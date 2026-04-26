import numpy as np

class NCF:
    
    def __init__(
        self,
        num_users,
        num_items,
        num_categories=None,
        emb_dim=32,
        mlp_layers=[80, 40],
        dropout=0.2,
        use_attention=True
    ):
        # Model hyperparameters
        self.num_users = num_users
        self.num_items = num_items
        self.num_categories = num_categories
        self.d = emb_dim
        self.use_categories = num_categories is not None
        self.mlp_layers = mlp_layers
        self.dropout_rate = dropout
        self.use_attention = use_attention

        # Embeddings: MF and MLP share same dims
        # Initialize with normal(0, 0.01)
        self.mf_user = np.random.randn(num_users, self.d) * 0.01
        self.mf_item = np.random.randn(num_items, self.d) * 0.01
        self.mlp_user = np.random.randn(num_users, self.d) * 0.01
        self.mlp_item = np.random.randn(num_items, self.d) * 0.01
        if self.use_categories:
            self.cate_emb = np.random.randn(num_categories, self.d // 2) * 0.01

        # Attention MLP weights: input 4*d -> 80 -> 40 -> 1
        if use_attention:
            self.W_a1 = self._xavier((4*self.d, 80))
            self.b_a1 = np.zeros(80)
            self.W_a2 = self._xavier((80, 40))
            self.b_a2 = np.zeros(40)
            self.W_a3 = self._xavier((40, 1))
            self.b_a3 = np.zeros(1)

        # MLP layers: sequence of [Linear, BatchNorm, ReLU, Dropout]
        self.mlp_W = []
        self.mlp_b = []
        self.bn_gamma = []
        self.bn_beta = []
        in_size = 2 * self.d
        for h in mlp_layers:
            self.mlp_W.append(self._xavier((in_size, h)))
            self.mlp_b.append(np.zeros(h))
            # BatchNorm params
            self.bn_gamma.append(np.ones(h))
            self.bn_beta.append(np.zeros(h))
            in_size = h

        # Fusion batchnorm on concat [d + mlp_last]
        fusion_dim = self.d + mlp_layers[-1]
        self.bn_gamma_f = np.ones(fusion_dim)
        self.bn_beta_f = np.zeros(fusion_dim)

        # Final output MLP: [Linear(d+mlp) -> Sigmoid -> Dropout -> Linear(40->1)]
        self.W_o1 = self._xavier((fusion_dim, 40))
        self.b_o1 = np.zeros(40)
        self.W_o2 = self._xavier((40, 1))
        self.b_o2 = np.zeros(1)

    def _xavier(self, shape):
        fan_in, fan_out = shape
        limit = np.sqrt(6.0 / (fan_in + fan_out))
        return np.random.uniform(-limit, limit, size=shape)

    def _relu(self, x):
        return np.maximum(0, x)

    def _sigmoid(self, x):
        return 1 / (1 + np.exp(-x))

    def _dropout(self, x):
        # No-op for inference
        return x

    def _batch_norm(self, x, gamma, beta, eps=1e-5):
        # x: (batch, dim)
        mu = x.mean(axis=0)
        var = x.var(axis=0)
        x_norm = (x - mu) / np.sqrt(var + eps)
        return gamma * x_norm + beta

    def attention_layer(self, query, keys):
        # query: (B, d), keys: (B, T, d)
        B, T, d = keys.shape
        # Expand query
        q = np.expand_dims(query, 1).repeat(T, axis=1)
        # Build attention input
        att_in = np.concatenate([q, keys, q - keys, q * keys], axis=2)  # (B, T, 4d)
        # MLP
        h1 = self._sigmoid(att_in.dot(self.W_a1) + self.b_a1)
        h1 = self._dropout(h1)
        h2 = self._sigmoid(h1.dot(self.W_a2) + self.b_a2)
        h2 = self._dropout(h2)
        logits = h2.dot(self.W_a3) + self.b_a3  # (B, T, 1)
        logits = logits.squeeze(2)
        # Softmax scores
        scores = np.exp(logits / np.sqrt(d))
        scores /= scores.sum(axis=1, keepdims=True)
        # Weighted sum
        hist = (scores[:,:,None] * keys).sum(axis=1)
        return hist

    def forward(self, user, item, categories=None, history=None):
        # user, item: arrays of shape (B,)
        # MF vector
        mf_u = self.mf_user[user]
        mf_i = self.mf_item[item]
        mf_vec = mf_u * mf_i

        # MLP embeddings
        mlp_u = self.mlp_user[user]
        mlp_i = self.mlp_item[item]
        # Category embedding override half of item
        if self.use_categories and categories is not None:
            cat_e = self.cate_emb[categories]
            mlp_i = np.concatenate([mlp_i[:,:self.d//2], cat_e], axis=1)

        # Attention on history
        if self.use_attention and history is not None:
            hist_emb = self.mf_item[history]  # (B, T, d)
            att_out = self.attention_layer(mf_i, hist_emb)
            mlp_u = mlp_u + att_out

        # MLP forward
        x = np.concatenate([mlp_u, mlp_i], axis=1)
        for i in range(len(self.mlp_W)):
            x = x.dot(self.mlp_W[i]) + self.mlp_b[i]
            x = self._batch_norm(x, self.bn_gamma[i], self.bn_beta[i])
            x = self._relu(x)
            x = self._dropout(x)
        mlp_vec = x

        # Fusion
        fusion = np.concatenate([mf_vec, mlp_vec], axis=1)
        fusion = self._batch_norm(fusion, self.bn_gamma_f, self.bn_beta_f)

        # Output MLP
        o = self._sigmoid(fusion.dot(self.W_o1) + self.b_o1)
        o = self._dropout(o)
        logits = o.dot(self.W_o2) + self.b_o2  # (B, 1)
        return logits.squeeze(1)

