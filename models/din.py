import numpy as np

class DIN:
    def __init__(self, num_users, num_items, num_categories,
                 emb_dim=32, max_seq_len=20, dropout=0.2, eps_bn=1e-5):
        self.num_users = num_users
        self.num_items = num_items
        self.num_categories = num_categories
        self.d = emb_dim
        self.d2 = emb_dim // 2
        self.max_seq_len = max_seq_len
        self.dropout_rate = dropout
        self.eps_bn = eps_bn

        # Embeddings
        self.user_emb = np.random.randn(num_users, self.d) * np.sqrt(1/self.d)
        self.item_emb = np.random.randn(num_items, self.d2) * np.sqrt(1/self.d2)
        self.cate_emb = np.random.randn(num_categories, self.d2) * np.sqrt(1/self.d2)

        # Attention MLP weights: input 4*d -> 80 -> 40 -> 1
        self.W_a1 = np.random.randn(4*self.d, 80) * np.sqrt(2/(4*self.d))
        self.b_a1 = np.zeros(80)
        self.W_a2 = np.random.randn(80, 40) * np.sqrt(2/80)
        self.b_a2 = np.zeros(40)
        self.W_a3 = np.random.randn(40, 1) * np.sqrt(2/40)
        self.b_a3 = np.zeros(1)

        # Hist FC
        self.W_hf = np.random.randn(self.d, self.d) * np.sqrt(2/self.d)
        self.b_hf = np.zeros(self.d)

        # BatchNorm parameters for history
        self.gamma = np.ones(self.d)
        self.beta = np.zeros(self.d)

        # Deep MLP: input 3*d -> 80 -> 40 -> 1
        self.W_d1 = np.random.randn(3*self.d, 80) * np.sqrt(2/(3*self.d))
        self.b_d1 = np.zeros(80)
        self.W_d2 = np.random.randn(80, 40) * np.sqrt(2/80)
        self.b_d2 = np.zeros(40)
        self.W_d3 = np.random.randn(40, 1) * np.sqrt(2/40)
        self.b_d3 = np.zeros(1)

    def _relu(self, x):
        return np.maximum(0, x)

    def _sigmoid(self, x):
        return 1 / (1 + np.exp(-x))

    def _dropout(self, x):
        # Inference dropout (no-op)
        return x

    def _batch_norm(self, x):
        # x: (batch, d)
        mu = x.mean(axis=0)
        var = x.var(axis=0)
        x_norm = (x - mu) / np.sqrt(var + self.eps_bn)
        return self.gamma * x_norm + self.beta

    def attention(self, query, keys, lengths):
        # query: (B, d), keys: (B, T, d), lengths: (B,)
        B, T, d = keys.shape
        q = np.expand_dims(query, 1).repeat(T, axis=1)
        att_in = np.concatenate([q, keys, q - keys, q * keys], axis=2)  # (B, T, 4d)

        # MLP: 4d->80->40->1
        h1 = self._sigmoid(att_in.dot(self.W_a1) + self.b_a1)
        h1 = self._dropout(h1)
        h2 = self._sigmoid(h1.dot(self.W_a2) + self.b_a2)
        h2 = self._dropout(h2)
        att_logits = h2.dot(self.W_a3) + self.b_a3  # (B, T, 1)
        att_logits = att_logits.squeeze(2)

        # Mask padding
        mask = np.arange(T)[None, :] < lengths[:, None]
        att_logits[~mask] = -1e9

        # Scaled softmax
        scale = np.sqrt(d)
        exp = np.exp(att_logits / scale - np.max(att_logits/scale, axis=1, keepdims=True))
        att_score = exp / exp.sum(axis=1, keepdims=True)

        # Weighted sum
        hist = att_score[:, :, None] * keys  # (B, T, d)
        hist = hist.sum(axis=1)  # (B, d)
        return hist

    def forward(self, u, hist_seq, hist_len, item, cat):
        # Embeddings
        u_emb = self.user_emb[u]            # (B, d)
        i_emb = np.concatenate([self.item_emb[item], self.cate_emb[cat]], axis=1)  # (B, d)

        # History embeddings
        h_item = self.item_emb[hist_seq]    # (B, T, d2)
        # Expand to d if needed
        if h_item.shape[2] != u_emb.shape[1]:
            pad = np.zeros((*h_item.shape[:2], u_emb.shape[1] - h_item.shape[2]))
            keys = np.concatenate([h_item, pad], axis=2)
        else:
            keys = h_item

        # Attention pooling
        hist = self.attention(i_emb, keys, hist_len)

        # BatchNorm + FC + ReLU + Dropout
        hist = self._batch_norm(hist)
        hist = self._relu(hist.dot(self.W_hf) + self.b_hf)
        hist = self._dropout(hist)

        # Deep part
        din_in = np.concatenate([hist, i_emb, hist * i_emb], axis=1)  # (B, 3d)
        x1 = self._sigmoid(din_in.dot(self.W_d1) + self.b_d1)
        x1 = self._dropout(x1)
        x2 = self._sigmoid(x1.dot(self.W_d2) + self.b_d2)
        x2 = self._dropout(x2)
        out = x2.dot(self.W_d3) + self.b_d3  # (B, 1)
        return out.squeeze(1)
