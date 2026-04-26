import numpy as np

class ClickCEM:
    

    def __init__(self, num_users, num_items, embed_dim, proj_dim=64, hidden_units=[128, 64]):
        # Model dimensions
        self.num_users = num_users
        self.num_items = num_items
        self.embed_dim = embed_dim
        self.proj_dim = proj_dim
        self.hidden_units = hidden_units

        # Embedding weight matrices
        self.user_embeddings = np.zeros((num_users, embed_dim))
        self.item_embeddings = np.zeros((num_items, embed_dim))

        # Projection MLP weights and biases
        # User projection: embed_dim -> proj_dim -> proj_dim
        self.W_u1 = np.zeros((embed_dim, proj_dim))
        self.b_u1 = np.zeros(proj_dim)
        self.W_u2 = np.zeros((proj_dim, proj_dim))
        self.b_u2 = np.zeros(proj_dim)
        # Item projection: embed_dim -> proj_dim -> proj_dim
        self.W_i1 = np.zeros((embed_dim, proj_dim))
        self.b_i1 = np.zeros(proj_dim)
        self.W_i2 = np.zeros((proj_dim, proj_dim))
        self.b_i2 = np.zeros(proj_dim)

        # MLP predictor: input 2*embed_dim -> hidden_units -> ... -> 1
        dims = [2 * embed_dim] + hidden_units + [1]
        self.Ws = []  # weights list
        self.bs = []  # biases list
        for fan_in, fan_out in zip(dims[:-1], dims[1:]):
            self.Ws.append(np.zeros((fan_in, fan_out)))
            self.bs.append(np.zeros(fan_out))

        # Initialize weights
        self._init_weights()

    def _init_weights(self):
        # Xavier uniform for embeddings
        limit_u = np.sqrt(6.0 / (self.num_users + self.embed_dim))
        self.user_embeddings = np.random.uniform(-limit_u, limit_u, self.user_embeddings.shape)
        limit_i = np.sqrt(6.0 / (self.num_items + self.embed_dim))
        self.item_embeddings = np.random.uniform(-limit_i, limit_i, self.item_embeddings.shape)

        # Kaiming normal for linear layers 
        def kaiming_normal(shape):
            fan_in = shape[0]
            std = np.sqrt(2.0 / fan_in)
            return np.random.randn(*shape) * std

        # Projection MLP
        self.W_u1 = kaiming_normal(self.W_u1.shape)
        self.b_u1.fill(0)
        self.W_u2 = kaiming_normal(self.W_u2.shape)
        self.b_u2.fill(0)
        self.W_i1 = kaiming_normal(self.W_i1.shape)
        self.b_i1.fill(0)
        self.W_i2 = kaiming_normal(self.W_i2.shape)
        self.b_i2.fill(0)

        # Predictor MLP
        for i in range(len(self.Ws)):
            self.Ws[i] = kaiming_normal(self.Ws[i].shape)
            self.bs[i].fill(0)

    def _relu(self, x):
        return np.maximum(0, x)

    def _normalize(self, x, axis=1, eps=1e-8):
        norm = np.linalg.norm(x, axis=axis, keepdims=True)
        return x / (norm + eps)

    def forward(self, user_indices, item_indices):
        # Lookup embeddings
        u_e = self.user_embeddings[user_indices]  # shape: (batch, embed_dim)
        i_e = self.item_embeddings[item_indices]  # shape: (batch, embed_dim)

        # User projection head
        x_u = u_e.dot(self.W_u1) + self.b_u1
        x_u = self._relu(x_u)
        x_u = x_u.dot(self.W_u2) + self.b_u2
        u_z = self._normalize(x_u, axis=1)

        # Item projection head
        x_i = i_e.dot(self.W_i1) + self.b_i1
        x_i = self._relu(x_i)
        x_i = x_i.dot(self.W_i2) + self.b_i2
        i_z = self._normalize(x_i, axis=1)

        # Concatenate original embeddings for predictor
        x = np.concatenate([u_e, i_e], axis=1)  # shape: (batch, 2*embed_dim)

        # Predictor MLP
        out = x
        for W, b in zip(self.Ws[:-1], self.bs[:-1]):
            out = self._relu(out.dot(W) + b)
        logits = out.dot(self.Ws[-1]) + self.bs[-1]  # shape: (batch, 1)
        logits = logits.reshape(-1)  # shape: (batch,)

        return logits, u_z, i_z

