import numpy as np

class WideAndDeep:
    
    def __init__(self, num_users, num_items, embed_dim, deep_layers=[128, 64], dropout=0.2, eps=1e-9):
        # Model hyperparameters
        self.num_users = num_users
        self.num_items = num_items
        self.embed_dim = embed_dim
        self.deep_layers = deep_layers
        self.dropout_rate = dropout
        self.eps = eps

        # Wide (bias) terms
        # Embedding biases: shape (N,1)
        self.user_bias = np.zeros((num_users, 1))
        self.item_bias = np.zeros((num_items, 1))

        # Deep embeddings
        limit = np.sqrt(6.0 / (num_users + embed_dim))
        self.user_embed = np.random.uniform(-limit, limit, (num_users, embed_dim))
        limit = np.sqrt(6.0 / (num_items + embed_dim))
        self.item_embed = np.random.uniform(-limit, limit, (num_items, embed_dim))

        # Deep MLP layers
        self.W_deep = []  # weights
        self.b_deep = []  # biases
        in_size = 2 * embed_dim
        for h in deep_layers:
            # Kaiming normal init for ReLU
            std = np.sqrt(2.0 / in_size)
            self.W_deep.append(np.random.randn(in_size, h) * std)
            self.b_deep.append(np.zeros(h))
            in_size = h

        # Final output layer: (deep_output_dim + 1) -> 1
        self.W_out = np.random.randn(in_size + 1, 1) * np.sqrt(2.0 / (in_size + 1))
        self.b_out = np.zeros(1)

    def _relu(self, x):
        return np.maximum(0, x)

    def _dropout(self, x):
        # No-op for inference
        return x

    def forward(self, user_indices, item_indices):
        # Wide part: biases
        # Look up biases and sum
        wide_u = self.user_bias[user_indices]    # (B,1)
        wide_i = self.item_bias[item_indices]    # (B,1)
        wide = wide_u + wide_i                   # (B,1)

        # Deep part: embeddings
        d_u = self.user_embed[user_indices]      # (B, embed_dim)
        d_i = self.item_embed[item_indices]      # (B, embed_dim)
        x = np.concatenate([d_u, d_i], axis=1)   # (B, 2*embed_dim)

        # Pass through deep MLP
        for W, b in zip(self.W_deep, self.b_deep):
            x = x.dot(W) + b                      # Linear
            x = self._relu(x)                    # ReLU
            x = self._dropout(x)                 # Dropout
        deep_vec = x                             # (B, deep_layers[-1])

        # Combine wide & deep
        combined = np.concatenate([wide, deep_vec], axis=1)  # (B, deep_output+1)

        # Final output linear
        logits = combined.dot(self.W_out) + self.b_out  # (B,1)
        return logits.squeeze(-1)               # (B,)

