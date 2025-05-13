import torch
import torch.nn as nn

class WideAndDeep(nn.Module):
    def __init__(self, num_users, num_items, embed_dim, deep_layers=[128, 64], dropout=0.2):
        super().__init__()

        # --- Wide part: per-user & per-item bias ---
        self.user_bias = nn.Embedding(num_users, 1)
        self.item_bias = nn.Embedding(num_items, 1)

        # --- Deep part: embeddings ---
        self.user_embed = nn.Embedding(num_users, embed_dim)
        self.item_embed = nn.Embedding(num_items, embed_dim)

        # --- Deep network layers with Dropout ---
        layers = []
        input_size = 2 * embed_dim
        for h in deep_layers:
            layers.append(nn.Linear(input_size, h))
            layers.append(nn.ReLU(inplace=True))
            layers.append(nn.Dropout(dropout))
            input_size = h
        self.deep = nn.Sequential(*layers)

        # --- Final prediction layer ---
        self.out = nn.Linear(input_size + 1, 1)

    def forward(self, user, item):
        wide = self.user_bias(user) + self.item_bias(item)
        d_u = self.user_embed(user)
        d_i = self.item_embed(item)
        deep_input = torch.cat([d_u, d_i], dim=-1)
        deep_vec = self.deep(deep_input)
        combined = torch.cat([wide, deep_vec], dim=-1)
        return self.out(combined).squeeze(-1)