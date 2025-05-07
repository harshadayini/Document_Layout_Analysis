import torch
import torch.nn as nn

class WideAndDeep(nn.Module):
    def __init__(self, num_users, num_items, embed_dim, deep_layers=[128,64]):
        super().__init__()
        # Wide part: per‐user & per‐item bias
        self.user_bias = nn.Embedding(num_users, 1)
        self.item_bias = nn.Embedding(num_items, 1)

        # Deep embeddings
        self.user_embed = nn.Embedding(num_users, embed_dim)
        self.item_embed = nn.Embedding(num_items, embed_dim)

        # Deep network
        layers, input_size = [], 2*embed_dim
        for h in deep_layers:
            layers += [nn.Linear(input_size, h), nn.ReLU()]
            input_size = h
        self.deep = nn.Sequential(*layers)

        # Final deep output
        self.out = nn.Linear(input_size, 1)

    def forward(self, user, item):
        wide = self.user_bias(user) + self.item_bias(item)  # [B,1]
        d_u  = self.user_embed(user)
        d_i  = self.item_embed(item)
        deep_vec = self.deep(torch.cat([d_u, d_i], -1))
        deep_out = self.out(deep_vec)
        return (wide + deep_out).squeeze(-1)  # raw logits
