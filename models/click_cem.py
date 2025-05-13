# models/click_cem.py

import torch
import torch.nn as nn
import torch.nn.functional as F

class ClickCEM(nn.Module):
    """
    Contrastive Embedding Predictive Model (CLICK-CEM)
    """
    def __init__(self, num_users, num_items, embed_dim, proj_dim=64, hidden_units=[128, 64]):
        super().__init__()
        self.user_embed = nn.Embedding(num_users, embed_dim)
        self.item_embed = nn.Embedding(num_items, embed_dim)

        self.user_proj = nn.Sequential(
            nn.Linear(embed_dim, proj_dim),
            nn.ReLU(inplace=True),
            nn.Linear(proj_dim, proj_dim)
        )
        self.item_proj = nn.Sequential(
            nn.Linear(embed_dim, proj_dim),
            nn.ReLU(inplace=True),
            nn.Linear(proj_dim, proj_dim)
        )

        mlp_layers = []
        input_size = 2 * embed_dim
        for h in hidden_units:
            mlp_layers += [nn.Linear(input_size, h), nn.ReLU(inplace=True)]
            input_size = h
        mlp_layers.append(nn.Linear(input_size, 1))
        self.predictor = nn.Sequential(*mlp_layers)

        self._init_weights()

    def _init_weights(self):
        nn.init.xavier_uniform_(self.user_embed.weight)
        nn.init.xavier_uniform_(self.item_embed.weight)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, user, item):
        u_e = self.user_embed(user)
        i_e = self.item_embed(item)

        u_z = F.normalize(self.user_proj(u_e), p=2, dim=1)
        i_z = F.normalize(self.item_proj(i_e), p=2, dim=1)

        x = torch.cat([u_e, i_e], dim=1)
        logits = self.predictor(x).squeeze(-1)
        return logits, u_z, i_z
