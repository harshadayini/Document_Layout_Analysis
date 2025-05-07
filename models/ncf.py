import torch
import torch.nn as nn

class NCF(nn.Module):
    def __init__(self, num_users, num_items, embed_dim, mlp_layers=[64,32,16,8]):
        super().__init__()
        # GMF embeddings
        self.mf_user = nn.Embedding(num_users, embed_dim)
        self.mf_item = nn.Embedding(num_items, embed_dim)
        # MLP embeddings
        self.mlp_user = nn.Embedding(num_users, embed_dim)
        self.mlp_item = nn.Embedding(num_items, embed_dim)

        # MLP layers
        layers, input_size = [], 2*embed_dim
        for h in mlp_layers:
            layers += [nn.Linear(input_size, h), nn.ReLU()]
            input_size = h
        self.mlp = nn.Sequential(*layers)

        # Final output
        self.output = nn.Linear(embed_dim + mlp_layers[-1], 1)

    def forward(self, user, item):
        # GMF part
        mf_u = self.mf_user(user)
        mf_i = self.mf_item(item)
        mf_vec = mf_u * mf_i

        # MLP part
        mlp_u = self.mlp_user(user)
        mlp_i = self.mlp_item(item)
        mlp_vec = self.mlp(torch.cat([mlp_u, mlp_i], dim=-1))

        # Concatenate and score
        vec = torch.cat([mf_vec, mlp_vec], dim=-1)
        out = self.output(vec).squeeze(-1)
        return out  # raw logits
