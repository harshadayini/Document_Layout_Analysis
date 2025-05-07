import torch
import torch.nn as nn
import torch.nn.functional as F

class DIN(nn.Module):
    def __init__(self, num_users, num_items, embed_dim, seq_len, hidden_units=[64, 32]):
        super().__init__()
        self.seq_len = seq_len
        
        # Embeddings with proper padding handling
        self.user_embedding = nn.Embedding(num_users + 1, embed_dim)
        self.item_embedding = nn.Embedding(num_items + 1, embed_dim, padding_idx=0)
        
        # Attention network with enhanced architecture
        self.attention = nn.Sequential(
            nn.Linear(4 * embed_dim, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Linear(128, 1)
        )
        # Final MLP with residual connections
        self.mlp = nn.Sequential(
            nn.Linear(2 * embed_dim, hidden_units[0]),
            nn.LayerNorm(hidden_units[0]),
            nn.GELU(),
            nn.Linear(hidden_units[0], hidden_units[1]),
            nn.LayerNorm(hidden_units[1]),
            nn.GELU(),
            nn.Linear(hidden_units[1], 1)
        )
        # Initialize embeddings
        self._init_weights()

    def _init_weights(self):
        nn.init.xavier_normal_(self.user_embedding.weight)
        nn.init.xavier_normal_(self.item_embedding.weight)
        for layer in self.attention:
            if isinstance(layer, nn.Linear):
                nn.init.kaiming_normal_(layer.weight)
        for layer in self.mlp:
            if isinstance(layer, nn.Linear):
                nn.init.kaiming_normal_(layer.weight)

    def forward(self, user, hist, target):
        # Create mask for padding items
        mask = (hist != 0).float()  # [B, seq_len]
        
        # Embeddings
        user_e = self.user_embedding(user)  # [B, D]
        hist_e = self.item_embedding(hist)  # [B, seq_len, D]
        target_e = self.item_embedding(target)  # [B, D]
        
        # Attention mechanism with masking
        tgt_exp = target_e.unsqueeze(1).expand_as(hist_e)  # [B, seq_len, D]
        att_input = torch.cat([
            hist_e, 
            tgt_exp,
            hist_e - tgt_exp,
            hist_e * tgt_exp
        ], dim=-1)  # [B, seq_len, 4D]
        
        att_scores = self.attention(att_input).squeeze(-1)  # [B, seq_len]
        att_scores = att_scores.masked_fill(mask == 0, -1e9)  # Mask padding
        att_weights = F.softmax(att_scores, dim=1)  # [B, seq_len]
        
        # Weighted sum of history embeddings
        agg_hist = (att_weights.unsqueeze(-1) * hist_e).sum(dim=1)  # [B, D]
        
        # Final prediction
        combined = torch.cat([agg_hist, target_e], dim=-1)  # [B, 2D]
        return self.mlp(combined).squeeze(-1)  # [B]

    def apply_mask(self, tensor, mask):
        return tensor * mask.unsqueeze(-1)