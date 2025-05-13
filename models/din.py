# models/din.py
import torch
import torch.nn as nn
import torch.nn.functional as F

class DIN(nn.Module):
    def __init__(self, num_users, num_items, num_categories,
                 emb_dim=32, max_seq_len=20, dropout=0.2):
        super().__init__()
        d = emb_dim
        d2 = d // 2

        # embeddings
        self.user_emb = nn.Embedding(num_users, d)
        self.item_emb = nn.Embedding(num_items, d2)
        self.cate_emb = nn.Embedding(num_categories, d2)

        # attention MLP: input is [q, k, q-k, q*k] of size 4*d
        self.att_mlp = nn.Sequential(
            nn.Linear(4 * d, 80),
            nn.Sigmoid(),
            nn.Dropout(dropout),
            nn.Linear(80, 40),
            nn.Sigmoid(),
            nn.Dropout(dropout),
            nn.Linear(40, 1)
        )

        # post-attention transform
        self.hist_bn = nn.BatchNorm1d(d)
        self.hist_fc = nn.Linear(d, d)
        self.hist_drop = nn.Dropout(dropout)

        # final DIN layers with dropout
        self.deep = nn.Sequential(
            nn.Linear(3 * d, 80),
            nn.Sigmoid(),
            nn.Dropout(dropout),
            nn.Linear(80, 40),
            nn.Sigmoid(),
            nn.Dropout(dropout),
            nn.Linear(40, 1)
        )

        self.max_seq_len = max_seq_len

    def attention(self, query, keys, lengths):
        B, T, d = keys.size()
        q = query.unsqueeze(1).expand(-1, T, -1)
        att_in = torch.cat([q, keys, q - keys, q * keys], dim=-1)
        att_out = self.att_mlp(att_in).squeeze(-1)

        mask = torch.arange(T, device=lengths.device).unsqueeze(0) < lengths.unsqueeze(1)
        att_out[~mask] = float('-inf')
        att_score = F.softmax(att_out / (d ** 0.5), dim=1)
        hist = torch.bmm(att_score.unsqueeze(1), keys).squeeze(1)
        return hist

    def forward(self, u, hist_seq, hist_len, item, cat):
        u_emb = self.user_emb(u)
        i_emb = torch.cat([self.item_emb(item), self.cate_emb(cat)], dim=1)

        h_item = self.item_emb(hist_seq)
        keys = torch.cat([h_item, torch.zeros_like(h_item)], dim=2) \
               if h_item.size(2) != u_emb.size(1) else h_item

        hist = self.attention(i_emb, keys, hist_len)
        hist = self.hist_bn(hist)
        hist = F.relu(self.hist_fc(hist))
        hist = self.hist_drop(hist)

        din_in = torch.cat([hist, i_emb, hist * i_emb], dim=1)
        out    = self.deep(din_in).squeeze(1)
        return out
