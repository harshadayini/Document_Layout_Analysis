import torch
import torch.nn as nn
import torch.nn.functional as F

class NCF(nn.Module):
    def __init__(
        self,
        num_users: int,
        num_items: int,
        num_categories: int = None,  # Optional category embeddings like in DIN
        emb_dim: int = 32,
        mlp_layers: list[int] = [80, 40],
        dropout: float = 0.2,  # Reduced dropout to match DIN
        use_attention: bool = True  # Toggle attention mechanism
    ):
        super().__init__()
        # Split embedding dimension for more efficient representation
        d = emb_dim
        d2 = d // 2
        
        # GMF embeddings
        self.mf_user = nn.Embedding(num_users, d)
        self.mf_item = nn.Embedding(num_items, d)
        
        # MLP embeddings with more dimensions
        self.mlp_user = nn.Embedding(num_users, d)
        self.mlp_item = nn.Embedding(num_items, d)
        
        # Optional category embeddings (from DIN)
        self.use_categories = num_categories is not None
        if self.use_categories:
            self.cate_emb = nn.Embedding(num_categories, d2)
        
        # Attention mechanism (inspired by DIN)
        self.use_attention = use_attention
        if use_attention:
            self.att_mlp = nn.Sequential(
                nn.Linear(4 * d, 80),
                nn.Sigmoid(),
                nn.Dropout(dropout),
                nn.Linear(80, 40),
                nn.Sigmoid(),
                nn.Dropout(dropout),
                nn.Linear(40, 1)
            )
        
        # MLP tower with batch normalization like in DIN
        layers = []
        in_size = 2 * d
        for h in mlp_layers:
            layers += [
                nn.Linear(in_size, h),
                nn.BatchNorm1d(h),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
            ]
            in_size = h
        self.mlp = nn.Sequential(*layers)
        
        # Additional transformation layers similar to DIN
        self.bn_fusion = nn.BatchNorm1d(d + mlp_layers[-1])
        
        # Enhanced final output with more parameters
        self.output = nn.Sequential(
            nn.Linear(d + mlp_layers[-1], 40),
            nn.Sigmoid(),
            nn.Dropout(dropout),
            nn.Linear(40, 1)
        )
        
        # Initialization (keeping the initialization strategy)
        for emb in (self.mf_user, self.mf_item, self.mlp_user, self.mlp_item):
            nn.init.normal_(emb.weight, std=0.01)
        
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def attention_layer(self, query, keys):
        """Attention mechanism inspired by DIN"""
        B, d = query.size()
        T, _ = keys.size(1), keys.size(2)
        q = query.unsqueeze(1).expand(-1, T, -1)
        
        # Create attention input with element-wise operations
        att_in = torch.cat([q, keys, q - keys, q * keys], dim=-1)
        att_out = self.att_mlp(att_in).squeeze(-1)
        
        # Apply softmax with scaling
        att_score = F.softmax(att_out / (d ** 0.5), dim=1)
        att_out = torch.bmm(att_score.unsqueeze(1), keys).squeeze(1)
        return att_out

    def forward(self, user, item, categories=None, history=None):
        # GMF path with enhanced interactions
        mf_u = self.mf_user(user)
        mf_i = self.mf_item(item)
        
        # Element-wise product AND concatenation for more interaction signals
        mf_vec = mf_u * mf_i
        
        # MLP path
        mlp_u = self.mlp_user(user)
        mlp_i = self.mlp_item(item)
        
        # Optional category integration
        if self.use_categories and categories is not None:
            cat_emb = self.cate_emb(categories)
            mlp_i = torch.cat([mlp_i[:, :self.mf_item.embedding_dim//2], cat_emb], dim=1)
        
        # Attention mechanism if enabled and history provided
        if self.use_attention and history is not None:
            # Process history items
            hist_emb = self.mf_item(history)
            att_out = self.attention_layer(mf_i, hist_emb)
            # Combine attention output with user embedding
            mlp_u = mlp_u + att_out
        
        mlp_in = torch.cat([mlp_u, mlp_i], dim=-1)
        mlp_vec = self.mlp(mlp_in)
        
        # Enhanced fusion with batch normalization
        fusion = torch.cat([mf_vec, mlp_vec], dim=-1)
        fusion = self.bn_fusion(fusion)
        
        # Final prediction
        return self.output(fusion).squeeze(-1)
