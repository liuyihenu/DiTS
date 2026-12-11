class GatedFusion(nn.Module):
    def __init__(self, gcn_dim=128, bert_dim=768, out_dim=128, p_drop=0.1):
        super().__init__()
        # 1. BERT 降维
        self.proj_b = nn.Sequential(
            nn.LayerNorm(bert_dim),
            nn.Dropout(p_drop),
            nn.Linear(bert_dim, gcn_dim),
            nn.Tanh()
        )
        self.proj_g = nn.Identity()
        # 3. 门控网络
        self.gate_net = nn.Sequential(
            nn.Linear(gcn_dim * 2, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )

        # 4. 输出映射
        self.out_proj = nn.Linear(gcn_dim, out_dim)

        if gcn_dim == out_dim:
            nn.init.eye_(self.out_proj.weight)
            nn.init.zeros_(self.out_proj.bias)

    def forward(self, gcn_vec, bert_vec):
        bert_trans = self.proj_b(bert_vec)

        # 计算门控
        concat = torch.cat([gcn_vec, bert_trans], dim=1)
        alpha = self.gate_net(concat)

        # 融合
        # fused = alpha * gcn_vec + (1 - alpha) * bert_trans
        fused = gcn_vec + (1 - alpha) * bert_trans
        return self.out_proj(fused)
