# GNN-WTCDL 空间感知边特征编码器
#
# 核心改动: GCNConv → GATv2Conv (heads=4, edge_dim=1)
# 边特征: 高斯 RBF 距离 e_ij = exp(-d_ij² / (2*r²))

import torch
import torch.nn as nn
from torch_geometric.nn import GATv2Conv, global_max_pool, global_mean_pool


class WTCDLEncoder(nn.Module):
    """GNN-WTCDL 空间感知编码器 — 使用多头 GATv2Conv 接收物理距离边特征。

    输入节点特征: [pos_x, pos_y, is_target, weight_norm, cover_state]，共 d_in=5 维。
    边特征: edge_attr=[E, 1]，高斯 RBF 距离值。
    边: 传感器与目标之间的全连接二分图边。
    """

    def __init__(self, d_in=5, hidden_dim=128, num_layers=3, dropout=0.0, heads=4):
        super().__init__()
        self.feature_proj = nn.Linear(d_in, hidden_dim)
        self.proj_norm = nn.LayerNorm(hidden_dim)
        self.dropout = dropout

        self.convs = nn.ModuleList()
        for _ in range(num_layers):
            self.convs.append(GATv2Conv(
                in_channels=hidden_dim,
                out_channels=hidden_dim,
                heads=heads,
                concat=False,       # 输出维度保持为 hidden_dim（取平均）
                edge_dim=1,         # 声明边特征维度
            ))

    def forward(self, x, edge_index, edge_attr, batch=None):
        # x:          [(B*m + B*n), d_in]    批量化节点特征
        # edge_index: [2, E]                 批量化边索引
        # edge_attr:  [E, 1]                 批量化边特征（高斯 RBF 距离）
        # batch:      LongTensor             节点所属图索引
        # 返回: Q_context [B, 2 * hidden_dim]

        if batch is None:
            batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)

        # 1. 特征投影: Linear → LayerNorm → ReLU
        h = self.feature_proj(x)
        h = self.proj_norm(h)
        h = torch.relu(h)

        # 2. 多层 GATv2 消息传递（含 edge_attr，最后一层不加 dropout 和 ReLU）
        for i, conv in enumerate(self.convs):
            h = conv(h, edge_index, edge_attr=edge_attr)
            if i < len(self.convs) - 1:
                h = torch.relu(h)
                h = torch.dropout(h, p=self.dropout, train=self.training)

        # 3. 全局池化: max_pool + mean_pool → 拼接 → 2 * hidden_dim
        Q_max = global_max_pool(h, batch)
        Q_mean = global_mean_pool(h, batch)
        Q_context = torch.cat([Q_max, Q_mean], dim=-1)

        return Q_context
