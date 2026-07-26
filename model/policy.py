# GNN-WTCDL 策略网络 — 空间感知边特征透传

import torch
import torch.nn as nn
from model.encoder import WTCDLEncoder


class WTCDLSchedulerNet(nn.Module):
    """GNN-WTCDL 元策略网络 — 通过 edge_attr 将物理距离信息注入 GNN 编码器。

    输入: 批量化二分图 (x, edge_index, edge_attr) + batch_vec
    输出: destroy/repair 算子 softmax 概率 + critic 价值估计
    """

    def __init__(self, d_in=5, hidden_dim=128, num_gnn_layers=3, dropout=0.0,
                 num_destroy_ops=4, num_repair_ops=2, heads=4):
        super().__init__()
        # GNN-WTCDL GNN 编码器: 接收 edge_attr，输出 2 * hidden_dim 的图级表示
        self.gnn_encoder = WTCDLEncoder(d_in, hidden_dim, num_gnn_layers, dropout, heads)

        # destroy 算子选择头
        self.mlp_destroy = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_destroy_ops),
        )

        # repair 算子选择头
        self.mlp_repair = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_repair_ops),
        )

        # critic 价值估计头
        self.mlp_critic = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x, edge_index, edge_attr, batch):
        """前向传播 — edge_attr 透传至编码器。"""
        Q_context = self.gnn_encoder(x, edge_index, edge_attr, batch)

        prob_d = torch.softmax(self.mlp_destroy(Q_context), dim=-1)
        prob_r = torch.softmax(self.mlp_repair(Q_context), dim=-1)
        values = self.mlp_critic(Q_context)

        return prob_d, prob_r, values
