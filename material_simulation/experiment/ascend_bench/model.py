from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class CrystalConv(nn.Module):
    """CGConv-style gated message passing using only native PyTorch ops."""

    def __init__(self, hidden_dim: int, edge_dim: int):
        super().__init__()
        message_dim = 2 * hidden_dim + edge_dim
        self.gate = nn.Linear(message_dim, hidden_dim)
        self.message = nn.Linear(message_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(
        self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor
    ) -> torch.Tensor:
        center, neighbor = edge_index[0], edge_index[1]
        pair = torch.cat((x[center], x[neighbor], edge_attr), dim=-1)
        message = self.gate(pair).sigmoid() * F.softplus(self.message(pair))
        # Embedding outputs stay FP32 under autocast while Linear outputs may be
        # FP16/BF16. index_add requires matching source and destination dtypes.
        message = message.to(dtype=x.dtype)

        aggregated = torch.zeros_like(x)
        aggregated.index_add_(0, center, message)
        degree = torch.zeros(x.size(0), dtype=x.dtype, device=x.device)
        degree.index_add_(0, center, torch.ones_like(center, dtype=x.dtype))
        aggregated = aggregated / degree.clamp_min(1.0).unsqueeze(-1)
        return self.norm(x + aggregated)


def global_mean_pool_native(
    x: torch.Tensor, batch: torch.Tensor, num_graphs: int
) -> torch.Tensor:
    pooled = x.new_zeros((num_graphs, x.size(-1)))
    pooled.index_add_(0, batch, x)
    count = x.new_zeros(num_graphs)
    count.index_add_(0, batch, torch.ones_like(batch, dtype=x.dtype))
    return pooled / count.clamp_min(1.0).unsqueeze(-1)


class CrystalGraphRegressor(nn.Module):
    def __init__(
        self,
        edge_dim: int,
        hidden_dim: int = 64,
        num_layers: int = 3,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.embedding = nn.Embedding(119, hidden_dim, padding_idx=0)
        self.convs = nn.ModuleList(
            [CrystalConv(hidden_dim, edge_dim) for _ in range(num_layers)]
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, data) -> torch.Tensor:
        x = self.embedding(data.z)
        for conv in self.convs:
            x = conv(x, data.edge_index, data.edge_attr)
        graph_features = global_mean_pool_native(x, data.batch, int(data.num_graphs))
        return self.head(graph_features).squeeze(-1)
