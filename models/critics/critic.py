import torch
import torch.nn as nn
from torch_geometric.nn import GCNConv


class PerAgentGCNCritic(nn.Module):

    def __init__(self, obs_dim: int, hidden_dim: int):
        super().__init__()

        # GCN backbone — identical topology to the actor
        self.conv1 = GCNConv(obs_dim, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, hidden_dim)

        # Per-node value head  (no pooling!)
        self.value_head = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        
        x = torch.relu(self.conv1(x, edge_index))
        x = torch.relu(self.conv2(x, edge_index))
        return self.value_head(x).squeeze(-1)   # [N]
