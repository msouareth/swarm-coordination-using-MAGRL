import torch
import torch.nn as nn
from torch.distributions import Normal#,TransformedDistribution, TanhTransform
from torch_geometric.nn import GCNConv

class ActorGCN(nn.Module):
    def __init__(self, obs_dim: int, hidden_dim: int, action_dim: int):
        super().__init__()

        self.conv1 = GCNConv(obs_dim, hidden_dim, add_self_loops=False,normalize=False)
        # self.conv2 = GCNConv(hidden_dim, hidden_dim, add_self_loops=False,normalize=False)

        self.policy_head = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.ReLU(),
            nn.Linear(64, action_dim),
            nn.Tanh(),
        )

        self.log_std = nn.Parameter(torch.ones(action_dim) * 0.5)          



    def forward(self, x, edge_index):
        x = torch.relu(self.conv1(x, edge_index))
        # x = torch.relu(self.conv2(x, edge_index))

        mean = self.policy_head(x)

        log_std = torch.clamp(self.log_std, -20, 2)
        std = torch.exp(log_std).expand_as(mean)    

        dist = Normal(mean, std)
        
        return dist   

        