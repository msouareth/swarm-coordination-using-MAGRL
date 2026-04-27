import torch
import torch.nn as nn
from torch.distributions import Normal
from torch_geometric.nn import GATv2Conv          

class ActorGAT(nn.Module):
    def __init__(
        self,
        obs_dim: int,
        hidden_dim: int,
        action_dim: int,
        edge_feat_dim,
        heads: int = 4,                           
        log_std_init: float = 0.0
    ):
        super().__init__()

        
        self.conv1 = GATv2Conv(
            in_channels=obs_dim,
            out_channels=hidden_dim,
            heads=heads,
            concat=True,
            edge_dim=edge_feat_dim,                         
            dropout=0.0
        )
        
        self.conv2 = GATv2Conv(
            in_channels=hidden_dim * heads,
            out_channels=hidden_dim,
            heads=1,                              
            concat=False,  
            edge_dim=edge_feat_dim,                        
            dropout=0.0
        )

        
        self.policy_head = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.Tanh(),
            nn.Linear(64, action_dim),            
        )

        self.log_std = nn.Parameter(
            torch.zeros(action_dim) + log_std_init
        )

    def forward(self, x, edge_index,edge_attr):
        # x shape:          (n_nodes, obs_dim)
        # edge_index shape: (2, n_edges)

        x = torch.relu(self.conv1(x, edge_index,edge_attr))
        x = self.conv2(x, edge_index,edge_attr)
 
        mean = self.policy_head(x)

        log_std = torch.clamp(self.log_std, -20, 2)
        std     = torch.exp(log_std).expand_as(mean)

        return Normal(mean, std)