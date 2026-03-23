import torch
import torch.nn as nn
from torch.distributions import Normal
from torch_geometric.nn import GCNConv


class ActorGCN(nn.Module):

    def __init__(self, obs_dim: int, hidden_dim: int, action_dim: int):
        super().__init__()

        self.conv1 = GCNConv(obs_dim, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, hidden_dim)

        self.policy_head = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.ReLU(),
            nn.Linear(64, action_dim),
        )


        self.log_std = nn.Parameter(torch.full((1, action_dim), -1.0))


    def forward(self, x, edge_index):
        x = torch.relu(self.conv1(x, edge_index))
        x = torch.relu(self.conv2(x, edge_index))

        mean = self.policy_head(x)
        std = torch.exp(self.log_std).expand_as(mean)

        dist = Normal(mean, std)

        pre_tanh = dist.rsample()
        action = torch.tanh(pre_tanh)

        log_prob = dist.log_prob(pre_tanh) - torch.log(1 - action.pow(2) + 1e-6)
        log_prob = log_prob.sum(dim=-1)

        entropy = dist.entropy().sum(dim=-1)

        return action, log_prob, entropy
        
