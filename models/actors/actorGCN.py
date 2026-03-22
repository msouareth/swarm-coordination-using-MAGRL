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
            nn.Tanh(),  
        )


        self.log_std = nn.Parameter(torch.full((1, action_dim), -1.0))


    def forward(self, x: torch.Tensor, edge_index: torch.Tensor):
        
        x = torch.relu(self.conv1(x, edge_index))
        x = torch.relu(self.conv2(x, edge_index))
        mean = self.policy_head(x)
        std = torch.exp(self.log_std).expand_as(mean)
        return mean, std


    def get_action(self, x: torch.Tensor, edge_index: torch.Tensor,
                   deterministic: bool = False):
        
        mean, std = self.forward(x, edge_index)

        if deterministic:
            return mean.detach(), None

        dist = Normal(mean, std)
        action = dist.sample()
        log_prob = dist.log_prob(action).sum(dim=-1)  
        action = torch.clamp(action, -1.0, 1.0)
        return action.detach(), log_prob.detach()

    def evaluate_actions(self, x: torch.Tensor, edge_index: torch.Tensor,
                         actions: torch.Tensor):
        
        mean, std = self.forward(x, edge_index)
        dist = Normal(mean, std)
        log_prob = dist.log_prob(actions).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        return log_prob, entropy
