import torch
import torch.nn as nn
from torch.distributions import Normal


class DecentralizedActorNetwork(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim, log_std_init=0.0):
        super(DecentralizedActorNetwork, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, action_dim),
            nn.Tanh(),
        )
        self.log_std = nn.Parameter(
            torch.ones(action_dim) * log_std_init, requires_grad=True
        )

    def forward(self, state):
        mu = self.model(state)
        
        log_std = torch.clamp(self.log_std, -20, 2)
        std = torch.exp(log_std).expand_as(mu)

        dist = Normal(mu, std)

        return dist