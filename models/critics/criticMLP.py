import torch
import torch.nn as nn

class CriticMLP(nn.Module):
    def __init__(self, obs_dim: int, hidden_dim: int, num_agents: int):
        super().__init__()
        
        self.mlp = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_agents),
        )

    def forward(self, x: torch.Tensor):   

        return self.mlp(x)