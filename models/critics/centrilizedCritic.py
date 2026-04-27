import torch
import torch.nn as nn


class CentralizedCriticNetwork(nn.Module):
    def __init__(self, state_dim, hidden_dim=256):
        super(CentralizedCriticNetwork, self).__init__()
        self.query = nn.Linear(state_dim, hidden_dim)
        self.key = nn.Linear(state_dim, hidden_dim)
        self.value = nn.Linear(state_dim, hidden_dim)

        self.mha = nn.MultiheadAttention(
            embed_dim=hidden_dim, num_heads=4, batch_first=True
        )

        self.layers = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, state):
        query = self.query(state)
        key = self.key(state)
        value = self.value(state)

        attn_output, _ = self.mha(query, key, value)
        
        values = self.layers(attn_output).squeeze(-1) 
        return values