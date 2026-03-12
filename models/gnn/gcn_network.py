import torch
import torch.nn as nn
from torch_geometric.nn import GCNConv

class GCNNetwork(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, is_actor=False):
        super(GCNNetwork, self).__init__()
        self.is_actor = is_actor
        
        # Graph Feature Extractors
        self.conv1 = GCNConv(input_dim, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, hidden_dim)
        
        # Task-specific Output Heads
        if self.is_actor:
            self.action_mean = nn.Linear(hidden_dim, output_dim)
            # Log standard deviation for exploration noise
            self.action_log_std = nn.Parameter(torch.zeros(1, output_dim))
        else:
            self.value_head = nn.Linear(hidden_dim, output_dim)

    def forward(self, x, edge_index):
        # Apply GCN layers with ReLU activation
        x = torch.relu(self.conv1(x, edge_index))
        x = torch.relu(self.conv2(x, edge_index))
        
        if self.is_actor:
            mean = torch.tanh(self.action_mean(x)) # Bound between -1 and 1
            log_std = self.action_log_std.expand_as(mean)
            std = torch.exp(log_std)
            return mean, std
        else:
            value = self.value_head(x)
            return value