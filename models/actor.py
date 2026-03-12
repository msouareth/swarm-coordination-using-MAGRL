import torch
import torch.nn as nn
from torch.distributions import Normal

class ActorGNN(nn.Module):
    """
    Decentralized Actor network utilizing a GNN to process local observations
    enriched by communication with neighbors.
    """
    def __init__(self, gnn_model, gnn_output_dim, action_dim):
        """
        Args:
            gnn_model (nn.Module): The instantiated GNN (e.g., GCN or GAT).
            gnn_output_dim (int): The dimension of the node embeddings output by the GNN.
            action_dim (int): The number of continuous specific actions per drone (e.g. 4 for PyFlyt quadx).
        """
        super(ActorGNN, self).__init__()
        
        # 1. The Graph Neural Network for processing communications/observations
        self.gnn = gnn_model
        
        # 2. The Policy Head (MLP) mapping node embeddings to action logits (mean)
        self.policy_mean = nn.Sequential(
            nn.Linear(gnn_output_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, action_dim),
            nn.Tanh() # Assuming actions are normalized roughly between -1 and 1
        )
        
        # 3. Action Standard Deviation parameter (Trainable, state-independent or dependent)
        # Using a state-independent learnable log standard deviation is common in PPO logic.
        self.action_log_std = nn.Parameter(torch.zeros(1, action_dim))

    def forward(self, graph_data):
        """
        Forward pass.
        Args:
            graph_data (Data): PyT Geometric Data object containing `x` (features) and `edge_index`.
        Returns:
            action_mean (Tensor): Mean values of the action distribution.
            action_std (Tensor): Standard deviations of the action distribution.
        """
        # 1. Pass local observations through GNN to get graph-aware node embeddings
        node_embeddings = self.gnn(graph_data.x, graph_data.edge_index)
        
        # 2. Extract the action mean for each node (agent)
        action_mean = self.policy_mean(node_embeddings)
        
        # 3. Calculate action std
        # Broadcast to match shape (num_agents, action_dim)
        action_std = torch.exp(self.action_log_std).expand_as(action_mean)
        
        return action_mean, action_std

    def get_action(self, graph_data, deterministic=False):
        """
        Sample an action from the policy distribution.
        """
        action_mean, action_std = self.forward(graph_data)
        
        if deterministic:
            return action_mean, None # Log prob not needed for deterministic
            
        # Create Normal distribution
        dist = Normal(action_mean, action_std)
        
        # Sample action
        action = dist.sample()
        
        # Calculate log probability of sampled action
        action_log_prob = dist.log_prob(action).sum(dim=-1)
        
        # Clip action to valid range [-1.0, 1.0] representing PyFlyt controls
        action = torch.clamp(action, -1.0, 1.0)
        
        return action, action_log_prob
