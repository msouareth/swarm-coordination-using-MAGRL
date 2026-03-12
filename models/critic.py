import torch
import torch.nn as nn

class CentralizedCritic(nn.Module):
    """
    Centralized Critic mapping global states (the concatenated observations of all drones)
    to a Centralized State-Value $V(s)$. Used heavily in CTDE (MAPPO).
    """
    def __init__(self, global_state_dim, hidden_dim=(128, 128)):
        """
        Args:
            global_state_dim (int): The total dimension of concatenated states across all agents.
                                    e.g., if PyFlyt state per drone is 12D, and there are 10 drones,
                                    this would be 120.
            hidden_dim (tuple): Hidden layer topology of the Critic MLP.
        """
        super(CentralizedCritic, self).__init__()
        
        layers = []
        input_dim = global_state_dim
        
        # Build MLP from hidden dimensions
        for h_dim in hidden_dim:
            layers.append(nn.Linear(input_dim, h_dim))
            layers.append(nn.ReLU())
            input_dim = h_dim
            
        # Output layer maps to a single scalar Quality/Value
        layers.append(nn.Linear(input_dim, 1))
        
        self.value_head = nn.Sequential(*layers)

    def forward(self, global_state):
        """
        Forward pass.
        Args:
            global_state (Tensor): The concatenated state/observations of all agents.
                                   Shape: [batch_size, global_state_dim]
        Returns:
            state_value (Tensor): Shape [batch_size, 1]
        """
        # Validate dimensionality
        if global_state.dim() == 1:
            global_state = global_state.unsqueeze(0) # Add batch dimension if missing
            
        value = self.value_head(global_state)
        return value
