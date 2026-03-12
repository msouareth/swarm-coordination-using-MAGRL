import torch
from torch_geometric.data import Data, Batch

class GraphReplayBuffer:
    """
    A rollout buffer specifically designed for MARL with GNNs under CTDE.
    It stores local graphs (for the Actor) and global states (for the Centralized Critic).
    """
    def __init__(self, capacity, num_agents, global_state_dim, action_dim):
        self.capacity = capacity
        self.num_agents = num_agents
        
        # Buffer containers
        self.graphs = [None] * capacity          # List of PyG Data objects
        self.global_states = torch.zeros(capacity, global_state_dim)
        
        # Actions are stored per agent
        self.actions = torch.zeros(capacity, num_agents, action_dim)
        self.action_log_probs = torch.zeros(capacity, num_agents)
        
        # Rewards and values
        self.rewards = torch.zeros(capacity, num_agents)
        self.values = torch.zeros(capacity, 1)    # Centralized Critic outputs single value
        self.returns = torch.zeros(capacity, 1)   # Computed monte-carlo returns
        self.advantages = torch.zeros(capacity, 1) # Computed advantages
        
        self.dones = torch.zeros(capacity, 1)
        
        self.ptr = 0
        self.size = 0

    def add(self, graph_data, global_state, action, log_prob, reward, value, done):
        """
        Store a single step of experience.
        """
        if self.ptr >= self.capacity:
            return # Buffer full
            
        self.graphs[self.ptr] = graph_data
        
        # Ensure tensors
        self.global_states[self.ptr] = torch.as_tensor(global_state, dtype=torch.float32)
        self.actions[self.ptr] = torch.as_tensor(action, dtype=torch.float32)
        self.action_log_probs[self.ptr] = torch.as_tensor(log_prob, dtype=torch.float32)
        self.rewards[self.ptr] = torch.as_tensor(reward, dtype=torch.float32)
        self.values[self.ptr] = torch.as_tensor(value, dtype=torch.float32)
        self.dones[self.ptr] = torch.as_tensor(done, dtype=torch.float32)
        
        self.ptr += 1
        self.size = min(self.size + 1, self.capacity)

    def compute_returns_and_advantages(self, last_value, gamma=0.99, gae_lambda=0.95):
        """
        Generalized Advantage Estimation (GAE).
        Computed centrally using the Critic's values.
        """
        gae = 0
        for step in reversed(range(self.size)):
            if step == self.size - 1:
                next_non_terminal = 1.0 - self.dones[-1].item()
                next_value = last_value
            else:
                next_non_terminal = 1.0 - self.dones[step].item()
                next_value = self.values[step + 1]
                
            # Mean reward across all agents vs central value
            # (In some MARL setups, you compute agent-specific advantages. 
            # For a fully cooperative swarm, often the mean global reward is used.)
            step_reward = self.rewards[step].mean() 
            
            delta = step_reward + gamma * next_value * next_non_terminal - self.values[step]
            gae = delta + gamma * gae_lambda * next_non_terminal * gae
            
            self.advantages[step] = gae
            self.returns[step] = gae + self.values[step]

    def get_batches(self, batch_size):
        """
        Generator that yields mini-batches of experiences.
        Uses PyTorch Geometric's Batch.from_data_list to collate graphs.
        """
        indices = torch.randperm(self.size)
        
        for start_idx in range(0, self.size, batch_size):
            batch_indices = indices[start_idx:start_idx + batch_size]
            
            # Collate graph objects into a single large disjoint graph batch
            graph_batch_list = [self.graphs[i] for i in batch_indices]
            batch_graphs = Batch.from_data_list(graph_batch_list)
            
            yield (
                batch_graphs,
                self.global_states[batch_indices],
                self.actions[batch_indices],
                self.action_log_probs[batch_indices],
                self.returns[batch_indices],
                self.advantages[batch_indices]
            )
            
    def clear(self):
        """Reset the buffer."""
        self.ptr = 0
        self.size = 0
