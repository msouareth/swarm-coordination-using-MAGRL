import torch
from torch.utils.data.sampler import BatchSampler, SubsetRandomSampler

class RolloutBuffer:
    def __init__(self, num_steps, num_agents, obs_dim, action_dim, device="cpu"):
        self.step = 0
        self.num_steps = num_steps
        self.device = device
        self.num_agents = num_agents
        self.obs = torch.zeros(num_steps, num_agents, obs_dim).to(device)
        self.actions = torch.zeros(num_steps, num_agents, action_dim).to(device)
        self.log_probs = torch.zeros(num_steps, num_agents).to(device)
        self.rewards = torch.zeros(num_steps, num_agents).to(device) 
        self.values = torch.zeros(num_steps, num_agents).to(device)

        self.dones = torch.zeros(num_steps).to(device)
        self.edge_indices =[]
        self.edge_attrs = []

    def insert(self,edge_index,edge_attr, obs, action, log_prob, reward, value, done):
        self.obs[self.step] = obs
        self.actions[self.step] = action
        self.log_probs[self.step] = log_prob
        self.rewards[self.step] = reward  
        self.values[self.step] = value    
        self.dones[self.step] = done      
        self.edge_indices.append(edge_index)
        self.edge_attrs.append(edge_attr)
        self.step += 1

    def clear(self):
        self.step = 0
        self.edge_indices =[]
        self.edge_attrs = []

    def generate_batches(self, advantages, returns, num_mini_batches=5):
        T = self.step
        mini_batch_size = max(T // num_mini_batches, 1)

        sampler = BatchSampler(
            SubsetRandomSampler(range(T)),  
            mini_batch_size,
            drop_last=False
        )

        for indices in sampler:
            yield (
                [self.edge_indices[i] for i in indices],
                [self.edge_attrs[i] for i in indices],
                self.obs[indices],
                self.actions[indices],
                self.log_probs[indices],
                returns[indices],
                advantages[indices]
            )