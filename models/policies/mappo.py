import torch
import torch.nn as nn
from torch.distributions import Normal

class MAPPO:
    def __init__(self, actor, critic, lr_actor=3e-4, lr_critic=1e-3, clip_ratio=0.2, ppo_epochs=5):
        self.actor = actor
        self.critic = critic
        self.clip_ratio = clip_ratio
        self.ppo_epochs = ppo_epochs
        
        self.optimizer_actor = torch.optim.Adam(self.actor.parameters(), lr=lr_actor)
        self.optimizer_critic = torch.optim.Adam(self.critic.parameters(), lr=lr_critic)
        self.mse_loss = nn.MSELoss()

    def select_action(self, obs, edge_index_local):
        """Called during simulation using the Decentralized Local Graph"""
        with torch.no_grad():
            mean, std = self.actor(obs, edge_index_local)
            dist = Normal(mean, std)
            action = dist.sample()
            log_prob = dist.log_prob(action).sum(dim=-1)
        return action, log_prob

    def get_value(self, obs, edge_index_global):
        """Called during training using the Centralized Global Graph"""
        with torch.no_grad():
            value = self.critic(obs, edge_index_global).squeeze()
        return value

    def update(self, buffer):
        """
        buffer is a list of tuples: 
        (obs, edge_local, edge_global, action, old_log_prob, return, advantage)
        """
        for _ in range(self.ppo_epochs):
            for obs, edge_local, edge_global, action, old_log_prob, ret, adv in buffer:
                
                # 1. Evaluate Current Actor
                mean, std = self.actor(obs, edge_local)
                dist = Normal(mean, std)
                log_prob = dist.log_prob(action).sum(dim=-1)
                entropy = dist.entropy().mean()

                # 2. PPO Actor Loss (with Clipping)
                ratio = torch.exp(log_prob - old_log_prob)
                surr1 = ratio * adv
                surr2 = torch.clamp(ratio, 1.0 - self.clip_ratio, 1.0 + self.clip_ratio) * adv
                actor_loss = -torch.min(surr1, surr2).mean() - 0.01 * entropy
                
                # 3. PPO Critic Loss
                value = self.critic(obs, edge_global).squeeze()
                critic_loss = self.mse_loss(value, ret)

                # 4. Backpropagation
                self.optimizer_actor.zero_grad()
                actor_loss.backward()
                self.optimizer_actor.step()

                self.optimizer_critic.zero_grad()
                critic_loss.backward()
                self.optimizer_critic.step()