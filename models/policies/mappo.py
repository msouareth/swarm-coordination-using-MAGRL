import torch
import torch.nn as nn
import torch.optim as optim
from torch_geometric.data import Data, Batch

class MAPPO:
    def __init__(self, actor, critic,
                 lr_actor=1e-4, lr_critic=3e-4,
                 gamma=0.99, lam=0.95,
                 clip_param=0.2, ppo_epochs=5,
                 entropy_coef=0.005):

        self.actor = actor
        self.critic = critic

        self.actor_optimizer = optim.Adam(actor.parameters(), lr=lr_actor)
        self.critic_optimizer = optim.Adam(critic.parameters(), lr=lr_critic)

        self.gamma = gamma
        self.lam = lam
        self.clip_param = clip_param
        self.ppo_epochs = ppo_epochs
        self.entropy_coef = entropy_coef

        self.mse_loss = nn.MSELoss()

    def compute_gae(self, rewards, values, next_value, dones):

        T = rewards.shape[0]

        advantages = torch.zeros_like(rewards)
        last_gae = 0.0

        for t in reversed(range(T)):
            mask = 1.0 - dones[t]

            delta = rewards[t] + self.gamma * next_value * mask - values[t]

            last_gae = delta + self.gamma * self.lam * mask * last_gae
            advantages[t] = last_gae

            next_value = values[t]

        returns = advantages + values
        return advantages.detach(), returns.detach()

    def update(self, buffer, advantages, returns):
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        batches = list(buffer.generate_batches(advantages, returns))   #####
        for _ in range(self.ppo_epochs):

            for batch in batches:
                obs_b, edge_b, global_b, actions_b, old_log_probs_b, returns_b, adv_b = batch
                B, num_agents, action_dim = actions_b.shape
                

                data_list =[Data(x=obs_b[i], edge_index=edge_b[i]) for i in range(B)]
                pyg_batch = Batch.from_data_list(data_list).to(obs_b.device)

                flat_actions = actions_b.view(B * num_agents, action_dim)

                dist = self.actor(pyg_batch.x, pyg_batch.edge_index)
                new_log_probs = dist.log_prob(flat_actions).sum(-1)  
                entropy = dist.entropy().sum(-1)

                new_log_probs = new_log_probs.view(B, num_agents)
                entropy = entropy.view(B, num_agents)

                ratio = torch.exp(new_log_probs - old_log_probs_b)

                surr1 = ratio * adv_b
                surr2 = torch.clamp(ratio, 1 - self.clip_param, 1 + self.clip_param) * adv_b

                actor_loss = -torch.min(surr1, surr2).mean()
                actor_loss -= self.entropy_coef * entropy.mean()

                self.actor_optimizer.zero_grad()
                actor_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 0.5)
                self.actor_optimizer.step()

                # Critic naturally outputs[B, num_agents], matches returns_b [B, num_agents]
                values = self.critic(global_b)
                critic_loss = self.mse_loss(values, returns_b)

                self.critic_optimizer.zero_grad()
                critic_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 0.5)
                self.critic_optimizer.step()

        print(f"Update done | Actor loss: {actor_loss.item():.4f} | Critic loss: {critic_loss.item():.4f}")

