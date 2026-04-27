import torch
import torch.nn as nn
import torch.optim as optim
from torch_geometric.data import Data, Batch

class MAPPOY:
    def __init__(self, actor, critic,config):

        self.actor = actor
        self.critic = critic
        self.n_agents = config.num_uavs
        self.actor_optimizer = optim.Adam(actor.parameters(), lr=config.lr_actor)
        self.critic_optimizer = optim.Adam(critic.parameters(), lr=config.lr_critic)

        self.gamma = config.gamma
        self.lam = config.gae_lambda
        self.clip_param = config.clip_param
        self.ppo_epochs = config.ppo_epochs
        self.entropy_coef = config.entropy_coef
        self.vf_coef = config.vf_coef
        self.device = config.device
        self.mse_loss = nn.MSELoss()
        self.batch_size = config.num_mini_batches




    def compute_gae(self, rewards, values, next_value, dones):
        T = rewards.shape[0]
        advantages = torch.zeros_like(rewards).to(self.device)
        last_gae = torch.zeros(self.n_agents).to(self.device)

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
        total_loss = 0
        for _ in range(self.ppo_epochs):
            batches = buffer.generate_batches(advantages, returns, self.batch_size)

            for batch in batches:
                edge_b,edge_attr_b, obs_b, actions_b, old_log_probs_b, returns_b, adv_b = batch

                B, num_agents, action_dim = actions_b.shape

                data_list =[Data(x=obs_b[i], edge_index=edge_b[i].long(),edge_attr=edge_attr_b[i]) for i in range(B)]
                pyg_batch = Batch.from_data_list(data_list).to(self.device)

                flat_actions = actions_b.view(B * num_agents, action_dim)

                dist = self.actor(pyg_batch.x, pyg_batch.edge_index, pyg_batch.edge_attr) 
                new_log_probs = dist.log_prob(flat_actions).sum(-1)
                entropy = dist.entropy().sum(-1)
                new_log_probs = new_log_probs.view(B, num_agents)
                entropy = entropy.view(B, num_agents)
                entropy_loss = -entropy.mean()
                total_loss += entropy_loss * self.entropy_coef

                ratio = torch.exp(new_log_probs - old_log_probs_b)
                surr1 = ratio * adv_b
                surr2 = torch.clamp(ratio, 1 - self.clip_param, 1 + self.clip_param) * adv_b

                actor_loss = -torch.min(surr1, surr2).mean()
                total_loss += actor_loss


                self.actor_optimizer.zero_grad()
                actor_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 0.5)
                self.actor_optimizer.step()

                # Critic naturally outputs[B, num_agents], matches returns_b [B, num_agents]
                values = self.critic(obs_b)
                # print(values.shape, returns_b.shape)
                critic_loss = self.mse_loss(values, returns_b)
                total_loss += critic_loss * self.vf_coef

                self.critic_optimizer.zero_grad()
                critic_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 0.5)
                self.critic_optimizer.step()
