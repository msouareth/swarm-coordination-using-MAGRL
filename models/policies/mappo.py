import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Normal
from torch_geometric.data import Data, Batch


class MAPPO:
    def __init__(self, actor, critic,
                 lr_actor=3e-4, lr_critic=1e-3,
                 gamma=0.99, lam=0.95,
                 clip_param=0.2, ppo_epochs=4,
                 entropy_coef=0.01):

        self.actor = actor
        self.critic = critic

        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=lr_actor)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=lr_critic)

        self.gamma = gamma
        self.lam = lam
        self.clip_param = clip_param
        self.ppo_epochs = ppo_epochs
        self.entropy_coef = entropy_coef

        self.mse_loss = nn.MSELoss()

    # ===============================
    # GAE
    # ===============================
    def compute_gae(self, rewards, values, next_values, dones):
        advantages = torch.zeros_like(rewards)
        last_gae_lam = 0

        for t in reversed(range(len(rewards))):
            next_non_terminal = 1.0 - dones[t]
            delta = rewards[t] + self.gamma * next_values * next_non_terminal - values[t]
            advantages[t] = last_gae_lam = delta + self.gamma * self.lam * next_non_terminal * last_gae_lam
            next_values = values[t] 

        returns = advantages + values
        return advantages.detach(), returns.detach()

    # ===============================
    # UPDATE
    # ===============================
    def update(self, buffer, advantages, returns):

        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        for _ in range(self.ppo_epochs):

            batches = buffer.generate_batches(advantages, returns)

            for batch in batches:
                obs_b, edge_b, global_b, actions_b, old_log_probs_b, returns_b, adv_b = batch

                # =========================
                # ACTOR
                # =========================
                actor_loss_total = 0
                entropy_total = 0

                B = len(obs_b)
                num_agents = actions_b.shape[1]

                # 1. Convert lists of graphs into a single PyG Batch block
                data_list = [Data(x=obs_b[i], edge_index=edge_b[i]) for i in range(B)]
                pyg_batch = Batch.from_data_list(data_list).to(obs_b.device)

                # 2. Process the entire batch through the GCN in ONE parallel pass
                mean_flat, std_flat = self.actor(pyg_batch.x, pyg_batch.edge_index)

                # 3. Reshape back to[Batch, Num_Agents, Action_Dim]
                mean = mean_flat.view(B, num_agents, -1)
                std = std_flat.view(B, num_agents, -1)

                dist = Normal(mean, std)

                # Calculate log probs and entropy
                new_log_probs = dist.log_prob(actions_b).sum(dim=-1)       # [B, num_agents]
                entropy = dist.entropy().sum(dim=-1).mean()                # Scalar

                ratio = torch.exp(new_log_probs - old_log_probs_b)         # [B, num_agents]

                # Expand advantages from [B] to [B, 1] to broadcast across agents
                adv_b_expanded = adv_b.unsqueeze(-1)                       

                surr1 = ratio * adv_b_expanded
                surr2 = torch.clamp(ratio, 1 - self.clip_param, 1 + self.clip_param) * adv_b_expanded

                # Take the mean over both batch and agents
                actor_loss = -torch.min(surr1, surr2).mean()

                actor_loss_total = actor_loss - self.entropy_coef * entropy

                self.actor_optimizer.zero_grad()
                actor_loss_total.backward()
                torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 0.5)
                self.actor_optimizer.step()

                # =========================
                # CRITIC
                # =========================
                values = self.critic(global_b)

                critic_loss = self.mse_loss(values, returns_b)

                self.critic_optimizer.zero_grad()
                critic_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 0.5)
                self.critic_optimizer.step()