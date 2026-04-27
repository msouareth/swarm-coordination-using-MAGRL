    import numpy as np
    import torch
    from PyFlyt.core import Aviary
    from scipy.spatial.transform import Rotation as R
    import torch
    import torch.nn as nn
    from torch.distributions import Normal#,TransformedDistribution, TanhTransform
    from torch_geometric.nn import GCNConv
    import torch.optim as optim
    from torch_geometric.data import Data, Batch
    from torch.utils.data.sampler import BatchSampler, SubsetRandomSampler
    import matplotlib.pyplot as plt
    import wandb



    class FlockingEnv:
        def __init__(self, num_uavs=5, safe_radius=0.3, max_steps=1000, render=False):
            self.num_uavs = num_uavs
            self.safe_radius = safe_radius
            self.max_steps = max_steps
            self.current_step = 0
            
            self.positions = np.zeros((self.num_uavs, 3))
            self.velocities = np.zeros((self.num_uavs, 3))
            
            self.goal_pos = np.array([
                3.0,
                3.0, 
                3.0 
            ])

            # self.start_pos = self.generate_safe_positions(self.num_uavs, self.safe_radius)    
            self.start_pos = self.generate_circle_spawn(self.num_uavs)                
            start_orn = np.zeros((self.num_uavs, 3))

            self.env = Aviary(
                start_pos=self.start_pos,
                start_orn=start_orn,
                drone_type="quadx",
                render=render
            )


            self.env.set_mode(4)
            self.env.register_all_new_bodies()  
            self.bounds = ((-4, 4), (-4, 4), (2, 5))
        
        def generate_safe_positions(self, num_drones, safe_radius, xy_limit=3.0, z_min=3.0, z_max=4.0, max_attempts=1000):
            positions =[]
            for i in range(num_drones):
                for attempt in range(max_attempts):
                    candidate = np.array([
                        np.random.uniform(-2, -1),  
                        np.random.uniform(-2, -1),  
                        3.0 #np.random.uniform(z_min, z_max)         
                    ])
                    if all(np.linalg.norm(candidate - np.array(pos)) >= safe_radius for pos in positions):
                        positions.append(candidate)
                        break
                else:
                    raise ValueError("Could not place drone without violating safe radius.")
            return np.array(positions)

        def generate_circle_spawn(self,n_agents, radius=0.5, altitude=3.0, center=(-3.0, -3.0)):
            angles    = np.linspace(0, 2 * np.pi, n_agents, endpoint=False)
            positions = np.array([
                [
                    center[0] + radius * np.cos(a),
                    center[1] + radius * np.sin(a),
                    altitude
                ]
                for a in angles
            ])
            return positions


        def get_global_velocity(self,state):
    
            rpy = state[1, :] 
            body_vel = state[2, :] 
            rot = R.from_euler('xyz', rpy)
            
            global_vel = rot.apply(body_vel)
            
            return global_vel
    

        def reset(self):
        
            self.env.reset()
            self.env.set_mode(4)
            self.current_step = 0

            self.prev_pairwise_dist = np.zeros((self.num_uavs, self.num_uavs))
            for i in range(self.num_uavs):
                for j in range(self.num_uavs):
                    if i != j:
                        d = np.linalg.norm(self.positions[i] - self.positions[j])
                        self.prev_pairwise_dist[i][j] = d

            obs = self.get_obs()

            return obs, self.positions.copy()

        def step(self, actions):
            self.current_step += 1
            full_actions = np.hstack([
                actions,                                          
                np.zeros((self.num_uavs, 1)),                    
                np.full((self.num_uavs, 1), 3.0)                 
            ])
                
            
            self.env.set_all_setpoints(full_actions)
            self.env.step()

            obs = self.get_obs()
            rewards = self.compute_rewards()

            dists_to_goal = np.linalg.norm(self.positions - self.goal_pos, axis=1)
            goal_radius = 1.0
            all_in_goal = np.all(dists_to_goal <= goal_radius)
            if all_in_goal :
                rewards+=100

            
            done = all_in_goal or (self.current_step >= self.max_steps) 
            return obs, self.positions.copy(), rewards, done

        def get_obs(self):
            positions =[]
            velocities =[]
            states =[]

            for i in range(self.num_uavs):
                _,_,_,pos = self.env.state(i)
                positions.append(pos)

            positions = np.array(positions)
            center_of_mass = np.mean(positions, axis=0)

            for i in range(self.num_uavs):
                ang_vel, orn,vel, pos = self.env.state(i)
                # vel=self.get_global_velocity(self.env.state(i))   
                
                velocities.append(vel[:2])
                yaw=orn[2]  
                yaw_rate=ang_vel[2] 
                rel_pos_goal=self.goal_pos-pos 
                rel_pos_cen_goal=center_of_mass-self.goal_pos 
                

                flat_state = np.concatenate([vel[:2],rel_pos_goal[:2]])
                states.append(flat_state)

            self.positions = np.array(positions)
            self.velocities = np.array(velocities)
    

            return torch.tensor(np.array(states), dtype=torch.float32)  

        def compute_rewards(self): 
            rewards = np.zeros(self.num_uavs)
            
        
                                        
            for i in range(self.num_uavs):
                pos_i = self.positions[i]

                r_cohesion = 0.0
                for j in range(self.num_uavs):
                    if i != j:
                        d = np.linalg.norm(self.positions[i] - self.positions[j])
                        distance_change = abs(d - self.prev_pairwise_dist[i][j]) 
                        if distance_change == 0:
                            r_cohesion +=1
                        else:   
                            r_cohesion -= distance_change

                r_goal=0.0
                dist_to_goal = np.linalg.norm(pos_i - self.goal_pos)
                if dist_to_goal < 1.0 :
                    r_goal += 1.0
                else :
                    r_goal -= dist_to_goal

                rewards[i] = r_goal 

            rewards = rewards / 10.0 
            return torch.tensor(rewards, dtype=torch.float32)   




    class ActorGCN(nn.Module):
        def __init__(self, obs_dim: int, hidden_dim: int, action_dim: int):
            super().__init__()

            self.conv1 = GCNConv(obs_dim, hidden_dim, add_self_loops=False,normalize=False)
            self.conv2 = GCNConv(hidden_dim, hidden_dim, add_self_loops=False,normalize=False)

            self.policy_head = nn.Sequential(
                nn.Linear(hidden_dim, 64),
                nn.ReLU(),
                nn.Linear(64, action_dim),
                nn.Tanh(),
            )

            self.log_std = nn.Parameter(torch.ones(action_dim) * -1.0)          



        def forward(self, x, edge_index):
            x = torch.relu(self.conv1(x, edge_index))
            x = torch.relu(self.conv2(x, edge_index))

            mean = self.policy_head(x)

            log_std = torch.clamp(self.log_std, -20, 2)
            std = torch.exp(log_std).expand_as(mean)    

            dist = Normal(mean, std)
            
            return dist   

            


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
            # return self.layers(attn_output.mean(dim=1))
            values = self.layers(attn_output).squeeze(-1) 
            return values


    class MAPPOY:
        def __init__(self, actor, critic,n_agents,
                    lr_actor=1e-4, lr_critic=3e-4,
                    gamma=0.99, lam=0.95,
                    clip_param=0.2, ppo_epochs=5,
                    entropy_coef=0.005,vf_coef=0.5):

            self.actor = actor
            self.critic = critic
            self.n_agents = n_agents
            self.actor_optimizer = optim.Adam(actor.parameters(), lr=lr_actor)
            self.critic_optimizer = optim.Adam(critic.parameters(), lr=lr_critic)

            self.gamma = gamma
            self.lam = lam
            self.clip_param = clip_param
            self.ppo_epochs = ppo_epochs
            self.entropy_coef = entropy_coef
            self.vf_coef = vf_coef
            self.device = "cpu"
            self.mse_loss = nn.MSELoss()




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
            batches = list(buffer.generate_batches(advantages, returns))   #####
            total_loss = 0
            for _ in range(self.ppo_epochs):

                for batch in batches:
                    edge_b,obs_b, global_b, actions_b, old_log_probs_b, returns_b, adv_b = batch

                    B, num_agents, action_dim = actions_b.shape

                    data_list =[Data(x=obs_b[i], edge_index=edge_b[i].long()) for i in range(B)]
                    pyg_batch = Batch.from_data_list(data_list).to(self.device)

                    flat_actions = actions_b.view(B * num_agents, action_dim)

                    dist = self.actor(pyg_batch.x, pyg_batch.edge_index) 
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



    class RolloutBuffer:
        def __init__(self, num_steps, num_agents, obs_dim, global_state_dim, action_dim, device="cpu"):
            self.step = 0
            self.num_steps = num_steps
            self.device = device
            self.num_agents = num_agents

            self.obs = torch.zeros(num_steps, num_agents, obs_dim).to(device)
            self.global_states = torch.zeros(num_steps, global_state_dim).to(device)

            self.actions = torch.zeros(num_steps, num_agents, action_dim).to(device)
            self.log_probs = torch.zeros(num_steps, num_agents).to(device)

            self.rewards = torch.zeros(num_steps, num_agents).to(device) 
            
            # FIXED: values array now tracks value per agent
            self.values = torch.zeros(num_steps, num_agents).to(device)

            self.dones = torch.zeros(num_steps).to(device)
            self.edge_indices =[]

        def insert(self,edge_index, obs, global_state, action, log_prob, reward, value, done):
            self.obs[self.step] = obs
            self.global_states[self.step] = global_state
            self.actions[self.step] = action
            self.log_probs[self.step] = log_prob
            self.rewards[self.step] = reward  
            self.values[self.step] = value    
            self.dones[self.step] = done      
            self.edge_indices.append(edge_index)
            self.step += 1

        def clear(self):
            self.step = 0
            self.edge_indices =[]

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
                    self.obs[indices],
                    self.global_states[indices],
                    self.actions[indices],
                    self.log_probs[indices],
                    returns[indices],
                    advantages[indices]
                )


    def get_adjacency_matrix(positions, k=3):
        pos_tensor = torch.tensor(positions, dtype=torch.float32)
        num_agents = pos_tensor.shape[0]
        dist_matrix = torch.cdist(pos_tensor, pos_tensor, p=2)
        adj_matrix = torch.zeros((num_agents, num_agents))

        _, knn_indices = torch.topk(dist_matrix, k=k+1, largest=False)
        for i in range(num_agents):
            # exclude self-loop by removing the first element (the node itself)
            neighbors = knn_indices[i][knn_indices[i] != i]
            adj_matrix[i, neighbors] = 1.0

        return adj_matrix

    def adj_to_edge_index(adj):
        edges = adj.nonzero(as_tuple=False).t().contiguous()
        return edges[[1, 0]]  # directed edges

    def get_fully_connected_edge_index(num_agents, device='cpu'):
        src, dst = [], []
        for i in range(num_agents):
            for j in range(num_agents):
                # if i != j:
                src.append(i)
                dst.append(j)
        return torch.tensor([src, dst], dtype=torch.long, device=device)


    def plot_uavs(positions_list, goal_pos=None, episode=0, goal_size=0.5):
        """
        positions_list: list of UAV positions per step, each shape (N, 3) [x, y, z]
        goal_pos: [x, y] or [x, y, z] of the goal
        goal_size: half-length of the square side (in meters)
        """
        plt.figure(figsize=(6,6))
        
        for step_idx, positions in enumerate(positions_list):
            plt.clf()  # Clear previous frame

            # Convert tensor to numpy if needed
            if torch.is_tensor(positions):
                positions = positions.cpu().numpy()

            x = positions[:, 0]
            y = positions[:, 1]
            z = positions[:, 2]  # altitude for coloring

            # UAV scatter plot
            plt.scatter(x, y, c=z, cmap='viridis', s=50)
            plt.colorbar(label='Altitude')

            # Plot the goal as a square
            if goal_pos is not None:
                gx, gy ,gz = goal_pos[:3]
                square = plt.Rectangle(
                    (gx - goal_size, gy - goal_size),
                    2*goal_size,
                    2*goal_size,
                    color='red',
                    alpha=0.3,
                    label='Goal'
                )
                plt.gca().add_patch(square)
                plt.scatter(gx, gy, c='red', s=50)  # mark center of goal

                # Annotate the goal coordinates
                plt.text(gx + 0.1, gy + 0.1,f"({gx:.2f}, {gy:.2f})", color='red', fontsize=9)

            # Keep plot limits fixed
            plt.xlim(-4, 4)
            plt.ylim(-4, 4)
            plt.title(f"Episode {episode+1} | Step {step_idx+1}")
            plt.xlabel("X")
            plt.ylabel("Y")
            plt.legend(loc='upper right')

            plt.pause(0.001)  # short pause for animation

        
        plt.close()

    def train_swarm():
        num_uavs = 5
        obs_dim = 4
        action_dim = 2
        hidden_dim = 64
        global_state_dim = num_uavs * obs_dim

        num_episodes = 5000
        steps_per_episode = 1000
        train_every = 250  

        device = "cuda" if torch.cuda.is_available() else "cpu"

        print(f"Training on: {device}")



        wandb.login(key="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")
        wandb.init(
        project="pyflyt-swarm",
        name="experiment 20-04-2026/1",
        config={
            "num_uavs": num_uavs,
            "safe_radius": 0.5,
            "max_steps": steps_per_episode,
            "learning_rate": 5e-4,
            "reward_type": "shape + goal",
            "graph_type": "fully_connected",
            "mode": 4,
            "start_positions":"fixed",
            "goal_postion":"fixed",
            "episodes":num_episodes,
            "rewards":"per_agent"
        }
        )

        env = FlockingEnv(
            num_uavs=num_uavs,
            safe_radius=0.3,
            max_steps=steps_per_episode,
            render=False
        )

        actor = ActorGCN(obs_dim, hidden_dim,action_dim).to(device)  
        critic = CentralizedCriticNetwork(obs_dim, hidden_dim).to(device)
        mappo = MAPPOY(actor, critic,num_uavs)

        buffer = RolloutBuffer(  
            train_every, 
            num_uavs,
            obs_dim,
            global_state_dim,
            action_dim,
            device=device
        )

        all_rewards =[]
        all_ep_reward_sum = []

        for episode in range(num_episodes):
            plot_positions = []
            obs, positions = env.reset()
            obs = obs.to(device)
            episode_reward = torch.zeros(num_uavs)
            ep_reward_sum = 0.0

            for step in range(steps_per_episode):
                edge_index = get_fully_connected_edge_index(num_uavs, device)
                global_state = obs.flatten()
                obs_tensor = obs.clone().detach().to(device)

                with torch.no_grad():
                    dist = actor(obs_tensor, edge_index)
                    raw_action = dist.sample()                                        
                    log_prob = dist.log_prob(raw_action).sum(-1) #- torch.log(1 - raw_action.pow(2) + 1e-6).sum(-1)

                    state = obs_tensor.unsqueeze(0)
                    value = critic(state).squeeze(0)
                    # values_repeated = value.repeat_interleave(repeats=num_uavs, dim=0)  
                    # state_for_critic = obs.unsqueeze(0).repeat_interleave(repeats=obs.shape[0], dim=0) 

                unclipped_action = raw_action.cpu().numpy()
                clipped_action = np.clip(unclipped_action, -1.0, 1.0)
                next_obs, next_positions, rewards, done = env.step(clipped_action)

                next_obs = next_obs.to(device)
                rewards = rewards.to(device)
                episode_reward += rewards
                ep_reward_sum += rewards.sum().item()   
                reward_global = rewards.mean().unsqueeze(0)

                buffer.insert(
                    edge_index=edge_index,
                    obs=obs,
                    global_state=global_state,
                    action=raw_action,
                    log_prob=log_prob,
                    reward=rewards,  
                    value=value,     
                    done=float(done) 
                )

                obs = next_obs
                positions = next_positions
                
                if(episode%200==0):
                    plot_positions.append(positions)
                
                if buffer.step == train_every or done: 
                    with torch.no_grad():
                        # next_global_state = obs.flatten().unsqueeze(0)
                        next_value = critic(obs)
                    
                    if done:
                        next_value = torch.zeros_like(next_value)
                    
                
                    valid = buffer.step 

                    advantages, returns = mappo.compute_gae(
                        buffer.rewards[:valid],
                        buffer.values[:valid],
                        next_value,
                        buffer.dones[:valid]
                    )

                    
                    mappo.update(buffer, advantages, returns)
                    buffer.clear()

                if done:
                    break
            
            if(episode%100==0):
                plot_uavs(plot_positions,env.goal_pos, episode) 

            all_rewards.append(episode_reward)
            all_ep_reward_sum.append(ep_reward_sum)
            wandb.log({
            "episode": episode,
            "episode_reward": ep_reward_sum,
            "steps": step
        })
            print(f"{episode+1} | {ep_reward_sum:.2f} | {step+1}")

            if (episode + 1) % 200 == 0:
                torch.save(actor.state_dict(), f"results/checkpoints/model{episode+1}.pth")

        plt.figure()
        plt.plot(all_ep_reward_sum)
        plt.xlabel("Episode")
        plt.ylabel("Total Reward")
        plt.title("MAPPO Goal-Oriented Swarm")
        plt.grid(True)
        plt.savefig("results/plots/training_curve.png")
        plt.show()



        all_rewards_np = torch.stack(all_rewards).cpu().numpy()  

        plt.figure()
        for i in range(all_rewards_np.shape[1]):
            plt.plot(all_rewards_np[:, i], label=f"Agent {i+1}")
        plt.xlabel("Episode")
        plt.ylabel("Cumulative Reward")
        plt.title("Per-Agent Rewards in MAPPO Swarm")
        plt.legend()
        plt.grid(True)
        plt.savefig("results/plots/per_agent_rewards.png")
        plt.show()

    if __name__ == "__main__":
        import os
        os.makedirs("results/checkpoints", exist_ok=True)
        os.makedirs("results/plots", exist_ok=True)
        train_swarm()