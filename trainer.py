import torch
import numpy as np
import matplotlib.pyplot as plt

from env.flocking_env import FlockingEnv
from models.actors.actorGCN import ActorGCN
from models.critics.criticMLP import CriticMLP
from models.policies.mappo import MAPPO
from models.rolloutBuffer import RolloutBuffer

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

def train_swarm():
    num_uavs = 8
    obs_dim = 15 
    action_dim = 4
    hidden_dim = 64
    global_state_dim = num_uavs * obs_dim

    num_episodes = 5000
    steps_per_episode = 1000
    train_every = 250  

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Training on: {device}")

    env = FlockingEnv(
        num_uavs=num_uavs,
        safe_radius=0.5,
        max_steps=steps_per_episode,
        render=False
    )

    actor = ActorGCN(obs_dim, hidden_dim, action_dim).to(device)
    critic = CriticMLP(global_state_dim, hidden_dim, num_uavs).to(device)

    mappo = MAPPO(actor, critic)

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
        obs, positions = env.reset()
        obs = obs.to(device)
        episode_reward = torch.zeros(num_uavs)
        ep_reward_sum = 0.0

        for step in range(steps_per_episode):
            adj_matrix = get_adjacency_matrix(positions, k=3).to(device)
            edge_index = adj_to_edge_index(adj_matrix).to(device)
            global_state = obs.flatten()

            with torch.no_grad():
                dist = actor(obs, edge_index)
                raw_action = dist.sample()                                        
                action = torch.tanh(raw_action)
                log_prob = dist.log_prob(raw_action).sum(-1) - torch.log(1 - action.pow(2) + 1e-6).sum(-1)
                value = critic(global_state.unsqueeze(0)).squeeze(0)

            action_np = action.cpu().numpy()
            action_np = np.clip(action_np, -1.0, 1.0)
            next_obs, next_positions, rewards, done = env.step(action_np)

            next_obs = next_obs.to(device)
            rewards = rewards.to(device)
            episode_reward += rewards
            ep_reward_sum += rewards.sum().item()   ####.sum().item()

            buffer.insert(
                obs=obs,
                edge_index=edge_index,
                global_state=global_state,
                action=action,
                log_prob=log_prob,
                reward=rewards,  
                value=value,     
                done=float(done) 
            )

            obs = next_obs
            positions = next_positions
            
            
            if buffer.step == train_every or done: 
                with torch.no_grad():
                    next_global_state = obs.flatten().unsqueeze(0)
                    next_value = critic(next_global_state).squeeze(0)
                
                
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

        all_rewards.append(episode_reward)
        all_ep_reward_sum.append(ep_reward_sum)
        print(f"{episode+1} | {episode_reward} | {ep_reward_sum} | {step+1}")

        if (episode + 1) % 100 == 0:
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