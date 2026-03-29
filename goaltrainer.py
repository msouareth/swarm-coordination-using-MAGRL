import torch
import numpy as np
from torch.distributions import Normal

from models.actors.actorGCN import ActorGCN
from models.critics.criticMLP import CriticMLP
from models.policies.mappo import MAPPO
from models.rolloutBuffer import RolloutBuffer
from env.goalENV import goalEnv

import matplotlib.pyplot as plt


def get_adjacency_matrix(positions, k=3):
    pos_tensor = torch.tensor(positions, dtype=torch.float32)
    num_agents = pos_tensor.shape[0]

    dist_matrix = torch.cdist(pos_tensor, pos_tensor, p=2)
    adj_matrix = torch.zeros((num_agents, num_agents))

    _, knn_indices = torch.topk(dist_matrix, k=k+1, largest=False)

    for i in range(num_agents):
        adj_matrix[i, knn_indices[i]] = 1.0

    return adj_matrix


def adj_to_edge_index(adj):
    edges = adj.nonzero(as_tuple=False).t().contiguous()
    return edges[[1, 0]]


def train_swarm():

    num_uavs = 8
    obs_dim = 12
    action_dim = 4
    hidden_dim = 128
    global_state_dim = num_uavs * obs_dim
    all_rewards = []

    num_episodes = 5000
    steps_per_episode = 2000
    train_every = 250

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Training on: {device}")

    env = goalEnv(
        num_uavs=num_uavs,
        safe_radius=0.8,
        max_steps=steps_per_episode,
        render=False
    )

    actor = ActorGCN(obs_dim, hidden_dim, action_dim).to(device)
    critic = CriticMLP(global_state_dim, hidden_dim).to(device)

    mappo = MAPPO(actor, critic)

    buffer = RolloutBuffer(
        train_every,
        num_uavs,
        obs_dim,
        global_state_dim,
        action_dim,
        device=device
    )

    for episode in range(num_episodes):

        obs, positions = env.reset()
        obs = obs.to(device)
        episode_reward = 0.0
        for step in range(steps_per_episode):

            adj_matrix = get_adjacency_matrix(positions, k=3).to(device)
            edge_index = adj_to_edge_index(adj_matrix).to(device)

            global_state = obs.flatten()

            with torch.no_grad():
                action, log_prob, entropy = actor(obs, edge_index)
                value = critic(global_state.unsqueeze(0)).squeeze(0)

            action_np = action.cpu().numpy()
            action_np = np.clip(action_np, -1.0, 1.0)

            next_obs, next_positions, rewards, done = env.step(action_np)

            next_obs = next_obs.to(device)
            rewards = rewards.to(device)  # shape: [num_agents]
            episode_reward += rewards.sum().item()
            # ✅ store per-agent reward
            buffer.insert(
                obs=obs,
                edge_index=edge_index,
                global_state=global_state,
                action=action,
                log_prob=log_prob,
                reward=rewards,  # IMPORTANT
                value=value,
                done=float(done)
            )

            obs = next_obs
            positions = next_positions

            if buffer.step == train_every or done:
                with torch.no_grad():
                    next_value = critic(obs.flatten().unsqueeze(0)).squeeze(0)

                advantages, returns = mappo.compute_gae(
                    buffer.rewards,
                    buffer.values,
                    next_value,
                    buffer.dones
                )

                mappo.update(buffer, advantages, returns)
                buffer.clear()

            if done:
                break


        all_rewards.append(episode_reward)
        print(f"Episode {episode+1} | Reward: {episode_reward:.2f} , steps : {step+1}")

        if (episode + 1) % 50 == 0:
            torch.save(actor.state_dict(), f"results/checkpoints/model{episode+1}.pth")
            print(f"Saved models at episode {episode+1}")

    plt.figure()
    plt.plot(all_rewards)
    plt.xlabel("Episode")
    plt.ylabel("Total Reward")
    plt.title("MAPPO UAV Flocking Training Curve")
    plt.grid(True)
    plt.savefig("results/plots/training_curve.png")
    plt.show()


if __name__ == "__main__":
    train_swarm()   