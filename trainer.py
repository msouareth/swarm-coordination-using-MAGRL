import torch
import numpy as np
import wandb
import torch.nn as nn
import matplotlib.pyplot as plt
from env.flocking_env import FlockingEnv
from models.actors.decentrilizedActor import DecentralizedActorNetwork
from models.actors.actorGCN import ActorGCN
from models.actors.actorGAT import ActorGAT
from visualization import plot_uavs
from config import Config
from models.critics.centrilizedCritic import CentralizedCriticNetwork
from models.policies.mappoY import MAPPOY
from models.rolloutBuffer import RolloutBuffer 
from utils.graph_builder import build_knn_graph


def train_swarm():
    config = Config()

    device = config.device

    print(f"Training on: {device}")



    wandb.login(key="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")
    wandb.init(
    project="pyflyt-swarm",
    name="experiment 27-04-2026/1",
    config={
        "num_uavs": config.num_uavs,
        "safe_radius": config.safe_radius,
        "max_steps": config.max_steps,
        "actor_lr": config.lr_actor,
        "critic_lr": config.lr_critic,
        "reward_type": "cohesion + collision + goal",
        "graph_type": "fully_connected",
        "flight_mode": config.flight_mode,
        "start_positions":"random",
        "goal_postion":"random",
        "episodes":config.num_episodes,
        "rewards":"per_agent",
        "informations":""
    }
    )

    env = FlockingEnv(config) 

    actor = ActorGAT(config.obs_dim, config.hidden_dim,config.action_dim,config.edge_feat_dim).to(device)  
    critic = CentralizedCriticNetwork(config.obs_dim).to(device)

    mappo = MAPPOY(actor, critic,config)

    buffer = RolloutBuffer(  
        config.rollout_length, 
        config.num_uavs,
        config.obs_dim,
        config.action_dim, 
        device=device
    )

    all_rewards =[]
    all_ep_reward_sum = []

    for episode in range(config.num_episodes):
        plot_positions = []
        obs, positions , velocities = env.reset()
        obs = obs.to(device)
        episode_reward = torch.zeros(config.num_uavs)
        ep_reward_sum = 0.0

        for step in range(config.max_steps):
            edge_index, edge_attr = build_knn_graph(
                positions, velocities, k=config.graph_k
            )
            edge_index = edge_index.to(device)
            edge_attr = edge_attr.to(device)

            obs_tensor = obs.clone().detach().to(device)

            with torch.no_grad():
                dist = actor(obs_tensor, edge_index , edge_attr) 
                raw_action = dist.sample()                                        
                log_prob = dist.log_prob(raw_action).sum(-1) 

                state = obs_tensor.unsqueeze(0)
                value = critic(state).squeeze(0)
                

            unclipped_action = raw_action.cpu().numpy()
            clipped_action = np.clip(unclipped_action, -1.0, 1.0)
            next_obs, next_positions,next_velocities, rewards, done = env.step(clipped_action,edge_index)

            next_obs = next_obs.to(device)
            rewards = rewards.to(device)
            episode_reward += rewards
            ep_reward_sum += rewards.sum().item()   
            reward_global = rewards.mean().unsqueeze(0)

            buffer.insert(
                edge_index=edge_index,
                edge_attr=edge_attr,
                obs=obs,
                action=raw_action,
                log_prob=log_prob,
                reward=rewards,  
                value=value,     
                done=float(done) 
            )

            obs = next_obs
            positions = next_positions
            velocities = next_velocities
            
            if(episode%100==0):
                plot_positions.append(positions)
            
            if buffer.step == config.rollout_length or done: 
                with torch.no_grad():
                    # next_global_state = obs.flatten().unsqueeze(0)
                    next_value = critic(obs.unsqueeze(0).to(device)).squeeze(0)
                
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
        "episode_reward": ep_reward_sum/(step+1),
        "steps": step,
        "N_collision":env.N_collision/2,
        "path_efficiency": np.mean(env.way_length/env.initial_distance)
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