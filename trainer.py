import torch
import numpy as np
from env.flocking_env import FlockingEnv
from models.gnn.gcn_network import GCNNetwork
from models.policies.mappo import MAPPO

def train():
    num_uavs = 15
    env = FlockingEnv(num_uavs=num_uavs, max_steps=1000)
    
    obs, edge_index = env.reset()
    state_dim = obs.shape[1] # Should be 12 (pos, orn, vel, ang_vel)
    action_dim = 4           #[vx, vy, yaw_rate, vz]
    hidden_dim = 64
    
    # 1. Initialize Actor and Critic using the SAME class
    actor = GCNNetwork(state_dim, hidden_dim, action_dim, is_actor=True)
    critic = GCNNetwork(state_dim, hidden_dim, output_dim=1, is_actor=False)
    mappo = MAPPO(actor, critic)
    
    # 2. Pre-compute the GLOBAL Graph for the Centralized Critic
    # A fully connected graph where every drone is connected to every drone
    edge_index_global = torch.combinations(torch.arange(num_uavs), r=2).t().contiguous()
    edge_index_global = torch.cat([edge_index_global, edge_index_global.flip(0)], dim=1)

    epochs = 500
    gamma = 0.99 # Discount factor

    for epoch in range(epochs):
        obs, edge_local = env.reset()
        
        # Trajectory buffers
        b_obs, b_edge_local, b_actions, b_log_probs, b_rewards, b_values = [],[], [], [], [],[]
        
        # --- PHASE 1: COLLECT TRAJECTORY ---
        done = False
        while not done:
            # Actor uses LOCAL graph (Decentralized Execution)
            action, log_prob = mappo.select_action(obs, edge_local)
            
            # Critic uses GLOBAL graph (Centralized Evaluation)
            value = mappo.get_value(obs, edge_index_global)
            
            # Step the environment
            next_obs, next_edge_local, reward, done = env.step(action.numpy())
            
            # Save to buffer
            b_obs.append(obs)
            b_edge_local.append(edge_local)
            b_actions.append(action)
            b_log_probs.append(log_prob)
            b_rewards.append(reward)
            b_values.append(value)
            
            obs = next_obs
            edge_local = next_edge_local

        # --- PHASE 2: CALCULATE RETURNS & ADVANTAGES ---
        b_returns =[]
        R = 0
        for r in reversed(b_rewards):
            R = r + gamma * R
            b_returns.insert(0, R)
            
        b_returns = torch.stack(b_returns)
        b_values_tensor = torch.stack(b_values)
        
        # Advantage = Return - Baseline (Value)
        b_advantages = b_returns - b_values_tensor
        # Normalize advantages for stable training
        b_advantages = (b_advantages - b_advantages.mean()) / (b_advantages.std() + 1e-8)

        # --- PHASE 3: MAPPO UPDATE ---
        # Group data into a list of tuples to pass to the update function
        buffer =[]
        for i in range(len(b_obs)):
            buffer.append((
                b_obs[i], 
                b_edge_local[i], 
                edge_index_global, # Global graph passed here!
                b_actions[i], 
                b_log_probs[i], 
                b_returns[i], 
                b_advantages[i]
            ))
            
        mappo.update(buffer)
        
        # Print metrics
        avg_reward = torch.stack(b_rewards).sum(dim=1).mean().item()
        print(f"Epoch: {epoch + 1}/{epochs} | Average Episode Reward: {avg_reward:.2f}")

if __name__ == "__main__":
    train()