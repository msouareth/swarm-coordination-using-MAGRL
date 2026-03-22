import torch
import numpy as np
from env.flocking_env import FlockingEnv
from models.gnn.gcn_network import GCNNetwork
from models.policies.mappo import MAPPO

def test_flock():
    num_uavs = 15
    # Render is True!
    env = FlockingEnv(num_uavs=num_uavs, max_steps=1000, render=True)
    
    obs, edge_index = env.reset()
    state_dim = obs.shape[1] 
    action_dim = 4           
    hidden_dim = 64
    
    actor = GCNNetwork(state_dim, hidden_dim, action_dim, is_actor=True)
    critic = GCNNetwork(state_dim, hidden_dim, output_dim=1, is_actor=False)
    mappo = MAPPO(actor, critic)
    
    try:
        mappo.load("mappo_flock_ep150.pth") # CHANGE THIS TO YOUR LATEST MODEL FILE
    except Exception as e:
        print("Could not load model. Train it first or check the filename!")
        return

    print("Model loaded successfully. Starting 3D simulation...")
    
    obs, edge_local = env.reset()
    done = False
    
    while not done:
        with torch.no_grad():
            # Use deterministic mean for stable evaluation
            action_mean, _ = mappo.actor(obs, edge_local)
            action = action_mean.numpy()
        
        obs, edge_local, reward, done = env.step(action)

if __name__ == "__main__":
    test_flock()