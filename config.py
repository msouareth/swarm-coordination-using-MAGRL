from dataclasses import dataclass, field
from typing import Tuple
import torch


@dataclass
class Config:
    # ── Environment ──────────────────────────────────────────
    num_uavs: int = 6
    safe_radius: float = 0.5         
    ideal_distance: float = 1.0      
    max_steps: int = 1024
    flight_mode: int = 4              
    bounds_xy: float = 5.0            
    bounds_z_min: float = 3.0
    bounds_z_max: float = 6.0
    goal_radius: float = 1.0          
    spawn_radius: float = 0.5        
    spawn_altitude: float = 3.0       
    render: bool = False
               

    # ── Dimensions ───────────────────────────────────────────
    obs_dim: int = 4        
    action_dim: int = 2        
    edge_feat_dim: int = 5            

    # ── GATv2 Actor ──────────────────────────────────────────
    hidden_dim: int = 64
    gat_heads: int = 4

    # ── Centralized Critic ───────────────────────────────────
    critic_hidden_dim: int = 128
    critic_heads: int = 4

    # ── MAPPO ────────────────────────────────────────────────
    lr_actor: float = 3e-4
    lr_critic: float = 5e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_param: float = 0.2
    ppo_epochs: int = 5
    num_mini_batches: int = 4
    entropy_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5

    # ── Training ─────────────────────────────────────────────
    num_episodes: int = 50000
    rollout_length: int = 128          

    # ── Graph ────────────────────────────────────────────────
    graph_k: int = 3                

      

    # ── Logging ──────────────────────────────────────────────
    plot_every: int = 200
    save_every: int = 500
    use_wandb: bool = True

    # ── Device ───────────────────────────────────────────────
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
