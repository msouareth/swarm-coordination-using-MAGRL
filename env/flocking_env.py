import numpy as np
import torch
from PyFlyt.core import Aviary

class FlockingEnv:
    def __init__(self, num_uavs=15, comm_radius=3.0, safe_radius=0.8, max_steps=400):
        self.num_uavs = num_uavs
        self.comm_radius = comm_radius
        self.safe_radius = safe_radius
        self.max_steps = max_steps
        self.current_step = 0
        
        # 1. 3D Scattered Initialization 
        start_pos = np.random.uniform(low=-5.0, high=5.0, size=(self.num_uavs, 3))
        start_pos[:, 2] = np.random.uniform(low=1.0, high=6.0, size=self.num_uavs) 
        start_orn = np.zeros((self.num_uavs, 3))
        
        # 2. PyFlyt Aviary Setup (Removed flight_modes from here!)
        self.env = Aviary(
            start_pos=start_pos, 
            start_orn=start_orn, 
            drone_type="quadx", 
            render=False # Change to True later to see the 3D simulation!
        )

        # 3. Apply Flight Mode 6 (Velocity Control) using the new API
        self.env.set_mode(6)

        # 4. Flight limits 
        self.max_xy_vel = 3.0   
        self.max_z_vel = 2.0    
        self.max_yaw_rate = 0.5 
        self.boundary_limit = 8.0 

    def reset(self):
        self.env.reset()
        self.env.set_mode(6) # Re-apply Mode 6 just in case reset clears it
        self.current_step = 0
        return self.get_state_and_graph()

    def step(self, actions):
        self.current_step += 1
        
        # Action Scaling
        scaled_actions = np.zeros((self.num_uavs, 4))
        scaled_actions[:, 0] = actions[:, 0] * self.max_xy_vel    
        scaled_actions[:, 1] = actions[:, 1] * self.max_xy_vel    
        scaled_actions[:, 2] = actions[:, 2] * self.max_yaw_rate  
        scaled_actions[:, 3] = actions[:, 3] * self.max_z_vel     
        
        # ---> THE FIX IS HERE: Use () instead of =
        self.env.set_all_setpoints(scaled_actions)
        
        self.env.step()
        
        obs, edge_index = self.get_state_and_graph()
        rewards = self.compute_rewards()
        done = self.current_step >= self.max_steps
        
        return obs, edge_index, rewards, done
        

    def get_state_and_graph(self):
        states, positions, velocities = [], [],[]
        
        for i in range(self.num_uavs):
            pos, orn, vel, ang_vel = self.env.state(i)
            positions.append(pos)
            velocities.append(vel)
            flat_state = np.concatenate([pos, orn, vel, ang_vel]) # 12D State
            states.append(flat_state)

        self.positions = np.array(positions)
        self.velocities = np.array(velocities)
        states_tensor = torch.tensor(np.array(states), dtype=torch.float32)
        
        # Build 3D proximity graph
        edge_index =[]
        for i in range(self.num_uavs):
            for j in range(self.num_uavs):
                if i != j:
                    dist = np.linalg.norm(self.positions[i] - self.positions[j])
                    if dist < self.comm_radius:
                        edge_index.append([i, j])
                        
        if len(edge_index) > 0:
            edge_index_tensor = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
        else:
            edge_index_tensor = torch.empty((2, 0), dtype=torch.long)
            
        return states_tensor, edge_index_tensor

    def compute_rewards(self):
        """
        Calculates 3D Flocking Rewards: Cohesion, Alignment, Separation + Boundary
        """
        rewards = np.zeros(self.num_uavs)
        
        for i in range(self.num_uavs):
            pos_i = self.positions[i]
            vel_i = self.velocities[i]
            
            neighbors_pos = []
            neighbors_vel =[]
            r_separation = 0.0
            
            # Find neighbors and calculate Separation
            for j in range(self.num_uavs):
                if i == j: continue
                dist = np.linalg.norm(pos_i - self.positions[j])
                
                if dist < self.comm_radius:
                    neighbors_pos.append(self.positions[j])
                    neighbors_vel.append(self.velocities[j])
                    
                # Heavy penalty for almost crashing
                if dist < self.safe_radius:
                    r_separation -= (self.safe_radius - dist) * 20.0 

            r_cohesion = 0.0
            r_alignment = 0.0
            r_movement = 0.0
            
            # Calculate Cohesion and Alignment using Center of Mass
            if len(neighbors_pos) > 0:
                # 1. Cohesion: Move to the 3D center of the local group
                center_of_mass = np.mean(neighbors_pos, axis=0)
                dist_to_com = np.linalg.norm(pos_i - center_of_mass)
                r_cohesion = -dist_to_com * 0.5 
                
                # 2. Alignment: Match the 3D average speed/direction of the group
                avg_vel = np.mean(neighbors_vel, axis=0)
                vel_diff = np.linalg.norm(vel_i - avg_vel)
                r_alignment = -vel_diff * 0.5
                
                # 3. Movement Motivation (encourages the whole flock to fly around)
                r_movement = np.linalg.norm(avg_vel) * 0.1 
            
            # 4. Cage Penalty (Keep them on the screen/in the box)
            r_boundary = 0.0
            if np.max(np.abs(pos_i[:2])) > self.boundary_limit or pos_i[2] > self.boundary_limit or pos_i[2] < 0.2:
                r_boundary = -5.0 # Hit the invisible wall
                
            rewards[i] = 0.5 + r_cohesion + r_alignment + r_separation + r_movement + r_boundary
            
        return torch.tensor(rewards, dtype=torch.float32)