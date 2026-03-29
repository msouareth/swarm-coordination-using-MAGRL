import numpy as np
import torch
from PyFlyt.core import Aviary

class FlockingEnv:
    def __init__(self, num_uavs=15, safe_radius=0.5, max_steps=1000, render=False):
        self.num_uavs = num_uavs
        self.safe_radius = safe_radius
        self.max_steps = max_steps
        self.current_step = 0
        
        self.positions = np.zeros((self.num_uavs, 3))
        self.velocities = np.zeros((self.num_uavs, 3))
        self.goal_pos = np.zeros(3) # Initialize goal

        start_pos = self.generate_safe_positions(self.num_uavs, max(self.safe_radius * 2.0, 1.5))
        start_orn = np.zeros((self.num_uavs, 3))

        self.env = Aviary(
            start_pos=start_pos,
            start_orn=start_orn,
            drone_type="quadx",
            render=render
        )

        self.env.set_mode(5)
        self.env.register_all_new_bodies()  
        self.bounds = ((-10, 10), (-10, 10), (2, 10))
    
    def generate_safe_positions(self, num_drones, safe_radius, xy_limit=6.0, z_min=3.0, z_max=6.0, max_attempts=1000):
        positions =[]
        for i in range(num_drones):
            for attempt in range(max_attempts):
                candidate = np.array([
                    np.random.uniform(-xy_limit, xy_limit),  
                    np.random.uniform(-xy_limit, xy_limit),  
                    np.random.uniform(z_min, z_max)          
                ])
                if all(np.linalg.norm(candidate - np.array(pos)) >= safe_radius for pos in positions):
                    positions.append(candidate)
                    break
            else:
                raise ValueError("Could not place drone without violating safe radius.")
        return np.array(positions)

    def reset(self):
        self.env.reset()
        self.env.set_mode(5)
        self.current_step = 0

        # Generate a random goal position for the swarm to reach
        self.goal_pos = np.array([
            np.random.uniform(-8.0, 8.0),  # x
            np.random.uniform(-8.0, 8.0),  # y
            np.random.uniform(3.0, 8.0)    # z
        ])

        obs = self.get_obs()

        self.prev_dist_to_com = np.zeros(self.num_uavs)
        self.prev_dist_to_goal = np.zeros(self.num_uavs) # Track goal progress
        
        for i in range(self.num_uavs):
            neighbors_pos = [self.positions[j] for j in range(self.num_uavs) if j != i]
            center_of_mass = np.mean(neighbors_pos, axis=0)
            self.prev_dist_to_com[i] = np.linalg.norm(self.positions[i] - center_of_mass)
            self.prev_dist_to_goal[i] = np.linalg.norm(self.positions[i] - self.goal_pos)

        return obs, self.positions.copy()

    def step(self, actions):
        self.current_step += 1
        print(actions)
        self.env.set_all_setpoints(actions)
        self.env.step()

        obs = self.get_obs()
        rewards = self.compute_rewards()
        
        # Check if ALL UAVs are within radius 4.0 of the goal
        dists_to_goal = np.linalg.norm(self.positions - self.goal_pos, axis=1)
        all_reached_goal = np.all(dists_to_goal <= 4.0)

        # Early termination if goal reached, or max steps reached
        done = (self.current_step >= self.max_steps) or all_reached_goal

        return obs, self.positions.copy(), rewards, done

    def get_obs(self):
        positions =[]
        velocities =[]

        for i in range(self.num_uavs):
            ang_vel, orn, vel, pos = self.env.state(i)
            positions.append(pos)
            velocities.append(vel)

        self.positions = np.array(positions)
        self.velocities = np.array(velocities)

        center_of_mass = np.mean(self.positions, axis=0)

        states =[]
        for i in range(self.num_uavs):
            ang_vel, orn, vel, pos = self.env.state(i)
            rel_pos_com = pos - center_of_mass
            
           
            rel_pos_goal = self.goal_pos - pos 
            
            
            flat_state = np.concatenate([ang_vel, orn, vel, rel_pos_com, rel_pos_goal])
            states.append(flat_state)  
            
        return torch.tensor(np.array(states), dtype=torch.float32)  

    def compute_rewards(self):
        rewards = np.zeros(self.num_uavs)
        
       
        dists_to_goal_all = np.linalg.norm(self.positions - self.goal_pos, axis=1)
        all_reached = np.all(dists_to_goal_all <= 4.0)
                               
        for i in range(self.num_uavs):
            pos_i = self.positions[i]
            vel_i = self.velocities[i]

            neighbors_pos = []
            neighbors_vel =[]
            r_separation = 0.0

            # 1. SEPARATION
            for j in range(self.num_uavs):
                if i == j: continue
                dist = np.linalg.norm(pos_i - self.positions[j])
                neighbors_pos.append(self.positions[j])
                neighbors_vel.append(self.velocities[j])
                
                if dist < self.safe_radius:
                    violation = self.safe_radius - dist
                    r_separation -= 2.0 * (violation / self.safe_radius)   
                    print(f"WARNING : Agent {i} is too close to agent {j} with : {dist}")

            # 2. COHESION & ALIGNMENT 
            center_of_mass = np.mean(neighbors_pos, axis=0)
            dist_to_com = np.linalg.norm(pos_i - center_of_mass)

            if dist_to_com > 2.0:   
                r_cohesion = (self.prev_dist_to_com[i] - dist_to_com) * 10.0  
            else:
                r_cohesion = 0.0   
            self.prev_dist_to_com[i] = dist_to_com

            avg_vel = np.mean(neighbors_vel, axis=0)
            speed_i = np.linalg.norm(vel_i) + 1e-6
            speed_avg = np.linalg.norm(avg_vel) + 1e-6
            cos_sim = np.dot(vel_i, avg_vel) / (speed_i * speed_avg)
            r_alignment = cos_sim * 1.0  

            # 3. GOAL PROGRESS (Only rewards active movement towards goal)
            dist_to_goal = np.linalg.norm(pos_i - self.goal_pos)
            r_goal_progress = (self.prev_dist_to_goal[i] - dist_to_goal) * 15.0 
            self.prev_dist_to_goal[i] = dist_to_goal
            

            r_win = 100.0 if all_reached else 0.0

            # r_time = -0.1

            rewards[i] = r_separation + r_cohesion + r_alignment + r_goal_progress + r_win 

        rewards = rewards / 10.0 # Scaling for PPO
        return torch.tensor(rewards, dtype=torch.float32)