import numpy as np
import torch
from PyFlyt.core import Aviary

class goalEnv:
    def __init__(self, num_uavs=15, safe_radius=0.5, max_steps=1000, render=False):
        self.num_uavs = num_uavs
        self.safe_radius = safe_radius
        self.max_steps = max_steps
        self.current_step = 0
        self.goal = np.array([5.0, 5.0, 5.0]) # Default goal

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
                    np.random.uniform(-xy_limit, xy_limit),  # x
                    np.random.uniform(-xy_limit, xy_limit),  # y
                    3.0      # z
                ])
                # Check distance to all existing drones
                if all(np.linalg.norm(candidate - np.array(pos)) >= safe_radius for pos in positions):
                    positions.append(candidate)
                    break
            else:
                raise ValueError(
                    f"Could not place drone {i+1} without violating safe radius. "
                    f"Try increasing the area or decreasing safe_radius."
                )
        return np.array(positions)

    def reset(self):
        self.env.reset()
        self.env.set_mode(5)
        self.current_step = 0
        
        # Randomize a new goal at the start of every episode
        self.goal = np.array([
            np.random.uniform(-6.0, 6.0),
            np.random.uniform(-6.0, 6.0),
            np.random.uniform(3.0, 8.0)
        ])

        obs = self.get_obs()

        # Track previous distance to GOAL instead of COM
        self.prev_dist_to_goal = np.zeros(self.num_uavs)
        for i in range(self.num_uavs):
            self.prev_dist_to_goal[i] = np.linalg.norm(self.positions[i] - self.goal)

        return obs, self.positions.copy()

    def step(self, actions):
        self.current_step += 1
        # coeffs = np.array([3.0, 3.0, 1.0, 0.0])
        # actions = actions * coeffs
        self.env.set_all_setpoints(actions)
        self.env.step()

        obs = self.get_obs()
        rewards = self.compute_rewards()
        
        distances_to_goal = np.linalg.norm(self.positions - self.goal, axis=1)
        
        all_reached = np.all(distances_to_goal <= 2.0)

        done = bool(self.current_step >= self.max_steps or all_reached)

        if all_reached:
            rewards += 50.0  

        return obs, self.positions.copy(), rewards, done

    def get_obs(self):
        positions = []
        velocities =[]

        for i in range(self.num_uavs):
            ang_vel, orn, vel, pos = self.env.state(i)
            positions.append(pos)
            velocities.append(vel)

        self.positions = np.array(positions)
        self.velocities = np.array(velocities)

        states =[]
        for i in range(self.num_uavs):
            ang_vel, orn, vel, pos = self.env.state(i)
            # Give the drone its relative position to the goal
            rel_pos_to_goal = self.goal - pos
            flat_state = np.concatenate([ang_vel, orn, vel, rel_pos_to_goal])
            states.append(flat_state)  
            
        return torch.tensor(np.array(states), dtype=torch.float32)

    def compute_rewards(self):
        rewards = np.zeros(self.num_uavs)

        for i in range(self.num_uavs):
            pos_i = self.positions[i]
            collision = 0.0

            for j in range(self.num_uavs):
                if i == j:
                    continue

                dist = np.linalg.norm(pos_i - self.positions[j])

                
                if dist < self.safe_radius:
                    collision -= np.exp(-(dist / self.safe_radius))

            
            dist_to_goal = np.linalg.norm(pos_i - self.goal)

          
            goal_progress = (self.prev_dist_to_goal[i] - dist_to_goal) * 5.0
            
           
            if dist_to_goal < 2:
                goal_progress += 10 

            self.prev_dist_to_goal[i] = dist_to_goal

            rewards[i] = collision + goal_progress

        return torch.tensor(rewards, dtype=torch.float32)