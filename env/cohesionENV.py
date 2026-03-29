import numpy as np
import torch
from PyFlyt.core import Aviary

class cohesionEnv:
    def __init__(self, num_uavs=15, safe_radius=0.5, max_steps=1000, render=False):
        self.num_uavs = num_uavs
        self.safe_radius = safe_radius
        self.max_steps = max_steps
        self.current_step = 0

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
    
    def generate_safe_positions(self,num_drones, safe_radius, xy_limit=6.0, z_min=3.0, z_max=6.0, max_attempts=1000):
            positions = []
            for i in range(num_drones):
                for attempt in range(max_attempts):
                    candidate = np.array([
                        np.random.uniform(-xy_limit, xy_limit),  # x
                        np.random.uniform(-xy_limit, xy_limit),  # y
                        3      # z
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

        obs = self.get_obs()

        center_of_mass = np.mean(self.positions, axis=0)
        self.prev_dist_to_com = np.array([
            np.linalg.norm(self.positions[i] - center_of_mass)
            for i in range(self.num_uavs)
        ])


        return obs, self.positions.copy()


    def step(self, actions):
        self.current_step += 1
        self.env.set_all_setpoints(actions)
        self.env.step()

        obs = self.get_obs()
        rewards = self.compute_rewards()
        done = self.current_step >= self.max_steps

        return obs, self.positions.copy(), rewards, done



    def get_obs(self):
        positions = []
        velocities = []

        for i in range(self.num_uavs):
            
            ang_vel, orn, vel, pos = self.env.state(i)
            positions.append(pos)
            velocities.append(vel)

        self.positions = np.array(positions)
        self.velocities = np.array(velocities)

        center_of_mass = np.mean(self.positions, axis=0)

        states = []
        for i in range(self.num_uavs):
            ang_vel, orn, vel, pos = self.env.state(i)
            rel_pos = pos - center_of_mass
            flat_state = np.concatenate([ang_vel, orn, vel, rel_pos])
            states.append(flat_state)  
        return torch.tensor(np.array(states), dtype=torch.float32)  #shape (num_uavs, obs_dim) (8,12)

    def compute_rewards(self):
            rewards = np.zeros(self.num_uavs)
            center_of_mass = np.mean(self.positions, axis=0)        

            for i in range(self.num_uavs):
                pos_i = self.positions[i]
                
                # 1. COHESION REWARD (Your original logic)
                dist_to_com = np.linalg.norm(pos_i - center_of_mass)
                r_cohesion = (self.prev_dist_to_com[i] - dist_to_com) * 10.0
                
                # 2. ALTITUDE PENALTY (Don't hit the floor!)
                # PyFlyt floor is at z=0. If they drop below z=1.0, heavily penalize them.
                r_altitude = 0.0
                if pos_i[2] < 1.0:
                    r_altitude = -5.0  # Big penalty for grinding on the floor
                    
                # 3. COLLISION AVOIDANCE (Don't trigger physics explosions!)
                # We must stop them from touching, otherwise PyFlyt blasts them apart
                r_collision = 0.0
                for j in range(self.num_uavs):
                    if i != j:
                        dist_ij = np.linalg.norm(pos_i - self.positions[j])
                        if dist_ij < self.safe_radius:
                            # Escalating penalty the closer they get to crashing
                            r_collision -= (self.safe_radius - dist_ij) * 5.0

                # Sum the rewards
                rewards[i] = r_cohesion + r_altitude + r_collision
                self.prev_dist_to_com[i] = dist_to_com

            return torch.tensor(rewards, dtype=torch.float32)