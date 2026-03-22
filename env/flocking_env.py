import numpy as np
import torch
from PyFlyt.core import Aviary

class FlockingEnv:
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

        self.env.set_mode(6)
        self.env.register_all_new_bodies()  
        self.bounds = ((-10, 10), (-10, 10), (2, 10))
    
    def generate_safe_positions(self,num_drones, safe_radius, xy_limit=6.0, z_min=3.0, z_max=6.0, max_attempts=1000):
            positions = []
            for i in range(num_drones):
                for attempt in range(max_attempts):
                    candidate = np.array([
                        np.random.uniform(-xy_limit, xy_limit),  # x
                        np.random.uniform(-xy_limit, xy_limit),  # y
                        np.random.uniform(z_min, z_max)          # z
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
        self.env.set_mode(6)
        self.current_step = 0

        obs = self.get_obs()

        self.prev_dist_to_com = np.zeros(self.num_uavs)
        for i in range(self.num_uavs):
            neighbors_pos = [self.positions[j] for j in range(self.num_uavs) if j != i]
            center_of_mass = np.mean(neighbors_pos, axis=0)
            self.prev_dist_to_com[i] = np.linalg.norm(self.positions[i] - center_of_mass)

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
        
        for i in range(self.num_uavs):
            pos_i = self.positions[i]
            vel_i = self.velocities[i]

            neighbors_pos = []
            neighbors_vel = []
            r_separation = 0.0

            for j in range(self.num_uavs):
                if i == j:
                    continue
                dist = np.linalg.norm(pos_i - self.positions[j])

                neighbors_pos.append(self.positions[j])
                neighbors_vel.append(self.velocities[j])
                
                if dist < self.safe_radius:
                    violation = self.safe_radius - dist
                    r_separation -= 15.0 * (violation / self.safe_radius)   # collision penalty

            center_of_mass = np.mean(neighbors_pos, axis=0)
            dist_to_com = np.linalg.norm(pos_i - center_of_mass)

            if dist_to_com > 1.5:
                r_cohesion = (self.prev_dist_to_com[i] - dist_to_com) * 5.0 # cohesion reward
            else:
                r_cohesion = 0.5   # small reward for being close to center of mass
            self.prev_dist_to_com[i] = dist_to_com

            
            avg_vel = np.mean(neighbors_vel, axis=0)
            speed_i = np.linalg.norm(vel_i) + 1e-6
            speed_avg = np.linalg.norm(avg_vel) + 1e-6
            cos_sim = np.dot(vel_i, avg_vel) / (speed_i * speed_avg)
            speed_diff = abs(speed_i - speed_avg)
            r_alignment = (cos_sim * 2.0) - (speed_diff * 0.5) #alignment reward

            xy_speed = np.linalg.norm(avg_vel[:2])
            z_speed = abs(avg_vel[2])
            target_xy_speed = 1.0

            if xy_speed < 0.3:
                r_movement = -3.0
            else:
                r_movement = 2.0 - abs(xy_speed - target_xy_speed) - (z_speed * 1.5)

            # r_boundary = 0.0
            # max_xy = np.max(np.abs(pos_i[:2]))
            # z_pos = pos_i[2]

            # if max_xy > (self.boundary_limit - 3.0):
            #     r_boundary -= (max_xy - (self.boundary_limit - 3.0)) * 2.0

            # if z_pos > 6.0:
            #     r_boundary -= (z_pos - 6.0) * 2.0
            # elif z_pos < 0.5:
            #     r_boundary -= (0.5 - z_pos) * 2.0

            # # Boundary logic (Soft walls only, no termination)
            # if max_xy > self.boundary_limit or z_pos > self.boundary_limit or z_pos < 0.2:
            #     r_boundary -= 10.0   # Constant soft penalty for being out of bounds

            rewards[i] = 0.5 + r_cohesion + r_alignment + r_separation + r_movement 

        # Scale down the massive penalties so the critic doesn't explode
        rewards = rewards / 10.0
        return torch.tensor(rewards, dtype=torch.float32)