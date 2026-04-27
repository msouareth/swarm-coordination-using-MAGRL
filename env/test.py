import numpy as np
import torch
from PyFlyt.core import Aviary
from scipy.spatial.transform import Rotation as R


class FlockingEnv:
    def __init__(self, num_uavs=5, safe_radius=0.3, max_steps=1000, render=False):
        self.num_uavs = num_uavs
        self.safe_radius = safe_radius
        self.max_steps = max_steps
        self.current_step = 0
        
        self.positions = np.zeros((self.num_uavs, 3))
        self.velocities = np.zeros((self.num_uavs, 3))
        # self.goal_pos = np.zeros(3) # Initialize goal
        self.goal_pos = np.array([
            3.0,#np.random.uniform(2.0, 3.0),  # x
            3.0, #np.random.uniform(2.0, 3.0),  # y
            3.0 #np.random.uniform(3.0, 4.0)    # z
        ])

        self.start_pos = self.generate_safe_positions(self.num_uavs, self.safe_radius)
        # self.start_pos = self.generate_circle_spawn(self.num_uavs)
        start_orn = np.zeros((self.num_uavs, 3))

        self.env = Aviary(
            start_pos=self.start_pos,
            start_orn=start_orn,
            drone_type="quadx",
            render=render
        )


        self.env.set_mode(4)
        self.env.register_all_new_bodies()  
        self.bounds = ((-4, 4), (-4, 4), (2, 5))
    
    def generate_safe_positions(self, num_drones, safe_radius, xy_limit=3.0, z_min=3.0, z_max=4.0, max_attempts=1000):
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

    def generate_circle_spawn(self,n_agents, radius=0.5, altitude=3.0, center=(-3.0, -3.0)):
        angles    = np.linspace(0, 2 * np.pi, n_agents, endpoint=False)
        positions = np.array([
            [
                center[0] + radius * np.cos(a),
                center[1] + radius * np.sin(a),
                altitude
            ]
            for a in angles
        ])
        return positions


    def get_global_velocity(self,state):
  
        rpy = state[1, :] 
        body_vel = state[2, :] 
        rot = R.from_euler('xyz', rpy)
        
        global_vel = rot.apply(body_vel)
        
        return global_vel
 

    def reset(self):
        # self.start_pos = self.generate_safe_positions(self.num_uavs, self.safe_radius) 
        self.env.reset()
        self.env.set_mode(4)
        self.current_step = 0

        # self.prev_pairwise_dist = np.zeros((self.num_uavs, self.num_uavs))
        # for i in range(self.num_uavs):
        #     for j in range(self.num_uavs):
        #         if i != j:
        #             d = np.linalg.norm(self.positions[i] - self.positions[j])
        #             self.prev_pairwise_dist[i][j] = d
        # self.goal_pos = np.array([
        #     np.random.uniform(-3.0, 3.0),  # x
        #     np.random.uniform(-3.0, 3.0),  # y
        #     np.random.uniform(3.0, 4.0)    # z
        # ])

        obs = self.get_obs()

        return obs, self.positions.copy()

    def step(self, actions):
        self.current_step += 1
        full_actions = np.hstack([
            actions,                                          
            np.zeros((self.num_uavs, 1)),                    
            np.full((self.num_uavs, 1), 3.0)                 
        ])
               
          
        self.env.set_all_setpoints(full_actions)
        self.env.step()

        obs = self.get_obs()
        rewards = self.compute_rewards()

        dists_to_goal = np.linalg.norm(self.positions - self.goal_pos, axis=1)
        goal_radius = 0.5
        all_in_goal = dists_to_goal <= goal_radius
        if all_in_goal :
            rewards+=100

        
        done = all_in_goal or (self.current_step >= self.max_steps) 
        return obs, self.positions.copy(), rewards, done

    def get_obs(self):
        positions =[]
        velocities =[]
        states =[]

        for i in range(self.num_uavs):
            _,_,_,pos = self.env.state(i)
            positions.append(pos)

        positions = np.array(positions)
        center_of_mass = np.mean(positions, axis=0)

        for i in range(self.num_uavs):
            ang_vel, orn,vel, pos = self.env.state(i)
            vel=self.get_global_velocity(self.env.state(i))   #global velocities of the uav
            
            velocities.append(vel[:2])
            yaw=orn[2]  # yaw of the uav
            yaw_rate=ang_vel[2] # yaw rate of the uav
            rel_pos_goal=self.goal_pos-pos # relative position of the goal
            rel_pos_cen_goal=center_of_mass-self.goal_pos # relative position of the center of swarm
            
            # find the closest neighbor
            diff = positions - pos 
            distances = np.linalg.norm(diff, axis=1)
            distances[i] = np.inf
            closest_idx = np.argmin(distances)
            closest_pos = positions[closest_idx]
            rel_pos_closest = closest_pos - pos  # relative position of the closest neighbor to the uav

            # neighbor_global_vel = self.get_global_velocity(self.env.state(closest_idx)) #compute the neighbor global velocities
            neighbor_vel=self.env.state(closest_idx)[2]
            rel_neighbor_vel = neighbor_vel - vel # relative velocities of the closest neighbor to the uav


            flat_state = np.concatenate(vel[:2],rel_pos_goal[:2])
            states.append(flat_state)

        self.positions = np.array(positions)
        self.velocities = np.array(velocities)
 

        return torch.tensor(np.array(states), dtype=torch.float32)  

    def compute_rewards(self): 
        rewards = np.zeros(self.num_uavs)
        
       
                                    
        for i in range(self.num_uavs):
            pos_i = self.positions[i]
            # vel_i = self.velocities[i]

            neighbors_pos = []
            neighbors_vel =[]
            r_separation = 0.0
            r_cohesion = 0.0
            r_alignment=0.0
            r_goal=0.0

            center_of_mass = np.mean(self.positions, axis=0)

            # # 1. SEPARATION
            # for j in range(self.num_uavs):
            #     if i == j: continue
            #     dist = np.linalg.norm(pos_i - self.positions[j])
            #     neighbors_pos.append(self.positions[j])
            #     neighbors_vel.append(self.velocities[j])
                
            #     if dist < self.safe_radius:
            #         violation = self.safe_radius - dist
            #         r_separation -=  (violation / self.safe_radius)   
                    

            # # 2. COHESION 
            
            # dist_to_com = np.linalg.norm(pos_i - center_of_mass)
            # r_cohesion -= dist_to_com
            
            # for j in range(self.num_uavs):
            #     if i != j:
            #         d = np.linalg.norm(self.positions[i] - self.positions[j])
            #         distance_change = abs(d - self.prev_pairwise_dist[i][j]) 
            #         # self.prev_pairwise_dist[i][j] = d
            #         r_cohesion -= distance_change
            
            
            # # 3. alignement
            # avg_vel = np.mean(neighbors_vel, axis=0)
            # speed_i = np.linalg.norm(vel_i) + 1e-6
            # speed_avg = np.linalg.norm(avg_vel) + 1e-6
            # cos_sim = np.dot(vel_i, avg_vel) / (speed_i * speed_avg)
            # r_alignment = cos_sim * 1.0
          
            # 4. goal
            dist_to_goal = np.linalg.norm(pos_i - self.goal_pos)
            r_goal -= dist_to_goal


            rewards[i] = r_goal #r_separation+r_cohesion+r_alignment+

        rewards = rewards / 10.0 
        return torch.tensor(rewards, dtype=torch.float32)   