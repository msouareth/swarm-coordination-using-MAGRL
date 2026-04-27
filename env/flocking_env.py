import numpy as np
import torch
from PyFlyt.core import Aviary
from scipy.spatial.transform import Rotation as R


class FlockingEnv:
    def __init__(self, config):
        self.num_uavs = config.num_uavs
        self.safe_radius = config.safe_radius
        self.max_steps = config.max_steps
        self.current_step = 0
        self.perfect_cohesion_dist = config.ideal_distance
        self.positions = np.zeros((self.num_uavs, 2))
        self.velocities = np.zeros((self.num_uavs, 2))
        self.flight_mode=config.flight_mode
        self.N_collision=0
        self.way_length=np.zeros(self.num_uavs) 
        self.previous_distances=np.zeros(self.num_uavs)
        self.initial_distance=np.zeros(self.num_uavs)
        self.cohesion_distances = np.zeros(self.num_uavs) 
        self.bounds = [[-config.bounds_xy, config.bounds_xy], [-config.bounds_xy, config.bounds_xy], [config.bounds_z_min, config.bounds_z_max]]

        self.goal_pos = self.random_goal()

        # self.start_pos = self.generate_safe_positions(self.num_uavs, self.safe_radius)    
        self.start_pos = self.generate_circle_spawn(self.num_uavs)                
        start_orn = np.zeros((self.num_uavs, 3))

        self.env = Aviary(
            start_pos=self.start_pos,
            start_orn=start_orn,
            drone_type="quadx",
            render=config.render
        )


        self.env.set_mode(self.flight_mode)
        self.env.register_all_new_bodies()  
        

    def generate_circle_spawn(self,n_agents, radius=0.5, altitude=3.0, center=None):
        if center is None:
            cx = np.random.uniform(-3.0, 3.0)
            cy = np.random.uniform(-3.0, 3.0)
           
        else:
            cx, cy = center
        angles    = np.linspace(0, 2 * np.pi, n_agents, endpoint=False)
        positions = np.array([
            [
                cx + radius * np.cos(a),
                cy + radius * np.sin(a),
                altitude
            ]
            for a in angles
        ])
        return positions


    def random_goal(self):
        return np.array([
            np.random.uniform(self.bounds[0][0], self.bounds[0][1]),
            np.random.uniform(self.bounds[1][0], self.bounds[1][1]),
            3.0 
        ])


    def reset(self):
       
        
        self.start_pos = self.generate_circle_spawn(self.num_uavs,radius=0.5, altitude=3.0, center=(np.random.uniform(-3.0, 3.0), np.random.uniform(-3.0, 3.0)))
        self.env.reset()
        self.env.set_mode(self.flight_mode)
        self.current_step = 0
        self.N_collision=0
        

        self.goal_pos = self.random_goal()

        for i in range(self.num_uavs):
            _, _, vel, pos = self.env.state(i)
            self.positions[i] = pos[:2]
            self.velocities[i] = vel[:2]
        
        
        for i in range(self.num_uavs):
            diff = self.positions - self.positions[i]
            dists = np.linalg.norm(diff, axis=1)
            dists[i] = np.inf
            closest_dists = np.sort(dists)[:k]
            self.cohesion_distances[i]= np.mean((closest_dists - self.ideal_distance)**2)
            
            

        self.Distances=np.linalg.norm(self.positions - self.goal_pos[:2], axis=1)      
        self.initial_distance=np.linalg.norm(self.positions - self.goal_pos[:2], axis=1)  
        obs = self.get_obs()

        return obs, self.positions.copy(),self.velocities.copy()

    def step(self, actions,edge_index):
        self.current_step += 1               
        n = actions.shape[0]

        full_actions = np.concatenate([
            actions,                           
            np.zeros((n, 1)),                  
            np.full((n, 1), 3.0),              
        ], axis=1) 
        
        self.env.set_all_setpoints(full_actions)
        self.env.step()

        for i in range(self.num_uavs):
            _, _, vel, pos = self.env.state(i)

            self.way_length[i]+=np.linalg.norm(pos[:2] - self.positions[i])
           
            self.positions[i] = pos[:2]
            self.velocities[i] = vel[:2]
        
        obs = self.get_obs()
        rewards = self.compute_rewards(edge_index)

        dists_to_goal = np.linalg.norm(self.positions - self.goal_pos[:2], axis=1)
        goal_radius = 1.0
        all_in_goal = np.all(dists_to_goal <= goal_radius)
                
        done = all_in_goal or (self.current_step >= self.max_steps) 
        return obs, self.positions.copy(),self.velocities.copy(), rewards, done

    def get_obs(self):
        states =[]

        obs_list = []
        for i in range(self.num_uavs):
            vel = self.velocities[i]                            
            rel_goal = self.goal_pos[:2] - self.positions[i]                          
            obs_i = np.concatenate([vel, rel_goal])        
            obs_list.append(obs_i)

        return torch.tensor(np.array(obs_list), dtype=torch.float32)



    def compute_rewards(self,edge_index): 
        rewards = np.zeros(self.num_uavs)
        ei = edge_index.cpu().numpy()   
        sources = ei[0]                 
        targets = ei[1]                
        
       
                                    
        for i in range(self.num_uavs):
            pos_i = self.positions[i]
            vel_i = self.velocities[i]

            neighbor_mask = sources == i
            neighbor_idxs = targets[neighbor_mask]

            #cohesion + collision
            r_collision =0.0
            r_cohesion = 0.0
            coh_sum=0.0
            for j in neighbor_idxs: 
              
                d = np.linalg.norm(self.positions[i] - self.positions[j])
                coh_sum+= (d - self.perfect_cohesion_dist)**2 
        
                if d < self.safe_radius:
                    r_collision -= 1  
                    self.N_collision += 1
                    
            dist=coh_sum/len(neighbor_idxs)
            r_cohesion=self.cohesion_distances[i]-dist
            self.cohesion_distances[i]=dist
            
            #alignment
            

            r_alignment = 0.0
            if len(neighbor_idxs) > 0:
                neighbor_vels = np.array([
                    self.velocities[j] for j in neighbor_idxs
                ])   

                avg_vel      = neighbor_vels.mean(axis=0)  
                vel_i_norm   = np.linalg.norm(vel_i)
                avg_vel_norm = np.linalg.norm(avg_vel)

                if vel_i_norm > 1e-6 and avg_vel_norm > 1e-6:
                    cos_sim     = np.dot(vel_i, avg_vel) / (vel_i_norm * avg_vel_norm)
                    r_alignment = cos_sim   
            

            


            #goal
            r_goal=0.0
            dist_to_goal = np.linalg.norm(pos_i - self.goal_pos[:2])
            
        
            if dist_to_goal < 1.0 :
                r_goal += 50.0
            else :
                r_goal = self.previous_distances[i] - dist_to_goal
        
            self.previous_distances[i] = dist_to_goal

            rewards[i] = 3*r_goal + r_cohesion + 5*r_collision + 3*r_alignment 

        rewards = rewards / 10.0 
        return torch.tensor(rewards, dtype=torch.float32)   