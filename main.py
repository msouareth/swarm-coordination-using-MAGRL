import time
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from torch_geometric.utils import to_networkx
from env.pyflyt_env import PyFlytEnvWrapper
from models.gnn.graph_builder import GraphBuilder

def generate_flocking_actions(obs, num_agents):
    """
    Generate actions to simulate 'flocking' or at least keep the drones airborne and together.
    """
    actions = np.zeros((num_agents, 4))
    for i in range(num_agents):
        roll = np.random.uniform(-0.1, 0.1)
        pitch = np.random.uniform(-0.1, 0.1)
        yaw = 0.0
        thrust = 0.55 + np.random.uniform(-0.05, 0.05)
        actions[i] = [roll, pitch, yaw, thrust]
    return actions

def main():
    num_agents = 10
    total_steps = 1000
    
    print(f"=== Starting UAV MARL GNN Simulation ===")
    print(f"Number of Agents: {num_agents}")
    
    # 1. Initialize custom PyFlyt Wrapper Environment
    # Note: We can turn off PyFlyt render=False if we only want to see the 2D graph, 
    # but let's keep it True so you see both the 3D sim and the 2D GNN topological graph.
    env = PyFlytEnvWrapper(num_agents=num_agents, render=True)
    
    # 2. Initialize our fully connected Graph Builder
    graph_builder = GraphBuilder(num_agents=num_agents)
    
    print("Resetting environment...")
    obs, global_state = env.reset()
    
    # --- Matplotlib Interactive Setup ---
    plt.ion() # Turn on interactive mode
    fig, ax = plt.subplots(figsize=(6, 6))
    fig.canvas.manager.set_window_title('GNN Graph Topology')
    
    print("Starting main loop...")
    try:
        for step in range(total_steps):
            # Slow down slightly for visualization
            time.sleep(0.02)
            
            # --- 1) Policy ---
            actions = generate_flocking_actions(obs, num_agents)
            
            # --- 2) Environment ---
            next_obs, next_global_state, rewards, dones, info = env.step(actions)
            
            # --- 3) Graph Construction ---
            graph = graph_builder.create_fully_connected_graph(next_obs)
            
            # --- 4) Extract XYZ positions for visualization layout ---
            # In our PyFlyt Env wrapper, state is 12D: [angular_vel(3), attitude(3), linear_vel(3), position(3)] depending on mode
            # For simplicity in drawing the topological graph, we'll use a circular layout or spring layout
            # because extracting actual XYZ dynamically requires slicing the right indices from PyFlyt state.
            
            ax.clear()
            ax.set_title(f"Step {step} - Fully Connected Graph")
            
            # Convert PyG Data to NetworkX graph for plotting
            nx_graph = to_networkx(graph, to_undirected=True)
            
            # Draw the graph
            pos = nx.circular_layout(nx_graph) # Arrange nodes in a circle
            nx.draw(nx_graph, pos, ax=ax, with_labels=True, node_color='skyblue', 
                    node_size=500, font_size=10, font_weight='bold', edge_color='gray')
            
            # Pause to update the figure
            plt.draw()
            plt.pause(0.001)
            
            obs = next_obs
            global_state = next_global_state
            
    except KeyboardInterrupt:
        print("\nSimulation interrupted by user.")
    except Exception as e:
        print(f"\nSimulation error: {e}")
    finally:
        plt.ioff()
        plt.show()
        print("Simulation Ended.")

if __name__ == "__main__":
    main()
