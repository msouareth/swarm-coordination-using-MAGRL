import matplotlib.pyplot as plt
import torch

def plot_uavs(positions_list, goal_pos=None, episode=0, goal_size=0.5):
    """
    positions_list: list of UAV positions per step, each shape (N, 3) [x, y, z]
    goal_pos: [x, y] or [x, y, z] of the goal
    goal_size: half-length of the square side (in meters)
    """
    plt.figure(figsize=(6,6))
    
    for step_idx, positions in enumerate(positions_list):
        plt.clf()  # Clear previous frame

        # Convert tensor to numpy if needed
        if torch.is_tensor(positions):
            positions = positions.cpu().numpy()

        x = positions[:, 0]
        y = positions[:, 1]

        # UAV scatter plot – fixed color, no altitude mapping
        plt.scatter(x, y, c='steelblue', s=50, label='UAVs')

        # Plot the goal as a square (using only x, y)
        if goal_pos is not None:
            gx = goal_pos[0]
            gy = goal_pos[1]
            square = plt.Rectangle(
                (gx - goal_size, gy - goal_size),
                2*goal_size,
                2*goal_size,
                color='red',
                alpha=0.3,
                label='Goal'
            )
            plt.gca().add_patch(square)
            plt.scatter(gx, gy, c='red', s=50)  # mark center of goal

            # Annotate the goal coordinates (x,y only)
            plt.text(gx + 0.1, gy + 0.1, f"({gx:.2f}, {gy:.2f})", color='red', fontsize=9)

        # Keep plot limits fixed
        plt.xlim(-5, 5)
        plt.ylim(-5, 5)
        plt.title(f"Episode {episode+1} | Step {step_idx+1}")
        plt.xlabel("X")
        plt.ylabel("Y")
        plt.legend(loc='upper right')

        plt.pause(0.001)  # short pause for animation

    plt.close()