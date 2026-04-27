import torch
import numpy as np


def build_knn_graph(positions, velocities, k=3):
    """
    Build a dynamic KNN graph from current 3D positions.

    Args:
        positions:  (N, 3) numpy array — world-frame 3D positions
        velocities: (N, 3) numpy array — world-frame 3D velocities
        k:          number of nearest neighbors per node

    Returns:
        edge_index: (2, N*k) long tensor — directed edges [src, dst]
        edge_attr:  (N*k, 7) float tensor — [rel_pos(3), rel_vel(3), dist(1)]
    """
    if isinstance(positions, np.ndarray):
        positions = torch.tensor(positions, dtype=torch.float32)
    if isinstance(velocities, np.ndarray):
        velocities = torch.tensor(velocities, dtype=torch.float32)

    N = positions.shape[0]
    k_actual = min(k, N - 1)

    # Pairwise 3D distances
    dist_matrix = torch.cdist(positions, positions, p=2)  # (N, N)
    dist_matrix.fill_diagonal_(float('inf'))

    # KNN: for each node, find k closest
    _, knn_idx = torch.topk(dist_matrix, k=k_actual, largest=False)  # (N, k)

    # Build directed edge_index: src → dst (i → neighbor_j)
    src = torch.arange(N).unsqueeze(1).expand(-1, k_actual).reshape(-1)
    dst = knn_idx.reshape(-1)
    edge_index = torch.stack([src, dst], dim=0).long()  # (2, N*k)

    # Edge features: relative position, relative velocity, distance
    rel_pos = positions[dst] - positions[src]         # (E, 2)
    rel_vel = velocities[dst] - velocities[src]       # (E, 2)
    distances = dist_matrix[src, dst].unsqueeze(1)    # (E, 1)

    edge_attr = torch.cat([rel_pos, rel_vel, distances], dim=1)  # (E, 5)

    return edge_index, edge_attr






def get_adjacency_matrix(positions, k=3):
    pos_tensor = torch.tensor(positions, dtype=torch.float32)
    num_agents = pos_tensor.shape[0]
    dist_matrix = torch.cdist(pos_tensor, pos_tensor, p=2)
    adj_matrix = torch.zeros((num_agents, num_agents))

    _, knn_indices = torch.topk(dist_matrix, k=k+1, largest=False)
    for i in range(num_agents):
        # exclude self-loop by removing the first element (the node itself)
        neighbors = knn_indices[i][knn_indices[i] != i]
        adj_matrix[i, neighbors] = 1.0

    return adj_matrix

def adj_to_edge_index(adj):
    edges = adj.nonzero(as_tuple=False).t().contiguous()
    return edges[[1, 0]]  # directed edges

def get_fully_connected_edge_index(num_agents, device='cpu'):
    src, dst = [], []
    for i in range(num_agents):
        for j in range(num_agents):
            # if i != j:
            src.append(i)
            dst.append(j)
    return torch.tensor([src, dst], dtype=torch.long, device=device)