import torch
import numpy as np
from torch_geometric.data import Data


class GraphBuilder:
    """
    Constructs PyTorch Geometric graph objects from agent observations.

    Supports two graph topologies:
      - Fully Connected: every agent connected to every other (default).
      - Proximity / k-NN:  only connect agents within a given radius or top-k nearest.
    """

    def __init__(self, num_agents: int):
        self.num_agents = num_agents

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def build(
        self,
        observations: dict,
        positions: np.ndarray | None = None,
        mode: str = "full",
        radius: float = 5.0,
        k: int = 3,
    ) -> Data:
        """
        Build a graph from agent observations.

        Args:
            observations (dict): Local obs per agent, keys = 'agent_0' … 'agent_{N-1}'.
            positions    (np.ndarray | None): Shape (N, 3) XYZ positions.
                         Required when mode='radius' or mode='knn'.
            mode  (str): 'full' | 'radius' | 'knn'.
            radius (float): Communication radius in metres (mode='radius').
            k      (int):   Number of nearest neighbours (mode='knn').

        Returns:
            Data: PyG Data object with .x and .edge_index.
        """
        node_features = self._extract_node_features(observations)

        if mode == "full":
            edge_index = self._fully_connected_edges()
        elif mode == "radius":
            assert positions is not None, "positions required for mode='radius'"
            edge_index = self._radius_edges(positions, radius)
        elif mode == "knn":
            assert positions is not None, "positions required for mode='knn'"
            edge_index = self._knn_edges(positions, k)
        else:
            raise ValueError(f"Unknown graph mode '{mode}'. Choose 'full', 'radius', or 'knn'.")

        return Data(x=node_features, edge_index=edge_index)

    # Convenience aliases kept for backward-compat with existing code
    def create_fully_connected_graph(self, observations: dict) -> Data:
        return self.build(observations, mode="full")

    # ------------------------------------------------------------------
    # Node features
    # ------------------------------------------------------------------

    def _extract_node_features(self, observations: dict) -> torch.Tensor:
        """
        Stack per-agent observations into a [N, feat_dim] tensor.
        Appends a normalised agent-ID feature to each node.
        """
        features = []
        for i in range(self.num_agents):
            key = f"agent_{i}"
            feat = observations[key]
            features.append(torch.as_tensor(feat, dtype=torch.float32))

        node_features = torch.stack(features, dim=0)  # [N, obs_dim]

        if node_features.dim() > 2:
            node_features = node_features.squeeze(dim=1)

        # Append normalised agent-ID  (value ∈ [0, 1])
        agent_ids = torch.arange(self.num_agents, dtype=torch.float32).unsqueeze(1) / self.num_agents
        node_features = torch.cat([node_features, agent_ids], dim=1)  # [N, obs_dim+1]

        return node_features

    # ------------------------------------------------------------------
    # Edge index builders
    # ------------------------------------------------------------------

    def _fully_connected_edges(self) -> torch.Tensor:
        """Bidirectional edges between every pair of agents."""
        edges = []
        for i in range(self.num_agents):
            for j in range(self.num_agents):
                if i != j:
                    edges.append([i, j])
        return torch.tensor(edges, dtype=torch.long).t().contiguous()

    def _radius_edges(self, positions: np.ndarray, radius: float) -> torch.Tensor:
        """Connect agents whose Euclidean distance ≤ radius."""
        edges = []
        for i in range(self.num_agents):
            for j in range(self.num_agents):
                if i == j:
                    continue
                dist = float(np.linalg.norm(positions[i] - positions[j]))
                if dist <= radius:
                    edges.append([i, j])

        if len(edges) == 0:
            # Guarantee at least self-loops to avoid empty graphs
            edges = [[i, i] for i in range(self.num_agents)]

        return torch.tensor(edges, dtype=torch.long).t().contiguous()

    def _knn_edges(self, positions: np.ndarray, k: int) -> torch.Tensor:
        """Connect each agent to its k nearest neighbours (bidirectional)."""
        edges = set()
        for i in range(self.num_agents):
            dists = []
            for j in range(self.num_agents):
                if i == j:
                    continue
                d = float(np.linalg.norm(positions[i] - positions[j]))
                dists.append((d, j))
            dists.sort()
            for _, j in dists[:k]:
                edges.add((i, j))
                edges.add((j, i))  # bidirectional

        edge_list = list(edges)
        return torch.tensor(edge_list, dtype=torch.long).t().contiguous()
