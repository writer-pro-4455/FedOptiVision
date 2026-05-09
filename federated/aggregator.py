"""
federated/aggregator.py
FedAvg Aggregation Server for FedOptiVision.

Implements weighted FedAvg: the global model is the dataset-size-weighted
average of all received client parameter updates.

Reference (equations):
    (1) theta_{t+1} = sum_{k=1}^{K} (n_k / N) * theta_k^{t+1}
    (2) N = sum_{k=1}^{K} n_k
"""

import torch
import copy
from typing import Dict, List, Tuple


class FedAvgAggregator:
    """
    Weighted FedAvg aggregation server.

    Receives parameter updates from participating nodes, computes the
    dataset-size-weighted average, and returns the new global model state.

    Note:
        DAN parameters (keys ending in 'dan.gamma' or 'dan.beta') are
        automatically excluded from aggregation — they are site-specific.

    Args:
        global_model_state (dict): Initial global model state_dict.

    Example:
        >>> aggregator = FedAvgAggregator(model.state_dict())
        >>> aggregator.collect(node_id=0, params=node0_params, n_samples=5000)
        >>> aggregator.collect(node_id=1, params=node1_params, n_samples=3000)
        >>> new_global = aggregator.aggregate()
    """

    # Keys containing these strings are excluded from aggregation
    LOCAL_ONLY_KEYS = ('dan.gamma', 'dan.beta')

    def __init__(self, global_model_state: dict):
        self.global_state = copy.deepcopy(global_model_state)
        self._node_params: List[Tuple[dict, int]] = []   # (params, n_samples)

    def collect(self, node_id: int, params: dict, n_samples: int):
        """
        Receive parameter update from a federated node.

        Args:
            node_id (int): Node identifier (for logging).
            params (dict): Parameter dict from node (DAN keys already excluded).
            n_samples (int): Number of local training samples at this node.
        """
        assert n_samples > 0, f"Node {node_id} reports 0 samples."
        # Filter out any accidentally included local-only keys
        filtered = {k: v for k, v in params.items()
                    if not any(k.endswith(s) for s in self.LOCAL_ONLY_KEYS)}
        self._node_params.append((filtered, n_samples))

    def aggregate(self) -> dict:
        """
        Compute weighted FedAvg over collected node updates.

        Returns:
            dict: New global model state dict (DAN keys unchanged from
                  the previous global state).

        Raises:
            RuntimeError: If no node updates have been collected.
        """
        if not self._node_params:
            raise RuntimeError("No node updates collected before aggregation.")

        # Total samples across all nodes
        N = sum(n for _, n in self._node_params)

        # Weighted average of federated parameters
        new_state = copy.deepcopy(self.global_state)

        # Identify which keys to aggregate (present in first node's update)
        fed_keys = set(self._node_params[0][0].keys())

        for key in fed_keys:
            if key not in new_state:
                continue
            # Weighted sum
            weighted = torch.zeros_like(new_state[key], dtype=torch.float32)
            for params, n_k in self._node_params:
                if key in params:
                    weighted += (n_k / N) * params[key].float()
            new_state[key] = weighted.to(new_state[key].dtype)

        self.global_state = new_state
        self._node_params.clear()   # reset for next round
        return copy.deepcopy(new_state)

    def reset(self):
        """Clear collected updates without aggregating."""
        self._node_params.clear()

    @property
    def num_collected(self) -> int:
        """Number of node updates collected so far."""
        return len(self._node_params)
