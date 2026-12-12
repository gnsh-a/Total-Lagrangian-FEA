"""Directed connectivity for the NeDO neighbor mean."""

import numpy as np

from feat10_physics import EDGES


def graph_edges(tets, *, split_edges=False):
    if split_edges:
        # Alternative graph to isolate the effect of dense T10 neighborhoods.
        i = EDGES.ravel()
        j = np.repeat(np.arange(4, 10), 2)
    else:
        # Same clique per element as BuildVertexAdjacency in lib_utils.
        i, j = np.triu_indices(10, 1)
    pairs = tets[:, np.column_stack([i, j])].reshape(-1, 2)
    return np.unique(np.vstack([pairs, pairs[:, ::-1]]), axis=0).T.copy()
