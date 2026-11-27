"""
Toy networks with known assortativity, for tests and examples.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import tysserand as ty

from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from scipy.sparse import csr_matrix
    import networkx as nx

__all__ = [
    'make_triangonal_net',
    'make_trigonal_net',
    'make_P_net',
    'make_high_assort_net',
    'make_high_disassort_net',
    'make_random_graph_2libs',
]


def make_triangonal_net() -> tuple[pd.DataFrame, csr_matrix]:
    """
    Make a triangonal network.
    """
    dict_nodes = {'x': [1,3,2],
                  'y': [2,2,1],
                  'a': [1,0,0],
                  'b': [0,1,0],
                  'c': [0,0,1]}
    nodes = pd.DataFrame.from_dict(dict_nodes)
    
    data_edges = [[0,1],
                  [1,2],
                  [2,0]]
    A = ty.vectors_to_csr(np.asarray(data_edges), n_nodes=len(nodes))
    
    return nodes, A


def make_trigonal_net() -> tuple[pd.DataFrame, csr_matrix]:
    """
    Make a trigonal network.
    """
    dict_nodes = {'x': [1,3,2,0,4,2],
                  'y': [2,2,1,3,3,0],
                  'a': [1,0,0,1,0,0],
                  'b': [0,1,0,0,1,0],
                  'c': [0,0,1,0,0,1]}
    nodes = pd.DataFrame.from_dict(dict_nodes)
    
    data_edges = [[0,1],
                  [1,2],
                  [2,0],
                  [0,3],
                  [1,4],
                  [2,5]]
    A = ty.vectors_to_csr(np.asarray(data_edges), n_nodes=len(nodes))
    
    return nodes, A


def make_P_net() -> tuple[pd.DataFrame, csr_matrix]:
    """
    Make a P-shaped network.
    """
    dict_nodes = {'x': [0,0,0,0,1,1],
                  'y': [0,1,2,3,3,2],
                  'a': [1,0,0,0,0,0],
                  'b': [0,0,0,0,1,0],
                  'c': [0,1,1,1,0,1]}
    nodes = pd.DataFrame.from_dict(dict_nodes)
    
    data_edges = [[0,1],
                  [1,2],
                  [2,3],
                  [3,4],
                  [4,5],
                  [5,2]]
    A = ty.vectors_to_csr(np.asarray(data_edges), n_nodes=len(nodes))
    
    return nodes, A


def make_high_assort_net() -> tuple[pd.DataFrame, csr_matrix]:
    """
    Make a highly assortative network.
    """
    dict_nodes = {'x': np.arange(12).astype(int),
                  'y': np.zeros(12).astype(int),
                  'a': [1] * 4 + [0] * 8,
                  'b': [0] * 4 + [1] * 4 + [0] * 4,
                  'c': [0] * 8 + [1] * 4}
    nodes = pd.DataFrame.from_dict(dict_nodes)
    
    edges_block = np.vstack((np.arange(3), np.arange(3) +1)).T
    data_edges = np.vstack((edges_block, edges_block + 4, edges_block + 8))
    A = ty.vectors_to_csr(np.asarray(data_edges), n_nodes=len(nodes))
    
    return nodes, A


def make_high_disassort_net() -> tuple[pd.DataFrame, csr_matrix]:
    """
    Make a highly dissassortative network.
    """
    dict_nodes = {'x': [1,2,3,4,4,4,3,2,1,0,0,0],
                  'y': [0,0,0,1,2,3,4,4,4,3,2,1],
                  'a': [1,0,0] * 4,
                  'b': [0,1,0] * 4,
                  'c': [0,0,1] * 4}
    nodes = pd.DataFrame.from_dict(dict_nodes)
    
    data_edges = np.vstack((np.arange(12), np.roll(np.arange(12), -1))).T
    A = ty.vectors_to_csr(np.asarray(data_edges), n_nodes=len(nodes))
    
    return nodes, A


def make_random_graph_2libs(nb_nodes: int = 100, p_connect: float = 0.1, attributes: list[str] | None = None, multi_mod: bool = False,
                            random_state: int | np.random.Generator | None = None) -> tuple[pd.DataFrame, csr_matrix, nx.Graph]:
    """
    Make a random Erdos-Renyi network, both as a CSR adjacency matrix and a NetworkX graph.

    ``random_state`` (None, int or numpy.random.Generator) seeds the network
    and the nodes' attributes, see :func:`numpy.random.default_rng`.
    """
    import networkx as nx
    if attributes is None:
        attributes = ['a', 'b', 'c']
    rng = np.random.default_rng(random_state)
    # initialize the network
    G = nx.fast_gnp_random_graph(nb_nodes, p_connect, seed=int(rng.integers(2**32)), directed=False)
    pos = nx.kamada_kawai_layout(G)
    nodes = pd.DataFrame.from_dict(pos, orient='index', columns=['x','y'])
    A = ty.vectors_to_csr(np.asarray(list(G.edges)), n_nodes=nb_nodes)

    # set attributes
    if multi_mod:
        nodes_class = rng.integers(0, 2, size=(nb_nodes, len(attributes))).astype(bool)
        nodes = nodes.join(pd.DataFrame(nodes_class, index=nodes.index, columns=attributes))
    else:
        nodes_class = rng.choice(attributes, nb_nodes)
        nodes = nodes.join(pd.DataFrame(nodes_class, index=nodes.index, columns=['nodes_class']))
        nodes = nodes.join(pd.get_dummies(nodes['nodes_class']))

    if multi_mod:
        for col in attributes:
        #     nx.set_node_attributes(G, df_nodes[col].to_dict(), col.replace('+','AND')) # only for glm extension file
            nx.set_node_attributes(G, nodes[col].to_dict(), col)
    else:
        nx.set_node_attributes(G, nodes['nodes_class'].to_dict(), 'nodes_class')
    
    return nodes, A, G
