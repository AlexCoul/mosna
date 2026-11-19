"""Tests for the CSR-network migration of mosna.

These validate that the CSR-based implementations reproduce the original
edge-list semantics (mixing matrix / assortativity) and the documented NAS
behaviour, plus the new .npz network IO. They use the *local* tysserand source
and stub the few heavy optional dependencies that are not needed here."""
import os
import sys
import types
import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix

# --- use the local tysserand source (the installed one may be stale) ---
TY_REPO = "/home/alexis/Pro/Postdoc_CRCT/Projects/tysserand"
MOSNA_REPO = "/home/alexis/Pro/Postdoc_CRCT/Projects/mosna"
for p in (TY_REPO, MOSNA_REPO):
    if p not in sys.path:
        sys.path.insert(0, p)

# --- stub optional heavy deps that mosna imports at module load ---
def _stub(name, **attrs):
    mod = types.ModuleType(name)
    for k, v in attrs.items():
        setattr(mod, k, v)
    sys.modules[name] = mod
    return mod

if "sksurv" not in sys.modules:
    _stub("sksurv")
    _stub("sksurv.linear_model", CoxnetSurvivalAnalysis=object)
    _stub("sksurv.preprocessing", OneHotEncoder=object)
if "scanorama" not in sys.modules:
    _stub("scanorama")
if "torchgmm" not in sys.modules:
    _stub("torchgmm")
    _stub("torchgmm.bayes", GaussianMixture=object)

from tysserand import tysserand as ty
from mosna import mosna as mm

assert hasattr(ty, "vectors_to_csr"), "local tysserand source not picked up"


def old_mixing_matrix(nodes, pairs, attributes, normalized=True, double_diag=True):
    """Reference: the original edge-list mixing matrix on upper-triangle pairs."""
    M = np.zeros((len(attributes), len(attributes)))
    av = {a: nodes[a].values.astype(bool) for a in attributes}
    s, t = pairs[:, 0], pairs[:, 1]
    for i, ai in enumerate(attributes):
        for j in range(i + 1):
            aj = attributes[j]
            cnt = np.logical_or(av[ai][s] & av[aj][t], av[ai][t] & av[aj][s]).sum()
            M[i, j] = cnt
            M[j, i] = cnt
    if double_diag:
        for i in range(len(attributes)):
            M[i, i] += M[i, i]
    if normalized:
        M = M / M.sum()
    return M


@pytest.mark.parametrize("maker", [mm.make_triangonal_net, mm.make_trigonal_net,
                                   mm.make_P_net, mm.make_high_assort_net,
                                   mm.make_high_disassort_net])
def test_makers_return_csr(maker):
    nodes, A = maker()
    assert isinstance(A, csr_matrix)
    assert A.shape == (len(nodes), len(nodes))
    # symmetric (both directions stored)
    assert (A != A.T).nnz == 0


@pytest.mark.parametrize("maker", [mm.make_high_assort_net, mm.make_high_disassort_net,
                                   mm.make_trigonal_net, mm.make_P_net])
def test_mixing_matrix_parity(maker):
    nodes, A = maker()
    attrs = ['a', 'b', 'c']
    pairs = ty.csr_to_edge_pairs(A)
    for normalized in (True, False):
        for double_diag in (True, False):
            new = mm.mixing_matrix(nodes, A, attrs, normalized=normalized, double_diag=double_diag)
            ref = old_mixing_matrix(nodes, pairs, attrs, normalized=normalized, double_diag=double_diag)
            assert np.allclose(new, ref), (maker.__name__, normalized, double_diag)


def test_assortativity_high_vs_low():
    nodes_hi, A_hi = mm.make_high_assort_net()
    nodes_lo, A_lo = mm.make_high_disassort_net()
    ac_hi = mm.attribute_ac(mm.mixing_matrix(nodes_hi, A_hi, ['a', 'b', 'c']))
    ac_lo = mm.attribute_ac(mm.mixing_matrix(nodes_lo, A_lo, ['a', 'b', 'c']))
    assert ac_hi > 0.5
    assert ac_lo < 0


def test_make_features_NAS_docstring_example():
    x = np.arange(5)
    X = x[np.newaxis, :] + x[:, np.newaxis] * 10
    A = ty.vectors_to_csr(np.array([[0, 1], [2, 3], [3, 4]]), n_nodes=5)
    nas = mm.make_features_NAS(X, A, stat_funcs=[np.mean, np.max],
                               stat_names=['mean', 'max'], var_sep=' - ')
    expected = np.array([[5, 6, 7, 8, 9, 10, 11, 12, 13, 14],
                         [5, 6, 7, 8, 9, 10, 11, 12, 13, 14],
                         [25, 26, 27, 28, 29, 30, 31, 32, 33, 34],
                         [30, 31, 32, 33, 34, 40, 41, 42, 43, 44],
                         [35, 36, 37, 38, 39, 40, 41, 42, 43, 44]], dtype=float)
    assert np.allclose(nas.values, expected)


@pytest.mark.parametrize("order", [1, 2])
def test_make_features_NAS_matches_bruteforce(order):
    rng = np.random.default_rng(0)
    nodes, A = mm.make_high_disassort_net()
    n = A.shape[0]
    X = rng.normal(size=(n, 4))
    funcs = [np.mean, np.std, np.max]
    names = ['mean', 'std', 'max']
    nas = mm.make_features_NAS(X, A, order=order, stat_funcs=funcs, stat_names=names).values
    # brute force using the (independent) BFS neighbor traversal
    ref = np.zeros_like(nas)
    for i in range(n):
        neigh = mm.flatten_neighbors(mm.neighbors_k_order(A, i, order))
        ref[i] = np.concatenate([f(X[neigh], axis=0) for f in funcs])
    assert np.allclose(nas, ref)


def test_neighbors_csr():
    A = ty.vectors_to_csr(np.array([[0, 1], [0, 2], [1, 2]]), n_nodes=3)
    assert set(mm.neighbors(A, 0).tolist()) == {1, 2}
    assert set(mm.neighbors(A, 2).tolist()) == {0, 1}


def test_save_load_roundtrip(tmp_path):
    _, A = mm.make_high_assort_net()
    p = tmp_path / "edges_test.npz"
    ty.save_network(A, p)
    B = ty.load_network(p)
    assert isinstance(B, csr_matrix)
    assert (A != B).nnz == 0


def test_migrate_edges_to_npz(tmp_path):
    nodes, A = mm.make_trigonal_net()
    pairs = ty.csr_to_edge_pairs(A)
    nodes.to_parquet(tmp_path / "nodes_patient-1_sample-1.parquet", index=False)
    pd.DataFrame(pairs, columns=['source', 'target']).to_parquet(
        tmp_path / "edges_patient-1_sample-1.parquet", index=False)
    ty.migrate_edges_to_npz(tmp_path, verbose=0)
    B = ty.load_network(tmp_path / "edges_patient-1_sample-1.npz")
    assert B.shape == (len(nodes), len(nodes))
    assert (B != A).nnz == 0


def test_randomized_mixmat_shapes():
    nodes, A = mm.make_high_assort_net()
    attrs = ['a', 'b', 'c']
    mixmat_rand, assort_rand = mm.randomized_mixmat(nodes, A, attrs, n_shuffle=5, parallel=False, verbose=0)
    assert mixmat_rand.shape == (5, 3, 3)
    assert assort_rand.shape == (5,)


def test_sample_assort_mixmat_runs():
    nodes, A = mm.make_high_assort_net()
    stats = mm.sample_assort_mixmat(nodes, A, ['a', 'b', 'c'], sample_id='s1',
                                    n_shuffle=10, parallel=False, verbose=0)
    assert stats.shape[0] == 1
    assert float(stats['# total'].iloc[0]) == len(nodes)


def test_link_solitaries_csr():
    # 4 collinear nodes; only 0-1 linked, nodes 2 and 3 are solitary
    coords = np.array([[0., 0], [1, 0], [2, 0], [3, 0]])
    A = ty.vectors_to_csr(np.array([[0, 1]]), n_nodes=4)
    B = ty.link_solitaries(coords, A, method='knn', min_neighbors=1, verbose=0)
    assert isinstance(B, csr_matrix)
    deg = np.asarray(B.sum(axis=1)).ravel()
    assert (deg > 0).all()  # no solitary node remains
