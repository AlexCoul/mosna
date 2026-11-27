"""Hand-checkable tests of the CSR Neighbors Aggregation Statistics (NAS).

Tiny networks with known topology are aggregated with node data chosen so that
results can be verified by hand:

- ``c_id``    = node index (0, 1, 2, ...)
- ``c_bits``  = 2**index, so the neighborhood *sum* uniquely encodes the exact
                set of aggregated nodes (e.g. 1 + 2 + 4 = 7 <=> {0, 1, 2})
- ``c_dup``   = exact copy of ``c_id`` -> must give identical statistics
- ``c_const`` = 7 everywhere -> mean 7, std 0

Neighbor sets are written by hand for every (network, order) case; a few cases
also carry fully hand-written mean/std arrays. Neighborhoods include the node
itself, and for directed (asymmetric) networks row ``i`` aggregates over its
out-neighbors (non-zero entries of ``A[i, :]``). ``std`` is the population std
(ddof=0)."""

import numpy as np
import pandas as pd
import pytest
import tysserand as ty
from scipy.sparse import csr_matrix

import mosna as mm

VAR_NAMES = ['c_id', 'c_bits', 'c_dup', 'c_const']
CONST = 7.0


def make_X(n):
    idx = np.arange(n, dtype=float)
    return np.column_stack([idx, 2.0**idx, idx, np.full(n, CONST)])


def undirected(edges, n):
    return ty.vectors_to_csr(np.array(edges, dtype=int).reshape(-1, 2), n_nodes=n)


def directed(edges, n):
    """Store only the given direction of each edge (asymmetric A)."""
    edges = np.array(edges, dtype=int)
    return csr_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(n, n))


# ----------------------------------------------------------------------------
# Toy networks
# ----------------------------------------------------------------------------
NETWORKS = {
    # 4 nodes, no edge at all
    'empty': csr_matrix((4, 4)),
    # 0 - 1 - 2 - 3 - 4
    'line': undirected([[0, 1], [1, 2], [2, 3], [3, 4]], 5),
    # hub 0 linked to leaves 1..4
    'star': undirected([[0, 1], [0, 2], [0, 3], [0, 4]], 5),
    # triangle {0, 1, 2} + edge 3 - 4 + isolated node 5
    'components': undirected([[0, 1], [1, 2], [0, 2], [3, 4]], 6),
    # 0 - 1 - 2 - 3 - 4 - 0
    'ring': undirected([[0, 1], [1, 2], [2, 3], [3, 4], [4, 0]], 5),
    # 0 -> 1 -> 2 -> 3 (only one direction stored)
    'directed_line': directed([[0, 1], [1, 2], [2, 3]], 4),
}

ALL5 = [0, 1, 2, 3, 4]
SELF4 = {0: [0], 1: [1], 2: [2], 3: [3]}

# hand-written neighborhoods (node itself included): {(network, order): {node: [nodes]}}
NEIGHBORHOODS = {
    ('empty', 0): SELF4,
    ('empty', 1): SELF4,
    ('empty', 2): SELF4,
    ('empty', 5): SELF4,
    ('line', 0): {0: [0], 1: [1], 2: [2], 3: [3], 4: [4]},
    ('line', 1): {0: [0, 1], 1: [0, 1, 2], 2: [1, 2, 3], 3: [2, 3, 4], 4: [3, 4]},
    ('line', 2): {0: [0, 1, 2], 1: [0, 1, 2, 3], 2: ALL5, 3: [1, 2, 3, 4], 4: [2, 3, 4]},
    ('line', 3): {0: [0, 1, 2, 3], 1: ALL5, 2: ALL5, 3: ALL5, 4: [1, 2, 3, 4]},
    ('line', 4): {0: ALL5, 1: ALL5, 2: ALL5, 3: ALL5, 4: ALL5},
    ('star', 1): {0: ALL5, 1: [0, 1], 2: [0, 2], 3: [0, 3], 4: [0, 4]},
    ('star', 2): {0: ALL5, 1: ALL5, 2: ALL5, 3: ALL5, 4: ALL5},
    ('components', 1): {0: [0, 1, 2], 1: [0, 1, 2], 2: [0, 1, 2], 3: [3, 4], 4: [3, 4], 5: [5]},
    ('components', 2): {0: [0, 1, 2], 1: [0, 1, 2], 2: [0, 1, 2], 3: [3, 4], 4: [3, 4], 5: [5]},
    ('ring', 1): {0: [4, 0, 1], 1: [0, 1, 2], 2: [1, 2, 3], 3: [2, 3, 4], 4: [3, 4, 0]},
    ('ring', 2): {0: ALL5, 1: ALL5, 2: ALL5, 3: ALL5, 4: ALL5},
    ('directed_line', 1): {0: [0, 1], 1: [1, 2], 2: [2, 3], 3: [3]},
    ('directed_line', 2): {0: [0, 1, 2], 1: [1, 2, 3], 2: [2, 3], 3: [3]},
}
CASES = sorted(NEIGHBORHOODS)
CASE_IDS = [f'{net}-order{order}' for net, order in CASES]

STAT_FUNCS = [np.mean, np.std, np.sum, np.max, np.min]
STAT_NAMES = ['mean', 'std', 'sum', 'max', 'min']


def nas(X, A, order, funcs=STAT_FUNCS, names=STAT_NAMES, **kwargs):
    return mm.make_features_NAS(
        X, A, order=order, var_names=VAR_NAMES, stat_funcs=funcs, stat_names=names, **kwargs
    )


def block(df, stat):
    """Columns of one statistic, in VAR_NAMES order."""
    return df[[f'{v} {stat}' for v in VAR_NAMES]].values


def reference(X, neighborhoods, funcs=STAT_FUNCS):
    """Plain numpy statistics over hand-written neighborhoods."""
    return np.vstack(
        [
            np.concatenate([f(X[neighborhoods[i]], axis=0) for f in funcs])
            for i in range(len(neighborhoods))
        ]
    )


# ----------------------------------------------------------------------------
# Correct neighbors, correct statistics
# ----------------------------------------------------------------------------
@pytest.mark.parametrize('case', CASES, ids=CASE_IDS)
def test_neighbor_sets_from_bit_sum(case):
    """sum(c_bits) over a neighborhood identifies exactly which nodes were aggregated."""
    net, order = case
    A = NETWORKS[net]
    X = make_X(A.shape[0])
    sums = block(nas(X, A, order), 'sum')[:, 1].astype(int)
    found = {i: sorted(j for j in range(A.shape[0]) if s >> j & 1) for i, s in enumerate(sums)}
    expected = {i: sorted(v) for i, v in NEIGHBORHOODS[case].items()}
    assert found == expected


@pytest.mark.parametrize('case', CASES, ids=CASE_IDS)
def test_stats_match_numpy_on_hand_neighborhoods(case):
    net, order = case
    A = NETWORKS[net]
    X = make_X(A.shape[0])
    result = nas(X, A, order).values
    assert np.allclose(result, reference(X, NEIGHBORHOODS[case]))


@pytest.mark.parametrize('case', CASES, ids=CASE_IDS)
def test_duplicated_and_constant_columns(case):
    net, order = case
    A = NETWORKS[net]
    df = nas(make_X(A.shape[0]), A, order)
    for stat in STAT_NAMES:
        assert np.array_equal(df[f'c_id {stat}'].values, df[f'c_dup {stat}'].values), stat
    assert np.allclose(df['c_const mean'], CONST)
    assert np.allclose(df['c_const std'], 0)
    assert np.allclose(df['c_const max'], CONST)
    assert np.allclose(df['c_const min'], CONST)


@pytest.mark.parametrize('case', CASES, ids=CASE_IDS)
def test_fast_path_matches_gather_path(case):
    """Vectorized mean/std (identity check on np.mean/np.std) == per-node gather."""
    net, order = case
    A = NETWORKS[net]
    X = make_X(A.shape[0])
    fast = nas(X, A, order, funcs=[np.mean, np.std], names=['mean', 'std']).values
    slow = nas(
        X,
        A,
        order,
        funcs=[lambda x, axis: np.mean(x, axis=axis), lambda x, axis: np.std(x, axis=axis)],
        names=['mean', 'std'],
    ).values
    assert np.allclose(fast, slow)


@pytest.mark.parametrize('case', CASES, ids=CASE_IDS)
def test_alias_aggregate_k_neighbors(case):
    net, order = case
    A = NETWORKS[net]
    X = make_X(A.shape[0])
    a = mm.make_features_NAS(X, A, order=order)
    b = mm.aggregate_k_neighbors(X, A, order=order)
    pd.testing.assert_frame_equal(a, b)


@pytest.mark.parametrize('case', CASES, ids=CASE_IDS)
def test_matches_bfs_bruteforce(case):
    net, order = case
    A = NETWORKS[net]
    X = make_X(A.shape[0])
    ref = np.vstack(
        [
            np.concatenate(
                [
                    f(X[mm.flatten_neighbors(mm.neighbors_k_order(A, i, order))], axis=0)
                    for f in STAT_FUNCS
                ]
            )
            for i in range(A.shape[0])
        ]
    )
    assert np.allclose(nas(X, A, order).values, ref)


# ----------------------------------------------------------------------------
# Fully hand-written mean / std arrays
# columns: c_id, c_bits, (c_dup = c_id), (c_const = 7 / 0)
# ----------------------------------------------------------------------------
s23 = np.sqrt(2 / 3)
s14 = np.sqrt(14) / 3  # std of {1, 2, 4}
HAND = {
    ('empty', 1): dict(
        mean_id=[0, 1, 2, 3], mean_bits=[1, 2, 4, 8], std_id=[0, 0, 0, 0], std_bits=[0, 0, 0, 0]
    ),
    ('line', 1): dict(
        mean_id=[0.5, 1, 2, 3, 3.5],
        mean_bits=[1.5, 7 / 3, 14 / 3, 28 / 3, 12],
        std_id=[0.5, s23, s23, s23, 0.5],
        std_bits=[0.5, s14, 2 * s14, 4 * s14, 4],
    ),
    ('line', 2): dict(
        mean_id=[1, 1.5, 2, 2.5, 3],
        mean_bits=[7 / 3, 15 / 4, 31 / 5, 30 / 4, 28 / 3],
        std_id=[s23, np.sqrt(1.25), np.sqrt(2), np.sqrt(1.25), s23],
        std_bits=[s14, np.sqrt(115) / 4, np.sqrt(744) / 5, np.sqrt(115) / 2, 4 * s14],
    ),
    ('star', 1): dict(
        mean_id=[2, 0.5, 1, 1.5, 2],
        mean_bits=[31 / 5, 1.5, 2.5, 4.5, 8.5],
        std_id=[np.sqrt(2), 0.5, 1, 1.5, 2],
        std_bits=[np.sqrt(744) / 5, 0.5, 1.5, 3.5, 7.5],
    ),
    ('directed_line', 1): dict(
        mean_id=[0.5, 1.5, 2.5, 3],
        mean_bits=[1.5, 3, 6, 8],
        std_id=[0.5, 0.5, 0.5, 0],
        std_bits=[0.5, 1, 2, 0],
    ),
}


@pytest.mark.parametrize('case', sorted(HAND), ids=[f'{n}-order{o}' for n, o in sorted(HAND)])
def test_hand_written_mean_std(case):
    net, order = case
    A = NETWORKS[net]
    n = A.shape[0]
    h = HAND[case]
    exp_mean = np.column_stack([h['mean_id'], h['mean_bits'], h['mean_id'], np.full(n, CONST)])
    exp_std = np.column_stack([h['std_id'], h['std_bits'], h['std_id'], np.zeros(n)])
    df = nas(make_X(n), A, order, funcs='default', names='default')
    assert np.allclose(block(df, 'mean'), exp_mean)
    assert np.allclose(block(df, 'std'), exp_std)


@pytest.mark.parametrize('net', ['empty', 'line', 'star', 'directed_line'])
def test_order_zero_is_identity(net):
    A = NETWORKS[net]
    X = make_X(A.shape[0])
    df = nas(X, A, 0)
    assert np.allclose(block(df, 'mean'), X)
    assert np.allclose(block(df, 'std'), 0)


# ----------------------------------------------------------------------------
# Unusual adjacency matrices: must behave like the plain 0/1 line network
# ----------------------------------------------------------------------------
def line_with_stored_zeros():
    """Line 0-1-2-3-4 plus *explicitly stored* zero entries 0<->4 and 1<->3."""
    edges = {
        (0, 1): 1,
        (1, 0): 1,
        (1, 2): 1,
        (2, 1): 1,
        (2, 3): 1,
        (3, 2): 1,
        (3, 4): 1,
        (4, 3): 1,
        (0, 4): 0,
        (4, 0): 0,
        (1, 3): 0,
        (3, 1): 0,
    }
    n = 5
    indptr, indices, data = [0], [], []
    for i in range(n):
        cols = sorted(j for (r, j) in edges if r == i)
        indices += cols
        data += [edges[(i, j)] for j in cols]
        indptr.append(len(indices))
    A = csr_matrix((np.array(data, dtype=float), np.array(indices), np.array(indptr)), shape=(n, n))
    assert A.nnz == 12  # fixture sanity: the zeros really are stored
    return A


def variant_weighted():
    A = NETWORKS['line'].copy().astype(float)
    A.data = np.array([2.5, 0.3, 7.0, 1.1, 4.2, 9.9, 0.01, 3.3])[: A.nnz]
    return A


def variant_self_loops():
    A = NETWORKS['line'].tolil()
    A.setdiag(1)
    return A.tocsr()


VARIANTS = {
    'weighted': variant_weighted,
    'self_loops': variant_self_loops,
    'stored_zeros': line_with_stored_zeros,
    'coo': lambda: NETWORKS['line'].tocoo(),
    'csc': lambda: NETWORKS['line'].tocsc(),
}


@pytest.mark.parametrize('variant', sorted(VARIANTS))
@pytest.mark.parametrize('order', [1, 2])
@pytest.mark.parametrize('gather', [False, True], ids=['fast', 'gather'])
def test_adjacency_variants_match_plain_line(variant, order, gather):
    A = VARIANTS[variant]()
    X = make_X(5)
    funcs = STAT_FUNCS
    if gather:
        funcs = [lambda x, axis: np.mean(x, axis=axis), lambda x, axis: np.std(x, axis=axis)]
        ref_funcs = [np.mean, np.std]
    else:
        ref_funcs = STAT_FUNCS
    names = STAT_NAMES[: len(funcs)]
    result = nas(X, A, order, funcs=funcs, names=names).values
    assert np.allclose(result, reference(X, NEIGHBORHOODS[('line', order)], ref_funcs))


def test_neighbors_ignores_stored_zeros():
    A = line_with_stored_zeros()
    assert sorted(mm.neighbors(A, 0).tolist()) == [1]
    assert sorted(mm.neighbors(A, 1).tolist()) == [0, 2]


def test_X_as_dataframe():
    A = NETWORKS['line']
    X = make_X(5)
    a = nas(X, A, 1).values
    b = nas(pd.DataFrame(X, columns=VAR_NAMES), A, 1).values
    assert np.allclose(a, b)


# ----------------------------------------------------------------------------
# Output format
# ----------------------------------------------------------------------------
def test_column_names_and_order():
    A = NETWORKS['line']
    df = mm.make_features_NAS(
        make_X(5),
        A,
        var_names=VAR_NAMES,
        stat_funcs=[np.mean, np.max],
        stat_names=['mean', 'max'],
        var_sep='_',
    )
    assert list(df.columns) == [
        'c_id_mean',
        'c_bits_mean',
        'c_dup_mean',
        'c_const_mean',
        'c_id_max',
        'c_bits_max',
        'c_dup_max',
        'c_const_max',
    ]
    df = mm.make_features_NAS(make_X(5), A)
    assert list(df.columns) == [
        '0 mean',
        '1 mean',
        '2 mean',
        '3 mean',
        '0 std',
        '1 std',
        '2 std',
        '3 std',
    ]
    assert df.shape == (5, 8)
