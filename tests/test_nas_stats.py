"""Tests of the vectorized Neighbors Aggregation Statistics (NAS) kernels of
``make_features_NAS``: every fast kernel must reproduce the per-node loop that
applies the reference numpy / scipy function (``fast=False``)."""

import warnings
from functools import partial

import numpy as np
import pytest
import tysserand as ty
from scipy import stats
from scipy.sparse import csr_matrix
from scipy.sparse import random as sparse_random

import mosna as mm

BASE_STATS = [
    'sum',
    'count',
    'mean',
    'std',
    'var',
    'min',
    'max',
    'median',
    'iqr',
    'mad',
    'skew',
    'kurtosis',
    'p90',
    'p2.5',
    'q0.25',
    'p0',
    'p100',
]
NAN_STATS = ['nan' + s for s in BASE_STATS]

CALLABLES = [
    np.sum,
    np.mean,
    np.std,
    np.var,
    np.min,
    np.amin,
    np.max,
    np.amax,
    np.median,
    np.nansum,
    np.nanmean,
    np.nanstd,
    np.nanvar,
    np.nanmin,
    np.nanmax,
    np.nanmedian,
    partial(np.percentile, q=90),
    partial(np.percentile, q=33.3),
    partial(np.quantile, q=0.1),
    partial(np.nanpercentile, q=75),
    partial(np.nanquantile, q=0.5),
    partial(np.std, ddof=1),
    partial(np.nanvar, ddof=1),
    stats.iqr,
    partial(stats.iqr, rng=(10, 90), scale='normal'),
    partial(stats.iqr, nan_policy='omit'),
    stats.median_abs_deviation,
    partial(stats.median_abs_deviation, scale='normal'),
    partial(stats.median_abs_deviation, nan_policy='omit'),
    stats.skew,
    partial(stats.skew, bias=False),
    partial(stats.skew, nan_policy='omit'),
    stats.kurtosis,
    partial(stats.kurtosis, fisher=False, bias=False),
    partial(stats.kurtosis, nan_policy='omit', bias=False),
]


def random_network(n, density, seed):
    A = sparse_random(n, n, density=density, random_state=seed, format='csr')
    return csr_matrix(((A + A.T) > 0).astype(float))


def make_data(n, n_var, seed, nan_frac=0.0, ties=True):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, n_var))
    if ties:
        # discretized columns create ties for median / percentiles / mad
        X[:, : n_var // 2] = np.round(X[:, : n_var // 2] * 2)
    if nan_frac > 0:
        X[rng.random(X.shape) < nan_frac] = np.nan
    return X


def fast_and_slow(X, A, order, stat_funcs, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        fast = mm.make_features_NAS(X, A, order=order, stat_funcs=stat_funcs, **kwargs)
        slow = mm.make_features_NAS(X, A, order=order, stat_funcs=stat_funcs, fast=False)
    return fast, slow


def assert_same(fast, slow):
    assert list(fast.columns) == list(slow.columns)
    bad = [
        c
        for c in fast.columns
        if not np.allclose(fast[c], slow[c], rtol=1e-9, atol=1e-9, equal_nan=True)
    ]
    assert not bad, f"mismatching columns: {bad[:10]}"


@pytest.mark.parametrize("order", [0, 1, 2, 3])
@pytest.mark.parametrize("max_memory_mb", [512, 1e-4])  # 1e-4: one node per chunk
def test_string_stats_match_reference(order, max_memory_mb):
    A = random_network(60, 0.05, seed=1)
    X = make_data(60, 6, seed=2)
    fast, slow = fast_and_slow(X, A, order, '-'.join(BASE_STATS), max_memory_mb=max_memory_mb)
    assert_same(fast, slow)


@pytest.mark.parametrize("order", [0, 1, 2, 3])
@pytest.mark.parametrize("stat_list", [BASE_STATS, NAN_STATS], ids=['propagate', 'omit'])
def test_string_stats_with_nan_match_reference(order, stat_list):
    A = random_network(60, 0.05, seed=3)
    # 40% NaN: at low order some neighborhoods are all-NaN for some variables
    X = make_data(60, 6, seed=4, nan_frac=0.4)
    fast, slow = fast_and_slow(X, A, order, stat_list, max_memory_mb=1e-3)
    assert_same(fast, slow)


@pytest.mark.parametrize("nan_frac", [0.0, 0.3])
@pytest.mark.parametrize("order", [1, 2])
def test_callables_match_reference(order, nan_frac):
    A = random_network(50, 0.06, seed=5)
    X = make_data(50, 4, seed=6, nan_frac=nan_frac)
    # all these callables must be recognized, hence no slow-path warning
    with warnings.catch_warnings():
        warnings.simplefilter('error', UserWarning)
        warnings.simplefilter('ignore', RuntimeWarning)
        mm.make_features_NAS(X, A, order=order, stat_funcs=CALLABLES)
    fast, slow = fast_and_slow(X, A, order, CALLABLES)
    assert_same(fast, slow)


def test_constant_neighborhoods():
    # zero variance: skew / kurtosis are NaN, mad / iqr are 0, like scipy
    A = random_network(30, 0.1, seed=7)
    X = np.ones((30, 3))
    X[:, 1] = 5.0
    fast, slow = fast_and_slow(X, A, 1, 'std-skew-kurtosis-mad-iqr-nanskew')
    assert_same(fast, slow)
    assert np.isnan(fast.filter(like='skew').values).all()


def test_tysserand_network_order_2():
    rng = np.random.default_rng(8)
    coords = rng.random((300, 2))
    A = ty.build_delaunay(coords)
    X = make_data(300, 5, seed=9, nan_frac=0.05)
    fast, slow = fast_and_slow(X, A, 2, BASE_STATS + NAN_STATS, max_memory_mb=0.05)
    assert_same(fast, slow)


def test_default_names_and_columns():
    A = random_network(20, 0.1, seed=10)
    X = make_data(20, 2, seed=11)
    nas = mm.make_features_NAS(X, A, stat_funcs=np.mean, var_names=['a', 'b'])
    assert list(nas.columns) == ['a mean', 'b mean']
    nas = mm.make_features_NAS(X, A, var_names=['a', 'b'])
    assert list(nas.columns) == ['a mean', 'b mean', 'a std', 'b std']
    funcs = [
        partial(np.percentile, q=90),
        partial(np.nanquantile, q=0.25),
        stats.skew,
        partial(stats.median_abs_deviation, nan_policy='omit'),
        'p2.5',
    ]
    nas = mm.make_features_NAS(X, A, stat_funcs=funcs, var_names=['a', 'b'])
    assert [c.split(' ')[1] for c in nas.columns[::2]] == [
        'p90',
        'nanq0.25',
        'skew',
        'nanmad',
        'p2.5',
    ]
    # explicit names keep working, dash-separated or list
    nas = mm.make_features_NAS(
        X, A, stat_funcs='mean-max', stat_names='avg-top', var_names=['a', 'b']
    )
    assert list(nas.columns) == ['a avg', 'b avg', 'a top', 'b top']
    with pytest.raises(ValueError, match="names"):
        mm.make_features_NAS(X, A, stat_funcs='mean-max', stat_names=['avg'])


def test_invalid_specs():
    A = random_network(10, 0.2, seed=12)
    X = make_data(10, 2, seed=13)
    with pytest.raises(ValueError, match="unknown statistic"):
        mm.make_features_NAS(X, A, stat_funcs='average')
    with pytest.raises(ValueError, match="needs `q`"):
        mm.make_features_NAS(X, A, stat_funcs=np.percentile)
    with pytest.raises(ValueError, match="scalar"):
        mm.make_features_NAS(X, A, stat_funcs=partial(np.percentile, q=[10, 90]))
    with pytest.raises(ValueError):
        mm.make_features_NAS(X, A, stat_funcs='p150')


@pytest.mark.parametrize(
    "func",
    [
        lambda x, axis: np.ptp(x, axis=axis),
        partial(np.percentile, q=90, method='nearest'),
        partial(stats.median_abs_deviation, center=np.mean),
        partial(stats.skew, nan_policy='raise'),
        partial(np.max, initial=-10.0),
    ],
)
def test_unsupported_falls_back_with_warning(func):
    A = random_network(30, 0.1, seed=14)
    X = make_data(30, 3, seed=15)
    with pytest.warns(UserWarning, match="per-node loop"):
        nas = mm.make_features_NAS(X, A, stat_funcs=['mean', func])
    neigh = mm.flatten_neighbors(mm.neighbors_k_order(A, 0, 1))
    assert np.allclose(nas.values[0, 3:], func(X[neigh], axis=0))


def test_all_nan_warning_counts_nodes():
    A = random_network(20, 0.1, seed=16)
    X = make_data(20, 2, seed=17)
    X[3, 0] = np.nan  # node 3 alone, at order 0, has an all-NaN variable
    X[7, 1] = np.nan
    with pytest.warns(RuntimeWarning, match=r"^make_features_NAS: 2 node\(s\)"):
        nas = mm.make_features_NAS(X, A, order=0, stat_funcs='nanmean-nanmedian')
    assert np.isnan(nas.iloc[3, 0]) and np.isnan(nas.iloc[3, 2])
    # nansum / nancount are well defined on all-NaN data: no warning
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        nas = mm.make_features_NAS(X, A, order=0, stat_funcs='nansum-nancount')
    assert nas.iloc[3, 0] == 0 and nas.iloc[3, 2] == 0


def test_aggregate_k_neighbors_passes_options():
    A = random_network(30, 0.1, seed=18)
    X = make_data(30, 3, seed=19)
    a = mm.aggregate_k_neighbors(X, A, order=2, stat_funcs='median-p90', max_memory_mb=1e-4)
    b = mm.aggregate_k_neighbors(X, A, order=2, stat_funcs='median-p90', fast=False)
    assert_same(a, b)
