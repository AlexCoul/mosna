"""
Neighbors Aggregation Statistics (NAS): k-hop neighborhoods of the CSR
network and vectorized statistics of node attributes over them, and
spatial omic features computed for one or many networks.
"""

from __future__ import annotations

import re
import warnings
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Iterable, List, Tuple, Union

import numpy as np
import pandas as pd
import tysserand as ty
from scipy import stats
from scipy.sparse import csr_matrix, eye

from ._parallel import _call_with_kwarg, _n_parallel_workers, _parallel_map
from .niches import make_features_SCANIT
from .preprocessing import make_data_index

if TYPE_CHECKING:
    from numpy.typing import ArrayLike

__all__ = [
    'neighbors',
    'neighbors_k_order',
    'flatten_neighbors',
    'make_features_NAS',
    'compute_spatial_omic_features_single_network',
    'compute_spatial_omic_features_all_networks',
    'aggregate_k_neighbors',
]


def neighbors(A: csr_matrix, n: int) -> np.ndarray:
    """
    Return the indices of the direct neighbors of node ``n`` in a network given
    by its CSR adjacency matrix.

    Parameters
    ----------
    A : scipy.sparse.csr_matrix
        Adjacency matrix of the network.
    n : int
        The node for which we look for the neighbors.

    Returns
    -------
    neigh : np.ndarray
        The indices of neighboring nodes.
    """
    if not isinstance(A, csr_matrix):
        A = csr_matrix(A)
    start, end = A.indptr[n], A.indptr[n + 1]
    # ignore explicitly stored zeros, which are not edges
    return A.indices[start:end][A.data[start:end] != 0]


def neighbors_k_order(A: csr_matrix, n: int, order: int) -> list[np.ndarray]:
    """
    Return the neighbors of node ``n`` up to the kth order, grouped by order, in
    a network given by its CSR adjacency matrix.

    Parameters
    ----------
    A : scipy.sparse.csr_matrix
        Adjacency matrix of the network.
    n : int
        The node for which we look for the neighbors.
    order : int
        Max order of neighbors.

    Returns
    -------
    all_neigh : list
        List of ``[array_of_node_indices, order]`` pairs, order 0 being the node
        itself.

    Examples
    --------
    >>> A = ty.vectors_to_csr(np.array([[0, 10], [0, 20], [0, 30]]))
    >>> neighbors_k_order(A, 0, 1)
    [[array([0]), 0], [array([10, 20, 30]), 1]]
    """
    all_neigh = [[np.array([n]), 0]]
    unique_neigh = np.array([n])

    for k in range(order):
        last_neigh = all_neigh[k][0]
        k_neigh = []
        for node in last_neigh:
            k_neigh.append(neighbors(A, node))
        if len(k_neigh) > 0:
            k_unique_neigh = np.unique(np.concatenate(k_neigh, axis=0))
            # keep only neighbors not detected at a previous order
            keep_neigh = np.in1d(k_unique_neigh, unique_neigh, invert=True)
            k_unique_neigh = k_unique_neigh[keep_neigh]
            all_neigh.append([k_unique_neigh, k + 1])
            unique_neigh = np.concatenate([unique_neigh, k_unique_neigh], axis=0)
        else:
            break

    return all_neigh


def flatten_neighbors(all_neigh: list[np.ndarray]) -> np.ndarray:
    """
    Convert the list of per-order neighbor arrays from :func:`neighbors_k_order`
    into a single 1D array of node indices (including the node itself).

    Parameters
    ----------
    all_neigh : list
        Output of :func:`neighbors_k_order`.

    Returns
    -------
    flat_neigh : np.ndarray
        The indices of all neighboring nodes.
    """
    return np.concatenate([neigh for neigh, order in all_neigh], axis=0)


class _NASStat:
    """
    Parsed specification of one Neighbors Aggregation Statistic.

    Attributes
    ----------
    name : str
        Default name of the statistic, used in column names.
    kind : str
        One of the vectorized kinds ('sum', 'count', 'mean', 'var', 'std',
        'min', 'max', 'median', 'quantile', 'iqr', 'mad', 'skew', 'kurtosis')
        or 'custom' for statistics only computable with the per-node loop.
    nan : bool
        If True, NaN values are ignored (``np.nan*`` / ``nan_policy='omit'``).
    params : dict
        Extra parameters of the kind (ddof, q, bias, fisher, scale...).
    func : callable
        Reference function ``func(X_neigh, axis=0)`` used by the per-node loop.
    """

    _LINEAR = ('sum', 'count', 'mean', 'var', 'std')

    def __init__(self, name, kind, nan, params, func):
        self.name = name
        self.kind = kind
        self.nan = nan
        self.params = params
        self.func = func

    @property
    def is_linear(self):
        return self.kind in self._LINEAR

    def __repr__(self):
        return f"_NASStat(name={self.name!r}, kind={self.kind!r}, nan={self.nan}, params={self.params})"


class _NASUnsupported(Exception):
    """Raised internally when a known callable is bound to unsupported arguments."""


def _nas_count(x, axis=0):
    """Number of values along ``axis`` (neighborhood size)."""
    return np.full(np.delete(x.shape, axis), x.shape[axis], dtype=float)


def _nas_nancount(x, axis=0):
    """Number of non-NaN values along ``axis``."""
    return np.sum(~np.isnan(x), axis=axis).astype(float)


# scale constants used by scipy.stats.iqr / median_abs_deviation for scale='normal'
_NAS_IQR_NORMAL_SCALE = 1.3489795003921634  # special.erfinv(0.5) * 2.0 * math.sqrt(2.0)
_NAS_MAD_NORMAL_SCALE = 0.6744897501960817  # special.ndtri(0.75)
_NAS_STR_RE = re.compile(r'^(nan)?(sum|count|mean|std|var|min|max|median|iqr|mad|skew|kurtosis)$')
_NAS_QUANT_RE = re.compile(r'^(nan)?([pq])(\d+(?:\.\d*)?|\.\d+)$')


def _nas_reference_func(kind, nan, params):
    """
    Build the numpy / scipy function that defines a statistic, used by the
    per-node loop (``fast=False``) and as the ground truth of the fast kernels.
    """
    if kind == 'count':
        return _nas_nancount if nan else _nas_count
    if kind in ('sum', 'mean', 'min', 'max', 'median'):
        return getattr(np, ('nan' if nan else '') + kind)
    if kind in ('std', 'var'):
        f = getattr(np, ('nan' if nan else '') + kind)
        ddof = params.get('ddof', 0)
        return f if ddof == 0 else partial(f, ddof=ddof)
    if kind == 'quantile':
        return partial(np.nanquantile if nan else np.quantile, q=params['q'])
    nan_policy = 'omit' if nan else 'propagate'
    if kind == 'iqr':
        return partial(
            stats.iqr,
            rng=(100 * params['q_lo'], 100 * params['q_hi']),
            scale=params['scale'],
            nan_policy=nan_policy,
        )
    if kind == 'mad':
        return partial(stats.median_abs_deviation, scale=params['scale'], nan_policy=nan_policy)
    if kind == 'skew':
        return partial(stats.skew, bias=params['bias'], nan_policy=nan_policy)
    if kind == 'kurtosis':
        return partial(
            stats.kurtosis, fisher=params['fisher'], bias=params['bias'], nan_policy=nan_policy
        )
    raise ValueError(f"unknown statistic kind {kind!r}")


def _nas_default_params(kind):
    return {
        'iqr': {'q_lo': 0.25, 'q_hi': 0.75, 'scale': 1.0},
        'mad': {'scale': 1.0},
        'skew': {'bias': True},
        'kurtosis': {'fisher': True, 'bias': True},
        'std': {'ddof': 0},
        'var': {'ddof': 0},
    }.get(kind, {})


def _nas_parse_string(s):
    """Parse a statistic name such as 'mean', 'nanmax', 'p90', 'q0.25' or 'nanmad'."""
    m = _NAS_STR_RE.match(s)
    if m is not None:
        nan, kind = m.group(1) is not None, m.group(2)
        params = _nas_default_params(kind)
        return _NASStat(s, kind, nan, params, _nas_reference_func(kind, nan, params))
    m = _NAS_QUANT_RE.match(s)
    if m is not None:
        nan, pq, val = m.group(1) is not None, m.group(2), float(m.group(3))
        # same arithmetic as np.percentile: q / 100
        q = float(np.true_divide(val, 100)) if pq == 'p' else val
        if not 0 <= q <= 1:
            raise ValueError(
                f"statistic {s!r}: percentiles must be in [0, 100], quantiles in [0, 1]"
            )
        params = {'q': q}
        return _NASStat(s, 'quantile', nan, params, _nas_reference_func('quantile', nan, params))
    raise ValueError(
        f"unknown statistic {s!r}. Valid names are sum, count, mean, std, var, min, max, "
        "median, iqr, mad, skew, kurtosis, p<percentile> (e.g. 'p90'), q<quantile> "
        "(e.g. 'q0.25'), each optionally prefixed by 'nan' (e.g. 'nanmean')."
    )


def _nas_callable_table():
    """Known numpy / scipy callables mapped to (kind, nan) of their fast kernel."""
    return {
        np.sum: ('sum', False),
        np.nansum: ('sum', True),
        np.mean: ('mean', False),
        np.nanmean: ('mean', True),
        np.std: ('std', False),
        np.nanstd: ('std', True),
        np.var: ('var', False),
        np.nanvar: ('var', True),
        np.min: ('min', False),
        np.amin: ('min', False),
        np.nanmin: ('min', True),
        np.max: ('max', False),
        np.amax: ('max', False),
        np.nanmax: ('max', True),
        np.median: ('median', False),
        np.nanmedian: ('median', True),
        np.percentile: ('percentile', False),
        np.nanpercentile: ('percentile', True),
        np.quantile: ('quantile', False),
        np.nanquantile: ('quantile', True),
        stats.iqr: ('iqr', None),
        stats.median_abs_deviation: ('mad', None),
        stats.skew: ('skew', None),
        stats.kurtosis: ('kurtosis', None),
    }


def _nas_format_number(x):
    return f"{x:g}"


def _nas_parse_callable(f):
    """Map a callable (possibly a ``functools.partial``) to a statistic spec."""
    base, args, kwargs = f, (), {}
    if isinstance(f, partial):
        base, args, kwargs = f.func, tuple(f.args), dict(f.keywords)
    custom_name = getattr(base, '__name__', type(base).__name__)
    custom = _NASStat(custom_name, 'custom', False, {}, f)
    try:
        entry = _nas_callable_table().get(base)
    except TypeError:  # unhashable callable
        entry = None
    if entry is None:
        return custom
    kind, nan = entry
    params = _nas_default_params(kind)
    try:
        if kind in ('percentile', 'quantile'):
            if args:
                # positional arguments of a partial bind the data `a`, not `q`
                raise _NASUnsupported
            if 'q' in kwargs:
                q = kwargs.pop('q')
            else:
                raise ValueError(
                    f"np.{base.__name__} needs `q`: use e.g. functools.partial(np.{base.__name__}, q=...) "
                    "or a string like 'p90' / 'q0.9'."
                )
            if kwargs.pop('method', 'linear') != 'linear':
                raise _NASUnsupported
            q = np.asarray(q, dtype=float)
            if q.ndim != 0:
                raise ValueError(
                    "only a scalar `q` is supported, pass one statistic per percentile"
                )
            if kind == 'percentile':
                name = 'p' + _nas_format_number(float(q))
                q = np.true_divide(q, 100)
            else:
                name = 'q' + _nas_format_number(float(q))
            q = float(q)
            if not 0 <= q <= 1:
                raise ValueError(f"`q` out of range for np.{base.__name__}")
            params = {'q': q}
            name = ('nan' if nan else '') + name
            kind = 'quantile'
        else:
            if args:
                raise _NASUnsupported
            if kind in ('std', 'var'):
                params['ddof'] = kwargs.pop('ddof', 0)
            if nan is None:  # scipy functions
                nan_policy = kwargs.pop('nan_policy', 'propagate')
                if nan_policy not in ('propagate', 'omit'):
                    raise _NASUnsupported
                nan = nan_policy == 'omit'
            if kind == 'iqr':
                rng = kwargs.pop('rng', (25, 75))
                if len(rng) != 2 or kwargs.pop('interpolation', 'linear') != 'linear':
                    raise _NASUnsupported
                lo, hi = sorted(rng)
                params['q_lo'] = float(np.true_divide(lo, 100))
                params['q_hi'] = float(np.true_divide(hi, 100))
                scale = kwargs.pop('scale', 1.0)
                if isinstance(scale, str):
                    if scale.lower() != 'normal':
                        raise ValueError(f"{scale} not a valid scale for `iqr`")
                    scale = _NAS_IQR_NORMAL_SCALE
                params['scale'] = scale
            elif kind == 'mad':
                if kwargs.pop('center', np.median) is not np.median:
                    raise _NASUnsupported
                scale = kwargs.pop('scale', 1.0)
                if isinstance(scale, str):
                    if scale.lower() != 'normal':
                        raise ValueError(f"{scale} is not a valid scale value.")
                    scale = _NAS_MAD_NORMAL_SCALE
                params['scale'] = scale
            elif kind == 'skew':
                params['bias'] = kwargs.pop('bias', True)
            elif kind == 'kurtosis':
                params['fisher'] = kwargs.pop('fisher', True)
                params['bias'] = kwargs.pop('bias', True)
            name = ('nan' if nan else '') + kind
        if args or kwargs:
            raise _NASUnsupported
    except _NASUnsupported:
        return custom
    return _NASStat(name, kind, nan, params, f)


def _nas_parse_stats(stat_funcs):
    """Normalize ``stat_funcs`` into a list of :class:`_NASStat`."""
    if isinstance(stat_funcs, str):
        stat_funcs = ['mean', 'std'] if stat_funcs == 'default' else stat_funcs.split('-')
    elif callable(stat_funcs) or not hasattr(stat_funcs, '__iter__'):
        stat_funcs = [stat_funcs]
    specs = []
    for f in stat_funcs:
        if isinstance(f, str):
            specs.append(_nas_parse_string(f))
        elif callable(f):
            specs.append(_nas_parse_callable(f))
        else:
            raise TypeError(f"statistics must be strings or callables, got {f!r}")
    return specs


class _LazyArrays(dict):
    """
    Dict computing each missing entry once, from ``factories[key](self)``.

    Used instead of a recursive closure: a closure referring to itself forms a
    reference cycle that keeps the (large) cached arrays alive until Python's
    cyclic garbage collector runs, which is triggered by object counts, not
    memory size.
    """

    def __init__(self, factories):
        super().__init__()
        self._factories = factories

    def __missing__(self, key):
        value = self[key] = self._factories[key](self)
        return value


def _nas_linear_stats(Nkf, X, counts, specs, nan_present, out):
    """
    Statistics that are linear in the data, computed for all nodes at once with
    sparse products of the neighborhood matrix: ``Nk @ X``, ``Nk @ X**2``.

    Results are written in ``out``, a list of ``(n_nodes, n_var)`` arrays (or
    views), one per statistic. Returns a boolean ``(n_nodes,)`` array flagging
    nodes having an all-NaN neighborhood for a nan-statistic.
    """
    get = _LazyArrays(
        {
            'S': lambda c: Nkf @ X,
            'S2': lambda c: Nkf @ (X * X),
            'valid': lambda c: ~np.isnan(X),
            'X0': lambda c: np.where(c['valid'], X, 0.0) if nan_present else X,
            'nS': lambda c: Nkf @ c['X0'] if nan_present else c['S'],
            'nS2': lambda c: Nkf @ (c['X0'] * c['X0']) if nan_present else c['S2'],
            'ncnt': lambda c: (
                Nkf @ c['valid'].astype(float)
                if nan_present
                else np.broadcast_to(counts[:, np.newaxis], X.shape)
            ),
        }
    ).__getitem__

    c = counts[:, np.newaxis]
    all_nan = np.zeros(X.shape[0], dtype=bool)
    for spec, res in zip(specs, out):
        if spec.nan:
            S, S2, cnt = (lambda: get('nS')), (lambda: get('nS2')), get('ncnt')
            if spec.kind not in ('sum', 'count'):
                all_nan |= (cnt == 0).any(axis=1)
        else:
            S, S2, cnt = (lambda: get('S')), (lambda: get('S2')), c
        # results are computed in place in `res` to limit temporary arrays
        if spec.kind == 'count':
            res[...] = cnt
        elif spec.kind == 'sum':
            res[...] = S()
        elif spec.kind == 'mean':
            np.divide(S(), cnt, out=res)
        else:  # var / std
            ddof = spec.params.get('ddof', 0)
            mean = S() / cnt
            mean *= mean
            # sum of squared deviations, (E[x^2] - E[x]^2) * n, clipped for rounding
            np.divide(S2(), cnt, out=res)
            res -= mean
            del mean
            np.maximum(res, 0, out=res)
            res *= cnt
            dof = cnt - ddof
            if spec.nan:
                # np.nanvar sets NaN when the degrees of freedom are <= 0
                res /= np.where(dof > 0, dof, 1)
                np.copyto(res, np.nan, where=np.broadcast_to(dof <= 0, res.shape))
            else:
                # np.var divides by max(n - ddof, 0)
                res /= np.maximum(dof, 0)
            if spec.kind == 'std':
                np.sqrt(res, out=res)
    return all_nan


def _block_take(Gs, pos):
    """``Gs[r, pos[r, v], v]`` for a ``(r, l, v)`` array and ``(r, v)`` positions."""
    return np.take_along_axis(Gs, pos[:, np.newaxis, :], axis=1)[:, 0, :]


def _block_quantile(Gs, n, q):
    """
    Quantile ``q`` along axis 1 of the sorted ``(r, l, v)`` array ``Gs`` (NaNs
    last), with numpy's default 'linear' method. ``n`` is the number of values
    used per ``(r, v)`` (non-NaN values for nan-statistics).
    """
    vi = (n - 1) * q
    prev = np.floor(vi)
    gamma = vi - prev
    prev = prev.astype(np.intp)
    above = vi >= n - 1
    nxt = np.where(above, n - 1, prev + 1)
    prev = np.where(above, n - 1, prev)
    # n == 0 (all-NaN) gives negative positions, masked by the caller
    a = _block_take(Gs, np.maximum(prev, 0))
    b = _block_take(Gs, np.maximum(nxt, 0))
    # numpy's _lerp
    diff_b_a = b - a
    res = a + diff_b_a * gamma
    np.subtract(b, diff_b_a * (1 - gamma), out=res, where=gamma >= 0.5)
    return res


def _block_median(Gs, n):
    """Median along axis 1 of the sorted ``(r, l, v)`` array ``Gs`` (NaNs last)."""
    odd = n % 2 == 1
    half = n // 2  # middle index for odd n, upper middle for even n
    hi = _block_take(Gs, half)
    lo = _block_take(Gs, np.where(odd, half, np.maximum(half - 1, 0)))
    # numpy's median averages the two middle values for even sizes
    return np.where(odd, hi, (lo + hi) / 2)


def _nas_gather_block(G, specs, nan_present):
    """
    Order and moment statistics of a block of nodes sharing the same
    neighborhood size ``l``: ``G[r, :, :]`` holds the ``(l, n_var)`` data of
    the neighbors of the block's ``r``-th node.
    """
    r, l, v = G.shape
    get = _LazyArrays(
        {
            'isnan': lambda c: np.isnan(G),
            'nan_any': lambda c: c['isnan'].any(axis=1),
            'nvalid': lambda c: l - c['isnan'].sum(axis=1),
            'sorted': lambda c: np.sort(G, axis=1),  # NaNs last
            'mean': lambda c: np.mean(G, axis=1),
            'nanmean': lambda c: (
                np.where(c['isnan'], 0.0, G).sum(axis=1) / c['nvalid'] if nan_present else c['mean']
            ),
        }
    ).__getitem__

    full = np.full((r, v), l)

    def count(spec):
        return get('nvalid') if (spec.nan and nan_present) else full

    def propagate(spec, res):
        # non-nan statistics are NaN as soon as a NaN is in the neighborhood
        if nan_present and not spec.nan:
            res = np.where(get('nan_any'), np.nan, res)
        return res

    out = []
    for spec in specs:
        k = spec.kind
        if k == 'min':
            res = (np.fmin if spec.nan else np.minimum).reduce(G, axis=1)
        elif k == 'max':
            res = (np.fmax if spec.nan else np.maximum).reduce(G, axis=1)
        elif k in ('median', 'quantile', 'iqr'):
            n = count(spec)
            Gs = get('sorted')
            if k == 'median':
                res = _block_median(Gs, n)
            elif k == 'quantile':
                res = _block_quantile(Gs, n, spec.params['q'])
            else:
                res = _block_quantile(Gs, n, spec.params['q_hi']) - _block_quantile(
                    Gs, n, spec.params['q_lo']
                )
                if spec.params['scale'] != 1.0:
                    res = res / spec.params['scale']
            res = propagate(spec, res)
        elif k == 'mad':
            n = count(spec)
            med = propagate(spec, _block_median(get('sorted'), n))
            D = np.sort(np.abs(G - med[:, np.newaxis, :]), axis=1)
            res = propagate(spec, _block_median(D, n)) / spec.params['scale']
            del D
        elif k in ('skew', 'kurtosis'):
            n = count(spec)
            mean = get('nanmean' if spec.nan else 'mean')
            d = G - mean[:, np.newaxis, :]
            if spec.nan and nan_present:
                d = np.where(get('isnan'), 0.0, d)
            d2 = d * d
            m2 = d2.sum(axis=1) / n
            if k == 'skew':
                m = (d2 * d).sum(axis=1) / n
                power = 1.5
            else:
                m = (d2 * d2).sum(axis=1) / n
                power = 2.0
            del d, d2
            # same zero-variance criterion as scipy
            zero = m2 <= (np.finfo(m2.dtype).resolution * mean) ** 2
            res = np.where(zero, np.nan, m / m2**power)
            if not spec.params['bias']:
                nf = n.astype(float)
                if k == 'skew':
                    corr = np.sqrt((nf - 1.0) * nf) / (nf - 2.0) * m / m2**1.5
                    res = np.where(~zero & (n > 2), corr, res)
                else:
                    corr = (
                        1.0
                        / (nf - 2)
                        / (nf - 3)
                        * ((nf**2 - 1.0) * m / m2**2.0 - 3 * (nf - 1) ** 2.0)
                        + 3.0
                    )
                    res = np.where(~zero & (n > 3), corr, res)
            if k == 'kurtosis' and spec.params['fisher']:
                res = res - 3
            res = propagate(spec, res)
        else:
            raise ValueError(f"not a gather statistic: {k!r}")
        if spec.nan and nan_present:
            res = np.where(get('nvalid') == 0, np.nan, res)
        out.append(res)

    if nan_present and any(s.nan for s in specs):
        all_nan = (get('nvalid') == 0).any(axis=1)
    else:
        all_nan = np.zeros(r, dtype=bool)
    return out, all_nan


def _nas_gather_stats(X, Nk, specs, nan_present, max_memory_mb, out):
    """
    Order / moment statistics for all nodes. Nodes are grouped by neighborhood
    size ``l`` so that each group's gathered neighborhoods form a regular
    ``(n_nodes_in_group, l, n_var)`` array, processed in chunks of nodes
    bounded by ``max_memory_mb``. Results are written in ``out``, a list of
    ``(n_nodes, n_var)`` arrays (or views), one per statistic. Returns a
    boolean array flagging nodes with an all-NaN neighborhood for a
    nan-statistic.
    """
    nb_obs, nb_var = X.shape
    # number of float64 arrays of the gathered block's size alive at once
    n_arrays = 4
    if any(s.kind in ('median', 'quantile', 'iqr', 'mad') for s in specs):
        n_arrays += 1  # sorted copy
    if any(s.kind == 'mad' for s in specs):
        n_arrays += 2  # absolute deviations and their sorted copy
    budget_elems = max(1, int(max_memory_mb * 2**20 / (8 * n_arrays)))

    all_nan = np.zeros(nb_obs, dtype=bool)
    indptr, indices = Nk.indptr, Nk.indices
    sizes = np.diff(indptr)
    for l in np.unique(sizes):
        rows = np.flatnonzero(sizes == l)
        step = max(1, budget_elems // (int(l) * max(nb_var, 1)))
        for c0 in range(0, len(rows), step):
            rws = rows[c0 : c0 + step]
            idx = indices[indptr[rws][:, np.newaxis] + np.arange(l)]
            G = X[idx]  # (len(rws), l, nb_var)
            res, an = _nas_gather_block(G, specs, nan_present)
            for o, r in zip(out, res):
                o[rws] = r
            all_nan[rws] = an
            del G, res
    return all_nan


def make_features_NAS(
    X: ArrayLike,
    A: csr_matrix,
    order: int = 1,
    var_names: list[str] | None = None,
    stat_funcs: str | Callable | Iterable[str | Callable] = 'default',
    stat_names: str | Iterable[str] = 'default',
    var_sep: str = ' ',
    fast: bool = True,
    max_memory_mb: float = 512,
) -> pd.DataFrame:
    """
    Compute statistics on variables aggregated across the neighbors (up to a
    given order, including the node itself) of each node in a network.

    The neighborhood membership matrix ``N = (A + I)^order`` (booleanized) gives,
    for each node, the set of nodes within ``order`` hops.

    Known statistics are computed for all nodes at once (vectorized "fast path"):

    - ``sum``, ``count``, ``mean``, ``var``, ``std`` with sparse products
      ``N @ X`` and ``N @ X**2``. ``var``/``std`` use ``E[x^2] - E[x]^2``, which
      loses precision when values are large compared to their spread (not an
      issue for transformed omics data, e.g. log or CLR).
    - ``min``, ``max``, ``median``, percentiles / quantiles, ``iqr``, ``mad``,
      ``skew``, ``kurtosis`` on the gathered neighborhoods ``X[N.indices]``
      (segmented reductions and sorts), processed in chunks of nodes so that
      memory stays around ``max_memory_mb``.

    Results match numpy / scipy with their default arguments (``ddof=0``,
    ``method='linear'`` percentiles, ``bias=True``, ``fisher=True``, ``scale=1``)
    up to floating point rounding. Other functions, or known functions bound to
    unsupported arguments, are computed with a per-node loop (slower), with a
    warning.

    Parameters
    ----------
    X : array_like
        Node data on which statistics are computed, shape ``(n_nodes, n_var)``.
    A : scipy.sparse.csr_matrix
        Symmetric CSR adjacency matrix of the network.
    order : int
        Max order of neighbors used to build each node's neighborhood. 0 means
        the node alone. For an asymmetric ``A``, row ``i`` aggregates over its
        out-neighbors (non-zero entries of ``A[i, :]``) along directed paths.
    var_names : list
        Names of the variables (columns of X).
    stat_funcs : str, callable or list of str / callables
        Statistics applied to each neighborhood. If 'default', mean and std are
        used. Statistics can be given:

        - as strings: 'sum', 'count', 'mean', 'std', 'var', 'min', 'max',
          'median', 'iqr', 'mad', 'skew', 'kurtosis', 'p<percentile>' (e.g.
          'p90', 'p2.5'), 'q<quantile>' (e.g. 'q0.25'), each with an optional
          'nan' prefix to ignore NaN values (e.g. 'nanmean', 'nanp90').
          'nancount' is the number of non-NaN values. A single string can hold
          several statistics separated by '-', e.g. 'mean-max-p90'.
        - as numpy / scipy functions: ``np.sum``, ``np.mean``, ``np.std``,
          ``np.var``, ``np.min``, ``np.max``, ``np.median``, their ``np.nan*``
          variants, ``scipy.stats.iqr``, ``scipy.stats.median_abs_deviation``,
          ``scipy.stats.skew``, ``scipy.stats.kurtosis``, possibly bound to
          arguments with ``functools.partial``, e.g.
          ``partial(np.percentile, q=90)``, ``partial(np.std, ddof=1)``,
          ``partial(scipy.stats.skew, bias=False, nan_policy='omit')``.
        - as any other function ``f(X_neigh, axis=0)`` returning one value per
          variable (per-node loop).
    stat_names : str or list of str
        Names of the statistics. If 'default', names are derived from the
        statistics ('mean', 'max', 'p90', 'nanstd', function names...).
    var_sep : str
        Separator between variable names and statistic names. Default ' '.
    fast : bool
        If False, compute all statistics with the per-node loop and the
        reference numpy / scipy functions (for debugging or cross-checks).
    max_memory_mb : float
        Approximate memory budget, in MB, of each chunk of gathered
        neighborhoods used by order / moment statistics.

    Returns
    -------
    nas : dataframe
        Neighbors Aggregation Statistics of X.

    Examples
    --------
    >>> x = np.arange(5)
    >>> X = x[np.newaxis,:] + x[:,np.newaxis] * 10
    >>> A = ty.vectors_to_csr(np.array([[0, 1], [2, 3], [3, 4]]), n_nodes=5)
    >>> nas = make_features_NAS(X, A, stat_funcs=[np.mean, np.max], var_sep=' - ')
    >>> nas.values
    array([[ 5.,  6.,  7.,  8.,  9., 10., 11., 12., 13., 14.],
           [ 5.,  6.,  7.,  8.,  9., 10., 11., 12., 13., 14.],
           [25., 26., 27., 28., 29., 30., 31., 32., 33., 34.],
           [30., 31., 32., 33., 34., 40., 41., 42., 43., 44.],
           [35., 36., 37., 38., 39., 40., 41., 42., 43., 44.]])
    >>> list(nas.columns[[0, 5]])
    ['0 - mean', '0 - max']
    """
    X = np.asarray(X, dtype=float)
    nb_obs, nb_var = X.shape

    # parse statistics and their names
    specs = _nas_parse_stats(stat_funcs)
    if isinstance(stat_names, str):
        if stat_names == 'default':
            stat_names = [s.name for s in specs]
        else:
            stat_names = stat_names.split('-') if '-' in stat_names else [stat_names]
    stat_names = list(stat_names)
    if len(stat_names) != len(specs):
        raise ValueError(f"{len(specs)} statistics but {len(stat_names)} names: {stat_names}")

    # neighborhood membership matrix: N[i, j] = True if j is within `order` hops
    # of i, including i itself.
    if order < 0:
        raise ValueError(f"order must be >= 0, got {order}")
    # accept any sparse format, and drop explicitly stored zeros (not edges)
    A = csr_matrix(A, copy=True)
    A.eliminate_zeros()
    N = (eye(nb_obs, dtype=bool, format='csr') + A.astype(bool)).astype(bool)
    if order == 0:
        # neighborhood restricted to the node itself
        Nk = eye(nb_obs, dtype=bool, format='csr')
    else:
        Nk = N
        for _ in range(order - 1):
            Nk = (Nk @ N).astype(bool)
    Nk = Nk.tocsr()
    Nk.eliminate_zeros()
    counts = np.asarray(Nk.sum(axis=1)).ravel().astype(float)

    # dispatch statistics to the vectorized kernels or the per-node loop
    if fast:
        slow = [j for j, s in enumerate(specs) if s.kind == 'custom']
        if slow:
            warnings.warn(
                "make_features_NAS: no vectorized implementation for statistic(s) "
                f"{[stat_names[j] for j in slow]} (unknown function or unsupported "
                "arguments), using the slower per-node loop.",
                UserWarning,
                stacklevel=2,
            )
    else:
        slow = list(range(len(specs)))
    linear = [j for j, s in enumerate(specs) if j not in slow and s.is_linear]
    gather = [j for j, s in enumerate(specs) if j not in slow and not s.is_linear]
    nan_present = bool(np.isnan(X).any())

    nas = np.zeros((nb_obs, nb_var * len(specs)))
    all_nan = np.zeros(nb_obs, dtype=bool)
    with np.errstate(all='ignore'):
        if linear:
            Nkf = Nk.astype(float)
            all_nan |= _nas_linear_stats(
                Nkf,
                X,
                counts,
                [specs[j] for j in linear],
                nan_present,
                out=[nas[:, j * nb_var : (j + 1) * nb_var] for j in linear],
            )
            del Nkf
        if gather:
            all_nan |= _nas_gather_stats(
                X,
                Nk,
                [specs[j] for j in gather],
                nan_present,
                max_memory_mb,
                out=[nas[:, j * nb_var : (j + 1) * nb_var] for j in gather],
            )
    if fast and all_nan.any():
        warnings.warn(
            f"make_features_NAS: {int(all_nan.sum())} node(s) have a neighborhood with only NaN "
            "values for some variable(s); their NaN-ignoring statistics are NaN.",
            RuntimeWarning,
            stacklevel=2,
        )

    if slow:
        # per-node loop: gather each node's neighborhood from Nk's rows
        for i in range(nb_obs):
            neigh = Nk.indices[Nk.indptr[i] : Nk.indptr[i + 1]]
            Xn = X[neigh, :]
            for j in slow:
                nas[i, j * nb_var : (j + 1) * nb_var] = specs[j].func(Xn, axis=0)

    if var_names is None:
        var_names = [str(i) for i in range(nb_var)]
    columns = []
    for stat_name in stat_names:
        stat_str = var_sep + stat_name
        columns += [var + stat_str for var in var_names]
    return pd.DataFrame(data=nas, columns=columns)


def compute_spatial_omic_features_single_network(
    method: str = 'NAS',
    net_dir: Union[str, Path] = None,
    nodes_dir: Union[str, Path] = None,
    edges_dir: Union[str, Path] = None,
    data_info: List[str] = None,
    extension: str = None,
    read_fct: Callable = None,
    id_level_1: str = None,
    id_level_2: Union[str, None] = None,
    col_coords: Union[Iterable, None] = None,
    attributes_col: Union[Iterable, None] = None,
    use_attributes: Union[Iterable, None] = None,
    make_onehot: bool = False,
    order: int = 1,
    stat_funcs: Union[str, List[Callable]] = 'default',
    stat_names: Union[str, List[str]] = 'default',
    var_sep: str = ' ',
    fast: bool = True,
    max_memory_mb: float = 512,
    save_intermediate_results: bool = False,
    dir_save_interm: Union[str, Path, None] = None,
    add_sample_info: bool = True,
    verbose: int = 1,
) -> pd.DataFrame:
    """
    Compute the spatial omic features for a single network.

    Parameters
    ----------
    method : str = 'NAS'
        Method used to compute features from spatial omic data.
        Currently implemented methods are 'NAS' for the Neighbors
        Aggregation Statistics and 'SCAN-IT'.
    net_dir : Union[str, Path], None
        Directory where network files are stored.
    data_info : List[str, str], None
        Identifier IDs of sample, e.g. patient id and sample id.
    extension : str, None
        File format of network files.
    read_fct : Callable, None
        Function used to load network files.
    id_level_1 : str, None
        Identifier of the first level of the dataset, like
        'patient' or 'chromosome'.
    id_level_2 : Union[str, None], None
        Identifier of the second level of the dataset, like
        'sample' or 'locus'.
    col_coords : Union[Iterable, None], None
        Coordinate columns if needed by the spatial omic method.
    attributes_col : Union[Iterable, None], None
        Unique columns storing attributes, like cell types, or
        list of columns used to aggregate variables.
        If None, all columns are used.
    use_attributes : Union[Iterable, None], None
        If provided, subset of variables used for aggregation.
    make_onehot : bool, False
        If True, convert a single column into multiple columns.
    order : int, 1
        Maximum order of neighborhoud for aggregation.
    stat_funcs : Union[str, List[Callable]], 'default'
        Statistics used on aggregated data, as strings ('mean', 'max', 'p90',
        'nanmedian', 'mean-max-p90'...) or callables, see :func:`make_features_NAS`.
        If 'default' mean and std are used.
    stat_names : Union[str, List[str]], 'default'
        Names of the statistical functions used on aggregated data.
        If 'default' names are derived from the statistics.
    var_sep : str, ' '
        Separation between variables names and statistical functions names.
    fast : bool, True
        If False, compute NAS with the per-node loop, see :func:`make_features_NAS`.
    max_memory_mb : float, 512
        Memory budget of the chunks of gathered neighborhoods, see
        :func:`make_features_NAS`.
    save_intermediate_results : bool, False
        If True, save results for each network.
    dir_save_interm : Union[str, Path, None], None
        Directory of intermediate results.
    add_sample_info : bool, True
        If True, add sample information to the final NAS table.
    verbose : int, 1
        Level of information displayed.

    Returns
    -------
    feats : pd.DataFrame
        Table of spatial omic features.
    """
    assert method in ['NAS', 'SCAN-IT']

    if net_dir is not None:
        net_dir = Path(net_dir)
        if nodes_dir is None:
            nodes_dir = net_dir
        if edges_dir is None:
            edges_dir = net_dir
    nodes_dir = Path(nodes_dir)
    edges_dir = Path(edges_dir)

    # load nodes and edges of a specific group
    if len(data_info) == 1:
        str_group = f'{id_level_1}-{data_info[0]}'
    elif len(data_info) == 2:
        str_group = f'{id_level_1}-{data_info[0]}_{id_level_2}-{data_info[1]}'
    nodes = read_fct(nodes_dir / f'nodes_{str_group}.{extension}')
    A = ty.load_network(edges_dir / f'edges_{str_group}.npz')

    if attributes_col is None:
        attributes_col = nodes.columns

    # make dummy variables for attributes (ex: phenotype) if needed
    if isinstance(attributes_col, str):
        attributes_col = [attributes_col]
    if make_onehot:
        assert len(attributes_col) == 1, (
            "`attributes_col` has to be of length 1 to make dummy variables"
        )
        # categories as strings: integer categories are encoded too, with
        # string column names matching `use_attributes`
        nodes = nodes.join(pd.get_dummies(nodes[attributes_col[0]].astype(str), dtype=int))
    if use_attributes is None:
        if len(attributes_col) == 1:
            use_attributes = [str(x) for x in np.unique(nodes[attributes_col[0]])]
        else:
            use_attributes = attributes_col
    else:
        # handle missing columns
        if len(attributes_col) == 1:
            missing_cols = set(use_attributes).difference(
                str(x) for x in np.unique(nodes[attributes_col[0]])
            )
        else:
            missing_cols = set(use_attributes).difference(np.unique(attributes_col))
        for col in missing_cols:
            nodes[col] = 0

    if method == 'NAS':
        # compute Neighbors Aggregation Statistics
        feats = make_features_NAS(
            X=nodes[use_attributes].astype(float).values,
            A=A,
            order=order,
            var_names=use_attributes,
            stat_funcs=stat_funcs,
            stat_names=stat_names,
            var_sep=var_sep,
            fast=fast,
            max_memory_mb=max_memory_mb,
        )
    elif method == 'SCAN-IT':
        if col_coords is None:
            col_coords = ['y', 'x']
        feats = make_features_SCANIT(
            X=nodes[use_attributes].astype(float).values,
            A=A,
            coords=nodes[col_coords].values,
            var_names=use_attributes,
        )
    if add_sample_info:
        feats[id_level_1] = data_info[0]
        feats[id_level_2] = data_info[1]

    if save_intermediate_results:
        if dir_save_interm is None:
            dir_save_interm = net_dir / '.temp'
        dir_save_interm.mkdir(parents=True, exist_ok=True)
        feats.to_parquet(dir_save_interm / f'{method}_{str_group}.parquet', index=False)

    return feats


def compute_spatial_omic_features_all_networks(
    method: str = 'NAS',
    net_dir: Union[str, Path] = None,
    nodes_dir: Union[str, Path] = None,
    edges_dir: Union[str, Path] = None,
    attributes_col: Union[str, Iterable, None] = None,
    use_attributes: Union[Iterable, None] = None,
    make_onehot: bool = False,
    stat_funcs: Union[str, List[Callable]] = 'default',
    stat_names: Union[str, List[str]] = 'default',
    order: int = 1,
    fast: bool = True,
    max_memory_mb: float = 512,
    id_level_1: str = 'patient',
    id_level_2: Union[str, None] = 'sample',
    extension: str = 'parquet',
    data_index: Union[List[Tuple], None] = None,
    parallel_groups: Union[bool, int, str] = 'max',
    memory_limit: str = 'auto',
    save_intermediate_results: bool = False,
    dir_save_interm: Union[str, Path, None] = None,
    add_sample_info: bool = True,
    verbose: int = 1,
) -> pd.DataFrame:
    """
    Compute the spatial omic features for all
    samples in a batch, cohort or other kind of groups.

    Parameters
    ----------
    method : str = 'NAS'
        Method used to compute features from spatial omic data.
        Currently implemented methods are 'NAS' for the Neighbors
        Aggregation Statistics and 'SCAN-IT'.
    net_dir : Union[str, Path], None
        Directory where network files are stored.
    attributes_col : Union[str, Iterable, None], None
        Unique columns storing attributes, like cell types, or
        list of columns used to aggregate variables.
        If None, all columns are used.
    use_attributes : Union[Iterable, None], None
        If provided, subset of variables used for aggregation.
    make_onehot : bool, False
        If True, convert a single column into multiple columns.
    stat_funcs : Union[str, List[Callable]], 'default'
        Statistics used on aggregated data, see :func:`make_features_NAS`.
    stat_names : Union[str, List[str]], 'default'
        Names of the statistics, see :func:`make_features_NAS`.
    order : int, 1
        Maximum order of neighborhood for aggregation.
    fast : bool, True
        If False, compute NAS with the per-node loop, see :func:`make_features_NAS`.
    max_memory_mb : float, 512
        Memory budget of the chunks of gathered neighborhoods, see
        :func:`make_features_NAS`.
    id_level_1 : str
        Identifier of the first level of the dataset, like
        'patient' or 'chromosome'.
    id_level_2 : Union[str, None], None
        Identifier of the second level of the dataset, like
        'sample' or 'locus'.
    extension : str
        File format of network files.
    data_index : Union[List[Tuple], None], None
        List of identifier IDs of network files.
    parallel_groups : Union[bool, int, str], 'max'
        Computation is run on a single CPU if False, on the specified
        number of CPU if it is an integer, or on the max or max-1
        number of CPUS if it is a string.
    memory_limit : str, 'auto'
        Memory needed by one worker process, like '4GB', used to cap the number
        of workers to fit in the available memory. 'auto' (or 'max') uses
        ``mosna.WORKER_MEMORY_DEFAULT``, None disables the cap.
        Parallel computation uses joblib's loky workers, which don't re-execute
        the calling script, so no ``if __name__ == '__main__':`` guard is needed.

    Returns
    -------
    nas : pd.DataFrame
        Table of Neighbors Aggregated Statistics.

    Notes
    -----
    The ordering of observations (cells) in the resulting table may differ
    from the ordering in the original data if cell are not ordered per sample
    or if parallel computation is used.
    """

    if net_dir is not None:
        net_dir = Path(net_dir)
        if nodes_dir is None:
            nodes_dir = net_dir
        if edges_dir is None:
            edges_dir = net_dir
    nodes_dir = Path(nodes_dir)
    edges_dir = Path(edges_dir)

    if isinstance(attributes_col, str):
        attributes_col = [attributes_col]
    if extension == 'parquet':
        read_fct = pd.read_parquet
    elif extension == 'csv':
        read_fct = pd.read_csv

    # build index of patients and samples files
    if data_index is None:
        data_index = make_data_index(
            nodes_dir,
            id_level_1,
            id_level_2,
            extension,
        )

    groups_data = []

    # redefine defaults values of the network analysis function
    use_compute_sof_single_network = partial(
        compute_spatial_omic_features_single_network,
        method=method,
        net_dir=net_dir,
        nodes_dir=nodes_dir,
        edges_dir=edges_dir,
        extension=extension,
        read_fct=read_fct,
        attributes_col=attributes_col,
        use_attributes=use_attributes,
        make_onehot=make_onehot,
        stat_funcs=stat_funcs,
        stat_names=stat_names,
        order=order,
        fast=fast,
        max_memory_mb=max_memory_mb,
        id_level_1=id_level_1,
        id_level_2=id_level_2,
        save_intermediate_results=save_intermediate_results,
        dir_save_interm=dir_save_interm,
        add_sample_info=add_sample_info,
        verbose=0,
    )  # don't display iterations

    n_workers = _n_parallel_workers(parallel_groups, len(data_index), memory_limit)
    groups_data = _parallel_map(
        _call_with_kwarg,
        ((use_compute_sof_single_network, 'data_info', data_info) for data_info in data_index),
        n_workers,
        desc='data',
        verbose=verbose,
        total=len(data_index),
    )
    nas = pd.concat(groups_data, axis=0, ignore_index=n_workers > 1)

    return nas


def aggregate_k_neighbors(
    X: ArrayLike,
    A: csr_matrix,
    order: int = 1,
    var_names: list[str] | None = None,
    stat_funcs: str | Callable | Iterable[str | Callable] = 'default',
    stat_names: str | Iterable[str] = 'default',
    var_sep: str = ' ',
    fast: bool = True,
    max_memory_mb: float = 512,
) -> pd.DataFrame:
    """
    Alias of :func:`make_features_NAS`, kept for backward compatibility. Computes
    statistics on variables aggregated across each node's neighbors (up to
    ``order`` hops, including the node itself) using the CSR adjacency matrix ``A``.
    """
    return make_features_NAS(
        X,
        A,
        order=order,
        var_names=var_names,
        stat_funcs=stat_funcs,
        stat_names=stat_names,
        var_sep=var_sep,
        fast=fast,
        max_memory_mb=max_memory_mb,
    )
