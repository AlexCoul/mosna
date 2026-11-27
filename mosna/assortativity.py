"""
Assortativity and mixing matrices, with randomized (permutation) nulls
and z-scores, per sample, per batch or per group of nodes.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from pathlib import Path
from functools import partial
import warnings
import tysserand as ty

from ._parallel import _call_with_kwarg, _n_parallel_workers, _parallel_map
from .preprocessing import make_data_index

from typing import Callable
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from numpy.typing import ArrayLike
    from scipy.sparse import csr_matrix

__all__ = [
    'count_edges_undirected',
    'mixing_matrix_from_C',
    'mixing_matrix',
    'attribute_ac',
    'mixmat_to_df',
    'mixmat_to_columns',
    'series_to_mixmat',
    'attributes_pairs',
    'mixing_matrix_from_C_args',
    'core_rand_mixmat',
    'randomized_mixmat',
    'zscore',
    'select_pairs_from_coords',
    'sample_assort_mixmat',
    'batch_assort_mixmat',
    'make_group_network_stats',
    'groups_assort_mixmat',
]


def count_edges_undirected(nodes: pd.DataFrame, A: csr_matrix, attributes: list[str]) -> np.ndarray:
    """
    Count undirected edges linking nodes with ``attributes[0]`` to nodes with
    ``attributes[1]`` in a network given by its symmetric CSR adjacency matrix.

    Parameters
    ----------
    nodes : dataframe
        Attributes of all nodes, aligned to the adjacency node order.
    A : scipy.sparse.csr_matrix
        Symmetric CSR adjacency matrix.
    attributes : list
        The two attributes of the nodes whose edges are counted.

    Returns
    -------
    count : float
        Count of edges.
    """
    a = ty.attributes_to_matrix(nodes, attributes[0]).ravel()
    b = ty.attributes_to_matrix(nodes, attributes[1]).ravel()
    count = float(a @ (A @ b))
    if attributes[0] == attributes[1]:
        # a symmetric A counts each within-group edge in both directions
        count = count / 2
    return count


def mixing_matrix_from_C(C: np.ndarray, A: csr_matrix, normalized: bool = True, double_diag: bool = True) -> np.ndarray:
    """
    Mixing matrix from a node-attribute matrix and a CSR adjacency matrix.

    Computes ``M = C.T @ A @ C`` where ``A`` is the symmetric CSR adjacency
    matrix (both edge directions stored, as produced by tysserand) and ``C`` is
    the ``(n_nodes, n_attributes)`` attribute matrix. With a symmetric ``A`` the
    diagonal is naturally doubled (each within-group edge counted in both
    directions), matching the NetworkX / iGraph convention used by
    :func:`attribute_ac`.

    Parameters
    ----------
    C : np.ndarray
        Attribute matrix of shape ``(n_nodes, n_attributes)``.
    A : scipy.sparse.csr_matrix
        Symmetric adjacency matrix.
    normalized : bool (default=True)
        Return probabilities (True) or counts (False).
    double_diag : bool (default=True)
        If True (default) keep the doubled diagonal of ``C.T @ A @ C``; if False,
        halve the diagonal so each within-group edge is counted once.

    Returns
    -------
    mixmat : np.ndarray
        Mixing matrix of shape ``(n_attributes, n_attributes)``.
    """
    mixmat = np.asarray(C.T @ (A @ C), dtype=float)
    if not double_diag:
        idx = np.diag_indices_from(mixmat)
        mixmat[idx] = mixmat[idx] / 2
    if normalized:
        mixmat = mixmat / mixmat.sum()
    return mixmat


def mixing_matrix(nodes: pd.DataFrame, A: csr_matrix, attributes: list[str], normalized: bool = True, double_diag: bool = True) -> np.ndarray:
    """Compute the mixing matrix of a network described by `nodes` and adjacency `A`.

    Parameters
    ----------
    nodes : dataframe
        Attributes of all nodes, aligned to the adjacency node order.
    A : scipy.sparse.csr_matrix
        Symmetric CSR adjacency matrix of the network.
    attributes : list
        Categorical attributes considered in the mixing matrix.
    normalized : bool (default=True)
        Return counts if False or probabilities if True.
    double_diag : bool (default=True)
        If True elements of the diagonal are doubled like in NetworkX or iGraph.

    Returns
    -------
    mixmat : array
        Mixing matrix.
    """
    C = ty.attributes_to_matrix(nodes, attributes)
    return mixing_matrix_from_C(C, A, normalized=normalized, double_diag=double_diag)


# NetworkX code:
def attribute_ac(M: np.ndarray) -> float:
    """Compute assortativity for attribute matrix M.

    Parameters
    ----------
    M : numpy array or matrix
        Attribute mixing matrix.

    Notes
    -----
    This computes Eq. (2) in Ref. [1]_ , (trace(e)-sum(e^2))/(1-sum(e^2)),
    where e is the joint probability distribution (mixing matrix)
    of the specified attribute.

    References
    ----------
    .. [1] M. E. J. Newman, Mixing patterns in networks,
       Physical Review E, 67 026126, 2003
    """
    
    if M.sum() != 1.0:
        M = M / float(M.sum())
    M = np.asmatrix(M)
    s = (M * M).sum()
    t = M.trace()
    r = (t - s) / (1 - s)
    return float(r)


def mixmat_to_df(mixmat: np.ndarray, attributes: list[str]) -> pd.DataFrame:
    """
    Make a dataframe of a mixing matrix.
    """
    return pd.DataFrame(mixmat, columns=attributes, index=attributes)


def mixmat_to_columns(mixmat: np.ndarray) -> list:
    """
    Flattens a mixing matrix taking only elements of the lower triangle and diagonal.
    To revert this use `series_to_mixmat`.
    """
    N = mixmat.shape[0]
    val = []
    for i in range(N):
        for j in range(i+1):
            val.append(mixmat[i,j])
    return val


def series_to_mixmat(series: pd.Series, medfix: str = ' - ', discard: str = ' Z') -> pd.DataFrame:
    """
    Convert a 1D pandas series into a 2D dataframe.
    To revert this use `mixmat_to_columns`.
    """
    N = series.size
    combi = [[x.split(medfix)[0].replace(discard, ''), x.split(medfix)[1].replace(discard, '')] for x in series.index]
    # get unique elements of the list of mists
    from itertools import chain 
    uniq = [*{*chain.from_iterable(combi)}]
    mat = pd.DataFrame(data=None, index=uniq, columns=uniq)
    for i in series.index:
        x = i.split(medfix)[0].replace(discard, '')
        y = i.split(medfix)[1].replace(discard, '')
        val = series[i]
        mat.loc[x, y] = val
        mat.loc[y, x] = val
    return mat


def attributes_pairs(attributes: list[str], prefix: str = '', medfix: str = ' - ', suffix: str = '') -> list[str]:
    """
    Make a list of unique pairs of attributes.
    Convenient to make the names of elements of the mixing matrix 
    that is flattened.
    """
    N = len(attributes)
    col = []
    for i in range(N):
        for j in range(i+1):
            col.append(prefix + attributes[i] + medfix + attributes[j] + suffix)
    return col


def mixing_matrix_from_C_args(A: csr_matrix, C: np.ndarray) -> np.ndarray:
    """``mixing_matrix_from_C(C, A)``, with arguments in the order of ``core_rand_mixmat``."""
    return mixing_matrix_from_C(C, A)


def core_rand_mixmat(A: csr_matrix, C: np.ndarray, random_state: int | np.random.Generator | None = None) -> np.ndarray:
    """
    Compute the mixing matrix of a network after randomizing node attributes once.

    Parameters
    ----------
    A : scipy.sparse.csr_matrix
        Symmetric CSR adjacency matrix.
    C : np.ndarray
        Attribute matrix of shape ``(n_nodes, n_attributes)``.
    random_state : None, int or numpy.random.Generator (default=None)
        Seed or generator of the attributes permutation, see
        :func:`numpy.random.default_rng`.

    Returns
    -------
    mixmat_rand : np.ndarray
        Mixing matrix of the randomized network.
    """
    rng = np.random.default_rng(random_state)
    Cp = C[rng.permutation(C.shape[0])]
    return mixing_matrix_from_C(Cp, A)


def randomized_mixmat(
        nodes: pd.DataFrame,
        A: csr_matrix,
        attributes: list[str],
        n_shuffle: int = 50,
        parallel: bool | int | str = 'max',
        memory_limit: str | float = 'auto',
        random_state: int | np.random.Generator | None = None,
        verbose: int = 1,
        ) -> tuple[np.ndarray, np.ndarray]:
    """Randomize a network several times by shuffling the nodes' attributes, then
    compute the mixing matrix and the corresponding assortativity coefficient.

    Parameters
    ----------
    nodes : dataframe
        Attributes of all nodes, aligned to the adjacency node order.
    A : scipy.sparse.csr_matrix
        Symmetric CSR adjacency matrix.
    attributes : list
        Categorical attributes considered in the mixing matrix.
    n_shuffle : int (default=50)
        Number of attributes permutations.
    parallel : bool, int or str (default="max")
        How parallelization is performed.
        If False, no parallelization is done.
        If int, use this number of cores.
        If 'max', use the maximum number of cores.
        If 'max-1', use the max of cores minus 1.
        The number of workers is also limited by the number of permutations
        and by the available memory, see `memory_limit`.
    memory_limit : str (default='auto')
        Memory needed by one worker process, like '4GB', used to cap the number
        of workers to fit in the available memory. 'auto' uses
        ``mosna.WORKER_MEMORY_DEFAULT``, None disables the cap.
    random_state : None, int or numpy.random.Generator (default=None)
        Seed or generator of the attributes permutations, see
        :func:`numpy.random.default_rng`. Use an int for reproducible results.
    verbose : int (default=1)
        Level of information displayed.

    Returns
    -------
    mixmat_rand : array (n_shuffle x n_attributes x n_attributes)
        Mixing matrices of each randomized version of the network.
    assort_rand : array of size n_shuffle
        Assortativity coefficients of each randomized version of the network.
    """

    mixmat_rand = np.zeros((n_shuffle, len(attributes), len(attributes)))
    assort_rand = np.zeros(n_shuffle)
    C = ty.attributes_to_matrix(nodes, attributes)

    # permutations are drawn sequentially from a single generator in the
    # calling process, so results don't depend on the parallelization
    rng = np.random.default_rng(random_state)
    n_workers = _n_parallel_workers(parallel, n_shuffle, memory_limit)
    tasks = ((A, C[rng.permutation(C.shape[0])]) for _ in range(n_shuffle))
    mixmats = _parallel_map(mixing_matrix_from_C_args, tasks, n_workers,
                            desc='randomization', verbose=verbose, total=n_shuffle)
    for i, mixmat in enumerate(mixmats):
        mixmat_rand[i] = mixmat
        assort_rand[i] = attribute_ac(mixmat)

    return mixmat_rand, assort_rand


def zscore(mat: np.ndarray | float, mat_rand: np.ndarray, axis: int = 0, return_stats: bool = False):
    rand_mean = mat_rand.mean(axis=axis)
    rand_std = mat_rand.std(axis=axis)
    # with warnings.simplefilter("ignore", category=RuntimeWarning):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        zscore = (mat - rand_mean) / rand_std
    if return_stats:
        return rand_mean, rand_std, zscore
    else:
        return zscore


    
# DEPRECATED: batch computations will be performed by loading each individual network files
def select_pairs_from_coords(coords_ids: ArrayLike, pairs: np.ndarray, how: str = 'inner', return_selector: bool = False):
    """
    Select edges related to specific nodes.
    
    Parameters
    ----------
    coords_ids : array
        Indices or ids of nodes.
    pairs : array
        Edges defined as pairs of nodes ids.
    how : str (default='inner')
        If 'inner', only edges that have both source and target 
        nodes in coords_ids are select. If 'outer', edges that 
        have at least a node in coords_ids are selected.
    return_selector : bool (default=False)
        If True, only the boolean mask is returned.
    
    Returns
    -------
    pairs_selected : array
        Edges having nodes in coords_ids.
    select : array
        Boolean array to select latter on edges.
    
    Example
    -------
    >>> coords_ids = np.array([5, 6, 7])
    >>> pairs = np.array([[1, 2],
                          [3, 4],
                          [5, 6],
                          [7, 8]])
    >>> select_pairs_from_coords(coords_ids, pairs, how='inner')
    array([[5, 6]])
    >>> select_pairs_from_coords(coords_ids, pairs, how='outer')
    array([[5, 6],
           [7, 8]])
    """
    
    select_source = np.in1d(pairs[:, 0], coords_ids)
    select_target = np.in1d(pairs[:, 1], coords_ids)
    if how == 'inner':
        select = np.logical_and(select_source, select_target)
    elif how == 'outer':
        select = np.logical_or(select_source, select_target)
    if return_selector:
        return select
    pairs_selected = pairs[select, :]
    return pairs_selected


def sample_assort_mixmat(nodes: pd.DataFrame, A: csr_matrix, attributes: list[str], sample_id: str | None = None, n_shuffle: int = 50,
                         parallel: bool | int | str = 'max', memory_limit: str | float = 'auto', random_state: int | np.random.Generator | None = 0, verbose: int = 1) -> pd.DataFrame:
    """
    Compute z-scored assortativity and mixing matrix elements for the network of
    a single sample.

    Parameters
    ----------
    nodes : dataframe
        Attributes of all nodes, aligned to the adjacency node order.
    A : scipy.sparse.csr_matrix
        Symmetric CSR adjacency matrix of the network.
    attributes : list
        Categorical attributes considered in the mixing matrix.
    sample_id : str
        Name of the analyzed sample.
    n_shuffle : int (default=50)
        Number of attributes permutations.
    parallel : bool, int or str (default="max")
        How parallelization is performed.
        If False, no parallelization is done.
        If int, use this number of cores.
        If 'max', use the maximum number of cores.
        If 'max-1', use the max of cores minus 1.
    memory_limit : str (default='auto')
        Memory needed by one worker process, see :func:`randomized_mixmat`.
    random_state : None, int or numpy.random.Generator (default=0)
        Seed or generator of the attributes permutations, see
        :func:`randomized_mixmat`.
    verbose : int (default=1)
        Level of information displayed.

    Returns
    -------
    sample_stats : dataframe
        Network's statistics including total number of nodes, attributes
        proportions, assortativity and mixing matrix elements, raw and z-scored.
    """

    col_sample = (['id', '# total'] +
                 ['% ' + x for x in attributes] +
                 ['assort', 'assort MEAN', 'assort STD', 'assort Z'] +
                 attributes_pairs(attributes, prefix='', medfix=' - ', suffix=' RAW') +
                 attributes_pairs(attributes, prefix='', medfix=' - ', suffix=' MEAN') +
                 attributes_pairs(attributes, prefix='', medfix=' - ', suffix=' STD') +
                 attributes_pairs(attributes, prefix='', medfix=' - ', suffix=' Z'))

    if sample_id is None:
        sample_id = 'None'
    # Network statistics
    mixmat = mixing_matrix(nodes, A, attributes)
    assort = attribute_ac(mixmat)

    mixmat_rand, assort_rand = randomized_mixmat(
        nodes, A, attributes,
        n_shuffle=n_shuffle,
        parallel=parallel,
        memory_limit=memory_limit,
        random_state=random_state,
        verbose=verbose)
    mixmat_mean, mixmat_std, mixmat_zscore = zscore(mixmat, mixmat_rand, return_stats=True)
    assort_mean, assort_std, assort_zscore = zscore(assort, assort_rand, return_stats=True)

    # Reformat sample's network's statistics
    nb_nodes = len(nodes)
    sample_data = ([sample_id, nb_nodes] +
                   [nodes[col].sum()/nb_nodes for col in attributes] +
                   [assort, assort_mean, assort_std, assort_zscore] +
                   mixmat_to_columns(mixmat) +
                   mixmat_to_columns(mixmat_mean) +
                   mixmat_to_columns(mixmat_std) +
                   mixmat_to_columns(mixmat_zscore))
    sample_stats = pd.DataFrame(data=sample_data, index=col_sample).T
    return sample_stats


def _select_nodes_edges_from_group(nodes, A, group, groups):
    """
    Select the nodes and the adjacency submatrix of a given group of nodes.

    Parameters
    ----------
    nodes : dataframe
        Attributes of all nodes, aligned to the adjacency node order.
    A : scipy.sparse.csr_matrix
        Symmetric CSR adjacency matrix of the full network.
    group : int or str
        Group of interest.
    groups : pd.Series or array-like
        Group identifier of each node.

    Returns
    -------
    nodes_sel : dataframe
        Nodes belonging to the group.
    A_sel : scipy.sparse.csr_matrix
        Adjacency submatrix restricted to the group's nodes.
    """
    select = np.asarray(groups == group)
    nodes_ids = np.where(select)[0]
    if isinstance(nodes, pd.DataFrame):
        nodes_sel = nodes.iloc[nodes_ids]
    else:
        nodes_sel = np.asarray(nodes)[nodes_ids]
    A_sel = A[nodes_ids][:, nodes_ids].tocsr()
    return nodes_sel, A_sel


def _batch_group_assort_mixmat(nodes, A, group, attributes, n_shuffle, parallel,
                               memory_limit, save_intermediate_results, dir_save_interm,
                               random_state=0):
    """Network statistics of one group of :func:`batch_assort_mixmat`."""
    group_data = sample_assort_mixmat(nodes, A, attributes, sample_id=group, n_shuffle=n_shuffle,
                                      parallel=parallel, memory_limit=memory_limit,
                                      random_state=random_state, verbose=0)
    if save_intermediate_results:
        group_data.to_csv(Path(dir_save_interm).expanduser() / f'network_statistics_group_{group}.csv',
                          encoding='utf-8', index=False)
    return group_data


def batch_assort_mixmat(nodes: pd.DataFrame, A: csr_matrix, attributes: list[str], groups: pd.Series | ArrayLike, n_shuffle: int = 50,
                        parallel_groups: bool | int | str = 'max', parallel_shuffle: bool | int | str = False, memory_limit: str | float = 'auto',
                        save_intermediate_results: bool = False, dir_save_interm: str | Path = '~', random_state: int | None = 0) -> pd.DataFrame:
    """
    Compute z-scored assortativity and mixing matrix elements for all samples in
    a batch, cohort or other kind of groups.

    Parameters
    ----------
    nodes : dataframe
        Attributes of all nodes, aligned to the adjacency node order.
    A : scipy.sparse.csr_matrix
        Symmetric CSR adjacency matrix of the full network.
    attributes : list
        Categorical attributes considered in the mixing matrix.
    groups : pd.Series
        Group identifier of each node (patient/sample id, chromosome, etc...).
    n_shuffle : int (default=50)
        Number of attributes permutations.
    parallel_groups : bool, int or str (default="max")
        How parallelization across groups is performed.
        If False, no parallelization is done.
        If int, use this number of cores.
        If 'max', use the maximum number of cores.
        If 'max-1', use the max of cores minus 1.
    parallel_shuffle : bool, int or str (default=False)
        How parallelization across shuffle rounds is performed.
        Parameter options are identical to `parallel_groups`.
    memory_limit : str (default='auto')
        Memory needed by one worker process, like '4GB', used to cap the number
        of workers to fit in the available memory. 'auto' uses
        ``mosna.WORKER_MEMORY_DEFAULT``, None disables the cap.
    save_intermediate_results : bool (default=False)
        If True network statistics are saved for each group.
    dir_save_interm : str (default='~')
        Directory where intermediate group network statistics are saved.
    random_state : None or int (default=0)
        Seed of the attributes permutations, used for each group (each group is
        then reproducible and independent of the parallelization).

    Returns
    -------
    networks_stats : dataframe
        Networks' statistics for all groups.
    """

    if not isinstance(groups, pd.Series):
        groups = pd.Series(groups).copy()

    uniq_groups = groups.unique()
    n_workers = _n_parallel_workers(parallel_groups, len(uniq_groups), memory_limit)
    if n_workers > 1:
        # don't nest parallel computations
        parallel_shuffle = False

    def tasks():
        # groups' data is selected in the calling process, so workers only
        # receive their group's network instead of the full one
        for group in uniq_groups:
            nodes_sel, A_sel = _select_nodes_edges_from_group(nodes, A, group, groups)
            yield (nodes_sel, A_sel, group)

    use_sample_assort_mixmat = partial(
        _batch_group_assort_mixmat,
        attributes=attributes,
        n_shuffle=n_shuffle,
        parallel=parallel_shuffle,
        memory_limit=memory_limit,
        save_intermediate_results=save_intermediate_results,
        dir_save_interm=dir_save_interm,
        random_state=random_state,
        )
    groups_data = _parallel_map(use_sample_assort_mixmat, tasks(), n_workers,
                                desc='group', verbose=1, total=len(uniq_groups))
    networks_stats = pd.concat(groups_data, axis=0, ignore_index=n_workers > 1)
    return networks_stats


def make_group_network_stats(
    net_dir: str | Path,
    data_info: tuple,
    extension: str,
    read_fct: Callable,
    id_level_1: str,
    id_level_2: str | None = None,
    attributes_col: str | list[str] | None = None,
    use_attributes: list[str] | None = None,
    make_onehot: bool = False,
    n_shuffle: int = 50,
    parallel_shuffle: bool | int | str = False,
    memory_limit: str | float = 'auto',
    save_intermediate_results: bool = False,
    dir_save_interm: str | Path | None = None,
    random_state: int | None = 0,
    verbose: int = 1) -> pd.DataFrame:
    """
    Load the network of a specific sample group (a given pair of id_level_1 and
    id_level_2) and compute its mixing matrix elements and assortativity. Node
    attributes are read from a ``nodes_{group}`` file (``read_fct``/``extension``);
    the network is loaded from a ``edges_{group}.npz`` sparse adjacency matrix.
    """

    # load nodes and adjacency matrix of a specific group
    str_group = f'{id_level_1}-{data_info[0]}_{id_level_2}-{data_info[1]}'
    nodes = read_fct(net_dir / f'nodes_{str_group}.{extension}')
    A = ty.load_network(net_dir / f'edges_{str_group}.npz')

    if isinstance(attributes_col, str):
        attributes_col = [attributes_col]
    # make dummy variables for attributes (ex: phenotype) if needed
    if make_onehot:
        assert len(attributes_col) == 1, "`attributes_col` has to be of length 1 to make dummy variables"
        # categories as strings: integer categories are encoded too, with
        # string column names matching `use_attributes`
        nodes = nodes.join(pd.get_dummies(nodes[attributes_col[0]].astype(str), dtype=int))
    if use_attributes is None:
        if len(attributes_col) == 1:
            # single categorical column: one attribute per category, whose
            # one-hot column is made by `make_onehot` or already in `nodes`
            use_attributes = [str(x) for x in np.unique(nodes[attributes_col[0]])]
        else:
            # several columns: attributes are already one-hot encoded
            use_attributes = list(attributes_col)
    # compute network statistics
    group_data = sample_assort_mixmat(
        nodes, A,
        attributes=use_attributes,
        sample_id=str_group,
        n_shuffle=n_shuffle,
        parallel=parallel_shuffle,
        memory_limit=memory_limit,
        random_state=random_state,
        verbose=verbose)

    if save_intermediate_results:
        if dir_save_interm is None:
            dir_save_interm = net_dir / '.temp'
        dir_save_interm.mkdir(parents=True, exist_ok=True)
        group_data.to_parquet(dir_save_interm / f'network_statistics_{str_group}.parquet', index=False)

    return group_data


def groups_assort_mixmat(
    net_dir: str | Path, 
    attributes_col: str | list[str],
    use_attributes: list[str] | None = None, 
    make_onehot: bool = False,
    id_level_1: str = 'patient',
    id_level_2: str = 'sample', 
    extension: str = 'parquet',
    data_index: list | None = None,
    n_shuffle: int = 50,
    parallel_groups: bool | int | str = 'max', 
    memory_limit: str | float = 'auto',
    save_intermediate_results: bool = False, 
    dir_save_interm: str | Path | None = None,
    random_state: int | None = 0,
    verbose: int = 1) -> pd.DataFrame:
    """
    Compute z-scored assortativity and mixing matrix elements for all
    samples in a batch, cohort or other kind of groups.
    
    Parameters
    ----------
    net_dir: str or path object
        Location of reconstructed networks data with nodes and edges files.
    attributes_col: str or list
        Column containing attributes, multiple columns if attributes are already one-hot encoded.
    use_attributes: list
        Categorical attributes considered in the mixing matrix (ex: phenotypes).
    make_onehot: bool
        If True, make one-hot encoded variables from `attributes_col`.
    id_level_1: str
        Label in filenames used to identify the first level of data (ex: patient_id).
    id_level_2: str or None
        Label in filenames used to identify the second level of data (ex: sample_id).
    extension: str
        Extension used to save network data. Either 'parquet' (default) or 'csv'.
    data_index: list(list) or list or None
        Index of all groups, i.e. patients and their samples, or genes and their loci.
        If None, the index is built from files in net_dir.
    n_shuffle : int (default=50)
        Number of attributes permutations.
    parallel_groups : bool, int or str (default="max")
        How parallelization across groups is performed.
        If False, no parallelization is done.
        If int, use this number of cores.
        If 'max', use the maximum number of cores.
        If 'max-1', use the max of cores minus 1.
    memory_limit : str (default='auto')
        Memory needed by one worker process, like '4GB', used to cap the number
        of workers to fit in the available memory. 'auto' (or 'max') uses
        ``mosna.WORKER_MEMORY_DEFAULT``, None disables the cap.
    save_intermediate_results : bool (default=False)
        If True network statistics are saved for each group.
    dir_save_interm : str (default=None)
        Directory where intermediate group network statistics are saved.
        If None, data is saved in net_dir / '.temp'.
    random_state : None or int (default=0)
        Seed of the attributes permutations, used for each group (each group is
        then reproducible and independent of the parallelization).

    Returns
    -------
    networks_stats : dataframe
        Networks's statistics for all groups, including total number of nodes, 
        attributes proportions, assortativity and mixing matrix elements, 
        both raw and z-scored.
    
    Examples
    --------
    >>> nodes_high, edges_high = make_high_assort_net()
    >>> nodes_low, edges_low = make_high_disassort_net()
    >>> nodes = nodes_high.append(nodes_low, ignore_index=True)
    >>> edges_low_shift = edges_low + nodes_high.shape[0]
    >>> edges = edges_high.append(edges_low_shift)
    >>> groups = pd.Series(['high'] * len(nodes_high) + ['low'] * len(nodes_low))
    >>> net_stats = batch_assort_mixmat(nodes, edges, 
                                        attributes=['a', 'b', 'c'], 
                                        groups=groups, 
                                        parallel_groups=False)
    """

    net_dir = Path(net_dir)
    data_single_level = id_level_2 is None
    
    if isinstance(attributes_col, str):
        attributes_col = [attributes_col]
    if extension == 'parquet':
        read_fct = pd.read_parquet
    elif extension == 'csv':
        read_fct = pd.read_csv
    
    # build index of patients and samples files
    if data_index is None:
        data_index = make_data_index(
            net_dir,
            id_level_1,
            id_level_2, 
            extension,
            )
    
    groups_data = []
    
    # redefine defaults values of the network analysis function
    use_group_network_stats = partial(
        make_group_network_stats,
        net_dir=net_dir,
        extension=extension,
        read_fct=read_fct,
        attributes_col=attributes_col,
        use_attributes=use_attributes, 
        make_onehot=make_onehot,
        id_level_1=id_level_1,
        id_level_2=id_level_2,
        n_shuffle=n_shuffle,
        parallel_shuffle=False,  # don't parallelize over iterations per network
        memory_limit=memory_limit,
        save_intermediate_results=save_intermediate_results,
        dir_save_interm=dir_save_interm,
        random_state=random_state,
        verbose=0)  # don't display iterations
    
    n_workers = _n_parallel_workers(parallel_groups, len(data_index), memory_limit)
    groups_data = _parallel_map(
        _call_with_kwarg,
        ((use_group_network_stats, 'data_info', data_info) for data_info in data_index),
        n_workers, desc='data', verbose=verbose, total=len(data_index))
    networks_stats = pd.concat(groups_data, axis=0, ignore_index=n_workers > 1)

    return networks_stats
