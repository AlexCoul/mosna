import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
import seaborn as sns
import os
from pathlib import Path
from time import time
import joblib
from itertools import combinations
from functools import partial
from copy import deepcopy
from sklearn.utils import shuffle
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix, eye
from scipy import stats
from scipy.stats import ttest_ind    # Welch's t-test
from scipy.stats import mannwhitneyu # Mann-Whitney rank test
from scipy.stats import ks_2samp     # Kolmogorov-Smirnov statistic
import statsmodels.formula.api as smf
from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM
from statsmodels.tools.tools import add_constant
from statsmodels.stats.multitest import fdrcorrection
import statsmodels.api as sm
from lifelines import KaplanMeierFitter, CoxPHFitter
from lifelines.statistics import logrank_test
from lifelines.utils import inv_normal_cdf
import warnings
from sklearn.impute import KNNImputer
from sklearn.preprocessing import StandardScaler
from sklearn import linear_model
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.metrics import confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.exceptions import FitFailedWarning, UndefinedMetricWarning
from sklearn.model_selection import train_test_split, GroupKFold
from sklearn import metrics
from sklearn.decomposition._pca import PCA as PCA_type
from sklearn.decomposition import PCA
import composition_stats as cs
import igraph as ig
import colorcet as cc
import re
from typing import Optional, Any, List, Tuple, Union, Iterable, Callable, Dict, Set, TYPE_CHECKING
import sys
warnings.filterwarnings("ignore", category=UndefinedMetricWarning)

from multiprocessing import cpu_count
from joblib import Parallel, delayed

from tysserand import tysserand as ty

if TYPE_CHECKING:
    import anndata as ad
    import xgboost

# Heavy optional libraries (torch via torchgmm, RAPIDS, umap, hdbscan, leidenalg,
# scanorama, sksurv, xgboost) are imported inside the functions that use them:
# importing all of them costs ~1.4 GB per process, which is paid again by every
# worker process of parallel computations.


def _detect_gpu_clustering():
    """True if the RAPIDS stack used for GPU clustering can be imported."""
    try:
        import cupy, cugraph, cudf  # noqa: F401
        from cuml import HDBSCAN  # noqa: F401
        return True
    except Exception:
        return False


def _use_gpu_clustering():
    """
    Value of the module flag ``gpu_clustering``, detected on first use. Set
    ``mosna.gpu_clustering = False`` to force the CPU path.
    """
    flag = globals().get('gpu_clustering')
    if flag is None:
        flag = globals()['gpu_clustering'] = _detect_gpu_clustering()
    return flag


def __getattr__(name):
    # `mosna.gpu_clustering` is detected lazily, as importing RAPIDS is costly
    if name == 'gpu_clustering':
        return _use_gpu_clustering()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _available_memory():
    """Memory available for new processes, in bytes."""
    try:
        import psutil
        return psutil.virtual_memory().available
    except ImportError:
        try:
            with open('/proc/meminfo') as f:
                for line in f:
                    if line.startswith('MemAvailable:'):
                        return int(line.split()[1]) * 1024
        except OSError:
            pass
    return None


def _parse_memory(memory):
    """Parse a memory size given as bytes or as a string like '4GB', '512 MB'."""
    if isinstance(memory, (int, float)):
        return float(memory)
    m = re.fullmatch(r'\s*([0-9.]+)\s*([kmgt]?i?b?)\s*', str(memory).lower())
    if m is None:
        raise ValueError(f"cannot parse memory size {memory!r}, use e.g. '4GB'")
    unit = m.group(2).rstrip('b').rstrip('i')
    return float(m.group(1)) * 1024 ** ' kmgt'.index(unit or ' ')


#: default memory budget of one worker process, used to cap the number of
#: workers of parallel computations when ``memory_limit='auto'``
WORKER_MEMORY_DEFAULT = '2GB'


def _n_parallel_workers(parallel, n_tasks, memory_limit='auto'):
    """
    Number of worker processes used to run ``n_tasks`` independent tasks.

    Parameters
    ----------
    parallel : bool, int or str
        False (or 0, 1): no parallelization. An int: maximum number of workers.
        'max' or 'max-1': all CPUs, or all CPUs but one.
    n_tasks : int
        Number of tasks, more workers than tasks would be idle.
    memory_limit : str or float, 'auto'
        Memory needed by one worker, as bytes or a string like '4GB'. The
        number of workers is capped so that they fit in the available memory.
        'auto' (or the legacy 'max') uses ``WORKER_MEMORY_DEFAULT``, None
        disables the cap.

    Returns
    -------
    n_workers : int
        Number of workers, 1 meaning sequential computation.
    """
    if parallel is False or parallel is None:
        return 1
    nb_cores = cpu_count()
    if parallel is True or parallel == 'max':
        n = nb_cores
    elif parallel == 'max-1':
        n = nb_cores - 1
    elif isinstance(parallel, (int, np.integer)):
        n = min(int(parallel), nb_cores)
    else:
        raise ValueError(f"`parallel` must be a bool, an int, 'max' or 'max-1', got {parallel!r}")
    n = min(n, n_tasks)
    if memory_limit is not None and n > 1:
        if memory_limit in ('auto', 'max'):
            memory_limit = WORKER_MEMORY_DEFAULT
        available = _available_memory()
        if available is not None:
            n = min(n, int(0.9 * available // _parse_memory(memory_limit)))
    return max(1, n)


def _parallel_map(func, tasks, n_workers, desc=None, verbose=0, total=None):
    """
    Return ``[func(*args) for args in tasks]``, computed by ``n_workers`` processes.

    ``tasks`` yields tuples of positional arguments. It can be a generator: it
    is consumed lazily, so tasks' data is only created a few tasks ahead of
    the workers.

    Workers are joblib's loky processes: unlike dask's or multiprocessing's
    spawned workers they don't re-execute the calling script, so scripts don't
    need an ``if __name__ == '__main__':`` guard, results are collected
    directly by the calling process, and the number of BLAS / OpenMP threads
    of each worker is limited to avoid over-subscription.
    """
    if verbose > 0:
        tasks = tqdm(tasks, desc=desc, total=total)
    if n_workers <= 1:
        return [func(*args) for args in tasks]
    return Parallel(n_jobs=n_workers, backend='loky')(delayed(func)(*args) for args in tasks)


def _call_with_kwarg(func, key, value):
    """``func(**{key: value})``, to map a partial function over a keyword argument."""
    return func(**{key: value})


def to_numpy(data):
    if isinstance(data, (pd.DataFrame, pd.Series)):
        data = data.values.ravel()
    # data can only be a cupy array if cupy has been imported
    cp = sys.modules.get('cupy')
    if cp is not None and isinstance(data, cp.ndarray):
        data = cp.asnumpy(data)
    return data


def renormalize(data, mini, maxi):
    data = data - np.min(data)
    data = data / np.max(data)
    data = data * (maxi - mini)
    data = data + mini
    return data


############ Make test networks ############

def make_triangonal_net():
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

def make_trigonal_net():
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

def make_P_net():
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

def make_high_assort_net():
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

def make_high_disassort_net():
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

def make_random_graph_2libs(nb_nodes=100, p_connect=0.1, attributes=['a', 'b', 'c'], multi_mod=False):
    import networkx as nx
    # initialize the network
    G = nx.fast_gnp_random_graph(nb_nodes, p_connect, directed=False)
    pos = nx.kamada_kawai_layout(G)
    nodes = pd.DataFrame.from_dict(pos, orient='index', columns=['x','y'])
    A = ty.vectors_to_csr(np.asarray(list(G.edges)), n_nodes=nb_nodes)

    # set attributes
    if multi_mod:
        nodes_class = np.random.randint(0, 2, size=(nb_nodes, len(attributes))).astype(bool)
        nodes = nodes.join(pd.DataFrame(nodes_class, index=nodes.index, columns=attributes))
    else:
        nodes_class = np.random.choice(attributes, nb_nodes)
        nodes = nodes.join(pd.DataFrame(nodes_class, index=nodes.index, columns=['nodes_class']))
        nodes = nodes.join(pd.get_dummies(nodes['nodes_class']))

    if multi_mod:
        for col in attributes:
        #     nx.set_node_attributes(G, df_nodes[col].to_dict(), col.replace('+','AND')) # only for glm extension file
            nx.set_node_attributes(G, nodes[col].to_dict(), col)
    else:
        nx.set_node_attributes(G, nodes['nodes_class'].to_dict(), 'nodes_class')
    
    return nodes, A, G


############ Pre-processing ############


def transform_CLR(X: np.ndarray):
    X = X.copy()
    X[X == 0] = X.max() / 100000
    X_out = cs.clr(cs.closure(X))
    return X_out

def transform_logp1(X):
    return np.log(X + 1)


def transform_data(
    data, 
    groups=None,
    use_cols=None,
    method='clr'):
    """
    Perform data transformation

    Parameters
    ----------
    data : ndarray or DataFrame
        Data to transform.
    groups : Iterable
        List of group (batch, sample, etc...).
    use_cols : Iterable, None
        List of columns to use if data is a DataFrame.
    method : str
        Method of data transformation.
    
    Returns
    -------
    data_out : ndarray
        Transformed data.
    """
    if not isinstance(data, np.ndarray):
        # data is a DataFrame, recursively call this function on the 
        # exracted values as an ndarray
        data_out = data.copy()
        if groups is not None and isinstance(groups, str):
            # groups is a varibale name, extract a list
            groups = data[groups]
        if use_cols is None:
            use_cols = data.columns
        data_out.loc[:, use_cols] = transform_data(
            data_out.loc[:, use_cols].values, 
            groups=groups,
            method=method)
    else:
        # data is an ndarray
        if method == 'clr':
            fct_transfo = transform_CLR
        elif method == 'logp1':
            fct_transfo = transform_logp1
        
        if groups is None:
            data_out = fct_transfo(data)
        else:
            data_out = data.copy()
            for group in np.unique(groups):
                select = groups == group
                data_out[select] = fct_transfo(data_out[select])
    return data_out


def make_data_index(
    nodes_dir: Union[str, Path],
    id_level_1: str = 'patient',
    id_level_2: Union[str, None] = 'sample', 
    extension: str = 'parquet',
    ):
    """
    Make an index of patient and samples ids.
    """

    data_index = []
    len_ext = len(extension) + 1
    len_l1 = len(id_level_1) + 1
    files = nodes_dir.glob(f'nodes_*.{extension}')
    data_single_level = id_level_2 is None

    if data_single_level:
        for file in files:
            # parse patient and sample description
            file_name = file.name[6:-len_ext]
            patient_info = file_name.split('_')[0]
            patient_id = patient_info[len_l1:]
            
            # add info to data index
            data_index.append([patient_id])
    else:
        len_l2 = len(id_level_2) + 1
        for file in files:
            # parse patient and sample description
            file_name = file.name[6:-len_ext]
            patient_info, sample_info = file_name.split('_')
            patient_id = patient_info[len_l1:]
            sample_id = sample_info[len_l2:]
            
            # add info to data index
            data_index.append((patient_id, sample_id))

    return data_index


def transform_nodes(
    nodes_dir: Union[str, Path],
    id_level_1: str = 'patient',
    id_level_2: Union[str, None] = 'sample', 
    extension: str = 'parquet',
    data_index: Union[List[Tuple], None] = None,
    use_cols: Union[Iterable, None] = None,
    method: str = 'clr',
    save_dir: Union[str, Path] = 'auto',
    force_recompute: bool = False,
    ):
    """
    Load nodes data in a directory, transform and save them
    in a sub-directory.

    Parameters
    ----------
    nodes_dir : Union[Path, str]
        Nodes directory.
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
    use_cols : Iterable, None
        List of columns to use if data is a DataFrame.
    method : str
        Data transformation method.
    save_dir : Union[Path, str, None]
        If auto, save_dir is a sub-folder of nodes_dir named after
        the data transformation method.
    force_recompute : bool, False
        If True, recompute and rewrite output even if it
        already exists on disk.
    
    Returns
    -------
    save_dir : Path
        Final save directory.
    """

    nodes_dir = Path(nodes_dir)
    data_single_level = id_level_2 is None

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

    if save_dir == 'auto':
        save_dir = nodes_dir / f"transfo-{method}"
    save_dir.mkdir(parents=True, exist_ok=True)

    for data_info in data_index:
        # load nodes of a specific group
        if len(data_info) == 1:
            str_group = f'{id_level_1}-{data_info[0]}'
        elif len(data_info) == 2:
            str_group = f'{id_level_1}-{data_info[0]}_{id_level_2}-{data_info[1]}'
        file_name = save_dir / f'nodes_{str_group}.parquet'
        if not file_name.exists() or force_recompute:
            nodes = read_fct(nodes_dir / f'nodes_{str_group}.{extension}')

            nodes_transfo = transform_data(
                data=nodes, 
                groups=None,  # node files already for a single sample or patient
                use_cols=use_cols,
                method=method)

            nodes_transfo.to_parquet(file_name, index=False)
        
    return save_dir


def aggregate_nodes(
    nodes_dir: Union[str, Path],
    id_level_1: str = 'patient',
    id_level_2: Union[str, None] = 'sample', 
    extension: str = 'parquet',
    data_index: Union[List[Tuple], None] = None,
    use_cols: Union[Iterable, None] = None,
    add_sample_info: bool = True,
    ):
    """
    Load nodes data in a directory, aggregate them and return
    or save them.

    Parameters
    ----------
    nodes_dir : Union[Path, str]
        Nodes directory.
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
    use_cols : Iterable, None
        List of columns to use if data is a DataFrame.
    method : str
        Data transformation method.
    add_sample_info : bool, True
        If True, add sample information to nodes data.
    
    Returns
    -------
    nodes_agg : Union[None, pd.DataFrame]
        Aggregated nodes data.
    """

    nodes_dir = Path(nodes_dir)
    data_single_level = id_level_2 is None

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
    
    nodes_agg = []
    for data_info in data_index:
        # load nodes of a specific group
        if len(data_info) == 1:
            str_group = f'{id_level_1}-{data_info[0]}'
        elif len(data_info) == 2:
            str_group = f'{id_level_1}-{data_info[0]}_{id_level_2}-{data_info[1]}'
        nodes = read_fct(nodes_dir / f'nodes_{str_group}.{extension}')
        if use_cols is not None:
            nodes = nodes[use_cols]
        if add_sample_info:
            nodes[id_level_1] = data_info[0]
            if not data_single_level:
                nodes[id_level_2] = data_info[1]
        nodes_agg.append(nodes)
    
    nodes_agg = pd.concat(nodes_agg, axis=0, ignore_index=True)

    return nodes_agg


def batch_correct_nodes_agg(
    nodes_agg: pd.DataFrame,
    batch_key: str = 'patient',
    use_cols: Union[Iterable, None] = None,
    max_dimred: int = 100,
    return_dense: bool = True,
    add_sample_info: bool = True,
    id_level_1: str = 'patient',
    id_level_2: str = 'sample', 
    ):
    """
    Batch correct omic data in aggregated nodes data with scanorama.

    Parameters
    ----------
    nodes_agg : pd.DataFrame
        Aggregated nodes data.
    batch_key : str, 'patient'
        Batch key used to partition data.
    use_cols : Iterable, None
        List of columns to use.
    max_dimred : int, 100
        Dimensionality used by scanorama for batch correction.
    add_sample_info : bool, True
        If True, add sample information to nodes data.
    return_dense : bool, True
        Return ndarray instead of csr matrix.
    id_level_1 : str, 'patient'
        Identifier of the first level of the dataset, like
        'patient' or 'chromosome'.
    id_level_2 : Union[str, None], None
        Identifier of the second level of the dataset, like 
        'sample' or 'locus'.
    
    Returns
    -------
    nodes_corr : pd.DataFrame
        Batch corrected nodes data.
    """

    # make list of datasets
    datasets = []
    uniq_keys = nodes_agg[batch_key].unique()
    if use_cols is None:
        use_cols = nodes_agg.columns
    datasets = [nodes_agg.loc[nodes_agg[batch_key] == key, use_cols].values for key in uniq_keys]

    # Set variable names for each dataset in datasets
    variable_names = [use_cols for _ in uniq_keys]

    # perform batch correction
    import scanorama
    dimred = min(max_dimred, len(use_cols))
    corrected, _ = scanorama.correct(
        datasets, 
        genes_list=variable_names,
        return_dense=return_dense,
        dimred=dimred,
        )
    
    # make DataFrame
    nodes_corr = pd.DataFrame(np.vstack(corrected), columns=use_cols)
    if add_sample_info:
        nodes_corr[id_level_1] = nodes_agg[id_level_1]
        nodes_corr[id_level_2] = nodes_agg[id_level_2]

    return nodes_corr


def batch_correct_nodes(
    nodes_dir: Union[str, Path],
    id_level_1: str = 'patient',
    id_level_2: str = 'sample', 
    extension: str = 'parquet',
    data_index: Union[List[Tuple], None] = None,
    use_cols: Union[Iterable, None] = None,
    add_sample_info: bool = True,
    batch_key: str = 'patient',
    max_dimred: int = 100,
    return_dense: bool = True,
    save_dir: Union[str, Path] = 'auto',
    force_recompute: bool = False,
    return_nodes: bool = False,
    verbose: int = 0,
    ):
    """
    Batch correct omic data from nodes in a directory.

    Parameters
    ----------
    nodes_dir : Union[Path, str]
        Nodes directory.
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
    use_cols : Iterable, None
        List of columns to use if data is a DataFrame.
    method : str
        Data transformation method.
    add_sample_info : bool, True
        If True, add sample information to nodes data.
    batch_key : str, 'patient'
        Batch key used to partition data.
    max_dimred : int, 100
        Dimensionality used by scanorama for batch correction.
    return_dense : bool, True
        Return ndarray instead of csr matrix.
    save_dir : Union[Path, str]
        If auto, save_dir is a sub-folder of nodes_dir.
    force_recompute : bool, False
        If True, recompute and rewrite output even if it
        already exists on disk.
    return_nodes : bool, False
        Return batch corrected aggregated nodes.
    verbose : int, 0
        Verbosity level.
    
    Returns
    -------
    save_dir : Path
        Final save directory.
    """

    nodes_dir = Path(nodes_dir)
    data_single_level = id_level_2 is None
    
    if save_dir == 'auto':
        save_dir = nodes_dir / f"batch_correction-scanorama_on-{batch_key}"
    save_dir.mkdir(parents=True, exist_ok=True)

    nodes_agg = aggregate_nodes(
        nodes_dir=nodes_dir,
        id_level_1=id_level_1,
        id_level_2=id_level_2, 
        extension=extension,
        data_index=data_index,
        use_cols=None, # aggregate all info (coordinates, markers, ...)
        add_sample_info=add_sample_info,
        )

    if not force_recompute:
        # check if all data already exist
        all_exist = True
        for id_1 in nodes_agg[id_level_1].unique():
            select_1 = nodes_agg[id_level_1] == id_1
            nodes_1 = nodes_agg.loc[select_1, :]
            if data_single_level:
                str_group = f'{id_level_1}-{id_1}'
                file_name = save_dir / f'nodes_{str_group}.parquet'
                if not file_name.exists():
                    all_exist = False
                    break
            else:
                for id_2 in nodes_1[id_level_2].unique():
                    select_2 = nodes_1[id_level_2] == id_2
                    str_group = f'{id_level_1}-{id_1}_{id_level_2}-{id_2}'
                    file_name = save_dir / f'nodes_{str_group}.parquet'
                    if not file_name.exists():
                        all_exist = False
                        break
        if not all_exist:
            force_recompute = True
            if verbose > 0:
                print("Some output files are missing, starting computation of batch correction")
        else:
            if verbose > 0:
                print("All output files already exist, skipping computation of batch correction")
            if return_nodes:
                    nodes_corr = aggregate_nodes(
                        nodes_dir=save_dir,
                        id_level_1=id_level_1,
                        id_level_2=id_level_2, 
                        extension=extension,
                        data_index=data_index,
                        use_cols=None, # aggregate all info (coordinates, markers, ...)
                        add_sample_info=add_sample_info,
                        )

    if force_recompute:
        import scanorama
        nodes_agg_corr = batch_correct_nodes_agg(
            nodes_agg=nodes_agg,
            batch_key=batch_key,
            use_cols=use_cols,
            max_dimred=max_dimred,
            return_dense=return_dense,
            add_sample_info=False, 
            )
        
        # replace raw aggregated variables by batch corrected variables
        # while keeping all other variables
        nodes_corr = nodes_agg.copy()
        nodes_corr.loc[:, use_cols] = nodes_agg_corr.loc[:, use_cols]
        del nodes_agg_corr

        # save nodes data
        for id_1 in nodes_corr[id_level_1].unique():
            select_1 = nodes_corr[id_level_1] == id_1
            nodes_1 = nodes_corr.loc[select_1, :]
            if data_single_level:
                str_group = f'{id_level_1}-{id_1}'
                nodes_1.to_parquet(save_dir / f'nodes_{str_group}.parquet', index=False)
            else:
                for id_2 in nodes_1[id_level_2].unique():
                    select_2 = nodes_1[id_level_2] == id_2
                    nodes_2 = nodes_1.loc[select_2, :]
                    str_group = f'{id_level_1}-{id_1}_{id_level_2}-{id_2}'
                    nodes_2.to_parquet(save_dir / f'nodes_{str_group}.parquet', index=False)

    if return_nodes:
        return save_dir, nodes_corr
    return save_dir


############ Assortativity ############

def count_edges_undirected(nodes, A, attributes):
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


def mixing_matrix_from_C(C, A, normalized=True, double_diag=True):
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


def mixing_matrix(nodes, A, attributes, normalized=True, double_diag=True):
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
def attribute_ac(M):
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

def mixmat_to_df(mixmat, attributes):
    """
    Make a dataframe of a mixing matrix.
    """
    return pd.DataFrame(mixmat, columns=attributes, index=attributes)

def mixmat_to_columns(mixmat):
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

def series_to_mixmat(series, medfix=' - ', discard=' Z'):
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

def attributes_pairs(attributes, prefix='', medfix=' - ', suffix=''):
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

def mixing_matrix_from_C_args(A, C):
    """``mixing_matrix_from_C(C, A)``, with arguments in the order of ``core_rand_mixmat``."""
    return mixing_matrix_from_C(C, A)


def core_rand_mixmat(A, C):
    """
    Compute the mixing matrix of a network after randomizing node attributes once.

    Parameters
    ----------
    A : scipy.sparse.csr_matrix
        Symmetric CSR adjacency matrix.
    C : np.ndarray
        Attribute matrix of shape ``(n_nodes, n_attributes)``.

    Returns
    -------
    mixmat_rand : np.ndarray
        Mixing matrix of the randomized network.
    """
    Cp = C[np.random.permutation(C.shape[0])]
    return mixing_matrix_from_C(Cp, A)


def randomized_mixmat(
        nodes,
        A,
        attributes,
        n_shuffle=50,
        parallel='max',
        memory_limit='auto',
        verbose=1,
        ):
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

    # permutations are drawn sequentially from numpy's global random state in
    # the calling process, so results don't depend on the parallelization
    n_workers = _n_parallel_workers(parallel, n_shuffle, memory_limit)
    tasks = ((A, C[np.random.permutation(C.shape[0])]) for _ in range(n_shuffle))
    mixmats = _parallel_map(mixing_matrix_from_C_args, tasks, n_workers,
                            desc='randomization', verbose=verbose, total=n_shuffle)
    for i, mixmat in enumerate(mixmats):
        mixmat_rand[i] = mixmat
        assort_rand[i] = attribute_ac(mixmat)

    return mixmat_rand, assort_rand

def zscore(mat, mat_rand, axis=0, return_stats=False):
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
def select_pairs_from_coords(coords_ids, pairs, how='inner', return_selector=False):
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

def sample_assort_mixmat(nodes, A, attributes, sample_id=None, n_shuffle=50,
                         parallel='max', memory_limit='auto', verbose=1):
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

    # ------ Randomization ------
    np.random.seed(0)
    mixmat_rand, assort_rand = randomized_mixmat(
        nodes, A, attributes,
        n_shuffle=n_shuffle,
        parallel=parallel,
        memory_limit=memory_limit,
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
                               memory_limit, save_intermediate_results, dir_save_interm):
    """Network statistics of one group of :func:`batch_assort_mixmat`."""
    group_data = sample_assort_mixmat(nodes, A, attributes, sample_id=group, n_shuffle=n_shuffle,
                                      parallel=parallel, memory_limit=memory_limit, verbose=0)
    if save_intermediate_results:
        group_data.to_csv(os.path.join(dir_save_interm, f'network_statistics_group_{group}.csv'),
                          encoding='utf-8', index=False)
    return group_data


def batch_assort_mixmat(nodes, A, attributes, groups, n_shuffle=50,
                        parallel_groups='max', parallel_shuffle=False, memory_limit='auto',
                        save_intermediate_results=False, dir_save_interm='~'):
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
        )
    groups_data = _parallel_map(use_sample_assort_mixmat, tasks(), n_workers,
                                desc='group', verbose=1, total=len(uniq_groups))
    networks_stats = pd.concat(groups_data, axis=0, ignore_index=n_workers > 1)
    return networks_stats

def make_group_network_stats(
    net_dir,
    data_info,
    extension,
    read_fct,
    id_level_1,
    id_level_2=None,
    attributes_col=None,
    use_attributes=None,
    make_onehot=False,
    n_shuffle=50,
    parallel_shuffle=False,
    memory_limit='auto',
    save_intermediate_results=False,
    dir_save_interm=None,
    verbose=1):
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
        verbose=verbose)

    if save_intermediate_results:
        if dir_save_interm is None:
            dir_save_interm = net_dir / '.temp'
        dir_save_interm.mkdir(parents=True, exist_ok=True)
        group_data.to_parquet(dir_save_interm / f'network_statistics_{str_group}.parquet', index=False)

    return group_data

def groups_assort_mixmat(
    net_dir, 
    attributes_col,
    use_attributes=None, 
    make_onehot=False,
    id_level_1='patient',
    id_level_2='sample', 
    extension='parquet',
    data_index=None,
    n_shuffle=50,
    parallel_groups='max', 
    memory_limit='auto',
    save_intermediate_results=False, 
    dir_save_interm=None,
    verbose=1):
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
        verbose=0)  # don't display iterations
    
    n_workers = _n_parallel_workers(parallel_groups, len(data_index), memory_limit)
    groups_data = _parallel_map(
        _call_with_kwarg,
        ((use_group_network_stats, 'data_info', data_info) for data_info in data_index),
        n_workers, desc='data', verbose=verbose, total=len(data_index))
    networks_stats = pd.concat(groups_data, axis=0, ignore_index=n_workers > 1)

    return networks_stats
    
############ Neighbors Aggegation Statistics ############

def neighbors(A, n):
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


def neighbors_k_order(A, n, order):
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


def flatten_neighbors(all_neigh):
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
_NAS_IQR_NORMAL_SCALE = 1.3489795003921634   # special.erfinv(0.5) * 2.0 * math.sqrt(2.0)
_NAS_MAD_NORMAL_SCALE = 0.6744897501960817   # special.ndtri(0.75)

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
        return partial(stats.iqr, rng=(100 * params['q_lo'], 100 * params['q_hi']),
                       scale=params['scale'], nan_policy=nan_policy)
    if kind == 'mad':
        return partial(stats.median_abs_deviation, scale=params['scale'], nan_policy=nan_policy)
    if kind == 'skew':
        return partial(stats.skew, bias=params['bias'], nan_policy=nan_policy)
    if kind == 'kurtosis':
        return partial(stats.kurtosis, fisher=params['fisher'], bias=params['bias'],
                       nan_policy=nan_policy)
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
            raise ValueError(f"statistic {s!r}: percentiles must be in [0, 100], quantiles in [0, 1]")
        params = {'q': q}
        return _NASStat(s, 'quantile', nan, params, _nas_reference_func('quantile', nan, params))
    raise ValueError(
        f"unknown statistic {s!r}. Valid names are sum, count, mean, std, var, min, max, "
        "median, iqr, mad, skew, kurtosis, p<percentile> (e.g. 'p90'), q<quantile> "
        "(e.g. 'q0.25'), each optionally prefixed by 'nan' (e.g. 'nanmean').")


def _nas_callable_table():
    """Known numpy / scipy callables mapped to (kind, nan) of their fast kernel."""
    return {
        np.sum: ('sum', False), np.nansum: ('sum', True),
        np.mean: ('mean', False), np.nanmean: ('mean', True),
        np.std: ('std', False), np.nanstd: ('std', True),
        np.var: ('var', False), np.nanvar: ('var', True),
        np.min: ('min', False), np.amin: ('min', False), np.nanmin: ('min', True),
        np.max: ('max', False), np.amax: ('max', False), np.nanmax: ('max', True),
        np.median: ('median', False), np.nanmedian: ('median', True),
        np.percentile: ('percentile', False), np.nanpercentile: ('percentile', True),
        np.quantile: ('quantile', False), np.nanquantile: ('quantile', True),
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
                    "or a string like 'p90' / 'q0.9'.")
            if kwargs.pop('method', 'linear') != 'linear':
                raise _NASUnsupported
            q = np.asarray(q, dtype=float)
            if q.ndim != 0:
                raise ValueError("only a scalar `q` is supported, pass one statistic per percentile")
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
    get = _LazyArrays({
        'S': lambda c: Nkf @ X,
        'S2': lambda c: Nkf @ (X * X),
        'valid': lambda c: ~np.isnan(X),
        'X0': lambda c: np.where(c['valid'], X, 0.0) if nan_present else X,
        'nS': lambda c: Nkf @ c['X0'] if nan_present else c['S'],
        'nS2': lambda c: Nkf @ (c['X0'] * c['X0']) if nan_present else c['S2'],
        'ncnt': lambda c: (Nkf @ c['valid'].astype(float) if nan_present
                           else np.broadcast_to(counts[:, np.newaxis], X.shape)),
    }).__getitem__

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
    get = _LazyArrays({
        'isnan': lambda c: np.isnan(G),
        'nan_any': lambda c: c['isnan'].any(axis=1),
        'nvalid': lambda c: l - c['isnan'].sum(axis=1),
        'sorted': lambda c: np.sort(G, axis=1),  # NaNs last
        'mean': lambda c: np.mean(G, axis=1),
        'nanmean': lambda c: (np.where(c['isnan'], 0.0, G).sum(axis=1) / c['nvalid']
                              if nan_present else c['mean']),
    }).__getitem__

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
                res = (_block_quantile(Gs, n, spec.params['q_hi'])
                       - _block_quantile(Gs, n, spec.params['q_lo']))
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
            res = np.where(zero, np.nan, m / m2 ** power)
            if not spec.params['bias']:
                nf = n.astype(float)
                if k == 'skew':
                    corr = np.sqrt((nf - 1.0) * nf) / (nf - 2.0) * m / m2 ** 1.5
                    res = np.where(~zero & (n > 2), corr, res)
                else:
                    corr = 1.0 / (nf - 2) / (nf - 3) * ((nf ** 2 - 1.0) * m / m2 ** 2.0
                                                        - 3 * (nf - 1) ** 2.0) + 3.0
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
    budget_elems = max(1, int(max_memory_mb * 2 ** 20 / (8 * n_arrays)))

    all_nan = np.zeros(nb_obs, dtype=bool)
    indptr, indices = Nk.indptr, Nk.indices
    sizes = np.diff(indptr)
    for l in np.unique(sizes):
        rows = np.flatnonzero(sizes == l)
        step = max(1, budget_elems // (int(l) * max(nb_var, 1)))
        for c0 in range(0, len(rows), step):
            rws = rows[c0:c0 + step]
            idx = indices[indptr[rws][:, np.newaxis] + np.arange(l)]
            G = X[idx]  # (len(rws), l, nb_var)
            res, an = _nas_gather_block(G, specs, nan_present)
            for o, r in zip(out, res):
                o[rws] = r
            all_nan[rws] = an
            del G, res
    return all_nan


def make_features_NAS(X, A, order=1, var_names=None, stat_funcs='default',
                      stat_names='default', var_sep=' ', fast=True, max_memory_mb=512):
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
                "arguments), using the slower per-node loop.", UserWarning, stacklevel=2)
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
                Nkf, X, counts, [specs[j] for j in linear], nan_present,
                out=[nas[:, j * nb_var:(j + 1) * nb_var] for j in linear])
            del Nkf
        if gather:
            all_nan |= _nas_gather_stats(
                X, Nk, [specs[j] for j in gather], nan_present, max_memory_mb,
                out=[nas[:, j * nb_var:(j + 1) * nb_var] for j in gather])
    if fast and all_nan.any():
        warnings.warn(
            f"make_features_NAS: {int(all_nan.sum())} node(s) have a neighborhood with only NaN "
            "values for some variable(s); their NaN-ignoring statistics are NaN.",
            RuntimeWarning, stacklevel=2)

    if slow:
        # per-node loop: gather each node's neighborhood from Nk's rows
        for i in range(nb_obs):
            neigh = Nk.indices[Nk.indptr[i]:Nk.indptr[i + 1]]
            Xn = X[neigh, :]
            for j in slow:
                nas[i, j * nb_var:(j + 1) * nb_var] = specs[j].func(Xn, axis=0)

    if var_names is None:
        var_names = [str(i) for i in range(nb_var)]
    columns = []
    for stat_name in stat_names:
        stat_str = var_sep + stat_name
        columns += [var + stat_str for var in var_names]
    return pd.DataFrame(data=nas, columns=columns)


def make_features_STAGATE(
    X: np.array, 
    pairs: np.array, 
    var_names: Union[Iterable[str], None] = None,
    ) -> pd.DataFrame:
    """
    Compute feature vectors of each node in a network
    given the STAGATE method.

    Parameters
    ----------
    X : array_like
        Nodes' attributes on which features are computed.
    pairs : array_like
        Pairs of nodes' id that define the network's edges.
    var_names : list
        Names of variables of X.

    Returns
    -------
    feats : dataframe
        Features computed with the STAGATE method.
    """
    # code here
    pass


def make_features_SCANIT(
    X: np.array = None, 
    coords: np.array = None, 
    A: csr_matrix = None, 
    adata: 'ad.AnnData' = None,
    var_names: Union[Iterable[str], None] = None,
    spatial_graph_kwargs: Union[dict, None] = None,
    spatial_representation: Union[dict, None] = None,
    return_anndata: bool = False,
    ) -> pd.DataFrame:
    """
    Compute feature vectors of each node in a network
    given the SCAN-IT method.

    Parameters
    ----------
    X : array_like
        Nodes' attributes on which features are computed.
    coords : array_like
        Coordinates of cells.
    pairs : array_like
        Pairs of nodes' id that define the network's edges.
    var_names : list
        Names of variables of X.

    Returns
    -------
    feats : dataframe
        Features computed with the SCAN-IT method.
    """
    import scanit

    if adata is None:
        adata = ty.add_to_AnnData(
            coords,
            A, 
            adata=None,
            counts=X,
            obs_names=None,
            var_names=var_names,
            return_adata=True,
            )

    # make a sparse matrix in adata.obsp['scanit-graph']
    if spatial_graph_kwargs is None:
        spatial_graph_kwargs = {
            'method': 'alpha shape', 
            'alpha_n_layer': 2, 
            'knn_n_neighbors': 5,
        }
    scanit.tl.spatial_graph(adata, **spatial_graph_kwargs)
    # make a N x n_h feature matrix in adata.obsm['X_scanit']
    if spatial_representation is None:
        spatial_representation = {
            'n_h': 30,
            'n_epoch': 2000, 
            'lr': 0.001, 
            'device': 'cuda', 
            'n_consensus': 1, 
            'projection': 'mds', 
            'python_seed': 0, 
            'torch_seed': 0, 
            'numpy_seed': 0,
        }
    scanit.tl.spatial_representation(adata, **spatial_representation)
    
    if return_anndata:
        return adata
    else:
        colnames = [f'scanit_{i}' for i in range(adata.obsm['X_scanit'].shape[1])]
        scanit_features = pd.DataFrame(adata.obsm['X_scanit'], columns=colnames)
        return scanit_features


def make_niches_HMRF(
    X: np.array = None, 
    coords: np.array = None, 
    pairs: np.array = None, 
    var_names: Union[Iterable[str], None] = None,
    k: int = 10,
    betas: list[int] = None,
    ) -> pd.DataFrame:
    """
    Compute niche IDs vector of each node in a network
    given the  hidden Markov random field (HMRF) method
    from the Giotto R package.

    Parameters
    ----------
    X : array_like
        Nodes' attributes on which features are computed.
    coords : array_like
        Coordinates of cells.
    pairs : array_like
        Pairs of nodes' id that define the network's edges.
    var_names : list
        Names of variables of X.
    k : int, 10
        Number of niches to find.
    betas : list[int]
        beta value of the HMRF model, controlling the smoothness of
        clustering. If None default values are used based on feature
        numbers, otherwise, a vector of three values: initial beta, 
        beta increment, and number of betas

    Returns
    -------
    feats : dataframe
        Features computed with the HMRF method.
    """

    if betas is None:
        betas = 'NULL'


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
        assert len(attributes_col) == 1, "`attributes_col` has to be of length 1 to make dummy variables"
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
               str(x) for x in np.unique(nodes[attributes_col[0]]))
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
            max_memory_mb=max_memory_mb)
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
    data_index: Union[List[Tuple], None]=None,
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
        verbose=0)  # don't display iterations
    
    n_workers = _n_parallel_workers(parallel_groups, len(data_index), memory_limit)
    groups_data = _parallel_map(
        _call_with_kwarg,
        ((use_compute_sof_single_network, 'data_info', data_info) for data_info in data_index),
        n_workers, desc='data', verbose=verbose, total=len(data_index))
    nas = pd.concat(groups_data, axis=0, ignore_index=n_workers > 1)

    return nas


def make_niches_HMRF(
    X: np.array = None, 
    coords: np.array = None, 
    pairs: np.array = None, 
    var_names: Union[Iterable[str], None] = None,
    k: int = 10,
    betas: list[int] = None,
    ) -> pd.DataFrame:
    """
    Compute niche IDs vector of each node in a network
    given the  hidden Markov random field (HMRF) method
    from the Giotto R package.

    Parameters
    ----------
    X : array_like
        Nodes' attributes on which features are computed.
    coords : array_like
        Coordinates of cells.
    pairs : array_like
        Pairs of nodes' id that define the network's edges.
    var_names : list
        Names of variables of X.
    k : int, 10
        Number of niches to find.
    betas : list[int]
        beta value of the HMRF model, controlling the smoothness of
        clustering. If None default values are used based on feature
        numbers, otherwise, a vector of three values: initial beta, 
        beta increment, and number of betas

    Returns
    -------
    feats : dataframe
        Features computed with the HMRF method.
    """

    if betas is None:
        betas = 'NULL'


def surv_col_to_numpy(df_surv, event_col, duration_col):
    y_df = df_surv[[event_col, duration_col]].copy()
    y_df.loc[:, event_col] = y_df.loc[:, event_col].astype(bool)
    records = y_df.to_records(index=False)
    y = np.array(records, dtype = records.dtype.descr)
    return y


def screen_nas_parameters(
    status_pred: pd.DataFrame,
    var_aggreg: pd.DataFrame = None,
    var_aggreg_samples_info: pd.DataFrame = None,
    pred_type: str = 'binary',
    predict_key: str = 'sample',
    group_col: str = None,
    var_label: str = None,
    duration_col: str = None,
    event_col: str = None,
    covariates: Iterable = [],
    strata: str = None,
    drop_nan: bool = True,
    split_train_test: bool = True,
    cv_train: int = 5,
    cv_adapt: bool = True, 
    cv_max:int = 10, 
    min_cluster_pred: int = 2,
    max_cluster_pred: int = 200,
    min_score_plot: float = 0.85,
    sof_dir: Union[str, Path] = None,
    dir_save_interm: Union[str, Path] = None,
    iter_reducer_type: Iterable = None,
    iter_dim_clust: Iterable = None,
    iter_n_neighbors: Iterable = None,
    iter_metric: Iterable = None,
    iter_clusterer_type: Iterable = None,
    iter_normalize: Iterable = None,
    clust_size_params: dict = None,
    iter_k_cluster: Iterable = None,
    plot_heatmap: bool = False,
    plot_alphas: bool = False,
    plot_best_model_coefs: bool = False,
    train_model: bool = True,
    recompute: bool = False,
    show_progress: bool = False,
    n_jobs_gridsearch: int = -1,
    verbose: int = 1,
    ):
    """
    Perform grid-search for hyperparameters of the NAS pipeline.

    Parameters
    ----------
    status_pred : pd.DataFrame
        Table containing clinical or biological data for samples or patients.
    var_aggreg : pd.DataFrame = None
        Aggregated statistics of omics data for each cell's neighborhood.
    var_aggreg_samples_info : pd.DataFrame = None
        Sample and patient data for each cell.
    pred_type : str = 'binary'
        Type of prediction task to perform.
    predict_key : str = 'sample'
        Whether predicitons are made per patient or per sample.
    group_col : str = None
        Column of binary value to predict (response, etc...)
    var_label : str = None
        Column of sample or patient IDs.
    duration_col : str = None
        Column of survival duration.
    event_col : str = None
        Column indicating event, like death.
    split_train_test: bool = True
        Set to False to model data, not to predict from it.
    min_score_plot: float = 0.85
        Minimum value of ROC AUC to plot heatmaps.
    """

    assert pred_type in ('binary', 'survival'), "`pred_type` must be 'binary' or 'survival'"
    assert predict_key in ('sample', 'patient'), "`predict_key` must be 'sample' or 'patient'"
    if pred_type == 'survival':
        from sksurv.linear_model import CoxnetSurvivalAnalysis

    columns = ['dim_clust', 'n_neighbors', 'metric', 'clusterer_type', 
                'k_cluster', 'clust_size_param', 'n_clusters', 'normalize', 
                'l1_ratio', 'alpha']
    col_types = {
        'dim_clust': int,
        'n_neighbors': int,
        'metric': 'category',
        'k_cluster': int,
        'clusterer_type': 'category',
        'clust_size_param': float,
        'n_clusters': int,
        'normalize': 'category',
        'l1_ratio': float,
        'alpha': float,
        }
    l1_ratios = [.1, .5, .7, .9, .95, .99, 1]
    min_alpha = 0.001

    if pred_type == 'binary':
        columns.extend(['score_roc_auc', 'score_ap', 'score_mcc'])
        col_types['score_roc_auc'] = float
        col_types['score_ap'] = float
        col_types['score_mcc'] = float
        if dir_save_interm is None:
            dir_save_interm = sof_dir / f'search_LogReg_on_{predict_key}'
            dir_save_interm.mkdir(parents=True, exist_ok=True)
    elif pred_type == 'survival':
        columns.extend(['n_coeffs', 'score'])
        col_types['n_coeffs'] = int
        col_types['score'] = float
        if dir_save_interm is None:
            dir_save_interm = sof_dir / f'search_CoxPH_on_{predict_key}'
            dir_save_interm.mkdir(parents=True, exist_ok=True)

    aggregated_path = dir_save_interm / 'all_models.parquet'
    if aggregated_path.exists() and not recompute:
        if verbose > 0:
            print('Load NAS hyperparameters search results')
        all_models = pd.read_parquet(aggregated_path)
        return all_models
    elif not aggregated_path.exists() and not recompute:
        if verbose > 0:
            print('Aggregate NAS hyperparameters search results')
        all_models = [pd.read_parquet(file_path) for file_path in dir_save_interm.glob('*.parquet')]
        if len(all_models) > 0:
            # compatibility with older version:
            if 'k_cluster' not in all_models[0].columns:
                del col_types['k_cluster']
                if verbose > 1:
                    print('Loading older version of models, `k_cluster` was not recorded')
            all_models = pd.concat(all_models, axis=0).astype(col_types)
            all_models.index = np.arange(len(all_models))
            return all_models
    
    # if no intermediate file was found or if recompute:
    if verbose > 0:
        print('searching hyperparameters')
    all_models = []
    if var_aggreg is None:
        print('To search for the best NAS models, please provide `var_aggreg`.')
        return
    if var_aggreg_samples_info is None:
        print('To search for the best NAS models, please provide `var_aggreg_samples_info`.')
        return
        
    # screen NAS parameters
    if iter_reducer_type is None:
        iter_reducer_type = ['umap']
    if iter_dim_clust is None:
        iter_dim_clust = [2, 3, 4, 5]
    if iter_n_neighbors is None:
        iter_n_neighbors = [15, 45, 75, 100, 200]
    if iter_k_cluster is None:
        iter_k_cluster = iter_n_neighbors
    if iter_metric is None:
        iter_metric = ['manhattan', 'euclidean', 'cosine']
    if iter_clusterer_type is None:
        iter_clusterer_type = ['hdbscan', 'spectral', 'ecg', 'leiden', 'gmm']
    if clust_size_params is None:
        clust_size_params = {
            'spectral': {
                'clust_size_param_name': 'n_clusters',
                'iter_clust_size_param': range(3, 20),
            },
            'leiden': {
                'clust_size_param_name': 'resolution',
                'iter_clust_size_param': [0.1, 0.03, 0.01, 0.003, 0.001],
            },
            'hdbscan': {
                'clust_size_param_name': 'min_cluster_size',
                'iter_clust_size_param': [50, 200],
            },
            'ecg': {
                'clust_size_param_name': 'ecg_ensemble_size',
                'iter_clust_size_param': [5, 10, 15, 20],
            },
            'gmm': {
                'clust_size_param_name': 'n_clusters',
                'iter_clust_size_param': range(3, 20),
            },
        }
    if iter_normalize is None:
        iter_normalize = ['total', 'niche', 'obs', 'clr', 'niche&obs']

    if show_progress:
        iter_reducer_type = tqdm(iter_reducer_type, leave=False)
    for reducer_type in iter_reducer_type:
        if reducer_type == 'none':
            iter_dim_clust_used = [0]
        else:
            iter_dim_clust_used = iter_dim_clust
        if show_progress:
            iter_dim_clust_used = tqdm(iter_dim_clust_used, leave=False)
        for dim_clust in iter_dim_clust_used:
            if show_progress:
                iter_n_neighbors = tqdm(iter_n_neighbors, leave=False)
            for n_neighbors in iter_n_neighbors:
                if show_progress:
                    iter_metric = tqdm(iter_metric, leave=False)
                for metric in iter_metric:
                    # avoid clustering given more neighbors than what was used for dim reduction
                    iter_k_cluster_used = [x for x in iter_k_cluster if x <= n_neighbors]
                    if show_progress:
                        iter_k_cluster_used = tqdm(iter_k_cluster_used, leave=False)
                    for k_cluster in iter_k_cluster_used:
                        if show_progress:
                            iter_clusterer_type = tqdm(iter_clusterer_type, leave=False)
                        for clusterer_type in iter_clusterer_type:
                            clust_size_param_name = clust_size_params[clusterer_type]['clust_size_param_name']
                            iter_clust_size_param = clust_size_params[clusterer_type]['iter_clust_size_param']

                            if show_progress:
                                iter_clust_size_param = tqdm(iter_clust_size_param, leave=False)
                            for clust_size_param in iter_clust_size_param:
                                cluster_params = {
                                    'reducer_type': reducer_type,
                                    'n_neighbors': n_neighbors, 
                                    'metric': metric,
                                    'min_dist': 0.0,
                                    'clusterer_type': clusterer_type, 
                                    'dim_clust': dim_clust, 
                                    'k_cluster': k_cluster, 
                                    # 'flavor': 'CellCharter',
                                    clust_size_param_name: clust_size_param,
                                }
                                str_params = '_'.join([str(key) + '-' + str(val) for key, val in cluster_params.items()])
                                if verbose > 1:
                                    print(str_params)

                                cluster_labels, cluster_dir, nb_clust, _ = get_clusterer(var_aggreg, sof_dir, verbose=verbose, **cluster_params)
                                n_clusters = len(np.unique(cluster_labels))
                                
                                # Survival analysis (just heatmap for now)
                                niches = cluster_labels
                                if n_clusters >= min_cluster_pred:
                                    for normalize in iter_normalize:
                                        str_params = '_'.join([str(key) + '-' + str(val) for key, val in cluster_params.items()])
                                        str_params = str_params + f'_normalize-{normalize}'

                                        results_path = dir_save_interm / f'{str_params}.parquet'
                                        new_model = None
                                        l1_ratio = np.nan
                                        alpha = np.nan
                                        score_roc_auc = np.nan
                                        score_ap = np.nan
                                        score_mcc = np.nan
                                        n_coefs = np.nan
                                        score_cic = np.nan

                                        if results_path.exists() and not recompute:
                                            if verbose > 2:
                                                print(f'load {results_path.stem}')
                                            new_model = pd.read_parquet(results_path)
                                        else:
                                            if train_model and n_clusters < max_cluster_pred:
                                                if verbose > 2:
                                                    print(f'compute {results_path.stem}')
                                        
                                                var_aggreg_niches = var_aggreg_samples_info.copy()
                                                var_aggreg_niches['niche'] = np.array(niches)

                                                counts = make_niches_composition(var_aggreg_niches[predict_key], niches, var_label=var_label, normalize=normalize)
                                                counts.index = counts.index.astype(status_pred.index.dtype)
                                                exo_vars = counts.columns.astype(str).tolist()

                                                df_surv = pd.concat([status_pred, counts], axis=1, join='inner').fillna(0)
                                                df_surv.columns = df_surv.columns.astype(str)
                                                df_surv.index.name = var_label
                                                if drop_nan:
                                                    n_obs_orig = len(df_surv)
                                                    df_surv.dropna(axis=0, inplace=True)
                                                    n_obs = len(df_surv)

                                                if pred_type == 'binary':
                                                    models = logistic_regression(
                                                        df_surv[exo_vars + [group_col]],
                                                        y_name=group_col,
                                                        col_drop=[var_label],
                                                        cv_train=cv_train, 
                                                        cv_adapt=cv_adapt, 
                                                        cv_max=cv_max,
                                                        plot_coefs=False,
                                                        split_train_test=split_train_test,
                                                        )
                                                    
                                                    score_roc_auc = np.nanmax([models[model_type]['score']['ROC AUC'] for model_type in models.keys()])
                                                    score_ap = np.nanmax([models[model_type]['score']['AP'] for model_type in models.keys()])
                                                    score_mcc = np.nanmax([models[model_type]['score']['MCC'] for model_type in models.keys()])
                                                    if verbose > 2:
                                                        print(f'score ROC AUCc: {score_roc_auc:.3f}')
                                                        print(f'score AP: {score_ap:.3f}')
                                                        print(f'score MCC: {score_mcc:.3f}')
                                                    
                                                    best_id = np.argmax([models[model_type]['score']['ROC AUC'] for model_type in models.keys()])
                                                    l1_ratio = [models[model_type]['model'].l1_ratio_[0] for model_type in models.keys()][best_id]
                                                    alpha = [models[model_type]['model'].C_[0] for model_type in models.keys()][best_id]
                                                    
                                                    if score_roc_auc >= min_score_plot:
                                                        if plot_heatmap:
                                                            # make folder to save figures
                                                            path_parts = cluster_dir.parts[-2:]
                                                            dir_save_figures = dir_save_interm
                                                            for part in path_parts:
                                                                dir_save_figures = dir_save_figures / part
                                                            dir_save_figures.mkdir(parents=True, exist_ok=True)

                                                            try:
                                                                g, d = plot_heatmap(
                                                                    df_surv[exo_vars + [group_col]].reset_index(), 
                                                                    obs_labels=var_label, 
                                                                    group_var=group_col, 
                                                                    groups=[0, 1],
                                                                    group_names=group_cat_mapper,
                                                                    figsize=(10, 10),
                                                                    z_score=False,
                                                                    cmap=sns.color_palette("Reds", as_cmap=True),
                                                                    return_data=True,
                                                                    )
                                                                figname = f"biclustering_{str_params}_roc_auc-{score_roc_auc:.3f}.jpg"
                                                                plt.savefig(dir_save_figures / figname, dpi=150)
                                                                plt.show()

                                                                g, d = plot_heatmap(
                                                                    df_surv[exo_vars + [group_col]].reset_index(), 
                                                                    obs_labels=var_label, 
                                                                    group_var=group_col, 
                                                                    groups=[0, 1],
                                                                    group_names=group_cat_mapper,
                                                                    figsize=(10, 10),
                                                                    z_score=1,
                                                                    cmap=sns.color_palette("Reds", as_cmap=True),
                                                                    return_data=True,
                                                                    )
                                                                figname = f"biclustering_{str_params}_roc_auc-{score_roc_auc:.3f}_col_zscored.jpg"
                                                                plt.savefig(dir_save_figures / figname, dpi=150)
                                                                plt.show()
                                                            except:
                                                                pass

                                                elif pred_type == 'survival':
                                                    # non_pred_cols = [patient_col, sample_col, event_col, duration_col]
                                                    # pred_cols = [x for x in df_surv if x not in non_pred_cols]

                                                    # Xt = OneHotEncoder().fit_transform(X)
                                                    Xt = df_surv[exo_vars]
                                                    Xt.columns = Xt.columns.astype(str)
                                                    y = surv_col_to_numpy(df_surv, event_col, duration_col)

                                                    # Search best CoxPH model
                                                    models = []
                                                    scores = []
                                                    all_cv_results = []
                                                    for l1_ratio in l1_ratios:
                                                        if verbose > 1:
                                                            print(f'l1_ratio: {l1_ratio}', end='; ')
                                                        
                                                        try:
                                                            coxnet_pipe = make_pipeline(StandardScaler(), CoxnetSurvivalAnalysis(l1_ratio=l1_ratio, alpha_min_ratio=min_alpha, max_iter=100))
                                                            coxnet_pipe.fit(Xt, y)

                                                            # retrieve best alpha
                                                            estimated_alphas = coxnet_pipe.named_steps["coxnetsurvivalanalysis"].alphas_
                                                            # estimated_alphas = [0.1, 0.01]

                                                            cv = KFold(n_splits=5, shuffle=True, random_state=0)
                                                            gcv = GridSearchCV(
                                                                make_pipeline(StandardScaler(), CoxnetSurvivalAnalysis(l1_ratio=l1_ratio)),
                                                                param_grid={"coxnetsurvivalanalysis__alphas": [[v] for v in estimated_alphas]},
                                                                cv=cv,
                                                                error_score=0.5,
                                                                n_jobs=n_jobs_gridsearch,
                                                            ).fit(Xt, y)

                                                            cv_results = pd.DataFrame(gcv.cv_results_)

                                                            # retrieve best model
                                                            best_model = gcv.best_estimator_.named_steps["coxnetsurvivalanalysis"]

                                                            models.append(best_model)
                                                            scores.append(best_model.score(Xt, y))
                                                            all_cv_results.append(cv_results)
                                                        except Exception as e:
                                                            print(e)
                                                    
                                                    if len(scores) > 0:
                                                        best_score_id = np.argmax(scores)
                                                        best_model = models[best_score_id]
                                                        best_cv = all_cv_results[best_score_id]
                                                        score_cic = scores[best_score_id] # concordance index right-censored
                                                        l1_ratio = best_model.l1_ratio
                                                        alpha = best_model.alphas[0]
                                                        best_coefs = pd.DataFrame(best_model.coef_, index=Xt.columns, columns=["coefficient"])
                                                        non_zero = np.sum(best_coefs.iloc[:, 0] != 0)
                                                        # print(f"Number of non-zero coefficients: {non_zero}")
                                                        non_zero_coefs = best_coefs.query("coefficient != 0")
                                                        coef_order = non_zero_coefs.abs().sort_values("coefficient").index
                                                        n_coefs = len(non_zero_coefs)

                                                        if plot_alphas:
                                                            alphas = cv_results.param_coxnetsurvivalanalysis__alphas.map(lambda x: x[0])
                                                            mean = cv_results.mean_test_score
                                                            std = cv_results.std_test_score

                                                            fig, ax = plt.subplots(figsize=(9, 6))
                                                            ax.plot(alphas, mean)
                                                            ax.fill_between(alphas, mean - std, mean + std, alpha=0.15)
                                                            ax.set_xscale("log")
                                                            ax.set_ylabel("concordance index")
                                                            ax.set_xlabel("alpha")
                                                            ax.axvline(gcv.best_params_["coxnetsurvivalanalysis__alphas"][0], c="C1")
                                                            ax.axhline(0.5, color="grey", linestyle="--")
                                                            ax.grid(True)

                                                        if plot_best_model_coefs:
                                                            _, ax = plt.subplots(figsize=(6, 8))
                                                            non_zero_coefs.loc[coef_order].plot.barh(ax=ax, legend=False)
                                                            ax.set_xlabel("coefficient")
                                                            ax.set_title(f'l1_ratio: {l1_ratio}  alpha: {alpha:.3g}  score: {score_cic:.3g}')
                                                            ax.grid(True)
                                            
                                            new_model = [dim_clust, n_neighbors, metric, clusterer_type, k_cluster, 
                                                         clust_size_param, n_clusters, normalize, l1_ratio, alpha]
                                            if pred_type == 'binary':
                                                new_model.extend([score_roc_auc, score_ap, score_mcc])
                                            elif pred_type == 'survival':
                                                new_model.extend([n_coefs, score_cic])
                                            new_model = pd.DataFrame(data=np.array(new_model).reshape((1, -1)), columns=columns)
                                            new_model = new_model.astype(col_types)
                                            new_model.to_parquet(results_path)
                                        
                                        all_models.append(new_model.values.ravel())

    all_models = pd.DataFrame(all_models, columns=columns)
    all_models = all_models.astype(col_types)
    all_models.to_parquet(aggregated_path)
    return all_models


def plot_screened_parameters(obj, cell_pos_cols, cell_type_col, orders, dim_clusts, processed_dir,
                             min_cluster_sizes, filter_samples=None, all_edges=None, sampling=False, var_type=None, 
                             n_neighbors=70, downsample=False, aggreg_dir=None, load_dir=None, save_dir=None, opt_str=''):
    """
    
    Example
    -------
    >>> processed_dir = Path('../data/processed/CODEX_CTCL')
    """

    # from skimage import color
    import colorcet as cc
  
    if var_type is None:
        var_type = 'markers'
    if aggreg_dir is None:
        aggreg_dir = processed_dir / "nas"
    if load_dir is None:
        load_dir = aggreg_dir / f"screening_dim_reduc_clustering_nas_on-{var_type}{opt_str}_n_neighbors-{n_neighbors}_downsample-{downsample}"
    if save_dir is None:
        save_dir = load_dir

    sample_ids = obj['Patients'].sort_values().unique()

    # For the visualization
    plots_marker = '.'
    size_points = 10
    if sampling is False:
        sampling = 1

    for order in orders:
        title = f"umap_on-{var_type}{opt_str}_order-{order}_n_neighbors-{n_neighbors}_dim_clust-2"
        file_path = str(save_dir / title) + '.csv'
        embed_viz = np.loadtxt(file_path, delimiter=',')

        n_cell_types = obj[cell_type_col].unique().size
        palette = sns.color_palette(cc.glasbey, n_colors=n_cell_types).as_hex()
        palette = [mpl.colors.rgb2hex(x) for x in mpl.cm.get_cmap('tab20').colors]

        for dim_clust in dim_clusts:
            print("dim_clust: {}".format(dim_clust))
            for min_cluster_size in min_cluster_sizes:
                print("    min_cluster_size: {}".format(min_cluster_size))

                # title = f"hdbscan_on-{var_type}_reducer-umap_nas{opt_str}_order-{order}_n_neighbors-{n_neighbors}_dim_clust-{dim_clust}_min_cluster_size-{min_cluster_size}_sampling-{sampling}"
                title = f"hdbscan_reducer-umap_nas_on-{var_type}{opt_str}_order-{order}_n_neighbors-{n_neighbors}_dim_clust-{dim_clust}_min_cluster_size-{min_cluster_size}_sampling-{sampling}"
                labels_hdbs = np.loadtxt(str(load_dir / title) + '.csv', delimiter=',')

                # Histogram of classes
                fig = plt.figure()
                class_id, class_count = np.unique(labels_hdbs, return_counts=True)
                plt.bar(class_id, class_count, width=0.8);
                plt.title('Clusters histogram');
                title = f"Clusters histogram - on {var_type} - order {order} - dim_clust {dim_clust} - min_cluster_size {min_cluster_size}"
                plt.savefig(str(save_dir / title) + '.png', bbox_inches='tight', facecolor='white')
                plt.show(block=False)
                plt.close()   
                
                # make a cohort-wide cmap
                hdbs_cmap = cc.palette["glasbey_category10"]
                # make color mapper
                # series to sort by decreasing order
                uniq = pd.Series(labels_hdbs).value_counts().index.astype(int)
                n_colors = len(hdbs_cmap)
                labels_color_mapper = {x: hdbs_cmap[i % n_colors] for i, x in enumerate(uniq)}
                # make list of colors
                labels_colors = [labels_color_mapper[x] for x in labels_hdbs]
                labels_colors = pd.Series(labels_colors)

                for sample in sample_ids:
                    print("        sample: {}".format(sample))
                    select_sample = obj['Patients'] == sample
                    filenames = obj.loc[select_sample, 'FileName'].unique()

                    for filename in filenames:
                        if filter_samples is None or filename in filter_samples:
                            print("            filename: {}".format(filename))
                            select_file = obj['FileName'] == filename
                            select = np.logical_and(select_sample, select_file)

                            # load nodes and build the CSR adjacency matrix
                            if isinstance(all_edges, str):
                                file_path = processed_dir / all_edges / f'edges_sample-{filename}.csv'
                                pairs = pd.read_csv(file_path, dtype=int).values
                                A = ty.vectors_to_csr(pairs, n_nodes=int(select.sum()))
                            else:
                                coords = obj.loc[select, cell_pos_cols].values
                                A = ty.build_delaunay(coords)
                                A = ty.link_solitaries(coords, A, method='knn', min_neighbors=2)
                            # we drop z for the 2D representation
                            coords = obj.loc[select, ['x', 'y']].values

                            # Big summary plot
                            fig, ax = plt.subplots(1, 4, figsize=(int(7*4)+1, 7), tight_layout=False)
                            i = 0
                            ty.plot_network(coords, A, labels=obj.loc[select, 'ClusterName'], cmap_nodes=palette, marker=plots_marker, size_nodes=size_points, ax=ax[0])
                            ax[i].set_title('Spatial map of phenotypes', fontsize=14);

                            i += 1
                            ax[i].scatter(coords[:, 0], coords[:, 1], c=labels_colors[select], marker=plots_marker, s=size_points)
                            ax[i].set_title('Spatial map of detected areas', fontsize=14);
                            ax[i].set_aspect('equal')

                            i += 1
                            ax[i].scatter(embed_viz[select, 0], embed_viz[select, 1], c=labels_colors[select], s=5);
                            ax[i].set_title("HDBSCAN clustering on NAS", fontsize=14);
                            ax[i].set_aspect('equal')

                            i += 1
                            ax[i].scatter(embed_viz[:, 0], embed_viz[:, 1], c=labels_colors);
                            ax[i].set_title("HDBSCAN clustering on NAS of all samples", fontsize=14);
                            ax[i].set_aspect('equal')
                            
                            # make plot limits equal
                            ax[i-1].set_xlim(ax[i].get_xlim())
                            ax[i-1].set_ylim(ax[i].get_ylim())

                            suptitle = f"Spatial omics data and detected areas - mean and std - order {order} - dim_clust {dim_clust} - min_cluster_size {min_cluster_size} - sample {sample} - file {filename}";
                            fig.suptitle(suptitle, fontsize=18)

                            fig.savefig(save_dir / suptitle, bbox_inches='tight', facecolor='white', dpi=200)
                            plt.show(block=False)
                            plt.close()


def make_cluster_cmap(labels, grey_pos='end', saturated_first=True, as_mpl_cmap=False):
    """
    Creates an appropriate colormap for a vector of cluster labels.
    
    Parameters
    ----------
    labels : array_like
        The labels of multiple clustered points
    grey_pos: str
        Where to put the grey color for the noise
    
    Returns
    -------
    cmap : matplotlib colormap object
        A correct colormap
    
    Examples
    --------
    >>> my_cmap = make_cluster_cmap(labels=np.array([-1,3,5,2,4,1,3,-1,4,2,5]))
    """    

    cmap = ['#1F77B4', '#FF7F0E',  '#2CA02C', '#D62728', '#9467BD',
            '#8C564B', '#17BECF', '#E377C2', '#BCBD22', '#7F7F7F']
    if grey_pos == 'start':
        cmap[0], cmap[-1] = cmap[-1], cmap[0]
    if len(labels) > 10:
        cmap_next = ['#AEC7E8', '#FFBB78', '#98DF8A', '#FF9896', '#C5B0D5',
                      '#C49C94', '#9EDAE5', '#F7B6D2', '#DBDB8D', '#C7C7C7']
        if grey_pos == 'start':
            cmap_next[0], cmap_next[-1] = cmap_next[-1], cmap_next[0]
        # select as few as lowly saturated colors as possible
        if len(labels) < 20:
            cmap_next = cmap_next[:len(labels)-10]
        if saturated_first:
            cmap = cmap + cmap_next
        else:
            # put the saturated colors at the end
            cmap = cmap_next + cmap
    if len(labels) > 20:
        cmap_end = ['#00FFFF', '#00FF00', '#FF00FF', '#FF007F']
        cmap = cmap + cmap_end
    if as_mpl_cmap:
        # TODO: check if hex convert to tuple of size 3
        from matplotlib.colors import ListedColormap
        cmap = ListedColormap(cmap)
    
    return cmap


def aggregate_cell_types(
    var_aggreg_samples_info: pd.DataFrame,
    cohort_data: pd.DataFrame,
    pheno_col: str,
    patient_col: str,
    sample_col: str,
    nodes_dir: Path = None,
    file_name: str = 'cell_types.npy',
    save_data: bool = True,
    force_recompute: bool = False,
    ):
    """
    Aggregate cell types in the same order of patients and samples
    IDs as for the Neighbors Aggregation Statistics method.

    Parameters
    ----------
    var_aggreg : pd.DataFrame
        Aggregated statistics of omics data for each cell's neighborhood.
    cohort_data : pd.DataFrame
        Data from the cohort per cell, including patients and samples IDs, 
        and cell types.
    pheno_col : str
        Column name of cell types.
    patient_col : str
        Column name of patients IDs
    sample_col : str
        Column name of samples IDs
    nodes_dir : Path or None
        Path to nodes data directory.
    file_name : str
        Name for the aggregated cell types file.
    save_data : bool
        If True, save aggregated data to disk.
    force_recompute : bool
        If True, recompute aggregated cell types even if 
        present on disk.

    Returns
    -------
    cell_types : np.array
        Numpy array of cell types.        
    """

    if nodes_dir is not None:
        path_cell_types = nodes_dir / file_name
        if path_cell_types.exists() and not force_recompute:
            print("Loading cell types in correct order")
            cell_types = np.load(path_cell_types, allow_pickle=True)
            return cell_types

    print("Aggregating cell types in correct order")
    # pairs of patient id and sample id
    uniq_pairs = var_aggreg_samples_info.drop_duplicates()

    all_cell_types = []
    for idx, patient_id, sample_id in tqdm(uniq_pairs.itertuples()):
        cell_types = cohort_data.loc[
                        (cohort_data[patient_col] == patient_id) &
                        (cohort_data[sample_col] == int(sample_id)),
                        pheno_col,
                        ]
        all_cell_types.append(cell_types.values)
    cell_types = np.hstack([*all_cell_types])
    print(f'Concatenated {cell_types.size} cells')
    
    if save_data:
        if nodes_dir is not None:
            path_cell_types = nodes_dir / file_name
            np.save(path_cell_types, cell_types)
        else:
            print("Provide `nodes_dir` to save aggregated cell types data.")
    
    return cell_types


def make_niches_composition(var, niches, var_label='variable', normalize='total'):
    """
    Make a counts matrix of cell types composition of niches.
    """
    df = pd.DataFrame({var_label: var,
                       'niches': niches})
    df['counts'] = np.arange(df.shape[0])
    counts = df.groupby([var_label, 'niches']).count()
    counts = counts.reset_index().pivot(
        index=var_label, 
        columns='niches', 
        values='counts').fillna(0)
    if normalize == 'total':
        counts = counts / df.shape[0]
    elif normalize == 'obs':
        # pandas has some unconvenient bradcasting behaviour otherwise
        counts = counts.div(counts.sum(axis=1), axis=0)
    elif normalize == 'niche':
        counts = counts / counts.sum(axis=0)
    elif normalize == 'clr':
        X = counts.values
        # avoid null values
        X[X == 0] = X.max() / 100000
        # CLR tranformation
        X_clr = cs.clr(cs.closure(X))
        counts.loc[:, :] = X_clr
    elif normalize == 'niche&obs':
        counts = counts.div(counts.sum(axis=1), axis=0)
        counts = counts / counts.sum(axis=0)
    
    return counts


def plot_niches_composition(counts=None, var=None, niches=None, var_label='variable', normalize='total', figsize=None):
    """
    Make a matrix plot of cell types composition of niches.
    """
    if counts is None:
        counts = make_niches_composition(var, niches, var_label='variable', normalize=normalize)
    
    plt.figure(figsize=figsize)
    fig = sns.heatmap(counts, linewidths=.5, cmap=sns.color_palette("Blues", as_cmap=True),
                      xticklabels=True, yticklabels=True)
    return fig


def plot_niches_histogram(niches, ax=None, figsize=None):
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    niche_id, niche_count = np.unique(niches, return_counts=True)
    ax.bar(niche_id, niche_count, width=0.8)
    ax.set_xticks(niche_id)
    return ax

def plot_pca(
    data: pd.DataFrame,
    pca: PCA_type = None,
    x_reduced: np.ndarray = None,
    n_components: int = 2,
    use_cols: Iterable = None,
    drop_cols: Iterable = None,
    show_var_names: bool = True,
    figsize: Tuple = (5, 5),
    scale_coords: int = True,
    group_var: str = None,
    groups: Iterable = None,
    group_colors: Union[str, Iterable] = None,
    groups_color_mapper: dict = None,
    groups_label_mapper: dict = None,
    legend: bool = True,
    legend_opt: dict = 'auto',
    show_grid: bool = True,
    ):
    """
    Perform Principal Components Analysis and plot observations in
    reduced dimensions and variables' contributions.

    Parameters
    ----------
    data : pd.DataFrame
        Data holding original variables.
    pca : PCA_type = None
        Pre-computed PCA model
    x_reduced : np.ndarray = None
        Pre-computed reduced coordinates.
    n_components : int = 2
        Number of PCA's components.
    use_cols : Iterable = None
        Variables to use for PCA.
    show_var_names : bool = True
        If True, display variables' names.
    figsize : Tuple = (7, 7)
        Figure size.
    scale_coords : int = True
        If True, coordinates are scaled with respect to the plot.
    group_var : str = None
        If provided, name of the column in `data` for groups
    groups : Iterable = None
        Observations' classes.
    group_colors : str = None
        If no group label is provided, a single color or an array of 
        colors, one for each observation.
    groups_color_mapper : dict = None
        Dictionnary mapping each class to a color.
    groups_label_mapper : dict = None
        Dictionnary mapping each class to a label.
    legend : bool = True
        If True, display a legend.
    legend_opt : dict, or str
        Position of the legend.
        If 'auto', sets the legend on the right of the axis.
    show_grid : bool = True
        If True, display a grid.
    """

    if group_var is not None:
        groups = data[group_var]
        # once we got groups, delete this columns from data for PCA
        if drop_cols is None:
            drop_cols = [group_var]
        else:
            drop_cols = drop_cols + [group_var]
    if groups_label_mapper is not None:
        groups = groups.map(groups_label_mapper)
    if use_cols is None:
        use_cols = data.columns
    if drop_cols is not None:
        use_cols = [col for col in use_cols if col not in drop_cols]
    if pca is None:
        sc = StandardScaler()
        X = data[use_cols]
        X = sc.fit_transform(X)
        pca = PCA(n_components=n_components)
    if x_reduced is None:
        x_reduced = pca.fit_transform(X)

    score = x_reduced[:, 0:2]
    coeff = np.transpose(pca.components_[0:2, :])

    # Get variance explained
    explained_var = pca.explained_variance_ratio_ * 100  # Convert to percentage

    xs = score[:, 0]
    ys = score[:, 1]
    n_var = coeff.shape[0]
    if scale_coords:
        scalex = 1.0/(xs.max() - xs.min())
        scaley = 1.0/(ys.max() - ys.min())
    else:
        scalex = 1.0
        scaley = 1.0

    if groups is not None:
        uniq_groups = np.unique(groups)
        nb_clust = len(uniq_groups)

        if groups_color_mapper is None:
            # choose colormap
            groups_cmap = mosna.make_cluster_cmap(uniq_groups)
            # make color mapper
            # series to sort by decreasing order
            n_colors = len(groups_cmap)
            groups_color_mapper = {x: groups_cmap[i % n_colors] for i, x in enumerate(uniq_groups)}
    else:
        if group_colors is None:
            group_colors = 'royalblue'
            
    fig, ax = plt.subplots(figsize=figsize)
    if groups is not None:
        for group_id in np.unique(groups):
            select = groups == group_id
            plt.scatter(score[select, 0]*scalex, score[select, 1]*scaley, 
                        c=groups_color_mapper[group_id], marker='.',
                        label=group_id);
        if legend:
            if legend_opt is None:
                plt.legend()
            else:
                if legend_opt == 'auto':
                    legend_opt = {'loc': 'center left', 'bbox_to_anchor': (1.05, 0.5)}
                plt.legend(**legend_opt)
    else:
        plt.scatter(score[:, 0]*scalex, embed_scoreviz[:, 1]*scaley, c=label_colors, marker='.');

    if show_var_names:
        for i in range(n_var):
            plt.arrow(0, 0, coeff[i,0], coeff[i,1], color='r', alpha=0.5)
            if use_cols is None:
                plt.text(coeff[i,0]* 1.15, coeff[i,1] * 1.15, "Var"+str(i+1), color = 'g', ha = 'center', va = 'center')
            else:
                    plt.text(coeff[i,0]* 1.15, coeff[i,1] * 1.15, use_cols[i], color = 'g', ha = 'center', va = 'center')
    # plt.xlim(-1,1)
    # plt.ylim(-1,1)
    plt.xlabel(f"PC1 ({explained_var[0]:.1f}%)")
    plt.ylabel(f"PC2 ({explained_var[1]:.1f}%)")
    if show_grid:
        plt.grid()
    return fig, ax, pca, x_reduced

###### Survival and response statistics ######

def clean_data(
        data, 
        method='mixed', 
        thresh=1, 
        cat_cols=None, 
        modify_infs=True, 
        axis=0, 
        verbose=1):
    """
    Delete or impute missing or non finite data.
    During imputation, they are replaced by continuous values, not by binary values.
    We correct them into int values

    Parameters
    ----------
    data : dataframe
        Dataframe with nan or inf elements.
    method : str
        Imputation method or 'drop' to discard lines. 'mixed' allows
        to drop lines that have more than a given threshold of non finite values,
        then use the knn imputation method to replace the remaining non finite values.
    thresh : int or float
        Absolute or relative number of finite variables for a line to be conserved.
        If 1, all variables (100%) have to be finite.
    cat_cols : None or list
        If not None, list of categorical columns were imputed float values 
        are transformed to integers
    modify_infs : bool
        If True, inf values are also replaced by imputation, or discarded.
    axis : int
        Axis over which elements are dropped.
    verbose : int
        If 0 the function stays quiet.
    
    Return
    ------
    data : dataframe
        Cleaned-up data.
    select : If method == 'drop', returns also a boolean vector
        to apply on potential other objects like survival data.
    """
    if data.values.dtype != 'float':
        data = data.astype(float)
    to_nan = ~np.isfinite(data.values)
    nb_nan = to_nan.sum()
    if nb_nan != 0:
        if verbose > 0: 
            perc_nan = 100 * nb_nan / to_nan.size
            print(f"There are {nb_nan} non finite values ({perc_nan:.1f}%)")
        # set also inf values to nan
        if modify_infs:
            data[to_nan] = np.nan
        # convert proportion threshold into absolute number of variables threshold
        if method in ['drop', 'mixed'] and (0 < thresh <= 1):
            thresh = thresh * data.shape[axis]
        if method in ['drop', 'mixed']:
            # we use a custom code instead of pandas.dropna to return the boolean selector
            count_nans = to_nan.sum(axis=axis)
            select = count_nans <= thresh
            if axis == 0:
                data = data.loc[:, select].copy()
            else:
                data = data.loc[select, :].copy()
        # impute non finite values (nan, +/-inf)
        if method in ['knn', 'mixed']:
            if verbose > 0:
                print('Imputing data')
            imputer = KNNImputer(n_neighbors=5, weights="distance")
            data.loc[:, :] = imputer.fit_transform(data.values)
            # set to intergers the imputed int-coded categorical variables
            # note: that's fine for 0/1 variables, avoid imputing on non binary categories
            if cat_cols is not None:
                data.loc[:, cat_cols] = data.loc[:, cat_cols].round().astype(int)
    if select is not None:
        return data, select
    else:
        return data


def make_clean_dummies(data, thresh=1, drop_first_binnary=True, verbose=1):
    """
    Delete missing or non finite categorical data and make dummy variables from them.
    Contrary to pandas' `get_dummy`, here nan values are not replaced by 0.

    Parameters
    ----------
    data : dataframe
        Dataframe of categorical data.
    thresh : int or float
        Absolute or relative number of finite variables for a line to be conserved.
        If 1, all variables (100%) have to be finite.
    drop_first_binnary : bool
        If True, the first dummy variable of a binary variable is dropped.
    verbose : int
        If 0 the function stays quiet.
    
    Return
    ------
    df_dum : dataframe
        Cleaned dummy variables.
    """

    # convert proportion threshold into absolute number of variables threshold
    if (0 < thresh <= 1):
        thresh = thresh * data.shape[1]
    # delete colums that have too many nan
    df_cat = data.dropna(axis=1, thresh=thresh)
    col_nan = df_cat.isna().sum()

    # one hot encoding of categories:
    # we make the nan dummy variable otherwise nan are converted and information is lost
    # then we manually change corresponding nan values and drop this column
    df_dum = pd.get_dummies(df_cat, drop_first=False, dummy_na=True)
    for col, nb_nan in col_nan.iteritems():
        col_nan = col + '_nan'
        if nb_nan > 0:
            columns = [x for x in df_dum.columns if x.startswith(col + '_')]
            df_dum.loc[df_dum[col_nan] == 1, columns] = np.nan
        df_dum.drop(columns=[col_nan], inplace=True)

    # Drop first class of binary variables for regression
    if drop_first_binnary:
        for col, nb_nan in col_nan.iteritems():
            columns = [x for x in df_dum.columns if x.startswith(col + '_')]
            if len(columns) == 2:
                if verbose > 0: 
                    print("dropping first class:", columns[0])
                df_dum.drop(columns=columns[0], inplace=True)
    return df_dum


def binarize_data(data, zero, one):
    """
    Tranform specific values of an array, dataframe or index into 0s and 1s.
    """
    binarized = deepcopy(data)
    binarized[data == zero] = 0
    binarized[data == one] = 1
    return binarized


def convert_quanti_to_categ(data, method='median'):
    """
    Transform continuous data into categorical data.
    """
    categ = {}
    if method == 'median':
        for col in data.columns:
            new_var = f'> med( {col} )'
            new_val = data[col] > np.median(data[col])
            categ[new_var] = new_val
    categ = pd.DataFrame(categ)
    return categ


def extract_X_y(data, y_name, y_values=None, col_names=None, col_exclude=None, binarize=True):
    """
    Extract data corresponding to specific values of a target variable.
    Useful to fit or train a statistical (learning) model. 

    Parameters
    ----------
    data : dataframe
        Data containing the X variables and target y variable
    y_name : str
        Name of the column or index of the target variable
    y_values : list or None
        List of accepted conditions to extract observations
    col_names : list or None
        List of variable to extract.
    col_exclude : list(str) or None
        Columns to ignore.
    binarize : bool
        If true and `y_values` has 2 elements, the vector `y` is
        binarized, with the 1st and 2nd elements of `y_values`
        tranformed into 0 and 1 respectivelly.
    
    Returns
    -------
    X : dataframe
        Data corresponding to specific target y values.
    y : array
        The y values related to X.
    """

    # if the y variable is in a pandas multiindex:
    if y_name not in data.columns and y_name in data.index.names:
        X = data.reset_index()
    else:
        X = deepcopy(data)
    if y_values is None:
        y_values = X[y_name].unique()
    if col_exclude is None:
        col_exclude = []
    col_exclude.append(y_name)
    if col_names is None:
        col_names = [x for x in data.columns if x not in col_exclude]

    # select desired groups
    select = np.any([X[y_name] == i for i in y_values], axis=0)
    y = X.loc[select, y_name]
    X = X.loc[select, col_names]
    if len(y_values) == 2 and binarize:
        y = binarize_data(y, zero=y_values[0], one=y_values[1])
    return X, y


def make_composed_variables(data, use_col=None, method='proportion', order=2):
    """
    Create derived or composed variables from simpler ones.  
    When producing ratios of variables, ratios of identical variables and
    reverse ratios are avoided, e.g. a/b, but no a/a nor b/a.
    When producing ratios of ratios of variables (order=2), equivalent and
    inverse ratios are avoided, e.g. (a/b)/(c/d), but no (a/b)/(a/d), and
    no (a/c)/(b/d).

    Example
    -------
    >>> df = pd.DataFrame({
            'a': [24, 24, 24],
            'b': [12, 8, 8],
            'c': [6, 4, 3],
            'd': [3, 4, 1],
        })
    >>> mosna.make_composed_variables(df)
       a / b  a / c  a / d     b / c  b / d  c / d  (a / b) / (c / d)
    0    2.0    4.0    8.0  2.000000    4.0    2.0                1.0
    1    3.0    6.0    6.0  2.000000    2.0    1.0                3.0
    2    3.0    8.0   24.0  2.666667    8.0    3.0                1.0                   
    """
    
    if use_col is None:
        use_col = data.columns
    if method == 'proportion':
        # ratio of variables
        new_vars = {}
        for i, var_1 in enumerate(use_col):
            for var_2 in use_col[i+1:]:
                new_var_name = f"{var_1} / ( {var_1} + {var_2} )"
                new_vars[new_var_name] = data[var_1] / (data[var_1] + data[var_2])
        new_data = pd.DataFrame(data=new_vars)
    elif method == 'ratio':
        # ratio of variables
        new_vars = {}
        for i, var_1 in enumerate(use_col):
            for var_2 in use_col[i+1:]:
                new_var_name = f"{var_1} / {var_2}"
                new_vars[new_var_name] = data[var_1] / data[var_2]
        new_data = pd.DataFrame(data=new_vars)
    
        if order == 2:
            # ratios of ratios of variables
            new_vars = {}
            for i, var_1 in enumerate(use_col):
                for j, var_2 in enumerate(use_col[i+1:]):
                    for k, var_3 in enumerate(use_col[i+j+2:]):
                        for var_4 in use_col[i+j+k+3:]:
                            pair_1 = [var_1, var_2]
                            pair_2 = [var_3, var_4]
                            new_var_name = f"({var_1} / {var_2}) / ({var_3} / {var_4})"
                            new_vars[new_var_name] = (data[var_1] / data[var_2]) / (data[var_3] / data[var_4])
            next_data = pd.DataFrame(data=new_vars)
            new_data = pd.concat([new_data, next_data], axis=1)


    return new_data


def find_DE_markers(
        data, 
        group_ref, 
        group_tgt, 
        group_var, 
        markers=None, 
        exclude_vars=None, 
        is_independent=True,
        patient_col=None,
        composed_vars=False, 
        composed_order=2, 
        test='Mann-Whitney', 
        fdr_method='indep', 
        alpha=0.05,
        ):
    

    if composed_vars:
        data = pd.concat([data, make_composed_variables(data, order=composed_order)], axis=1)
    if markers is None:
        markers = data.columns
    if isinstance(group_var, str):
        if group_var in data.columns:
            if exclude_vars is None:
                exclude_vars = [group_var]
            else:
                exclude_vars = exclude_vars + [group_var]
            group_var = data[group_var].values
        elif group_var in data.index.names:
            group_var = data.index.to_frame()[group_var]
        else:
            raise ValueError('The name of the group variable is not in columns nor in the index.')

    select_tgt = group_var == group_tgt
    if group_ref == 'other':
        select_ref = group_var != group_tgt
    elif not isinstance(group_ref, list):
        select_ref = group_var == group_ref
    else:
        select_ref = group_var == group_ref[0]
        for ref_id in group_ref[1:]:
            select_ref = np.logical_or(select_ref, group_var == ref_id)
    if isinstance(select_tgt, pd.Series):
        select_tgt = select_tgt.values
        select_ref = select_ref.values

    pvals = []
    # filter variable_names if exclude_vars was given
    if exclude_vars is not None:
        markers = [x for x in markers if x not in exclude_vars]
    used_markers = []
    if is_independent:
        for marker in markers:
            dist_tgt = data.loc[select_tgt, marker].dropna()
            dist_ref = data.loc[select_ref, marker].dropna()
            # select = np.logical_and(np.isfinite(dist_tgt), np.isfinite(dist_ref))
            # dist_tgt = dist_tgt[select]
            # dist_ref = dist_ref[select]
            if len(dist_tgt) > 0 and len(dist_ref) > 0:
                if test == 'Mann-Whitney':
                    mwu_stat, pval = mannwhitneyu(dist_tgt, dist_ref)
                if test == 'Welch':
                    w_stat, pval = ttest_ind(dist_tgt, dist_ref, equal_var=False)
                if test == 'Kolmogorov-Smirnov': 
                    ks_stat, pval = ks_2samp(dist_tgt, dist_ref)
                pvals.append(pval)
                used_markers.append(marker)
        pvals = pd.DataFrame(data=pvals, index=used_markers, columns=['pval'])
        pvals = pvals.sort_values(by='pval', ascending=True)
    else:
        y = group_var  # binary outcome
        X = data.loc[:, markers]
        # Add intercept to fixed effects
        X = add_constant(X)
        # exog_vc: variance components for random intercepts
        # One-hot encode patient IDs
        patients_dummies = pd.get_dummies(data.loc[:, patient_col], drop_first=False)
        # ident: all patient columns share the same variance parameter
        ident = np.zeros(patients_dummies.shape[1], dtype=int)
        # Fit Bayesian logistic mixed model
        model = BinomialBayesMixedGLM(y, X, patients_dummies, ident)
        result = model.fit_vb()  # variational Bayes for speed
        pvals = result.summary().tables[0]

    if fdr_method is not None and is_independent:
        rejected, pval_corr = fdrcorrection(pvals['pval'], method=fdr_method)
        pvals['pval_corr'] = pval_corr
    
    return pvals


def plot_distrib_groups(
    data, 
    group_var, 
    groups=None,
    pval_data=None, 
    pval_col='pval_corr', 
    pval_thresh=0.05, 
    test='Mann-Whitney',
    max_cols=-1, 
    n_cols=None,
    exclude_vars=None, 
    id_vars=None, 
    var_name='variable', 
    value_name='value', 
    group_names=None,
    multi_ind_to_col=False, 
    scale_data=False,
    showfliers=False,
    figsize=(20, 6), 
    fontsize=20, 
    orientation=30, 
    palette='red_green', # or Set2
    legend_opt=None,
    ax=None,
    plot_type='boxplot', 
    add_points=True,
    ):
    """
    Plot the distribution of variables by groups.
    """

    data = data.copy()
    # Select variables that will be plotted
    if groups is None:
        groups = data[group_var].unique()
    if len(groups) == 2 and pval_data is not None:
        if isinstance(pval_data, str) and pval_data == 'compute':
            if 'other' in groups:
                # need to transform data
                data[group_var] = data[group_var].astype('category')
                select = data[group_var] != groups[1]
                data[group_var] = data[group_var].cat.add_categories("other")
                data.loc[select, group_var] = 'other'
                data[group_var] = data[group_var].cat.remove_unused_categories()
            pval_data = find_DE_markers(data, groups[0], groups[1], group_var=group_var, composed_order=0, test=test)
        nb_vars = np.sum(pval_data[pval_col] <= pval_thresh)
        print(f'There are {nb_vars} significant variables in `{pval_col}`')
        if n_cols is not None:
            nb_vars = n_cols
        else:
            if nb_vars == 0:
                nb_vars = len(pval_data)
            if max_cols > 0:
                nb_vars = min(nb_vars, max_cols)
        marker_vars = pval_data.sort_values(by=pval_col, ascending=True).head(nb_vars).index.tolist()
    else:
        marker_vars = data.columns.tolist()
        if max_cols > 0:
            marker_vars = marker_vars[:max_cols]
    # filter variable_names if exclude_vars was given
    if group_var in data.columns:
        gp_in_cols = [group_var] # exclude column of groups anyway
        if exclude_vars is None:
            exclude_vars = [group_var]
        else:
            exclude_vars = exclude_vars + [group_var]
    else:
        gp_in_cols = []
    if exclude_vars is not None:
        marker_vars = [x for x in marker_vars if x not in exclude_vars]
    
    # TODO: utility function to put id variables in multi-index into columns if not already in cols
    wide = data.loc[:, gp_in_cols + marker_vars]
    if id_vars is None:
        list_id_vars = list(wide.index.names) + gp_in_cols
        id_vars = [x for x in list_id_vars if x is not None]
    if multi_ind_to_col:
        wide = wide.reset_index()

    # select desired groups
    select = np.any([wide[group_var] == i for i in groups], axis=0)
    wide = wide.loc[select, :]

    if scale_data:
        wide.loc[:, marker_vars] = StandardScaler().fit_transform(wide.loc[:, marker_vars])

    long = pd.melt(
        wide, 
        id_vars=id_vars, 
        value_vars=marker_vars,
        var_name=var_name, 
        value_name=value_name)
    select = np.isfinite(long[value_name])
    long = long.loc[select, :]

    if ax is None:
        ax_none = True
        fig, ax = plt.subplots(figsize=figsize)
    else:
        ax_none = False
    if len(groups) == 2:
        split = True
    else:
        split = False
    
    # manage colors
    if palette is not None:
        if isinstance(palette, str) and palette == 'red_green':
            palette = ['#F8766D', '#009E73']
            # else palette is the standard name of a palette
    
    # TODO: display variables on different axes if the have very differents ranges
    if plot_type == 'boxplot':
        sns.boxplot(x=var_name, y=value_name, hue=group_var, 
                    data=long, palette=palette, ax=ax, showfliers=showfliers);
    elif plot_type == 'violinplot':
        sns.violinplot(x=var_name, y=value_name, hue=group_var, 
                       data=long, palette=palette, split=split, ax=ax);
    if add_points:
        sns.stripplot(long, x=var_name, y=value_name, hue=group_var, 
                      dodge=True, size=4, palette='dark:.3', legend=None);
    plt.xticks(rotation=orientation, ha='right', fontsize=fontsize);
    plt.yticks(fontsize=fontsize);
    if group_names is not None:
        handles, previous_labels = ax.get_legend_handles_labels()
        try:
            new_labels = [group_names[x] for x in previous_labels]
        except KeyError:
            # keys and groups types are different, like str vs int
            to_type = type(previous_labels[0])
            # convert key types
            group_names = {to_type(key): val for key, val in group_names.items()}
            new_labels = [group_names[x] for x in previous_labels]
        if legend_opt is None:
            ax.legend(handles=handles, labels=new_labels)
        else:
            ax.legend(handles=handles, labels=new_labels, **legend_opt)
    if ax_none:
        return fig, ax


def plot_heatmap(
    data, 
    obs_labels=None, 
    group_var=None, 
    groups=None, 
    group_names=None,
    use_col=None, 
    skip_cols=[], 
    z_score=1, 
    drop_unique=True, 
    cmap=None, 
    center=None, 
    row_cluster=True, 
    col_cluster=True,
    palette='red_green', 
    figsize=(10, 10), 
    fontsize=10, 
    colors_ratio=0.03, 
    dendrogram_ratio=0.2, 
    cbar_kws=None,
    cbar_pos=(0.02, 0.8, 0.05, 0.18),
    legend_opt=None,
    legend_markersize=15,
    xlabels_rotation=30, 
    ax=None, 
    return_data=False,
    ):
    """
    Paameters
    ---------
    data : pd.DataFrame
        Table holding samples or patients clinical data and proportion
        of cells in niches.
    obs_labels : str, None
        Column of patient or sample IDs.
    group_var : str, None
        Column of clinical group (like responder vs non-responder)
    groups : Iterable, None
        Values of group to use for plotting, other values are ignored.
    group_names : dict, None
        Labels to display for each group.
    """

    data = data.copy(deep=True)
    # display(data.sample(3))
    if obs_labels is not None:
        data.index = data[obs_labels]
        data.drop(columns=[obs_labels], inplace=True)
    if use_col is None:
        skip_cols = skip_cols + [obs_labels, group_var]
        use_col = [x for x in data.columns if x not in skip_cols]
    else:
        data = data[use_col]
    if drop_unique:
        drop_cols = []
        keep_cols = []
        for col in use_col:
            n_uniq = len(data[col].unique())
            if n_uniq > 0:
                keep_cols.append(col)
            else:
                drop_cols.append(col)
        if len(drop_cols) > 0:
            print("Dropping colunms with unique value:")
            print(drop_cols)
            data = data.loc[:, keep_cols]
            use_col = keep_cols

    if group_var is not None:
        if groups is None:
            groups = data[group_var].unique()        
        # select desired groups
        data = data.query(f'{group_var} in @groups')
        # make lut group <--> color
        if palette is not None:
            if isinstance(palette, str) and palette == 'red_green':
                palette = ['#F8766D', '#009E73']
                # else palette is the standard name of a palette
            elif isinstance(palette, str) and palette == 'default':
                palette = sns.color_palette()
        lut = dict(zip(groups, palette))
        # Make the vector of colors
        colors = data[group_var].map(lut)
        data.drop(columns=[group_var], inplace=True)
    else:
        colors = None
    if cmap is None:
        if z_score is not None or (data.values.min() < 0 and data.values.max() > 0):
            cmap = sns.diverging_palette(230, 20, as_cmap=True)
            center = 0
        else:
            cmap = sns.light_palette("#C25539", as_cmap=True)
            center = None
    g = sns.clustermap(data, z_score=z_score, figsize=figsize, 
                       row_colors=colors, cmap=cmap, center=center,
                       row_cluster=row_cluster, col_cluster=col_cluster,
                       colors_ratio=colors_ratio, dendrogram_ratio=dendrogram_ratio,
                       cbar_pos=cbar_pos, cbar_kws=cbar_kws)
    g.ax_heatmap.set_xticklabels(g.ax_heatmap.get_xticklabels(), rotation=xlabels_rotation, ha='right', fontsize=fontsize);
    g.ax_heatmap.set_yticklabels(g.ax_heatmap.get_yticklabels(), fontsize=fontsize);

    if colors is not None:
        all_markers = []
        all_labels = []
        for key, val in lut.items():
            all_markers.append(mpl.lines.Line2D([], [], marker="s", markersize=legend_markersize, linewidth=0, color=val))
            all_labels.append(key)
        if group_names is not None:
            all_labels = [group_names[x] for x in all_labels]
        if legend_opt is None:
            legend_opt = {'loc': 'lower right', 'bbox_to_anchor': (1.2, 1.1)}
        g.ax_heatmap.legend(all_markers, all_labels, **legend_opt)

    if hasattr(g, 'ax_row_colors') and colors is not None:
        g.ax_row_colors.set_xticklabels(g.ax_row_colors.get_xticklabels(), rotation=xlabels_rotation, ha='right', fontsize=fontsize);
    if return_data:
        return g, data
    else:
        return g


def color_val_inf(val, thresh=0.05, col='green', col_back='white'):
    """
    Takes a scalar and returns a string with
    the css property `'color: green'` for values
    below a threshold, black otherwise.
    """
    color = col if val < thresh else col_back
    return 'color: %s' % color


def get_significant_coefficients(
    df: pd.DataFrame, 
    lower_col: str = '95% lower-bound', 
    upper_col: str = '95% upper-bound', 
    variables_in: str = 'index') -> Iterable[str]:
    """"
    Pick variables with significant coefficients in a predictive model.

    Parameters
    ----------
    df : dataframe
        Coefficients with lower and upper confidence intervals.
    lower_col : str
        Column storing the lower bound
    upper_col : str
        Column storing the upper bound
    variables_in : str
        If 'index', variables are selected from the index, otherwise
        they are selected from the column indicated by variables_in.
    
    Returns
    -------
    variables : Iterable[str]
        Variables with significant coefficients.
    """
    select = np.logical_or(
        np.logical_and(df[lower_col] < 0, df[upper_col] < 0),
        np.logical_and(df[lower_col] > 0, df[upper_col] > 0))
    if variables_in == 'index':
        variables = df.index.values[select]
    else:
        variables = df.loc[select, variables_in]
    return variables


def find_best_survival_threshold(
    data: pd.DataFrame, 
    variable_name: str, 
    duration_col: str, 
    event_col: str, 
    perc_range: Tuple[int, int, int] = (10, 91, 10)
    ) -> Tuple[float, int, float]:
    """
    Find the threshold that minimizes the p-value of the log-rank test.

    Parameters
    ----------
    data : pd.DataFrame
        Survival data.
    variable_name : str
        Column to use in data. 
    duration_col : str
        Column for survival duration.
    event_col : str
        Column for survival event (death).
    perc_range : Tuple[int, int, int]
        Parameters to generate the percentiles used as potential thresholds.
    
    Returns
    -------
    best_thresh : float
        Best threshold.
    best_perc : int
        Best percentile.
    best_pval : float
        Best p-value. 
    """
    
    variable = data[variable_name]
    T = data[duration_col]
    E = data[event_col]
    
    all_perc = np.arange(*perc_range)
    all_thresh = []
    all_pvals = []
    for perc in all_perc:
        thresh = np.percentile(variable, perc)
        select = (variable > thresh)
        p_val = logrank_test(T[select], T[~select], E[select], E[~select], alpha=.99).p_value
        all_thresh.append(thresh)
        all_pvals.append(p_val)

    best_idx = np.argmin(all_pvals)
    best_thresh = all_thresh[best_idx]
    best_perc = all_perc[best_idx]
    best_pval = all_pvals[best_idx]

    return best_thresh, best_perc, best_pval


def plot_survival_threshold(
    data: pd.DataFrame, 
    variable_name: str, 
    duration_col: str, 
    event_col: str, 
    thresh: float, 
    with_confidence: bool = True,
    colors: Union[str, list, None] = 'red_green',
    ax: plt.Axes = None,
    figsize: Iterable = (8, 5),
    ) -> Tuple[plt.Figure, plt.Axes]:
    """
    Plot Kaplan-Meier curves of observations discriminated by a threshold.

    Parameters
    ----------
    data : pd.DataFrame
        Survival data.
    variable_name : str
        Column to use in data. 
    duration_col : str
        Column for survival duration.
    event_col : str
        Column for survival event (death).
    thresh : float
        Threshold applied on variable.
    with_confidence : bool
        If True, KM curves are plotted with estimated confidence intervals.
    colors : list or None
        If not None, sets colors for patient groups.
    ax : plt.Axes
        Existing pyplot ax if any to draw KM curves.
    figsize: Iterable = (6, 4)
        Size of the figure to display.
    
    Returns
    -------
    fig : plt.Figure
        Figure of KM curves.
    ax : plt.Axes
        Axes of KM curves.
    """
    
    kmf_1 = KaplanMeierFitter()
    kmf_2 = KaplanMeierFitter()

    variable = data[variable_name]
    T = data[duration_col]
    E = data[event_col]
    select = (variable > thresh)

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.get_figure()

    kmf_1.fit(T[select], event_observed=E[select], label=f">   {thresh:.3g}")
    kmf_2.fit(T[~select], event_observed=E[~select], label=f"<= {thresh:.3g}")

    # modify default matplotlib colormaps to get correct colors
    if colors is not None:
        if isinstance(colors, str) and colors == 'red_green':
            color_inf = '#009E73' 
            color_sup = '#F8766D'
        else:
            color_inf = colors[0]
            color_sup = colors[1] 
    else:
            color_inf = None
            color_sup = None 
    # plot with correct cmap
    if with_confidence:
        kmf_1.plot_survival_function(ax=ax, color=color_sup)
        kmf_2.plot_survival_function(ax=ax, color=color_inf)
    else:
        kmf_1.survival_function_.plot(ax=ax, color=color_sup)
        kmf_2.survival_function_.plot(ax=ax, color=color_inf)

    ax.set_title(f"Survival given {variable_name}")
    return fig, ax


def plot_survival_coeffs(
    model, 
    data=None, 
    columns=None, 
    p_thresh=None,
    hazard_ratios=False, 
    sort_coefficients=True,
    colors=None, 
    min_size=1,
    max_size=5,
    auto_colors=False,
    grey_non_significant=True,
    default_color='royalblue',
    y_ticks_coeff=0.25,
    ax=None, 
    figsize=None,
    **errorbar_kwargs,
    ):
    """
    Produces a visual representation of the coefficients (i.e. log hazard ratios), including their standard errors and magnitudes.

    Parameters
    ----------
    model : lifeline object
        Trained lifeline CoxPH model.
    data : pd.DataFrame, None
        Survival data used to add more information on plots such as coeficients size.
    columns : list, optional
        specify a subset of the columns to plot
    p_thresh : float, None
        The p-value threshold used to filter out coefficients of the CoxPH model.
    hazard_ratios: bool, optional
        by default, ``plot`` will present the log-hazard ratios (the coefficients). However, by turning this flag to True, the hazard ratios are presented instead.
    sort_coefficients: bool, optional
        Sort coefficients for plotting.
    errorbar_kwargs:
        pass in additional plotting commands to matplotlib errorbar command

    Examples
    ---------
    >>> cph = CoxPHFitter(penalizer=alpha, l1_ratio=l1_ratio)
    >>> cph.fit(df_surv, duration_col=duration_col, event_col=event_col, strata=strata)
    >>> ax = plot_survival_coeffs(cph, data=df_surv)

    Returns
    -------
    ax: matplotlib axis
        the matplotlib axis that be edited.

    """
    from matplotlib import pyplot as plt

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)

    errorbar_kwargs.setdefault("c", "k")
    errorbar_kwargs.setdefault("fmt", "o")
    errorbar_kwargs.setdefault("markerfacecolor", "white")
    errorbar_kwargs.setdefault("markeredgewidth", 1.25)
    errorbar_kwargs.setdefault("elinewidth", 1.25)
    errorbar_kwargs.setdefault("capsize", None)

    z = inv_normal_cdf(1 - model.alpha / 2)

    if columns is None:
        columns = model.params_.index

    if p_thresh is not None:
        assert 0.0 < p_thresh < 1.0
        pval_columns = model.summary.index[model.summary['p'] <= p_thresh]
        columns = [x for x in columns if x in pval_columns]

    yaxis_locations = np.arange(len(columns))
    log_hazards = model.params_.loc[columns].values.copy()

    order = list(range(len(columns) - 1, -1, -1)) if not sort_coefficients else np.argsort(log_hazards)

    if colors is None:
        if auto_colors:
            cols_cmap = make_cluster_cmap(columns)
            # make color mapper
            # series to sort by decreasing order
            n_colors = len(cols_cmap)
            colors = [cols_cmap[i % n_colors] for i in range(len(columns))]
        else:
            colors = [default_color] * len(order)
    if grey_non_significant:
        coefs_sig = get_significant_coefficients(model.confidence_intervals_)
        # model[pval_col][i]<= 0.05
        colors = [x if columns[i] in coefs_sig else 'k' for i, x in enumerate(colors)]
    colors = np.array(colors)[order]
    if data is not None:
        weights = data.loc[:, columns].sum(axis=0)
        sizes = renormalize(np.array(weights), min_size, max_size)[order] * 50
        errorbar_kwargs['fmt'] = 'none'
    else:
        sizes = np.ones(len(columns)) * min_size * 50
    # errorbar_kwargs["s"] = sizes

    if hazard_ratios:
        exp_log_hazards = np.exp(log_hazards)
        upper_errors = exp_log_hazards * (np.exp(z * model.standard_errors_[columns].values) - 1)
        lower_errors = exp_log_hazards * (1 - np.exp(-z * model.standard_errors_[columns].values))
        ax.scatter(
            exp_log_hazards[order],
            yaxis_locations,
            c=colors, 
            s=sizes, 
            alpha=0.5,
            # cmap='viridis',
            )
        ax.errorbar(
            exp_log_hazards[order],
            yaxis_locations,
            xerr=np.vstack([lower_errors[order], upper_errors[order]]),
            **errorbar_kwargs,
        )
        ax.set_xlabel("HR (%g%% CI)" % ((1 - model.alpha) * 100))
    else:
        symmetric_errors = z * model.standard_errors_[columns].values
        ax.scatter(
            log_hazards[order],
            yaxis_locations,
            c=colors, 
            s=sizes, 
            alpha=0.5,
            # cmap='viridis',
            )
        ax.errorbar(
            log_hazards[order], 
            yaxis_locations, 
            xerr=symmetric_errors[order], 
            **errorbar_kwargs)
        ax.set_xlabel("log(HR) (%g%% CI)" % ((1 - model.alpha) * 100))

    best_ylim = ax.get_ylim()
    ax.vlines(1 if hazard_ratios else 0, -2, len(columns) + 1, linestyles="dashed", linewidths=1, alpha=0.65, color="k")
    ax.set_ylim(best_ylim)

    tick_labels = [columns[i] for i in order]

    ax.set_yticks(yaxis_locations);
    ax.set_yticklabels(tick_labels);
    fig = ax.get_figure()
    fig.set_size_inches([6.4, y_ticks_coeff * len(columns)])

    return ax


def find_survival_variable(surv, X, reverse_response=False, return_table=True, return_model=True, model_kwargs=None, model_fit=None):
    """
    Fit a CoxPH model for each single variable, and detect the ones
    that are statistically significant.
    """
    pass


def make_reducer_name(
    reducer_type,
    n_dimensions=None,
    n_neighbors=None,
    metric=None,
    min_dist=None,
    ):
    if reducer_type == 'umap':
        reducer_name = f"reducer-{reducer_type}_dim-{n_dimensions}_nneigh-{n_neighbors}_metric-{metric}_min_dist-{min_dist}"
    elif reducer_type == 'none':
        reducer_name = f"reducer-{reducer_type}"
    return reducer_name


def get_reducer(
    data, 
    data_dir, 
    reducer_type='umap', 
    n_components=2, 
    n_neighbors=15, 
    metric='manhattan', 
    min_dist=0.0, 
    force_recompute=False,
    save_reduced_coords=True, 
    save_reducer=False,
    return_path_coords=False, 
    random_state=None, 
    verbose=1,
    ):
    """
    Generate or load a dimensionality reduction (DR) model and transformed (reduced) data.

    Parameters
    ----------
    data : ndarray
        Dataset on which we want to apply the DR method.
    data_dir : str or pathlib Path object
        Directory where the DR model and transformed data are stored.
    reducer_type : str
        DR method, can be 'umap', for now, other ones coming soon.
    n_components : int
        Number of final dimensions.
    n-neighbors : int
        Number of closest neighbors used in various DR methods.
    metric : str
        Type of distance used, like 'manhattan', 'euclidean' or 'cosine'.
    min_dist : float
        Minimum distance between DRed data, we usually want 0.
    save_reducer : bool
        Whether the reducer object is saved. 
    random_state : int
        Controls the random initialization of the DR model.
    
    Returns
    -------
    embedding : ndarray
        Reduced coordinates of the dataset.
    reducer : object
        The DR model, its type depends on the choosen DR method.

    Example
    -------
    In the *mosna* pipeline, `var_aggreg` is the array of aggregated statistics:
    >>> embedding, reducer = get_reducer(data=var_aggreg, data_dir=nas_dir)
    """

    reducer_name = make_reducer_name(reducer_type, n_components, n_neighbors, metric, min_dist)
    data_dir = Path(data_dir) / reducer_name
    file_path = data_dir / "embedding"
    if os.path.exists(str(file_path) + '.npy') and not force_recompute:
        if verbose > 0: 
            print("Loading reducer object and reduced coordinates")
        embedding = np.load(str(file_path) + '.npy')
        if os.path.exists(str(data_dir / "reducer") + '.pkl'):
            reducer = joblib.load(str(data_dir / "reducer") + '.pkl')
        else:
            reducer = None
    else:
        if verbose > 0: 
            print("Computing dimensionality reduction")
        if reducer_type == 'umap':
            from umap import UMAP
            n_neighbors = int(n_neighbors)
            reducer = UMAP(
                random_state=random_state,
                n_components=n_components,
                n_neighbors=n_neighbors,
                metric=metric,
                min_dist=min_dist,
                )
            if isinstance(data, pd.DataFrame):
                embedding = reducer.fit_transform(data.values)
            else:
                embedding = reducer.fit_transform(data)
        elif reducer_type == 'none':
            reducer = {'reducer_type': 'none'}
            if isinstance(data, pd.DataFrame):
                embedding = data.values
            else:
                embedding = data

        path_coords = str(file_path) + '.npy'
        if save_reduced_coords:
            # save reduced coordinates
            data_dir.mkdir(parents=True, exist_ok=True)
            np.save(path_coords, embedding, allow_pickle=False, fix_imports=False)
        if save_reducer:
            # save the reducer object
            joblib.dump(reducer, str(data_dir / "reducer") + '.pkl')
    
    if return_path_coords:
        return embedding, reducer, path_coords
    return embedding, reducer


def get_clusterer(
        data,
        data_dir,
        reducer_type='umap', 
        n_neighbors=15, 
        metric='manhattan', 
        min_dist=0.0,
        clusterer_type='leiden', 
        dim_clust=2, 
        k_cluster=15, 
        resolution=0.005,
        resolution_parameter=None,
        n_clusters=None,
        ecg_min_weight=0.05, 
        ecg_ensemble_size=20,
        min_cluster_size=0.001,
        noise_to_cluster=False,
        flavor=None,
        avoid_neigh_overflow=True,
        force_recompute=False, 
        use_gpu=True,
        random_state=None,
        save_net_data=True,
        verbose=1,
        ):
    """
    Generate or load a clustering model and cluster labels.

    Parameters
    ----------
    data : ndarray
        Dataset on which we want to apply the DR method.
    data_dir : str or pathlib Path object
        Directory where the DR model and transformed data are stored.
    reducer_type : str
        DR method, can be 'umap', for now, other ones coming soon.
    n_components : int
        Number of final dimensions.
    n-neighbors : int
        Number of closest neighbors used in various DR methods.
    metric : str
        Type of distance used.
    min_dist : float
        Minimum distance between DRed data, we usually want 0.
    clusterer_type : str
        Clustering algorithm to partition data, either 'leiden', 'ecg' for Ensemble 
        Clustering for Graphs, 'spectral' for balanced spectral clustering or 'gmm' 
        for Gaussian Mixture Model.
    dim_clust : int
        Dimensionality of the reducede space in which data is clustered.
        A higher number allows for more complex cluster shapes, but introduces outliers.
    k_cluster : int
        Number of neighbors considered during the clustering.
    resolution : float
        Level of details of the clustering. A higher number increases the level of details.
    n_clusters : int, None
        Number of target clusters, used with GaussianMixtureModel clusterer.
    ecg_min_weight : float, 0.05
        min_weight parameter for the ecg method.
    ecg_ensemble_size : int, 20
        ensemble_size parameter for the ecg method.
    flavor : str, None
        If 'CellCharter', uses UMAP for dimensionality reduction, and a gaussian mixture
        model for clustering. 
    avoid_neigh_overflow : bool, True
        Whether the number of neighbors for clustering is limited by the number of
        neighbors for dimensionality reduction.
    force_recompute : bool
        Whether computation occurs even if results already exist in `data_dir`.
    use_gpu : boo
        If True, GMM clustering leverages GPU.
    
    Returns
    -------
    embedding : ndarray
        Reduced coordinates of the dataset.
    reducer : object
        The DR model, its type depends on the choosen DR method.

    Example
    -------
    >>> np.random.seed(0)
    >>> data = np.random.rand(800, 4)
    >>> cluster_labels, cluster_dir, nb_clust, G = get_clusterer(data, "test")
    """
    gpu_clustering = _use_gpu_clustering()
    if gpu_clustering:
        import cudf
        import cugraph
        from cuml import HDBSCAN
        from cuml.cluster.hdbscan import all_points_membership_vectors
    else:
        from hdbscan import HDBSCAN, all_points_membership_vectors
        import leidenalg as la
    n_neighbors = int(n_neighbors)
    dim_clust = int(dim_clust)
    min_dist = float(min_dist)          
    
    # API compatibility
    if resolution_parameter is not None:
        resolution_parameter = float(resolution_parameter)  
        resolution = resolution_parameter

    if flavor is not None:
        if flavor == 'UTAG':
            print('not implemented yet')
        elif flavor == 'CellCharter':
            reducer_type = 'umap'
            clusterer_type = 'gmm'
            if n_clusters is None:
                n_clusters = 10
    reducer_name = make_reducer_name(reducer_type, dim_clust, n_neighbors, metric, min_dist)
    reducer_dir = Path(data_dir) / reducer_name
    k_cluster = int(k_cluster)
    if avoid_neigh_overflow and k_cluster > n_neighbors:
        if verbose > 0:
            print('setting k_cluster = {k_cluster} to n_neighbors: {n_neighbors}')
        k_cluster = n_neighbors

    if clusterer_type == "leiden":
        cluster_dir = reducer_dir / f"clusterer-{clusterer_type}_n_neighbors-{k_cluster}"
        cluster_dir.mkdir(parents=True, exist_ok=True)
        clusterer_name = f"leiden_resolution-{resolution}"
        # knn network in reduced space, common to several clustering methods:
        reduced_net_path = reducer_dir / f'edges_n_neighbors-{k_cluster}.parquet'
    elif clusterer_type == "ecg":
        cluster_dir = reducer_dir / f"clusterer-{clusterer_type}_n_neighbors-{k_cluster}"
        cluster_dir.mkdir(parents=True, exist_ok=True)
        clusterer_name = f"ecg_min_weight-{ecg_min_weight}_ensemble_size-{ecg_ensemble_size}"
        reduced_net_path = reducer_dir / f'edges_n_neighbors-{k_cluster}.parquet'
    elif clusterer_type == "spectral":
        assert n_clusters is not None
        cluster_dir = reducer_dir / f"clusterer-{clusterer_type}_n_neighbors-{k_cluster}"
        cluster_dir.mkdir(parents=True, exist_ok=True)
        clusterer_name = f"spectral_n_clusters-{n_clusters}"
        reduced_net_path = reducer_dir / f'edges_n_neighbors-{k_cluster}.parquet'
    elif clusterer_type == "hdbscan":
        assert min_cluster_size is not None
        cluster_dir = reducer_dir / f"clusterer-{clusterer_type}"
        cluster_dir.mkdir(parents=True, exist_ok=True)
        clusterer_name = f"hdbscan_min_cluster_size-{min_cluster_size}_noise_to_cluster-{noise_to_cluster}"
    elif clusterer_type == "gmm":
        assert n_clusters is not None
        cluster_dir = reducer_dir / f"clusterer-{clusterer_type}"
        cluster_dir.mkdir(parents=True, exist_ok=True)
        clusterer_name = f"gmm_n_clusters-{n_clusters}"
    file_path = cluster_dir / clusterer_name

    if os.path.exists(str(file_path) + '_labels.npy') and not force_recompute:
        # load clustered data
        if verbose > 0: 
            print("Loading clusterer object and cluster labels")
        cluster_labels = np.load(str(file_path) + '_labels.npy')
        nb_clust = len(np.unique(cluster_labels))
        if verbose > 0: 
            print(f"There are {nb_clust} clusters")
        
        # load estimator or network data for return
        if clusterer_type in ['leiden', 'ecg', 'spectral']:
            try:
                if gpu_clustering:
                    edges = cudf.read_parquet(reduced_net_path)
                else:
                    edges = pd.read_parquet(reduced_net_path)
            except FileNotFoundError:
                edges = None
        elif clusterer_type in ["hdbscan", "gmm"]:
            try:
                clusterer = joblib.load(str(file_path) + '_clusterer.joblib')
            except FileNotFoundError:
                clusterer = None
        save_net_data = False
    else:
        # get the embedding of data
        embedding, _ = get_reducer(
            data, data_dir, reducer_type, dim_clust, n_neighbors, 
            metric, min_dist, random_state=random_state, verbose=verbose)
        if verbose > 0: 
            print("Performing clustering")

        if clusterer_type in ['leiden', 'ecg', 'spectral']:
            if reduced_net_path.exists():
                if verbose > 1:
                    print('loading knn graph')
                if gpu_clustering:
                    edges = cudf.read_parquet(reduced_net_path)
                    # send edges to GPU, with dummy weights
                    G = cugraph.Graph()
                    G.from_cudf_edgelist(
                        edges, 
                        source='src', 
                        destination='dst', 
                        edge_attr='weight', 
                        renumber=False,
                        )
                else:
                    edges = pd.read_parquet(reduced_net_path)
                    embedding_pairs = edges[['src', 'dst']].values
                    A_knn = ty.vectors_to_csr(embedding_pairs, n_nodes=len(embedding))
                    G = ty.to_iGraph(embedding, A_knn)
            else:
                # need to build knn graph
                if verbose > 1:
                    print('building knn graph')
                # from the UMAP documentation:
                # "By default UMAP embeds data into Euclidean space"
                # so the clusterer should use the Euclidean metric
                embedding_A = ty.build_knn(embedding, k=k_cluster, metric='euclidean')
                embedding_pairs = ty.csr_to_edge_pairs(embedding_A)

                if gpu_clustering:
                    # send edges to GPU, with dummy weights
                    edges_np = np.hstack((embedding_pairs, np.ones((len(embedding_pairs), 1)))).astype(np.int32)
                    edges = cudf.DataFrame(edges_np, columns=['src', 'dst', 'weight'])
                    G = cugraph.Graph()
                    G.from_cudf_edgelist(
                        edges, 
                        source='src', 
                        destination='dst', 
                        edge_attr='weight', 
                        renumber=False,
                        )
                else:
                    edges_np = np.hstack((embedding_pairs, np.ones((len(embedding_pairs), 1)))).astype(np.int32)
                    edges = pd.DataFrame(edges_np, columns=['src', 'dst', 'weight'])
                    G = ty.to_iGraph(embedding, embedding_A)
                    
            if clusterer_type == "leiden":
                if gpu_clustering:
                    if verbose > 1:
                        print("performing leiden clustering on GPU")    
                    partition, modularity_score = cugraph.leiden(G, max_iter=100, resolution=resolution)
                    cluster_labels = partition['partition'].values
                else:
                    if verbose > 1:
                        print("performing leiden clustering on CPU")
                    partition = la.find_partition(G, la.RBConfigurationVertexPartition, resolution_parameter=resolution, seed=0)
                    # or other partition such as la.RBERVertexPartition
                    cluster_labels = np.array(partition.membership)

            elif clusterer_type == "ecg":
                if gpu_clustering:
                    if verbose > 1:
                        print("performing ECG clustering on GPU")
                    partition = cugraph.ecg(G, min_weight=ecg_min_weight, ensemble_size=ecg_ensemble_size)
                    cluster_labels = partition['partition'].values
                else:
                    raise RuntimeError('ecg clustering requires the cugraph library')

            elif clusterer_type == "spectral":
                if gpu_clustering:
                    if verbose > 1:
                        print("performing spectral clustering on GPU")
                    partition = cugraph.spectralBalancedCutClustering(G, n_clusters)
                    cluster_labels = partition['cluster'].values
                else:
                    if verbose > 1:
                        print("performing spectral clustering on CPU")
                    from sklearn.cluster import SpectralClustering
                    cluster_labels = SpectralClustering(
                        n_clusters=n_clusters, 
                        assign_labels='discretize', 
                        random_state=0,
                        ).fit_predict(embedding)

        elif clusterer_type == 'hdbscan':
            if min_cluster_size < 1:
                min_cluster_size = int(min_cluster_size * len(embedding))
            args_clust = {}
            if not gpu_clustering:
                args_clust['core_dist_n_jobs'] = cpu_count()
            
            if noise_to_cluster:
                clusterer = HDBSCAN(
                    min_cluster_size=min_cluster_size, 
                    min_samples=None, 
                    prediction_data=True, 
                    **args_clust,
                )
                clusterer.fit(embedding)
                soft_clusters = all_points_membership_vectors(clusterer)
                if len(soft_clusters.shape) > 1:
                    cluster_labels = soft_clusters.argmax(axis=1)
                else:
                    cluster_labels = soft_clusters
            else:
                clusterer = HDBSCAN( 
                    min_cluster_size=min_cluster_size, 
                    min_samples=1,
                    **args_clust,
                )
                clusterer.fit(embedding)
                cluster_labels = clusterer.labels_

        elif clusterer_type == "gmm":
            from torchgmm.bayes import GaussianMixture
            if use_gpu:
                if verbose > 1:
                    print("performing GMM clustering on GPU")
                clusterer = GaussianMixture(n_clusters, trainer_params=dict(accelerator='gpu', devices=1))
            else:
                if verbose > 1:
                    print("performing GMM clustering on CPU")
                clusterer = GaussianMixture(n_clusters)
            # make cluster predictions
            clusterer.fit(embedding.astype(np.float32))
            cluster_labels = np.array(clusterer.predict(embedding.astype(np.float32)))
            
        # make sure cluster_labels is numpy array
        cluster_labels = to_numpy(cluster_labels)

        nb_clust = len(np.unique(cluster_labels))
        if verbose > 0: 
            print(f"Found {nb_clust} clusters")
        # save cluster labels
        np.save(str(file_path) + '_labels.npy', cluster_labels, allow_pickle=False)
    if clusterer_type in ["leiden", "ecg", "spectral"]:
        if save_net_data:
            edges.to_parquet(reduced_net_path)
        return cluster_labels, cluster_dir, nb_clust, edges
    elif clusterer_type in ["hdbscan", "gmm"]:
        if save_net_data:
            joblib.dump(clusterer, str(file_path) + '_estimator.joblib')
        return cluster_labels, cluster_dir, nb_clust, clusterer


def relabel_clusters(
    clusters: np.array,
) -> np.array:
    """
    Relabel the N clusters to have ids between 0 and N-1.

    Parameters
    ----------
    clusters : np.array
        Cluster labels.
    
    Returns
    -------
    new_clusters : np.array
        Potentially relabelled clusters.
    """
    bins, counts = np.unique(clusters, return_counts=True)
    if len(bins) == bins.max() - 1:
        return clusters
    else:
        new_bins = np.arange(len(bins))
        new_clusters = np.zeros_like(clusters)
        for i in range(len(new_bins)):
            new_clusters[clusters == bins[i]] = new_bins[i]
        return new_clusters


def merge_clusters(
    clusters: np.array,
    coords: np.ndarray,
    size_thresh: Union[int, None] = None,
    size_perc: int = 25,
    ratio_size: float = 0.1,
    n_neigh_max: int = 10,
    force_merge: bool = False,
    verbose: int = 1,
) -> Tuple[np.array, bool]:
    """
    Merge the smallest cluster to it's closest cluster if its size
    is lower than a given size.

    Parameters
    ----------
    clusters : np.array
        Cluster labels.
    coords : np.ndarray
        Coordinates of points in clusters.
    size_thresh : Union[int, None], None
        If provided, the size threshold to merge the smallest cluster.
        If none, computed as the base size * ratio_size
    size_perc : int, 25
        Percentile of cluster size as the base size used for the size threshold.
    ratio_size : float, 0.1
        Ratio to compute size_thresh.
    n_neigh_max : int, 10
        Number of points to consider inside the cluster to merge for the closest neighbor.
    force_merge : bool, False
        If True, the smallest cluster is merged even if it is big enough.
    verbose : int, 1
        Verbosity level.
    
    Returns
    -------
    clusters : np.array
        Potentially merged clusters.
    merged : bool
        Whether a merge occured.
    """

    merged = False
    cluster_ids, cluster_sizes = np.unique(clusters, return_counts=True)
    if len(cluster_ids) == 1:
        return clusters, merged
    smallest_id = np.argmin(cluster_sizes)
    if size_thresh is None:
        size_thresh = np.percentile(cluster_sizes, size_perc) * ratio_size
    if force_merge or cluster_sizes[smallest_id] < size_thresh:
        select = clusters == cluster_ids[smallest_id]
        coords_in = coords[select, :]
        coords_out = coords[~select, :]
        clusters_out = clusters[~select]
        n_neigh_max = min(n_neigh_max, cluster_sizes[smallest_id])

        kdt = cKDTree(coords_out)
        # closest point id
        dist, pairs = kdt.query(x=coords_in, k=1)

        # Get the closest points to another cluster (avoid inner points)
        closest_neigh_ids = np.argsort(dist)[:n_neigh_max]
        closest_clusters = clusters_out[pairs][closest_neigh_ids]
        val, counts = np.unique(closest_clusters, return_counts=True)
        closest_cluster = val[np.argmax(counts)]
        # make a copy of clusters
        clusters = np.array(clusters)
        clusters[select] = closest_cluster
        if verbose:
            print(f'cluster {cluster_ids[smallest_id]} merged with cluster {closest_cluster}')
        merged = True
    return clusters, merged


def merge_clusters_until(
    clusters: np.array,
    coords: np.ndarray,
    cond_n_clust: Union[int, None] = None,
    force_n_clust: bool = False,
    size_thresh: Union[int, None] = None,
    size_perc: int = 25,
    ratio_size: float = 0.1,
    n_neigh_max: int = 10,
    relabel_clusters_ids: bool = True,
    verbose: int = 1,
) -> np.array:
    """
    Merge iteratively the smallest cluster to it's closest cluster 
    if its size is lower than a given size, until no further merging
    occurs or until a condition is reached.

    Parameters
    ----------
    clusters : np.array
        Cluster labels.
    coords : np.ndarray
        Coordinates of points in clusters.
    cond_n_clust: Union[int, None], None
        Sufficient condition on the number of clusters below which the iterative
        merge stops.
    force_n_clust : bool, False
        If True, force merging until the desired number of clusters is reached.
        It overides the 'until no further merging occurs' condition.
    size_thresh : Union[int, None], None
        If provided, the size threshold to merge the smallest cluster.
        If none, computed as the base size * ratio_size
    size_perc : int, 25
        Percentile of cluster size as the base size used for the size threshold.
    ratio_size : float, 0.1
        Ratio to compute size_thresh.
    n_neigh_max : int, 10
        Number of points to consider inside the cluster to merge for the closest neighbor.
    relabel_clusters_ids : bool, True
        If True, relabel N clusters between 0 and N-1.
    verbose : int, 1
        Verbosity level.
    
    Returns
    -------
    clusters : np.array
        Potentially merged clusters.
    """

    keep_merging = True
    while keep_merging:
        clusters, merged = merge_clusters(
            clusters=clusters,
            coords=coords,
            size_thresh=size_thresh,
            size_perc=size_perc,
            ratio_size=ratio_size,
            n_neigh_max=n_neigh_max,
            force_merge=force_n_clust,
            verbose=verbose,
        )

        if not merged and not force_n_clust:
            keep_merging = False
            if verbose > 0:
                print('no further merging can occur')
        else:
            bins = np.unique(clusters)
            if cond_n_clust is not None and len(bins) <= cond_n_clust:
                keep_merging = False
                if verbose > 0:
                    print(f'maximum number of clusters {cond_n_clust} reached')
    if relabel_clusters_ids:
        clusters = relabel_clusters(clusters)
    return clusters




def plot_clusters(embed_viz, 
                  cluster_labels=None, 
                  save_dir=None, 
                  cluster_params=None, 
                  extra_str='', 
                  show_id=True,
                  legend=True, 
                  legend_opt=None,
                  sort_legend=True,
                  cluster_colors=None,
                  aspect='equal',
                  return_cmap=False, 
                  figsize=(10,10),
                  ax=None,
                  ):
    """
    Plots clustered data on its 2D projection.

    Parameters
    ----------
    embed_viz : ndarray
        Mx2 array of points coordinates in the 2D projection.
    cluster_labels : array
        Cluster label ids of data points.
    save_dir : str or pathlib Path object
        Directory where the vizualisation is stored.
    cluster_params : dic
        Parameters used to generate the 2D projection and clustering to be
        included in the file name of saved figure.
    extra_str : str
        Additional string to add in the file name to indicate manual curation
        of clustering for instance.
    
    Returns
    -------
    fig, ax : matplotlib figure objects.
    """

    if cluster_labels is not None:
        nb_clust = cluster_labels.max()
        uniq_clusters = pd.Series(cluster_labels).value_counts().index
        if cluster_colors is None:
            # choose colormap
            clusters_cmap = make_cluster_cmap(uniq_clusters)
            # make color mapper
            # series to sort by decreasing order
            n_colors = len(clusters_cmap)
            cluster_colors = {x: clusters_cmap[i % n_colors] for i, x in enumerate(uniq_clusters)}

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    if cluster_labels is not None:
        for clust_id in uniq_clusters:
            select = cluster_labels == clust_id
            plt.scatter(embed_viz[select, 0], embed_viz[select, 1], 
                        c=cluster_colors[clust_id], marker='.',
                        label=clust_id);
        if legend:
            if legend_opt is None:
                legend_opt = {}
            plt.legend(**legend_opt)
            if sort_legend:
                # reorder legend labels
                handles, labels = ax.get_legend_handles_labels()
                labels = [int(x) for x in labels]
                # sort both labels and handles by labels
                labels, handles = zip(*sorted(zip(labels, handles), key=lambda t: t[0]))
                ax.legend(handles, labels, **legend_opt)
    else:
        plt.scatter(embed_viz[:, 0], embed_viz[:, 1], c=cluster_colors, marker='.');
    plt.axis('off')
    if aspect == 'equal':
        ax.set_aspect('equal')

    if cluster_labels is not None and show_id:
        for clust_id in np.unique(cluster_labels):
            clust_targ = cluster_labels == clust_id
            x_mean = embed_viz[clust_targ, 0].mean()
            y_mean = embed_viz[clust_targ, 1].mean()
            plt.text(x_mean, y_mean, str(clust_id))

    if save_dir is not None:
        if cluster_params is None:
            str_params = ''
        else:
            str_params = '_' + '_'.join([str(key) + '-' + str(val) for key, val in cluster_params.items()])
        figname =  f'cluster_labels{str_params}{extra_str}.png'
        plt.savefig(save_dir / figname, dpi=150)

    if return_cmap:
        return ax, cluster_colors
    return ax


# ------ Stepwise linear / logistic regression ------

def forward_regression(X, y,
                       learner=sm.OLS, # sm.Logit
                       threshold_in=0.05,
                       verbose=False):
    initial_list = []
    included = list(initial_list)
    while True:
        changed=False
        excluded = list(set(X.columns)-set(included))
        new_pval = pd.Series(index=excluded)
        for new_column in excluded:
            try:
                model = learner(y, sm.add_constant(pd.DataFrame(X[included+[new_column]]))).fit()
                new_pval[new_column] = model.pvalues[new_column]
            except np.linalg.LinAlgError:
                print(f"LinAlgError with column {new_column}")
                new_pval[new_column] = 1
        best_pval = new_pval.min()
        if best_pval < threshold_in:
            best_feature = new_pval.idxmin()
            included.append(best_feature)
            changed=True
            if verbose:
                print('Add  {:30} with p-value {:.6}'.format(best_feature, best_pval))

        if not changed:
            break

    return included


def backward_regression(X, y,
                        learner=sm.OLS,
                        threshold_out=0.05,
                        verbose=False):
    included=list(X.columns)
    while True:
        changed=False
        model = learner(y, sm.add_constant(pd.DataFrame(X[included]))).fit()
        # use all coefs except intercept
        pvalues = model.pvalues.iloc[1:]
        worst_pval = pvalues.max() # null if pvalues is empty
        if worst_pval > threshold_out:
            changed=True
            worst_feature = pvalues.idxmax()
            included.remove(worst_feature)
            if verbose:
                print('Drop {:30} with p-value {:.6}'.format(worst_feature, worst_pval))
        if not changed:
            break
    return included


def stepwise_regression(X, y=None,
                        y_name=None,
                        y_values=None,
                        col_names=None,
                        learner=sm.OLS,
                        threshold_in=0.05,
                        threshold_out=0.05,
                        support=1,
                        verbose=False,
                        ignore_warnings=True,
                        kwargs_model={},
                        kwargs_fit={}):
    """
    Parameters
    ----------
    suport : int
        Minimal "support", i.e the minimal number of
        different values (avoid only 1s, etc...)
    """

    if y is None:
        X, y = extract_X_y(X, y_name, y_values)
    if col_names is not None:
        col_names = [x for x in X.columns if x in col_names]
        X = X[col_names]
    
    # drop variable that don't have enough different values
    if support > 0:
        drop_cols = []
        for col in X.columns:
            uniq = X[col].value_counts()
            if len(uniq) == 1:
                drop_cols.append(col)
            else:
                # drop variables with non-most numerous values are too few
                minority_total = uniq.sort_values(ascending=False).iloc[1:].sum()
                if minority_total < support:
                    drop_cols.append(col)
        if len(drop_cols) > 0:
            X.drop(columns=drop_cols, inplace=True)
            if verbose:
                print("Dropping variables with not enough support:\n", drop_cols)
        
    if ignore_warnings:
        warnings.filterwarnings("ignore")
    initial_list = []
    included = list(initial_list)
    # record of dropped columns to avoid infinite cycle of adding/dropping
    drop_history = []
    
    while True:
        changed = False
        # ------ Forward selection ------
        excluded = list(set(X.columns) - set(included))
        new_pval = pd.Series(index=excluded)
        for new_column in excluded:
            try:
                model = learner(y, sm.add_constant(pd.DataFrame(X[included+[new_column]])), **kwargs_model).fit(**kwargs_fit)
                new_pval[new_column] = model.pvalues[new_column]
            except np.linalg.LinAlgError:
                print(f"LinAlgError with column {new_column}")
                new_pval[new_column] = 1
        best_pval = new_pval.min()
        if best_pval < threshold_in:
            best_feature = new_pval.idxmin()
            included.append(best_feature)
            changed = True
            if verbose:
                print('Add  {:30} with p-value {:.6}'.format(best_feature, best_pval))
            
            # ------ Backward selection ------
            while True:
                back_changed = False
                model = learner(y, sm.add_constant(pd.DataFrame(X[included])), **kwargs_model).fit(**kwargs_fit)
                # use all coefs except intercept
                pvalues = model.pvalues.iloc[1:]
                worst_pval = pvalues.max() # null if pvalues is empty
                if worst_pval > threshold_out:
                    worst_feature = pvalues.idxmax()
                    if worst_feature in drop_history:
                        changed = False # escape the forward/backward selection
                        if verbose:
                            print('Variable "{:30}" already dropped once, escaping adding/dropping cycle.'.format(worst_feature))
                    else: 
                        back_changed = True
                        included.remove(worst_feature)
                        drop_history.append(worst_feature)
                        if verbose:
                            print('Drop {:30} with p-value {:.6}'.format(worst_feature, worst_pval))
                if not back_changed:
                    break
        
        if not changed:
            model = learner(y, sm.add_constant(pd.DataFrame(X[included])), **kwargs_model).fit(**kwargs_fit)
            return model, included


def logistic_regression(
    data, 
    y=None,
    y_name=None,
    y_values=None,
    col_drop=None, 
    cv_train=5, 
    cv_adapt=True, 
    cv_max=10, 
    l1_ratios_list='auto', 
    split_train_test=True,
    test_size=0.25,
    compare_null_model=True,
    patient_data=None,
    dir_save=None,
    plot_coefs=True,
    save_plot_coefs=False,
    save_coefs=False,
    save_scores=False,
    save_preds=False,
    plot_confusion_matrix=True,
    save_confusion_matrix=False,
    plot_ROC_curve=False,
    save_ROC_curve=True,
    display_nsamples=True,
    str_prefix='',
    figsize=(8, 8),
    verbose=1,
    ):
    """
    Train logistic regression models looking for the best hyperparameters
    for the ElasticNet penalization, and dislay or save results and models.

    Parameters
    ----------
    data : DataFrame
        Table containing predictive variables.
    y : array_like, optional
        Response / target variable if it is not included in `data`.
    y_name : str, optional
        If `y` is not provided, it is used to extract the response from `data`.
    y_values : list, optional
        List of accepted conditions to extract observations
        If provided, the fist value is set to zero and the second is set to one for prediction.
    col_drop : iterable, optional
        Columns to ignore in `data`

    Returns
    -------
    models : dict
        Record of scikit-learn's models and their associated performance and
        coefficients for each l1 ratios list.
    
    Example
    -------
    >>> col_drop = ['Patients', 'Spots']
    >>> y_name = 'Groups'
    """

    # Elasticnet logistic regression
    # l1_ratio = 0 the penalty is an L2 penalty (Ridge)
    # l1_ratio = 1 the penalty is an L1 penalty (Lasso)

    # Test either one of those combinations
    if l1_ratios_list == 'auto':
        l1_ratios_list = [
            ['default', [0.5]],
            ['naive', np.linspace(0, 1, 21)],           # naive param grid
            ['advised', [.1, .5, .7, .9, .95, .99, 1]], # advised in scikit-learn documentation
        ]

    score_labels = [
        'ROC AUC', # Receiver Operating Characteristic Area Under the Curve
        'AP',      # Average Precision
        'MCC',     # Matthews Correlation Coefficient
    ]

    # /!\ not related to `X = obj[aggreg_vars].values`
    if y is None:
        X, y = extract_X_y(data, y_name, y_values)

    X = data.reset_index()
    for col in col_drop:
        if col in X.columns:
            X.drop(columns=col, inplace=True)
    # # select groups
    X = X.drop(columns=[y_name])
    var_idx = X.columns

    start = time()

    models = dict()
    for l1_name, l1_ratios in l1_ratios_list:

        if split_train_test:
            # stratify train / test by response
            np.random.seed(0)
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, 
                test_size=test_size, 
                random_state=0, 
                shuffle=True, 
            )
        else:
            X_train = X
            X_test = X
            y_train = y
            y_test = y
        test_index = X_test.index
        # Standardize data to give same weight to regularization
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)

        if patient_data is not None:
            cv = GroupKFold(n_splits=cv_train)
            import sklearn
            sklearn.set_config(enable_metadata_routing=True)
            groups=patient_data

            np.random.seed(0)
            clf = linear_model.LogisticRegressionCV(
                cv=cv,
                Cs=20, 
                penalty='elasticnet', 
                # scoring='neg_log_loss', 
                scoring='roc_auc', 
                solver='saga', 
                l1_ratios=l1_ratios,
                max_iter=10000,
                n_jobs=-1,  # or n_jobs-1 to leave one core available
            )
            clf.fit(X, y, groups=groups)
            training_succeeded = not np.all(clf.coef_ == 0)
            sklearn.set_config(enable_metadata_routing=False)
        else:
            training_succeeded = False
            cv_used = cv_train
            while not training_succeeded and cv_used <= cv_max:
                np.random.seed(0)
                clf = linear_model.LogisticRegressionCV(
                    cv=cv_used,
                    Cs=20, 
                    penalty='elasticnet', 
                    # scoring='neg_log_loss', 
                    scoring='roc_auc', 
                    solver='saga', 
                    l1_ratios=l1_ratios,
                    max_iter=10000,
                    n_jobs=-1,  # or n_jobs-1 to leave one core available
                )
                clf = clf.fit(X_train, y_train)
                training_succeeded = not np.all(clf.coef_ == 0)
                if not training_succeeded:
                    if cv_adapt:
                        cv_used += 1
                        print(f"        training failed, trying with cv = {cv_used}")
                    else:
                        print(f"        training failed")
                        break
        
        models[l1_name] = {'model': clf}

        if training_succeeded:
            if patient_data is not None:
                # Predictions using group-aware CV
                y_pred_proba = y.copy()
                y_pred_proba.iloc[:] = 0
                y_pred = y.copy()
                y_pred.iloc[:] = 0
                for train_idx, test_idx in cv.split(X, y, groups):
                    sklearn.set_config(enable_metadata_routing=True)
                    clf_fold = linear_model.LogisticRegressionCV(
                        cv=cv,
                        Cs=[clf.C_[0]],
                        penalty="elasticnet",
                        solver="saga",
                        l1_ratios=l1_ratios,
                        scoring="roc_auc",
                        max_iter=10000,
                        n_jobs=-1
                    )

                    clf_fold.fit(X.loc[train_idx, :], y[train_idx], groups=groups[train_idx])
                    y_pred_proba.loc[test_idx] = clf_fold.predict_proba(X.loc[test_idx, :])[:, 1]
                    y_pred.loc[test_idx] = clf.predict(X.loc[test_idx, :])
                    sklearn.set_config(enable_metadata_routing=False)

            else:
                y_pred_proba = clf.predict_proba(X_test)[:, 1]
                y_pred = clf.predict(X_test)

            score = {
                'ROC AUC': metrics.roc_auc_score(y_test, y_pred_proba),
                'AP' : metrics.average_precision_score(y_test, y_pred_proba),
                'MCC': metrics.matthews_corrcoef(y_test, y_pred),
            }
            if score['ROC AUC'] <= 0.5:
                compare_null_model = False

            # Save model coefficients and plots
            l1_ratio = np.round(clf.l1_ratio_[0], decimals=4)
            C = np.round(clf.C_[0], decimals=4)

            coef = pd.DataFrame({'coef': clf.coef_.flatten()}, index=var_idx)
            coef['abs coef'] = coef['coef'].abs()
            coef = coef.sort_values(by='abs coef', ascending=False)
            coef['% total'] = coef['abs coef'] / coef['abs coef'].sum()
            coef['cum % total'] = coef['% total'].cumsum()
            coef['coef OR'] = np.exp(coef['coef'])
            nb_coef = coef.shape[0]
            if save_coefs:
                coef.to_csv(dir_save / f"LogisticRegressionCV_coefficients.csv")
        
            fpr, tpr, roc_thresholds = metrics.roc_curve(y_test, y_pred_proba)
            j_scores = tpr - fpr  # Youden's J = sensitivity - (1 - specificity)
            best_roc_threshold = roc_thresholds[np.argmax(j_scores)]
            roc_auc = metrics.auc(fpr, tpr)
            y_pred = (y_pred_proba >= best_roc_threshold).astype(int)

            preds = pd.DataFrame(data={'y_pred_proba': y_pred_proba,
                                        'y_pred': y_pred,
                                        'y_test': np.array(y_test)},
                                    index=test_index)
            models[l1_name]['preds'] = preds
            models[l1_name]['l1_ratio'] = l1_ratio
            models[l1_name]['C'] = C
            models[l1_name]['best_roc_threshold'] = best_roc_threshold
            if save_preds:
                preds.to_csv(dir_save / f'{str_prefix}logistic_regression_predictions_{l1_name}.csv')
            
            if plot_coefs:
                nb_coef_plot = min(20, nb_coef)
                labels = coef.index[:nb_coef_plot]

                fig, ax = plt.subplots(figsize=(nb_coef_plot, 6))
                ax = coef.loc[labels, 'coef'].to_frame().plot.bar(ax=ax, color='#a6a6a6')
                ax.hlines(y=0, xmin=0, xmax=nb_coef_plot-1, colors='gray', linestyles='dashed')
                ticks_pos = np.linspace(start=0, stop=nb_coef_plot-1, num=nb_coef_plot)
                # ticks_label = np.round(ticks_label, decimals=2)
                ax.set_xticks(ticks_pos);
                # ax.set_xticklabels(ticks_label)
                ax.set_xticklabels(labels, rotation=45, ha='right');
                ax.set_xlabel('variables')
                ax.set_ylabel('coef')
                ax.set_title(f" l1_ratio {l1_ratio}, C {C}, AUC {score['ROC AUC']:.3f}")
                if save_plot_coefs:
                    fig.savefig(
                        dir_save / f"{str_prefix}logistic_regression_coefficients_grid-{l1_name}.jpg", 
                        bbox_inches='tight', 
                        facecolor='white', 
                        dpi=150,
                        )

            if plot_ROC_curve:
                fig_roc, ax_roc = plt.subplots(figsize=figsize)
                if display_nsamples:
                    add_str = f"\n(n_test_samples={len(y_test)})"
                else:
                    add_str = ''
                ax_roc.plot(fpr, tpr, color='blue', label=f'ROC curve (area = {roc_auc:.3f}){add_str}')
                ax_roc.plot([0, 1], [0, 1], color='gray', linestyle='--')
                ax_roc.legend(loc='best')
                ax_roc.set_xlabel('False Positive Rate')
                ax_roc.set_ylabel('True Positive Rate')
                ax_roc.set_title(f"ROC curve for {l1_name}")
                if save_ROC_curve:
                    fig_roc.savefig(
                        dir_save / f"{str_prefix}logistic_regression_ROC_curve_grid-{l1_name}.jpg", 
                        bbox_inches='tight', 
                        facecolor='white', 
                        dpi=150,
                        )
            
            if plot_confusion_matrix:
                cm = confusion_matrix(y_test, y_pred)

                fig_cm, ax_cm = plt.subplots(figsize=(4, 4))
                sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                            xticklabels=['Pred 0', 'Pred 1'],
                            yticklabels=['True 0', 'True 1'])
                plt.xlabel('Predicted')
                plt.ylabel('Actual')
                plt.title(f'Confusion Matrix (Threshold = {best_roc_threshold:.2f})')
                if save_confusion_matrix:
                    fig_cm.savefig(
                        dir_save / f"{str_prefix}logistic_regression_confusion_matrix_grid-{l1_name}.jpg", 
                        bbox_inches='tight', 
                        facecolor='white', 
                        dpi=150,
                        )
        else:
            score = {
                'ROC AUC': np.nan,
                'AP' : np.nan,
                'MCC': np.nan,
            }
            coef = None
            print(f"        training failed with cv <= {cv_max}")

        if compare_null_model:
            y_shuffled = shuffle(y, random_state=0)

            if split_train_test:
                # stratify train / test by response
                np.random.seed(0)
                X_train, X_test, y_train, y_test = train_test_split(
                    X, y_shuffled, 
                    test_size=test_size, 
                    random_state=0, 
                    shuffle=True, 
                )
            else:
                X_train = X
                X_test = X
                y_train = y_shuffled
                y_test = y_shuffled
            test_index = X_test.index
            # Standardize data to give same weight to regularization
            scaler = StandardScaler()
            X_train = scaler.fit_transform(X_train)
            X_test = scaler.transform(X_test)   

            clf.fit(X_train, y_train)

            y_pred_proba = clf.predict_proba(X_test)[:, 1]
            fpr, tpr, roc_thresholds = metrics.roc_curve(y_test, y_pred_proba)
            j_scores = tpr - fpr  # Youden's J = sensitivity - (1 - specificity)
            best_roc_threshold = roc_thresholds[np.argmax(j_scores)]
            roc_auc = metrics.auc(fpr, tpr)
            y_pred = (y_pred_proba >= best_roc_threshold).astype(int)

            score['ROC AUC Null Model'] = roc_auc
            score['AP Null Model'] = metrics.average_precision_score(y_test, y_pred_proba)
            score['MCC Null Model'] = metrics.matthews_corrcoef(y_test, y_pred)
                
        models[l1_name]['score'] = score
        models[l1_name]['coef'] = coef

        if save_scores:
            scores = pd.DataFrame.from_dict(score, orient='index')
            scores.to_csv(dir_save / f'{str_prefix}logistic_regression_scores_grid-{l1_name}.csv')

    end = time()
    duration = end - start
    if verbose > 0:
        print(f"Training took {duration:.3f}s")

    return models


def train_XGBoost(
    data: pd.DataFrame, 
    y: Iterable = None,
    ) -> 'xgboost.core.Booster':
    """
    Train an XGBoost model.

    Parameters
    ----------
    data : DataFrame
        Table containing predictive variables.
    y : array_like, optional
        Response / target variable.

    Returns
    -------
    model : xgboost
        Trained XGBoost model
    """
    # training code here
    pass


# ------ Risk ratios ------

def relative_risk(expo, nonexpo, alpha_risk=0.05):
    """
    Compute the relative risk between exposed and non exposed conditions.
    Diseases is coded as True or 1, healthy is codes as False or 0.
    alpha is the risk, default is 0.05.
    
    Example
    -------
    >>> expo = np.array([1, 1, 0, 0])
    >>> nonexpo = np.array([1, 0, 0, 0])
    >>> relative_risk(expo, nonexpo)
    """
        
    # number of exposed
    Ne = expo.size
    # number of diseased exposed
    De = expo.sum()
    # number of healthy exposed
    He = Ne - De
    # number of non-exposed
    Nn = nonexpo.size
    # number of diseased non-exposed
    Dn = nonexpo.sum()
    # number of healthy non-exposed
    Hn = Nn - Dn
    # relative risk
    RR = (De / Ne) / (Dn / Nn)
    
    # confidence interval
    eff = np.sqrt( He / (De * Ne) + Hn / (Dn + Nn))
    Z_alpha = np.array(stats.norm.interval(1 - alpha_risk, loc=0, scale=1))
    interv = np.exp( np.log(RR) + Z_alpha * eff)
    
    return RR, interv


def make_expo(control, test, filter_obs=None):
    """
    Make arrays of exposed and non-exposed samples from a control
    array defining the exposure (True or 1) and a test array defining
    disease status (True or 1).
    """
    
    # filter missing values
    select = np.logical_and(np.isfinite(control), np.isfinite(test))
    # combine with given selector
    if filter_obs is not None:
        select = np.logical_and(select, filter_obs)
    control = control[select]
    test = test[select]
    control = control.astype(bool)
    test = test.astype(bool)
    
    expo = test[control]
    nonexpo = test[~control]
    return expo, nonexpo


def make_risk_ratio_matrix(data, y_name=None, y_values=None, rows=None, columns=None, 
                           alpha_risk=0.5, col_filters={}):
    """
    Make the matrices of risk ratio and lower and upper bounds
    of confidence intervals.
    
    col_filters is a dictionnary to select observations for a given set of columns.
    the keys are the conditionnal columns, values are dictionaries which keys are either
    'all' to apply selector to all target columns of several taret columns names.
    """
    if y_name is not None:
        X, y = extract_X_y(data, y_name, y_values, binarize=False)
        X[y_name] = y
        data = X
    if rows is None:
        rows = data.columns
    if columns is None:
        columns = data.columns
    N = len(columns)
    rr = pd.DataFrame(data=np.zeros((N, N)), index=columns, columns=columns)
    rr_low = rr.copy()
    rr_high = rr.copy()

    for i in rows:
        for j in columns:
            # i tells what variable is used to define exposure
            # j is used to define disease status
            if i == j:
                rr.loc[i, j], (rr_low.loc[i, j], rr_high.loc[i, j]) = 1, (1, 1)
            else:
                if i in col_filters:
                    if 'all' in col_filters[i]:
                        filter_obs = col_filters[i]['all']
                        expo, nonexpo = make_expo(data[i], data[j], filter_obs=filter_obs)
                    elif j in col_filters[i]:
                        filter_obs = col_filters[i][j]
                        expo, nonexpo = make_expo(data[i], data[j], filter_obs=filter_obs)
                    else:
                        expo, nonexpo = make_expo(data[i], data[j])
                else:
                    expo, nonexpo = make_expo(data[i], data[j])
                rr.loc[i, j], (rr_low.loc[i, j], rr_high.loc[i, j]) = relative_risk(expo, nonexpo, alpha_risk=alpha_risk)
    # significance matrix
    rr_sig = (rr_low > 1) | (rr_high < 1)
    
    return rr, rr_low, rr_high, rr_sig


def aggregate_k_neighbors(X, A, order=1, var_names=None, stat_funcs='default', stat_names='default', var_sep=' ',
                          fast=True, max_memory_mb=512):
    """
    Alias of :func:`make_features_NAS`, kept for backward compatibility. Computes
    statistics on variables aggregated across each node's neighbors (up to
    ``order`` hops, including the node itself) using the CSR adjacency matrix ``A``.
    """
    return make_features_NAS(
        X, A, order=order, var_names=var_names,
        stat_funcs=stat_funcs, stat_names=stat_names, var_sep=var_sep,
        fast=fast, max_memory_mb=max_memory_mb)
