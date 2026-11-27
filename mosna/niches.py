"""
Niches: alternative niche features (STAGATE, SCAN-IT, HMRF), dimensionality
reduction and clustering (CPU or RAPIDS GPU backends), and niches
composition.
"""

from __future__ import annotations

import logging
import numpy as np
import pandas as pd
from pathlib import Path
import joblib
from tqdm import tqdm
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
import composition_stats as cs
from typing import Any, Tuple, Union, Iterable
from multiprocessing import cpu_count
import tysserand as ty
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import anndata as ad
    from numpy.typing import ArrayLike

from ._gpu import _use_gpu_clustering
from ._utils import to_numpy

logger = logging.getLogger(__name__)

__all__ = [
    'make_features_STAGATE',
    'make_features_SCANIT',
    'make_niches_HMRF',
    'aggregate_cell_types',
    'make_niches_composition',
    'make_reducer_name',
    'get_reducer',
    'get_clusterer',
    'relabel_clusters',
    'merge_clusters',
    'merge_clusters_until',
]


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
    A : scipy.sparse.csr_matrix
        CSR adjacency matrix of the network.
    adata : AnnData, optional
        AnnData object holding the data, network and coordinates, built from
        `X`, `coords` and `A` if not provided.
    var_names : list
        Names of variables of X.
    spatial_graph_kwargs : dict, optional
        Arguments of ``scanit.tl.spatial_graph``.
    spatial_representation : dict, optional
        Arguments of ``scanit.tl.spatial_representation``.
    return_anndata : bool
        If True, also return the AnnData object.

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
    ) -> np.ndarray:
    """
    Aggregate cell types in the same order of patients and samples
    IDs as for the Neighbors Aggregation Statistics method.

    Parameters
    ----------
    var_aggreg_samples_info : pd.DataFrame
        Patient and sample IDs of each cell of the aggregated statistics.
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
            logger.info("Loading cell types in correct order")
            cell_types = np.load(path_cell_types, allow_pickle=True)
            return cell_types

    logger.info("Aggregating cell types in correct order")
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
    logger.info(f'Concatenated {cell_types.size} cells')
    
    if save_data:
        if nodes_dir is not None:
            path_cell_types = nodes_dir / file_name
            np.save(path_cell_types, cell_types)
        else:
            logger.warning("Provide `nodes_dir` to save aggregated cell types data.")
    
    return cell_types


def make_niches_composition(var: ArrayLike, niches: ArrayLike, var_label: str = 'variable', normalize: str = 'total') -> pd.DataFrame:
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


def make_reducer_name(
    reducer_type: str,
    n_dimensions: int | None = None,
    n_neighbors: int | None = None,
    metric: str | None = None,
    min_dist: float | None = None,
    ) -> str:
    if reducer_type == 'umap':
        reducer_name = f"reducer-{reducer_type}_dim-{n_dimensions}_nneigh-{n_neighbors}_metric-{metric}_min_dist-{min_dist}"
    elif reducer_type == 'none':
        reducer_name = f"reducer-{reducer_type}"
    return reducer_name


def get_reducer(
    data: pd.DataFrame, 
    data_dir: str | Path, 
    reducer_type: str = 'umap', 
    n_components: int = 2, 
    n_neighbors: int = 15, 
    metric: str = 'manhattan', 
    min_dist: float = 0.0, 
    force_recompute: bool = False,
    save_reduced_coords: bool = True, 
    save_reducer: bool = False,
    return_path_coords: bool = False, 
    random_state: int | None = None, 
    verbose: int = 1,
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
    n_neighbors : int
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
    path_coords = data_dir / "embedding.npy"
    path_reducer = data_dir / "reducer.pkl"
    if path_coords.exists() and not force_recompute:
        if verbose > 0:
            logger.info("Loading reducer object and reduced coordinates")
        embedding = np.load(path_coords)
        reducer = joblib.load(path_reducer) if path_reducer.exists() else None
    else:
        if verbose > 0: 
            logger.info("Computing dimensionality reduction")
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

        if save_reduced_coords:
            # save reduced coordinates
            data_dir.mkdir(parents=True, exist_ok=True)
            np.save(path_coords, embedding, allow_pickle=False, fix_imports=False)
        if save_reducer:
            # save the reducer object
            joblib.dump(reducer, path_reducer)
    
    if return_path_coords:
        return embedding, reducer, path_coords
    return embedding, reducer


def get_clusterer(
        data: pd.DataFrame,
        data_dir: str | Path,
        reducer_type: str = 'umap', 
        n_neighbors: int = 15, 
        metric: str = 'manhattan', 
        min_dist: float = 0.0,
        clusterer_type: str = 'leiden', 
        dim_clust: int = 2, 
        k_cluster: int = 15, 
        resolution: float = 0.005,
        resolution_parameter: float | None = None,
        n_clusters: int | None = None,
        ecg_min_weight: float = 0.05, 
        ecg_ensemble_size: int = 20,
        min_cluster_size: float = 0.001,
        noise_to_cluster: bool = False,
        flavor: str | None = None,
        avoid_neigh_overflow: bool = True,
        force_recompute: bool = False, 
        use_gpu: bool = True,
        random_state: int | None = None,
        save_net_data: bool = True,
        verbose: int = 1,
        ) -> tuple[np.ndarray, Path, int, Any]:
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
    n_neighbors : int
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
    cluster_labels : ndarray
        Cluster label of each observation.
    cluster_dir : Path
        Directory where the clustering results are stored.
    nb_clust : int
        Number of clusters.
    output : DataFrame or object
        For graph-based clusterers ('leiden', 'ecg', 'spectral'), the edges
        table of the knn graph in the reduced space, else the fitted estimator
        (None if it was not saved).

    Example
    -------
    >>> rng = np.random.default_rng(0)
    >>> data = rng.random((800, 4))
    >>> cluster_labels, cluster_dir, nb_clust, G = get_clusterer(data, "test")
    """
    gpu_clustering = _use_gpu_clustering()
    n_neighbors = int(n_neighbors)
    dim_clust = int(dim_clust)
    min_dist = float(min_dist)

    # API compatibility
    if resolution_parameter is not None:
        resolution = float(resolution_parameter)

    if flavor is not None:
        if flavor == 'UTAG':
            logger.warning("flavor 'UTAG' is not implemented yet, it is ignored")
        elif flavor == 'CellCharter':
            reducer_type = 'umap'
            clusterer_type = 'gmm'
            if n_clusters is None:
                n_clusters = 10
    if clusterer_type not in _CLUSTERERS:
        raise ValueError(f"`clusterer_type` must be one of {list(_CLUSTERERS)}, not {clusterer_type!r}")
    k_cluster = int(k_cluster)
    if avoid_neigh_overflow and k_cluster > n_neighbors:
        if verbose > 0:
            logger.info(f'setting k_cluster = {k_cluster} to n_neighbors: {n_neighbors}')
        k_cluster = n_neighbors

    params = {
        'resolution': resolution,
        'n_clusters': n_clusters,
        'ecg_min_weight': ecg_min_weight,
        'ecg_ensemble_size': ecg_ensemble_size,
        'min_cluster_size': min_cluster_size,
        'noise_to_cluster': noise_to_cluster,
        'use_gpu': use_gpu,
        'random_state': random_state,
    }
    cluster_fct, on_graph, name_template = _CLUSTERERS[clusterer_type]
    if clusterer_type in ('spectral', 'gmm'):
        assert n_clusters is not None, f"`n_clusters` is needed by the {clusterer_type} clusterer"
    elif clusterer_type == 'hdbscan':
        assert min_cluster_size is not None, "`min_cluster_size` is needed by the hdbscan clusterer"

    reducer_name = make_reducer_name(reducer_type, dim_clust, n_neighbors, metric, min_dist)
    reducer_dir = Path(data_dir) / reducer_name
    if on_graph:
        cluster_dir = reducer_dir / f"clusterer-{clusterer_type}_n_neighbors-{k_cluster}"
        # knn network in reduced space, common to several clustering methods
        reduced_net_path = reducer_dir / f'edges_n_neighbors-{k_cluster}.parquet'
    else:
        cluster_dir = reducer_dir / f"clusterer-{clusterer_type}"
    cluster_dir.mkdir(parents=True, exist_ok=True)
    clusterer_name = name_template.format(**params)
    labels_path = cluster_dir / f'{clusterer_name}_labels.npy'
    estimator_path = cluster_dir / f'{clusterer_name}_estimator.joblib'

    if labels_path.exists() and not force_recompute:
        # load clustered data, and the knn network or the estimator
        if verbose > 0:
            logger.info("Loading clusterer object and cluster labels")
        cluster_labels = np.load(labels_path)
        nb_clust = len(np.unique(cluster_labels))
        if verbose > 0:
            logger.info(f"There are {nb_clust} clusters")
        if on_graph:
            output = _read_edges(reduced_net_path, gpu_clustering) if reduced_net_path.exists() else None
        else:
            output = joblib.load(estimator_path) if estimator_path.exists() else None
        return cluster_labels, cluster_dir, nb_clust, output

    # get the embedding of data
    embedding, _ = get_reducer(
        data, data_dir, reducer_type, dim_clust, n_neighbors,
        metric, min_dist, random_state=random_state, verbose=verbose)
    if verbose > 0:
        logger.info("Performing clustering")
    if on_graph:
        G, output = _knn_graph(embedding, k_cluster, reduced_net_path, gpu_clustering, verbose)
        cluster_labels = cluster_fct(G, embedding, gpu_clustering, verbose, **params)
    else:
        cluster_labels, output = cluster_fct(embedding, gpu_clustering, verbose, **params)
    # make sure cluster_labels is numpy array
    cluster_labels = to_numpy(cluster_labels)
    nb_clust = len(np.unique(cluster_labels))
    if verbose > 0:
        logger.info(f"Found {nb_clust} clusters")
    np.save(labels_path, cluster_labels, allow_pickle=False)
    if save_net_data:
        if on_graph:
            output.to_parquet(reduced_net_path)
        else:
            joblib.dump(output, estimator_path)
    return cluster_labels, cluster_dir, nb_clust, output


# ------ clustering backends of get_clusterer ------
# Graph-based clusterers take the knn graph of the embedding (igraph on CPU,
# cugraph on GPU) and return cluster labels; the other ones take the embedding
# and return cluster labels and the fitted estimator.

def _read_edges(path, gpu_clustering):
    if gpu_clustering:
        import cudf
        return cudf.read_parquet(path)
    return pd.read_parquet(path)


def _knn_graph(embedding, k_cluster, reduced_net_path, gpu_clustering, verbose):
    """Load or build the knn graph of the embedding, returns the graph and its edges table."""
    if reduced_net_path.exists():
        if verbose > 1:
            logger.info('loading knn graph')
        edges = _read_edges(reduced_net_path, gpu_clustering)
        A_knn = None
    else:
        if verbose > 1:
            logger.info('building knn graph')
        # from the UMAP documentation: "By default UMAP embeds data into
        # Euclidean space", so the clusterer uses the Euclidean metric
        A_knn = ty.build_knn(embedding, k=k_cluster, metric='euclidean')
        pairs = ty.csr_to_edge_pairs(A_knn)
        # dummy weights
        edges_np = np.hstack((pairs, np.ones((len(pairs), 1)))).astype(np.int32)
        if gpu_clustering:
            import cudf
            edges = cudf.DataFrame(edges_np, columns=['src', 'dst', 'weight'])
        else:
            edges = pd.DataFrame(edges_np, columns=['src', 'dst', 'weight'])

    if gpu_clustering:
        import cugraph
        G = cugraph.Graph()
        G.from_cudf_edgelist(edges, source='src', destination='dst', edge_attr='weight', renumber=False)
    else:
        if A_knn is None:
            A_knn = ty.vectors_to_csr(edges[['src', 'dst']].values, n_nodes=len(embedding))
        G = ty.to_iGraph(A_knn)
    return G, edges


def _cluster_leiden(G, embedding, gpu_clustering, verbose, resolution, **params):
    if gpu_clustering:
        import cugraph
        if verbose > 1:
            logger.info("performing leiden clustering on GPU")
        partition, _ = cugraph.leiden(G, max_iter=100, resolution=resolution)
        return partition['partition'].values
    import leidenalg as la
    if verbose > 1:
        logger.info("performing leiden clustering on CPU")
    partition = la.find_partition(G, la.RBConfigurationVertexPartition,
                                  resolution_parameter=resolution, seed=0)
    return np.array(partition.membership)


def _cluster_ecg(G, embedding, gpu_clustering, verbose, ecg_min_weight, ecg_ensemble_size, **params):
    if not gpu_clustering:
        raise RuntimeError('ecg clustering requires the cugraph library')
    import cugraph
    if verbose > 1:
        logger.info("performing ECG clustering on GPU")
    partition = cugraph.ecg(G, min_weight=ecg_min_weight, ensemble_size=ecg_ensemble_size)
    if isinstance(partition, tuple):
        # recent cugraph versions also return the modularity
        partition = partition[0]
    return partition['partition'].values


def _cluster_spectral(G, embedding, gpu_clustering, verbose, n_clusters, **params):
    if gpu_clustering:
        import cugraph
        if verbose > 1:
            logger.info("performing spectral clustering on GPU")
        partition = cugraph.spectralBalancedCutClustering(G, n_clusters)
        return partition['cluster'].values
    from sklearn.cluster import SpectralClustering
    if verbose > 1:
        logger.info("performing spectral clustering on CPU")
    return SpectralClustering(n_clusters=n_clusters, assign_labels='discretize',
                              random_state=0).fit_predict(embedding)


def _cluster_hdbscan(embedding, gpu_clustering, verbose, min_cluster_size, noise_to_cluster, **params):
    if gpu_clustering:
        from cuml import HDBSCAN
        from cuml.cluster.hdbscan import all_points_membership_vectors
        args_clust = {}
    else:
        from hdbscan import HDBSCAN, all_points_membership_vectors
        args_clust = {'core_dist_n_jobs': cpu_count()}
    if min_cluster_size < 1:
        min_cluster_size = int(min_cluster_size * len(embedding))

    if noise_to_cluster:
        # assign noise points to their most likely cluster
        clusterer = HDBSCAN(min_cluster_size=min_cluster_size, min_samples=None,
                            prediction_data=True, **args_clust)
        clusterer.fit(embedding)
        soft_clusters = all_points_membership_vectors(clusterer)
        if len(soft_clusters.shape) > 1:
            cluster_labels = soft_clusters.argmax(axis=1)
        else:
            cluster_labels = soft_clusters
    else:
        clusterer = HDBSCAN(min_cluster_size=min_cluster_size, min_samples=1, **args_clust)
        clusterer.fit(embedding)
        cluster_labels = clusterer.labels_
    return cluster_labels, clusterer


def _cluster_gmm(embedding, gpu_clustering, verbose, n_clusters, use_gpu, **params):
    from torchgmm.bayes import GaussianMixture
    if use_gpu:
        if verbose > 1:
            logger.info("performing GMM clustering on GPU")
        clusterer = GaussianMixture(n_clusters, trainer_params=dict(accelerator='gpu', devices=1))
    else:
        if verbose > 1:
            logger.info("performing GMM clustering on CPU")
        clusterer = GaussianMixture(n_clusters)
    embedding = embedding.astype(np.float32)
    clusterer.fit(embedding)
    return np.array(clusterer.predict(embedding)), clusterer


# clusterer_type: (function, clusters the knn graph, file name of results)
_CLUSTERERS = {
    'leiden': (_cluster_leiden, True, "leiden_resolution-{resolution}"),
    'ecg': (_cluster_ecg, True, "ecg_min_weight-{ecg_min_weight}_ensemble_size-{ecg_ensemble_size}"),
    'spectral': (_cluster_spectral, True, "spectral_n_clusters-{n_clusters}"),
    'hdbscan': (_cluster_hdbscan, False, "hdbscan_min_cluster_size-{min_cluster_size}_noise_to_cluster-{noise_to_cluster}"),
    'gmm': (_cluster_gmm, False, "gmm_n_clusters-{n_clusters}"),
}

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
            logger.info(f'cluster {cluster_ids[smallest_id]} merged with cluster {closest_cluster}')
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
                logger.info('no further merging can occur')
        else:
            bins = np.unique(clusters)
            if cond_n_clust is not None and len(bins) <= cond_n_clust:
                keep_merging = False
                if verbose > 0:
                    logger.info(f'maximum number of clusters {cond_n_clust} reached')
    if relabel_clusters_ids:
        clusters = relabel_clusters(clusters)
    return clusters
