"""
Screening of NAS and niches parameters against clinical outcomes.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from itertools import product
from pathlib import Path
from typing import Iterable, Union

import colorcet as cc
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import tysserand as ty
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

from .models import _first_value, logistic_regression
from .niches import get_clusterer, make_niches_composition
from .plotting import plot_heatmap
from .survival import surv_col_to_numpy

logger = logging.getLogger(__name__)

__all__ = [
    'screen_nas_parameters',
    'plot_screened_parameters',
]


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
    covariates: Iterable = None,
    strata: str = None,
    drop_nan: bool = True,
    split_train_test: bool = True,
    cv_train: int = 5,
    cv_adapt: bool = True,
    cv_max: int = 10,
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
) -> pd.DataFrame | None:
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
    plot_heatmap, plot_alphas, plot_best_model_coefs : bool
        Plot the niches composition heatmaps of the best binary models, the
        concordance index vs alpha and the coefficients of the best survival
        models. Figures are not displayed, they are saved in a sub-directory
        of `dir_save_interm` named after the clustering parameters, then closed.
    """

    assert pred_type in ('binary', 'survival'), "`pred_type` must be 'binary' or 'survival'"
    assert predict_key in ('sample', 'patient'), "`predict_key` must be 'sample' or 'patient'"

    columns, col_types = _screening_columns(pred_type)
    if dir_save_interm is None:
        model_name = 'LogReg' if pred_type == 'binary' else 'CoxPH'
        dir_save_interm = sof_dir / f'search_{model_name}_on_{predict_key}'
        dir_save_interm.mkdir(parents=True, exist_ok=True)

    aggregated_path = dir_save_interm / 'all_models.parquet'
    if not recompute:
        all_models = _load_screening_results(dir_save_interm, aggregated_path, col_types, verbose)
        if all_models is not None:
            return all_models

    # if no intermediate file was found or if recompute:
    if verbose > 0:
        logger.info('searching hyperparameters')
    if var_aggreg is None:
        logger.warning('To search for the best NAS models, please provide `var_aggreg`.')
        return
    if var_aggreg_samples_info is None:
        logger.warning(
            'To search for the best NAS models, please provide `var_aggreg_samples_info`.'
        )
        return

    grid = _ScreeningGrid.from_args(
        iter_reducer_type,
        iter_dim_clust,
        iter_n_neighbors,
        iter_metric,
        iter_clusterer_type,
        iter_normalize,
        clust_size_params,
        iter_k_cluster,
    )
    all_cluster_params = list(grid.cluster_params())
    if show_progress:
        all_cluster_params = tqdm(all_cluster_params, leave=False)
    model_params = dict(
        group_col=group_col,
        var_label=var_label,
        duration_col=duration_col,
        event_col=event_col,
        split_train_test=split_train_test,
        cv_train=cv_train,
        cv_adapt=cv_adapt,
        cv_max=cv_max,
        n_jobs_gridsearch=n_jobs_gridsearch,
        verbose=verbose,
    )
    plot_params = dict(
        plot_heatmap=plot_heatmap,
        plot_alphas=plot_alphas,
        plot_best_model_coefs=plot_best_model_coefs,
        min_score_plot=min_score_plot,
    )

    all_models = []
    for cluster_params, clust_size_param in all_cluster_params:
        str_cluster = '_'.join([str(key) + '-' + str(val) for key, val in cluster_params.items()])
        if verbose > 1:
            logger.info(str_cluster)
        niches, cluster_dir, _, _ = get_clusterer(
            var_aggreg, sof_dir, verbose=verbose, **cluster_params
        )
        n_clusters = len(np.unique(niches))
        if n_clusters < min_cluster_pred:
            continue
        for normalize in grid.normalize:
            str_params = str_cluster + f'_normalize-{normalize}'
            results_path = dir_save_interm / f'{str_params}.parquet'
            if results_path.exists() and not recompute:
                if verbose > 2:
                    logger.info(f'load {results_path.stem}')
                new_model = pd.read_parquet(results_path)
            else:
                results = _NAN_RESULTS[pred_type].copy()
                if train_model and n_clusters < max_cluster_pred:
                    if verbose > 2:
                        logger.info(f'compute {results_path.stem}')
                    df_surv, exo_vars = _niches_composition_table(
                        status_pred,
                        var_aggreg_samples_info,
                        niches,
                        predict_key,
                        var_label,
                        normalize,
                        drop_nan,
                    )
                    figures_dir = None
                    if plot_heatmap or plot_alphas or plot_best_model_coefs:
                        figures_dir = _figures_dir(dir_save_interm, cluster_dir)
                    if pred_type == 'binary':
                        results = _screen_binary_model(
                            df_surv,
                            exo_vars,
                            str_params,
                            figures_dir,
                            **model_params,
                            **plot_params,
                        )
                    else:
                        results = _screen_survival_model(
                            df_surv,
                            exo_vars,
                            str_params,
                            figures_dir,
                            **model_params,
                            **plot_params,
                        )
                new_model = [
                    cluster_params['dim_clust'],
                    cluster_params['n_neighbors'],
                    cluster_params['metric'],
                    cluster_params['clusterer_type'],
                    cluster_params['k_cluster'],
                    clust_size_param,
                    n_clusters,
                    normalize,
                ] + list(results.values())
                new_model = pd.DataFrame(data=np.array(new_model).reshape((1, -1)), columns=columns)
                new_model = new_model.astype(col_types)
                new_model.to_parquet(results_path)
            all_models.append(new_model.values.ravel())

    all_models = pd.DataFrame(all_models, columns=columns)
    all_models = all_models.astype(col_types)
    all_models.to_parquet(aggregated_path)
    return all_models


# ------ helpers of screen_nas_parameters ------

_L1_RATIOS = [0.1, 0.5, 0.7, 0.9, 0.95, 0.99, 1]
_MIN_ALPHA = 0.001
# results of a model, in the order of the screening table columns, before training
_NAN_RESULTS = {
    'binary': {
        'l1_ratio': np.nan,
        'alpha': np.nan,
        'score_roc_auc': np.nan,
        'score_ap': np.nan,
        'score_mcc': np.nan,
    },
    'survival': {'l1_ratio': np.nan, 'alpha': np.nan, 'n_coeffs': np.nan, 'score': np.nan},
}
_DEFAULT_CLUST_SIZE_PARAMS = {
    'spectral': {'clust_size_param_name': 'n_clusters', 'iter_clust_size_param': range(3, 20)},
    'leiden': {
        'clust_size_param_name': 'resolution',
        'iter_clust_size_param': [0.1, 0.03, 0.01, 0.003, 0.001],
    },
    'hdbscan': {'clust_size_param_name': 'min_cluster_size', 'iter_clust_size_param': [50, 200]},
    'ecg': {'clust_size_param_name': 'ecg_ensemble_size', 'iter_clust_size_param': [5, 10, 15, 20]},
    'gmm': {'clust_size_param_name': 'n_clusters', 'iter_clust_size_param': range(3, 20)},
}


@dataclass(frozen=True)
class _ScreeningGrid:
    """Grid of dimensionality reduction, clustering and normalization
    parameters screened by :func:`screen_nas_parameters`."""

    reducer_type: list = field(default_factory=lambda: ['umap'])
    dim_clust: list = field(default_factory=lambda: [2, 3, 4, 5])
    n_neighbors: list = field(default_factory=lambda: [15, 45, 75, 100, 200])
    metric: list = field(default_factory=lambda: ['manhattan', 'euclidean', 'cosine'])
    clusterer_type: list = field(
        default_factory=lambda: ['hdbscan', 'spectral', 'ecg', 'leiden', 'gmm']
    )
    normalize: list = field(default_factory=lambda: ['total', 'niche', 'obs', 'clr', 'niche&obs'])
    clust_size_params: dict = field(default_factory=lambda: dict(_DEFAULT_CLUST_SIZE_PARAMS))
    k_cluster: list = None  # defaults to n_neighbors

    @classmethod
    def from_args(
        cls,
        reducer_type,
        dim_clust,
        n_neighbors,
        metric,
        clusterer_type,
        normalize,
        clust_size_params,
        k_cluster,
    ):
        """Grid from the ``iter_*`` arguments, None values take the defaults."""
        args = dict(
            reducer_type=reducer_type,
            dim_clust=dim_clust,
            n_neighbors=n_neighbors,
            metric=metric,
            clusterer_type=clusterer_type,
            normalize=normalize,
            clust_size_params=clust_size_params,
            k_cluster=k_cluster,
        )
        return cls(**{key: val for key, val in args.items() if val is not None})

    def cluster_params(self):
        """Yield the parameters of each screened clustering, for
        :func:`get_clusterer`, and the value of its cluster size parameter."""
        k_cluster = self.n_neighbors if self.k_cluster is None else self.k_cluster
        for reducer_type in self.reducer_type:
            dim_clusts = [0] if reducer_type == 'none' else self.dim_clust
            for dim_clust, n_neighbors, metric in product(
                dim_clusts, self.n_neighbors, self.metric
            ):
                # avoid clustering given more neighbors than what was used for dim reduction
                k_cluster_used = [x for x in k_cluster if x <= n_neighbors]
                for k_clust, clusterer_type in product(k_cluster_used, self.clusterer_type):
                    size_params = self.clust_size_params[clusterer_type]
                    for clust_size_param in size_params['iter_clust_size_param']:
                        cluster_params = {
                            'reducer_type': reducer_type,
                            'n_neighbors': n_neighbors,
                            'metric': metric,
                            'min_dist': 0.0,
                            'clusterer_type': clusterer_type,
                            'dim_clust': dim_clust,
                            'k_cluster': k_clust,
                            size_params['clust_size_param_name']: clust_size_param,
                        }
                        yield cluster_params, clust_size_param


def _screening_columns(pred_type):
    """Columns and their types of the table of screened models."""
    col_types = {
        'dim_clust': int,
        'n_neighbors': int,
        'metric': 'category',
        'clusterer_type': 'category',
        'k_cluster': int,
        'clust_size_param': float,
        'n_clusters': int,
        'normalize': 'category',
        'l1_ratio': float,
        'alpha': float,
    }
    if pred_type == 'binary':
        col_types.update({'score_roc_auc': float, 'score_ap': float, 'score_mcc': float})
    else:
        col_types.update({'n_coeffs': int, 'score': float})
    return list(col_types), col_types


def _load_screening_results(dir_save_interm, aggregated_path, col_types, verbose):
    """Screening results already computed, aggregated or per model, if any."""
    if aggregated_path.exists():
        if verbose > 0:
            logger.info('Load NAS hyperparameters search results')
        return pd.read_parquet(aggregated_path)
    if verbose > 0:
        logger.info('Aggregate NAS hyperparameters search results')
    all_models = [pd.read_parquet(file_path) for file_path in dir_save_interm.glob('*.parquet')]
    if len(all_models) == 0:
        return None
    col_types = dict(col_types)
    # compatibility with older version:
    if 'k_cluster' not in all_models[0].columns:
        del col_types['k_cluster']
        if verbose > 1:
            logger.info('Loading older version of models, `k_cluster` was not recorded')
    all_models = pd.concat(all_models, axis=0).astype(col_types)
    all_models.index = np.arange(len(all_models))
    return all_models


def _niches_composition_table(
    status_pred, var_aggreg_samples_info, niches, predict_key, var_label, normalize, drop_nan
):
    """Clinical data joined with the niches composition of each sample or
    patient, and the names of the composition variables."""
    counts = make_niches_composition(
        var_aggreg_samples_info[predict_key], niches, var_label=var_label, normalize=normalize
    )
    counts.index = counts.index.astype(status_pred.index.dtype)
    exo_vars = counts.columns.astype(str).tolist()
    df_surv = pd.concat([status_pred, counts], axis=1, join='inner').fillna(0)
    df_surv.columns = df_surv.columns.astype(str)
    df_surv.index.name = var_label
    if drop_nan:
        df_surv = df_surv.dropna(axis=0)
    return df_surv, exo_vars


def _screen_binary_model(
    df_surv,
    exo_vars,
    str_params,
    figures_dir,
    group_col,
    var_label,
    split_train_test,
    cv_train,
    cv_adapt,
    cv_max,
    plot_heatmap,
    min_score_plot,
    verbose,
    **kwargs,
):
    """Train logistic regressions of a binary response on the niches
    composition, returns the hyperparameters and scores of the best one."""
    models = logistic_regression(
        df_surv[exo_vars + [group_col]],
        y_name=group_col,
        col_drop=[var_label],
        cv_train=cv_train,
        cv_adapt=cv_adapt,
        cv_max=cv_max,
        plot_coefs=False,
        plot_confusion_matrix=False,
        split_train_test=split_train_test,
        compare_null_model=False,
        verbose=0,
    )
    scores = {
        metric: np.nanmax([model['score'][metric] for model in models.values()])
        for metric in ['ROC AUC', 'AP', 'MCC']
    }
    if verbose > 2:
        for metric, score in scores.items():
            logger.info(f'score {metric}: {score:.3f}')
    best_model = list(models.values())[
        np.argmax([model['score']['ROC AUC'] for model in models.values()])
    ]

    if plot_heatmap and scores['ROC AUC'] >= min_score_plot:
        _save_screening_heatmaps(
            df_surv[exo_vars + [group_col]].reset_index(),
            var_label,
            group_col,
            figures_dir,
            str_params,
            scores['ROC AUC'],
        )
    return {
        'l1_ratio': _first_value(best_model['model'].l1_ratio_),
        'alpha': _first_value(best_model['model'].C_),
        'score_roc_auc': scores['ROC AUC'],
        'score_ap': scores['AP'],
        'score_mcc': scores['MCC'],
    }


def _save_screening_heatmaps(data, var_label, group_col, figures_dir, str_params, score_roc_auc):
    """Save heatmaps of the niches composition, raw and z-scored by column.
    A failing heatmap (like the clustering of constant columns) doesn't
    stop the screening."""
    for z_score, suffix in [(False, ''), (1, '_col_zscored')]:
        figname = f"biclustering_{str_params}_roc_auc-{score_roc_auc:.3f}{suffix}.jpg"
        try:
            g = plot_heatmap(
                data,
                obs_labels=var_label,
                group_var=group_col,
                groups=[0, 1],
                figsize=(10, 10),
                z_score=z_score,
                cmap=sns.color_palette("Reds", as_cmap=True),
            )
        except (ValueError, FloatingPointError) as e:
            logger.warning(f'heatmap {figname} failed: {e}')
            continue
        g.savefig(figures_dir / figname, dpi=150)
        plt.close(g.figure)


def _screen_survival_model(
    df_surv,
    exo_vars,
    str_params,
    figures_dir,
    duration_col,
    event_col,
    n_jobs_gridsearch,
    plot_alphas,
    plot_best_model_coefs,
    verbose,
    **kwargs,
):
    """Train Coxnet survival models on the niches composition, returns the
    hyperparameters, number of non-null coefficients and concordance index
    of the best one."""
    from sksurv.linear_model import CoxnetSurvivalAnalysis

    Xt = df_surv[exo_vars]
    Xt.columns = Xt.columns.astype(str)
    y = surv_col_to_numpy(df_surv, event_col, duration_col)

    # search the best Coxnet model for each l1 ratio
    models, scores, all_cv_results = [], [], []
    for l1_ratio in _L1_RATIOS:
        if verbose > 1:
            logger.info(f'l1_ratio: {l1_ratio}')
        try:
            coxnet_pipe = make_pipeline(
                StandardScaler(),
                CoxnetSurvivalAnalysis(l1_ratio=l1_ratio, alpha_min_ratio=_MIN_ALPHA, max_iter=100),
            )
            coxnet_pipe.fit(Xt, y)
            estimated_alphas = coxnet_pipe.named_steps["coxnetsurvivalanalysis"].alphas_

            cv = KFold(n_splits=5, shuffle=True, random_state=0)
            gcv = GridSearchCV(
                make_pipeline(StandardScaler(), CoxnetSurvivalAnalysis(l1_ratio=l1_ratio)),
                param_grid={"coxnetsurvivalanalysis__alphas": [[v] for v in estimated_alphas]},
                cv=cv,
                error_score=0.5,
                n_jobs=n_jobs_gridsearch,
            ).fit(Xt, y)
            best_model = gcv.best_estimator_.named_steps["coxnetsurvivalanalysis"]
            models.append(best_model)
            scores.append(best_model.score(Xt, y))
            all_cv_results.append(pd.DataFrame(gcv.cv_results_))
        except Exception as e:
            logger.warning(f'Coxnet training failed with l1_ratio {l1_ratio}: {e}')

    results = _NAN_RESULTS['survival'].copy()
    if len(scores) == 0:
        return results
    best_score_id = np.argmax(scores)
    best_model = models[best_score_id]
    best_coefs = pd.DataFrame(best_model.coef_, index=Xt.columns, columns=["coefficient"])
    non_zero_coefs = best_coefs.query("coefficient != 0")
    results.update(
        {
            'l1_ratio': best_model.l1_ratio,
            'alpha': best_model.alphas[0],
            'n_coeffs': len(non_zero_coefs),
            # concordance index right-censored
            'score': scores[best_score_id],
        }
    )
    if plot_alphas:
        _save_coxnet_alphas_plot(
            all_cv_results[best_score_id],
            results['alpha'],
            figures_dir / f"alphas_{str_params}.jpg",
        )
    if plot_best_model_coefs:
        title = f"l1_ratio: {results['l1_ratio']}  alpha: {results['alpha']:.3g}  score: {results['score']:.3g}"
        _save_coxnet_coefs_plot(
            non_zero_coefs, title, figures_dir / f"coefficients_{str_params}.jpg"
        )
    return results


def _save_coxnet_alphas_plot(cv_results, best_alpha, path):
    """Save the plot of the concordance index vs the penalization strength."""
    alphas = cv_results.param_coxnetsurvivalanalysis__alphas.map(lambda x: x[0])
    mean = cv_results.mean_test_score
    std = cv_results.std_test_score
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.plot(alphas, mean)
    ax.fill_between(alphas, mean - std, mean + std, alpha=0.15)
    ax.set_xscale("log")
    ax.set_ylabel("concordance index")
    ax.set_xlabel("alpha")
    ax.axvline(best_alpha, c="C1")
    ax.axhline(0.5, color="grey", linestyle="--")
    ax.grid(True)
    fig.savefig(path, bbox_inches='tight', facecolor='white', dpi=150)
    plt.close(fig)


def _save_coxnet_coefs_plot(non_zero_coefs, title, path):
    """Save the bar plot of the non-null coefficients of a Coxnet model."""
    coef_order = non_zero_coefs.abs().sort_values("coefficient").index
    fig, ax = plt.subplots(figsize=(6, 8))
    non_zero_coefs.loc[coef_order].plot.barh(ax=ax, legend=False)
    ax.set_xlabel("coefficient")
    ax.set_title(title)
    ax.grid(True)
    fig.savefig(path, bbox_inches='tight', facecolor='white', dpi=150)
    plt.close(fig)


def _figures_dir(dir_save_interm, cluster_dir):
    """Directory of the figures of a screened clustering, made if needed."""
    dir_save_figures = Path(dir_save_interm).joinpath(*Path(cluster_dir).parts[-2:])
    dir_save_figures.mkdir(parents=True, exist_ok=True)
    return dir_save_figures


def plot_screened_parameters(
    obj: pd.DataFrame,
    cell_pos_cols: list[str],
    cell_type_col: str,
    orders: Iterable[int],
    dim_clusts: Iterable[int],
    processed_dir: Path,
    min_cluster_sizes: Iterable[float],
    filter_samples: Iterable[str] | None = None,
    all_edges: str | None = None,
    sampling: bool | float = False,
    var_type: str | None = None,
    n_neighbors: int = 70,
    downsample: bool = False,
    aggreg_dir: str | Path | None = None,
    load_dir: str | Path | None = None,
    save_dir: str | Path | None = None,
    opt_str: str = '',
) -> None:
    """
    Save, for each screened NAS / HDBSCAN parameters, the histogram of
    clusters and a summary plot of each sample (spatial map of phenotypes and
    of detected areas, UMAP projections). Figures are saved in `save_dir`
    and closed, not displayed.

    Example
    -------
    >>> processed_dir = Path('../data/processed/CODEX_CTCL')
    """

    # from skimage import color

    if var_type is None:
        var_type = 'markers'
    if aggreg_dir is None:
        aggreg_dir = processed_dir / "nas"
    if load_dir is None:
        load_dir = (
            aggreg_dir
            / f"screening_dim_reduc_clustering_nas_on-{var_type}{opt_str}_n_neighbors-{n_neighbors}_downsample-{downsample}"
        )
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
            logger.info("dim_clust: {}".format(dim_clust))
            for min_cluster_size in min_cluster_sizes:
                logger.info("    min_cluster_size: {}".format(min_cluster_size))

                # title = f"hdbscan_on-{var_type}_reducer-umap_nas{opt_str}_order-{order}_n_neighbors-{n_neighbors}_dim_clust-{dim_clust}_min_cluster_size-{min_cluster_size}_sampling-{sampling}"
                title = f"hdbscan_reducer-umap_nas_on-{var_type}{opt_str}_order-{order}_n_neighbors-{n_neighbors}_dim_clust-{dim_clust}_min_cluster_size-{min_cluster_size}_sampling-{sampling}"
                labels_hdbs = np.loadtxt(str(load_dir / title) + '.csv', delimiter=',')

                # Histogram of classes
                fig, ax = plt.subplots()
                class_id, class_count = np.unique(labels_hdbs, return_counts=True)
                ax.bar(class_id, class_count, width=0.8)
                ax.set_title('Clusters histogram')
                title = f"Clusters histogram - on {var_type} - order {order} - dim_clust {dim_clust} - min_cluster_size {min_cluster_size}"
                fig.savefig(str(save_dir / title) + '.png', bbox_inches='tight', facecolor='white')
                plt.close(fig)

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
                    logger.info("        sample: {}".format(sample))
                    select_sample = obj['Patients'] == sample
                    filenames = obj.loc[select_sample, 'FileName'].unique()

                    for filename in filenames:
                        if filter_samples is None or filename in filter_samples:
                            logger.info("            filename: {}".format(filename))
                            select_file = obj['FileName'] == filename
                            select = np.logical_and(select_sample, select_file)

                            # load nodes and build the CSR adjacency matrix
                            if isinstance(all_edges, str):
                                file_path = (
                                    processed_dir / all_edges / f'edges_sample-{filename}.csv'
                                )
                                pairs = pd.read_csv(file_path, dtype=int).values
                                A = ty.vectors_to_csr(pairs, n_nodes=int(select.sum()))
                            else:
                                coords = obj.loc[select, cell_pos_cols].values
                                A = ty.build_delaunay(coords)
                                A = ty.link_solitaries(coords, A, method='knn', min_neighbors=2)
                            # we drop z for the 2D representation
                            coords = obj.loc[select, ['x', 'y']].values

                            # Big summary plot
                            fig, ax = plt.subplots(
                                1, 4, figsize=(int(7 * 4) + 1, 7), tight_layout=False
                            )
                            i = 0
                            ty.plot_network(
                                coords,
                                A,
                                labels=obj.loc[select, 'ClusterName'],
                                cmap_nodes=palette,
                                marker=plots_marker,
                                size_nodes=size_points,
                                ax=ax[0],
                            )
                            ax[i].set_title('Spatial map of phenotypes', fontsize=14)

                            i += 1
                            ax[i].scatter(
                                coords[:, 0],
                                coords[:, 1],
                                c=labels_colors[select],
                                marker=plots_marker,
                                s=size_points,
                            )
                            ax[i].set_title('Spatial map of detected areas', fontsize=14)
                            ax[i].set_aspect('equal')

                            i += 1
                            ax[i].scatter(
                                embed_viz[select, 0],
                                embed_viz[select, 1],
                                c=labels_colors[select],
                                s=5,
                            )
                            ax[i].set_title("HDBSCAN clustering on NAS", fontsize=14)
                            ax[i].set_aspect('equal')

                            i += 1
                            ax[i].scatter(embed_viz[:, 0], embed_viz[:, 1], c=labels_colors)
                            ax[i].set_title("HDBSCAN clustering on NAS of all samples", fontsize=14)
                            ax[i].set_aspect('equal')

                            # make plot limits equal
                            ax[i - 1].set_xlim(ax[i].get_xlim())
                            ax[i - 1].set_ylim(ax[i].get_ylim())

                            suptitle = f"Spatial omics data and detected areas - mean and std - order {order} - dim_clust {dim_clust} - min_cluster_size {min_cluster_size} - sample {sample} - file {filename}"
                            fig.suptitle(suptitle, fontsize=18)

                            fig.savefig(
                                save_dir / suptitle, bbox_inches='tight', facecolor='white', dpi=200
                            )
                            plt.close(fig)
