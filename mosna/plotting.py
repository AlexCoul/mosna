"""
Plotting helpers: PCA, heatmaps, distributions per group, clusters and
niches.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Iterable, Tuple, Union

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn import metrics
from sklearn.decomposition import PCA
from sklearn.decomposition._pca import PCA as PCA_type
from sklearn.preprocessing import StandardScaler

from .models import find_DE_markers
from .niches import make_niches_composition

if TYPE_CHECKING:
    from pathlib import Path

    from matplotlib.colors import Colormap, ListedColormap
    from numpy.typing import ArrayLike

logger = logging.getLogger(__name__)

__all__ = [
    'make_cluster_cmap',
    'plot_niches_composition',
    'plot_niches_histogram',
    'plot_pca',
    'plot_distrib_groups',
    'plot_heatmap',
    'color_val_inf',
    'plot_clusters',
    'plot_coefficients',
    'plot_roc_curve',
    'plot_confusion_matrix',
]


def make_cluster_cmap(
    labels: ArrayLike,
    grey_pos: str = 'end',
    saturated_first: bool = True,
    as_mpl_cmap: bool = False,
) -> list[str] | ListedColormap:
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

    cmap = [
        '#1F77B4',
        '#FF7F0E',
        '#2CA02C',
        '#D62728',
        '#9467BD',
        '#8C564B',
        '#17BECF',
        '#E377C2',
        '#BCBD22',
        '#7F7F7F',
    ]
    if grey_pos == 'start':
        cmap[0], cmap[-1] = cmap[-1], cmap[0]
    if len(labels) > 10:
        cmap_next = [
            '#AEC7E8',
            '#FFBB78',
            '#98DF8A',
            '#FF9896',
            '#C5B0D5',
            '#C49C94',
            '#9EDAE5',
            '#F7B6D2',
            '#DBDB8D',
            '#C7C7C7',
        ]
        if grey_pos == 'start':
            cmap_next[0], cmap_next[-1] = cmap_next[-1], cmap_next[0]
        # select as few as lowly saturated colors as possible
        if len(labels) < 20:
            cmap_next = cmap_next[: len(labels) - 10]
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


def plot_niches_composition(
    counts: pd.DataFrame | None = None,
    var: ArrayLike | None = None,
    niches: ArrayLike | None = None,
    var_label: str = 'variable',
    normalize: str = 'total',
    figsize: tuple[float, float] | None = None,
    ax: plt.Axes | None = None,
) -> plt.Axes:
    """
    Make a matrix plot of cell types composition of niches.

    Returns
    -------
    ax : matplotlib Axes
        Axes of the heatmap, drawn on `ax` if provided, else on a new figure.
    """
    if counts is None:
        counts = make_niches_composition(var, niches, var_label=var_label, normalize=normalize)

    if ax is None:
        _, ax = plt.subplots(figsize=figsize)
    ax = sns.heatmap(
        counts,
        linewidths=0.5,
        cmap=sns.color_palette("Blues", as_cmap=True),
        xticklabels=True,
        yticklabels=True,
        ax=ax,
    )
    return ax


def plot_niches_histogram(
    niches: ArrayLike, ax: plt.Axes | None = None, figsize: tuple[float, float] | None = None
) -> plt.Axes:
    """Bar plot of the number of cells per niche, returns the Axes."""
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
    ax: plt.Axes = None,
) -> tuple[plt.Figure, plt.Axes, PCA, np.ndarray]:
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
    ax : plt.Axes = None
        Existing axes to draw on, else a new figure is made.

    Returns
    -------
    fig, ax : matplotlib Figure and Axes
    pca : PCA model
    x_reduced : np.ndarray
        Reduced coordinates of observations.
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
        scalex = 1.0 / (xs.max() - xs.min())
        scaley = 1.0 / (ys.max() - ys.min())
    else:
        scalex = 1.0
        scaley = 1.0

    if groups is not None:
        uniq_groups = np.unique(groups)

        if groups_color_mapper is None:
            # choose colormap
            groups_cmap = make_cluster_cmap(uniq_groups)
            # make color mapper
            # series to sort by decreasing order
            n_colors = len(groups_cmap)
            groups_color_mapper = {x: groups_cmap[i % n_colors] for i, x in enumerate(uniq_groups)}
    else:
        if group_colors is None:
            group_colors = 'royalblue'

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.get_figure()
    if groups is not None:
        for group_id in np.unique(groups):
            select = groups == group_id
            ax.scatter(
                score[select, 0] * scalex,
                score[select, 1] * scaley,
                c=groups_color_mapper[group_id],
                marker='.',
                label=group_id,
            )
        if legend:
            if legend_opt is None:
                ax.legend()
            else:
                if legend_opt == 'auto':
                    legend_opt = {'loc': 'center left', 'bbox_to_anchor': (1.05, 0.5)}
                ax.legend(**legend_opt)
    else:
        ax.scatter(score[:, 0] * scalex, score[:, 1] * scaley, c=group_colors, marker='.')

    if show_var_names:
        for i in range(n_var):
            ax.arrow(0, 0, coeff[i, 0], coeff[i, 1], color='r', alpha=0.5)
            ax.text(
                coeff[i, 0] * 1.15,
                coeff[i, 1] * 1.15,
                use_cols[i],
                color='g',
                ha='center',
                va='center',
            )
    ax.set_xlabel(f"PC1 ({explained_var[0]:.1f}%)")
    ax.set_ylabel(f"PC2 ({explained_var[1]:.1f}%)")
    if show_grid:
        ax.grid()
    return fig, ax, pca, x_reduced


def plot_distrib_groups(
    data: pd.DataFrame,
    group_var: str,
    groups: Iterable | None = None,
    pval_data: pd.DataFrame | str | None = None,
    pval_col: str = 'pval_corr',
    pval_thresh: float = 0.05,
    test: str = 'Mann-Whitney',
    max_cols: int = -1,
    n_cols: int | None = None,
    exclude_vars: list[str] | None = None,
    id_vars: list[str] | None = None,
    var_name: str = 'variable',
    value_name: str = 'value',
    group_names: dict | None = None,
    multi_ind_to_col: bool = False,
    scale_data: bool = False,
    showfliers: bool = False,
    figsize: tuple[float, float] = (20, 6),
    fontsize: float = 20,
    orientation: float = 30,
    palette: str | list = 'red_green',  # or Set2
    legend_opt: dict | None = None,
    ax: plt.Axes | None = None,
    plot_type: str = 'boxplot',
    add_points: bool = True,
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
            pval_data = find_DE_markers(
                data, groups[0], groups[1], group_var=group_var, composed_order=0, test=test
            )
        nb_vars = np.sum(pval_data[pval_col] <= pval_thresh)
        logger.info(f'There are {nb_vars} significant variables in `{pval_col}`')
        if n_cols is not None:
            nb_vars = n_cols
        else:
            if nb_vars == 0:
                nb_vars = len(pval_data)
            if max_cols > 0:
                nb_vars = min(nb_vars, max_cols)
        marker_vars = (
            pval_data.sort_values(by=pval_col, ascending=True).head(nb_vars).index.tolist()
        )
    else:
        marker_vars = data.columns.tolist()
        if max_cols > 0:
            marker_vars = marker_vars[:max_cols]
    # filter variable_names if exclude_vars was given
    if group_var in data.columns:
        gp_in_cols = [group_var]  # exclude column of groups anyway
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
        wide, id_vars=id_vars, value_vars=marker_vars, var_name=var_name, value_name=value_name
    )
    select = np.isfinite(long[value_name])
    long = long.loc[select, :]

    if ax is None:
        ax_none = True
        fig, ax = plt.subplots(figsize=figsize)
    else:
        ax_none = False
        fig = ax.get_figure()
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
        sns.boxplot(
            x=var_name,
            y=value_name,
            hue=group_var,
            data=long,
            palette=palette,
            ax=ax,
            showfliers=showfliers,
        )
    elif plot_type == 'violinplot':
        sns.violinplot(
            x=var_name, y=value_name, hue=group_var, data=long, palette=palette, split=split, ax=ax
        )
    if add_points:
        sns.stripplot(
            long,
            x=var_name,
            y=value_name,
            hue=group_var,
            dodge=True,
            size=4,
            palette='dark:.3',
            legend=None,
            ax=ax,
        )
    ax.tick_params(axis='x', labelrotation=orientation, labelsize=fontsize)
    for label in ax.get_xticklabels():
        label.set_horizontalalignment('right')
    ax.tick_params(axis='y', labelsize=fontsize)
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
    data: pd.DataFrame,
    obs_labels: str | None = None,
    group_var: str | None = None,
    groups: Iterable | None = None,
    group_names: dict | None = None,
    use_col: list[str] | None = None,
    skip_cols: list[str] | None = None,
    z_score: int | None = 1,
    drop_unique: bool = True,
    cmap: str | Colormap | None = None,
    center: float | None = None,
    row_cluster: bool = True,
    col_cluster: bool = True,
    palette: str | list = 'red_green',
    figsize: tuple[float, float] = (10, 10),
    fontsize: float = 10,
    colors_ratio: float = 0.03,
    dendrogram_ratio: float = 0.2,
    cbar_kws: dict | None = None,
    cbar_pos: tuple[float, float, float, float] = (0.02, 0.8, 0.05, 0.18),
    legend_opt: dict | None = None,
    legend_markersize: float = 15,
    xlabels_rotation: float = 30,
    ax: plt.Axes | None = None,
    return_data: bool = False,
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
        skip_cols = list(skip_cols or []) + [obs_labels, group_var]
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
            logger.info("Dropping columns with unique value:\n%s", drop_cols)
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
    g = sns.clustermap(
        data,
        z_score=z_score,
        figsize=figsize,
        row_colors=colors,
        cmap=cmap,
        center=center,
        row_cluster=row_cluster,
        col_cluster=col_cluster,
        colors_ratio=colors_ratio,
        dendrogram_ratio=dendrogram_ratio,
        cbar_pos=cbar_pos,
        cbar_kws=cbar_kws,
    )
    g.ax_heatmap.set_xticklabels(
        g.ax_heatmap.get_xticklabels(), rotation=xlabels_rotation, ha='right', fontsize=fontsize
    )
    g.ax_heatmap.set_yticklabels(g.ax_heatmap.get_yticklabels(), fontsize=fontsize)

    if colors is not None:
        all_markers = []
        all_labels = []
        for key, val in lut.items():
            all_markers.append(
                mpl.lines.Line2D(
                    [], [], marker="s", markersize=legend_markersize, linewidth=0, color=val
                )
            )
            all_labels.append(key)
        if group_names is not None:
            all_labels = [group_names[x] for x in all_labels]
        if legend_opt is None:
            legend_opt = {'loc': 'lower right', 'bbox_to_anchor': (1.2, 1.1)}
        g.ax_heatmap.legend(all_markers, all_labels, **legend_opt)

    if hasattr(g, 'ax_row_colors') and colors is not None:
        g.ax_row_colors.set_xticklabels(
            g.ax_row_colors.get_xticklabels(),
            rotation=xlabels_rotation,
            ha='right',
            fontsize=fontsize,
        )
    if return_data:
        return g, data
    else:
        return g


def color_val_inf(
    val: float, thresh: float = 0.05, col: str = 'green', col_back: str = 'white'
) -> str:
    """
    Takes a scalar and returns a string with
    the css property `'color: green'` for values
    below a threshold, black otherwise.
    """
    color = col if val < thresh else col_back
    return 'color: %s' % color


def plot_clusters(
    embed_viz: np.ndarray,
    cluster_labels: np.ndarray | None = None,
    save_dir: str | Path | None = None,
    cluster_params: dict | None = None,
    extra_str: str = '',
    show_id: bool = True,
    legend: bool = True,
    legend_opt: dict | None = None,
    sort_legend: bool = True,
    cluster_colors: dict | ArrayLike | None = None,
    aspect: str = 'equal',
    return_cmap: bool = False,
    figsize: tuple[float, float] = (10, 10),
    ax: plt.Axes | None = None,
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
            ax.scatter(
                embed_viz[select, 0],
                embed_viz[select, 1],
                c=cluster_colors[clust_id],
                marker='.',
                label=clust_id,
            )
        if legend:
            if legend_opt is None:
                legend_opt = {}
            ax.legend(**legend_opt)
            if sort_legend:
                # reorder legend labels
                handles, labels = ax.get_legend_handles_labels()
                labels = [int(x) for x in labels]
                # sort both labels and handles by labels
                labels, handles = zip(*sorted(zip(labels, handles), key=lambda t: t[0]))
                ax.legend(handles, labels, **legend_opt)
    else:
        ax.scatter(embed_viz[:, 0], embed_viz[:, 1], c=cluster_colors, marker='.')
    ax.axis('off')
    if aspect == 'equal':
        ax.set_aspect('equal')

    if cluster_labels is not None and show_id:
        for clust_id in np.unique(cluster_labels):
            clust_targ = cluster_labels == clust_id
            x_mean = embed_viz[clust_targ, 0].mean()
            y_mean = embed_viz[clust_targ, 1].mean()
            ax.text(x_mean, y_mean, str(clust_id))

    if save_dir is not None:
        if cluster_params is None:
            str_params = ''
        else:
            str_params = '_' + '_'.join(
                [str(key) + '-' + str(val) for key, val in cluster_params.items()]
            )
        figname = f'cluster_labels{str_params}{extra_str}.png'
        ax.get_figure().savefig(save_dir / figname, dpi=150)

    if return_cmap:
        return ax, cluster_colors
    return ax


def plot_coefficients(
    coef: pd.DataFrame,
    n_max: int = 20,
    title: str | None = None,
    ax: plt.Axes | None = None,
    figsize: tuple[float, float] | None = None,
) -> tuple[plt.Figure, plt.Axes]:
    """
    Bar plot of the largest coefficients of a linear model.

    Parameters
    ----------
    coef : pd.DataFrame
        Coefficients in a 'coef' column, indexed by variable, sorted by
        decreasing importance (like ``logistic_regression(...)[grid]['coef']``).
    n_max : int (default=20)
        Maximum number of coefficients displayed.
    title : str, optional
        Title of the plot.
    ax : plt.Axes, optional
        Existing axes to draw on, else a new figure is made.
    figsize : tuple, optional
        Size of the new figure, by default its width scales with the number
        of coefficients.

    Returns
    -------
    fig, ax : matplotlib Figure and Axes
    """
    nb_coef_plot = min(n_max, coef.shape[0])
    labels = coef.index[:nb_coef_plot]
    if ax is None:
        if figsize is None:
            figsize = (max(nb_coef_plot, 4), 6)
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.get_figure()
    coef.loc[labels, 'coef'].to_frame().plot.bar(ax=ax, color='#a6a6a6', legend=False)
    ax.hlines(y=0, xmin=0, xmax=nb_coef_plot - 1, colors='gray', linestyles='dashed')
    ax.set_xticks(np.arange(nb_coef_plot))
    ax.set_xticklabels(labels, rotation=45, ha='right')
    ax.set_xlabel('variables')
    ax.set_ylabel('coef')
    if title is not None:
        ax.set_title(title)
    return fig, ax


def plot_roc_curve(
    y_true: ArrayLike,
    y_score: ArrayLike,
    title: str | None = None,
    display_nsamples: bool = True,
    ax: plt.Axes | None = None,
    figsize: tuple[float, float] = (8, 8),
) -> tuple[plt.Figure, plt.Axes]:
    """
    Plot the ROC curve of binary predictions.

    Parameters
    ----------
    y_true : array_like
        True binary labels.
    y_score : array_like
        Predicted probabilities of the positive class.
    title : str, optional
        Title of the plot.
    display_nsamples : bool (default=True)
        If True, the number of observations is displayed in the legend.
    ax : plt.Axes, optional
        Existing axes to draw on, else a new figure is made.

    Returns
    -------
    fig, ax : matplotlib Figure and Axes
    """
    fpr, tpr, _ = metrics.roc_curve(y_true, y_score)
    roc_auc = metrics.auc(fpr, tpr)
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.get_figure()
    add_str = f"\n(n_test_samples={len(y_true)})" if display_nsamples else ''
    ax.plot(fpr, tpr, color='blue', label=f'ROC curve (area = {roc_auc:.3f}){add_str}')
    ax.plot([0, 1], [0, 1], color='gray', linestyle='--')
    ax.legend(loc='best')
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    if title is not None:
        ax.set_title(title)
    return fig, ax


def plot_confusion_matrix(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    threshold: float | None = None,
    ax: plt.Axes | None = None,
    figsize: tuple[float, float] = (4, 4),
) -> tuple[plt.Figure, plt.Axes]:
    """
    Plot the confusion matrix of binary predictions.

    Parameters
    ----------
    y_true : array_like
        True binary labels.
    y_pred : array_like
        Predicted binary labels.
    threshold : float, optional
        Probability threshold used to make `y_pred`, displayed in the title.
    ax : plt.Axes, optional
        Existing axes to draw on, else a new figure is made.

    Returns
    -------
    fig, ax : matplotlib Figure and Axes
    """
    cm = metrics.confusion_matrix(y_true, y_pred, labels=[0, 1])
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.get_figure()
    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues',
        xticklabels=['Pred 0', 'Pred 1'],
        yticklabels=['True 0', 'True 1'],
        ax=ax,
    )
    ax.set_xlabel('Predicted')
    ax.set_ylabel('Actual')
    if threshold is None:
        ax.set_title('Confusion Matrix')
    else:
        ax.set_title(f'Confusion Matrix (Threshold = {threshold:.2f})')
    return fig, ax
