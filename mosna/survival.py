"""
Survival analysis: survival thresholds, survival variables and plots of
survival curves and Cox coefficients.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from lifelines import KaplanMeierFitter
from lifelines.statistics import logrank_test
from lifelines.utils import inv_normal_cdf
from typing import Tuple, Union, Iterable

from ._utils import renormalize
from .models import get_significant_coefficients
from .plotting import make_cluster_cmap

from typing import Any

__all__ = [
    'surv_col_to_numpy',
    'find_best_survival_threshold',
    'plot_survival_threshold',
    'plot_survival_coeffs',
    'find_survival_variable',
]


def surv_col_to_numpy(df_surv: pd.DataFrame, event_col: str, duration_col: str) -> np.ndarray:
    y_df = df_surv[[event_col, duration_col]].copy()
    y_df.loc[:, event_col] = y_df.loc[:, event_col].astype(bool)
    records = y_df.to_records(index=False)
    y = np.array(records, dtype = records.dtype.descr)
    return y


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
    model: Any, 
    data: pd.DataFrame | None = None, 
    columns: list[str] | None = None, 
    p_thresh: float | None = None,
    hazard_ratios: bool = False, 
    sort_coefficients: bool = True,
    colors: list[str] | None = None, 
    min_size: float = 1,
    max_size: float = 5,
    auto_colors: bool = False,
    grey_non_significant: bool = True,
    default_color: str = 'royalblue',
    y_ticks_coeff: float = 0.25,
    ax: plt.Axes | None = None, 
    figsize: tuple[float, float] | None = None,
    **errorbar_kwargs,
    ) -> plt.Axes:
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
    new_fig = ax is None
    if new_fig:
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
    if new_fig and figsize is None:
        # figure height scales with the number of coefficients
        ax.get_figure().set_size_inches([6.4, y_ticks_coeff * len(columns)])

    return ax


def find_survival_variable(surv: pd.DataFrame, X: pd.DataFrame, reverse_response: bool = False, return_table: bool = True, return_model: bool = True, model_kwargs: dict | None = None, model_fit: dict | None = None):
    """
    Fit a CoxPH model for each single variable, and detect the ones
    that are statistically significant.
    """
    pass
