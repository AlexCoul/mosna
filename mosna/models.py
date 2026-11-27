"""
Predictive models of clinical outcomes: data cleaning, composed
variables, differential markers, elastic-net logistic regression,
stepwise regressions, XGBoost and risk ratios.
"""

from __future__ import annotations

import inspect
import logging
import warnings
from copy import deepcopy
from time import time
from typing import TYPE_CHECKING, Iterable

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from scipy.stats import ks_2samp, mannwhitneyu, ttest_ind
from sklearn import linear_model, metrics
from sklearn.base import clone
from sklearn.exceptions import UndefinedMetricWarning
from sklearn.impute import KNNImputer
from sklearn.model_selection import GroupKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.utils import shuffle
from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM
from statsmodels.stats.multitest import fdrcorrection
from statsmodels.tools.tools import add_constant

from ._utils import ignore_warnings

if TYPE_CHECKING:
    from pathlib import Path

    import xgboost
    from numpy.typing import ArrayLike

from typing import Any, Callable

logger = logging.getLogger(__name__)

__all__ = [
    'clean_data',
    'make_clean_dummies',
    'binarize_data',
    'convert_quanti_to_categ',
    'extract_X_y',
    'make_composed_variables',
    'find_DE_markers',
    'get_significant_coefficients',
    'forward_regression',
    'backward_regression',
    'stepwise_regression',
    'logistic_regression',
    'train_XGBoost',
    'relative_risk',
    'make_expo',
    'make_risk_ratio_matrix',
]


def clean_data(
    data: pd.DataFrame,
    method: str = 'mixed',
    thresh: float = 1,
    cat_cols: list[str] | None = None,
    modify_infs: bool = True,
    axis: int = 0,
    verbose: int = 1,
):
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
            logger.info(f"There are {nb_nan} non finite values ({perc_nan:.1f}%)")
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
                logger.info('Imputing data')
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


def make_clean_dummies(
    data: pd.DataFrame, thresh: float = 1, drop_first_binnary: bool = True, verbose: int = 1
) -> pd.DataFrame:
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
    if 0 < thresh <= 1:
        thresh = thresh * data.shape[1]
    # delete colums that have too many nan
    df_cat = data.dropna(axis=1, thresh=thresh)
    nb_nans = df_cat.isna().sum()

    # one hot encoding of categories:
    # we make the nan dummy variable otherwise nan are converted and information is lost
    # then we manually change corresponding nan values and drop this column
    df_dum = pd.get_dummies(df_cat, drop_first=False, dummy_na=True, dtype=float)
    for col, nb_nan in nb_nans.items():
        col_nan = col + '_nan'
        if nb_nan > 0:
            columns = [x for x in df_dum.columns if x.startswith(col + '_')]
            df_dum.loc[df_dum[col_nan] == 1, columns] = np.nan
        df_dum = df_dum.drop(columns=[col_nan])

    # Drop first class of binary variables for regression
    if drop_first_binnary:
        for col in nb_nans.index:
            columns = [x for x in df_dum.columns if x.startswith(col + '_')]
            if len(columns) == 2:
                if verbose > 0:
                    logger.info("dropping first class: %s", columns[0])
                df_dum = df_dum.drop(columns=columns[0])
    return df_dum


def binarize_data(data: ArrayLike, zero: Any, one: Any) -> ArrayLike:
    """
    Tranform specific values of an array, dataframe or index into 0s and 1s.
    """
    binarized = deepcopy(data)
    dtype = data.dtype if hasattr(data, 'dtype') else np.asarray(data).dtype
    if not pd.api.types.is_numeric_dtype(dtype):
        # string dtypes (inferred by pandas >= 3) don't accept integers
        binarized = binarized.astype(object)
    binarized[data == zero] = 0
    binarized[data == one] = 1
    if set(np.unique(np.asarray(binarized)).tolist()) <= {0, 1}:
        # categorical (object) data replaced by 0s and 1s
        binarized = binarized.astype(int)
    return binarized


def convert_quanti_to_categ(data: pd.DataFrame, method: str = 'median') -> pd.DataFrame:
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


def extract_X_y(
    data: pd.DataFrame,
    y_name: str,
    y_values: list | None = None,
    col_names: list[str] | None = None,
    col_exclude: list[str] | None = None,
    binarize: bool = True,
) -> tuple[pd.DataFrame, pd.Series]:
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
    col_exclude = [] if col_exclude is None else list(col_exclude)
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


def make_composed_variables(
    data: pd.DataFrame, use_col: list[str] | None = None, method: str = 'proportion', order: int = 2
) -> pd.DataFrame:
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
            for var_2 in use_col[i + 1 :]:
                new_var_name = f"{var_1} / ( {var_1} + {var_2} )"
                new_vars[new_var_name] = data[var_1] / (data[var_1] + data[var_2])
        new_data = pd.DataFrame(data=new_vars)
    elif method == 'ratio':
        # ratio of variables
        new_vars = {}
        for i, var_1 in enumerate(use_col):
            for var_2 in use_col[i + 1 :]:
                new_var_name = f"{var_1} / {var_2}"
                new_vars[new_var_name] = data[var_1] / data[var_2]
        new_data = pd.DataFrame(data=new_vars)

        if order == 2:
            # ratios of ratios of variables
            new_vars = {}
            for i, var_1 in enumerate(use_col):
                for j, var_2 in enumerate(use_col[i + 1 :]):
                    for k, var_3 in enumerate(use_col[i + j + 2 :]):
                        for var_4 in use_col[i + j + k + 3 :]:
                            new_var_name = f"({var_1} / {var_2}) / ({var_3} / {var_4})"
                            new_vars[new_var_name] = (data[var_1] / data[var_2]) / (
                                data[var_3] / data[var_4]
                            )
            next_data = pd.DataFrame(data=new_vars)
            new_data = pd.concat([new_data, next_data], axis=1)

    return new_data


def find_DE_markers(
    data: pd.DataFrame,
    group_ref: Any,
    group_tgt: Any,
    group_var: str,
    markers: list[str] | None = None,
    exclude_vars: list[str] | None = None,
    is_independent: bool = True,
    patient_col: str | None = None,
    composed_vars: bool = False,
    composed_order: int = 2,
    test: str = 'Mann-Whitney',
    fdr_method: str = 'indep',
    alpha: float = 0.05,
) -> pd.DataFrame:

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


def get_significant_coefficients(
    df: pd.DataFrame,
    lower_col: str = '95% lower-bound',
    upper_col: str = '95% upper-bound',
    variables_in: str = 'index',
) -> Iterable[str]:
    """ "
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
        np.logical_and(df[lower_col] > 0, df[upper_col] > 0),
    )
    if variables_in == 'index':
        variables = df.index.values[select]
    else:
        variables = df.loc[select, variables_in]
    return variables


def forward_regression(
    X: pd.DataFrame,
    y: ArrayLike,
    learner: Callable = sm.OLS,  # sm.Logit
    threshold_in: float = 0.05,
    verbose: bool = False,
) -> list[str]:
    initial_list = []
    included = list(initial_list)
    while True:
        changed = False
        excluded = list(set(X.columns) - set(included))
        new_pval = pd.Series(index=excluded)
        for new_column in excluded:
            try:
                model = learner(y, sm.add_constant(pd.DataFrame(X[included + [new_column]]))).fit()
                new_pval[new_column] = model.pvalues[new_column]
            except np.linalg.LinAlgError:
                logger.warning(f"LinAlgError with column {new_column}")
                new_pval[new_column] = 1
        best_pval = new_pval.min()
        if best_pval < threshold_in:
            best_feature = new_pval.idxmin()
            included.append(best_feature)
            changed = True
            if verbose:
                logger.info('Add  {:30} with p-value {:.6}'.format(best_feature, best_pval))

        if not changed:
            break

    return included


def backward_regression(
    X: pd.DataFrame,
    y: ArrayLike,
    learner: Callable = sm.OLS,
    threshold_out: float = 0.05,
    verbose: bool = False,
) -> list[str]:
    included = list(X.columns)
    while True:
        changed = False
        model = learner(y, sm.add_constant(pd.DataFrame(X[included]))).fit()
        # use all coefs except intercept
        pvalues = model.pvalues.iloc[1:]
        worst_pval = pvalues.max()  # null if pvalues is empty
        if worst_pval > threshold_out:
            changed = True
            worst_feature = pvalues.idxmax()
            included.remove(worst_feature)
            if verbose:
                logger.info('Drop {:30} with p-value {:.6}'.format(worst_feature, worst_pval))
        if not changed:
            break
    return included


def stepwise_regression(
    X: pd.DataFrame,
    y: ArrayLike | None = None,
    y_name: str | None = None,
    y_values: list | None = None,
    col_names: list[str] | None = None,
    learner: Callable = sm.OLS,
    threshold_in: float = 0.05,
    threshold_out: float = 0.05,
    support: int = 1,
    verbose: bool = False,
    ignore_warnings: bool = True,
    kwargs_model: dict | None = None,
    kwargs_fit: dict | None = None,
) -> tuple[Any, list[str]]:
    """
    Parameters
    ----------
    support : int
        Minimal "support", i.e the minimal number of
        different values (avoid only 1s, etc...)
    """

    kwargs_model = {} if kwargs_model is None else kwargs_model
    kwargs_fit = {} if kwargs_fit is None else kwargs_fit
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
            X = X.drop(columns=drop_cols)
            if verbose:
                logger.info("Dropping variables with not enough support:\n%s", drop_cols)

    with warnings.catch_warnings():
        if ignore_warnings:
            warnings.simplefilter("ignore")
        return _stepwise_selection(
            X, y, learner, threshold_in, threshold_out, verbose, kwargs_model, kwargs_fit
        )


def _stepwise_selection(
    X, y, learner, threshold_in, threshold_out, verbose, kwargs_model, kwargs_fit
):
    """Forward / backward selection loop of :func:`stepwise_regression`."""
    initial_list = []
    included = list(initial_list)
    # record of dropped columns to avoid infinite cycle of adding/dropping
    drop_history = []

    while True:
        changed = False
        excluded = list(set(X.columns) - set(included))
        new_pval = pd.Series(index=excluded)
        for new_column in excluded:
            try:
                model = learner(
                    y, sm.add_constant(pd.DataFrame(X[included + [new_column]])), **kwargs_model
                ).fit(**kwargs_fit)
                new_pval[new_column] = model.pvalues[new_column]
            except np.linalg.LinAlgError:
                logger.warning(f"LinAlgError with column {new_column}")
                new_pval[new_column] = 1
        best_pval = new_pval.min()
        if best_pval < threshold_in:
            best_feature = new_pval.idxmin()
            included.append(best_feature)
            changed = True
            if verbose:
                logger.info('Add  {:30} with p-value {:.6}'.format(best_feature, best_pval))

            while True:
                back_changed = False
                model = learner(y, sm.add_constant(pd.DataFrame(X[included])), **kwargs_model).fit(
                    **kwargs_fit
                )
                # use all coefs except intercept
                pvalues = model.pvalues.iloc[1:]
                worst_pval = pvalues.max()  # null if pvalues is empty
                if worst_pval > threshold_out:
                    worst_feature = pvalues.idxmax()
                    if worst_feature in drop_history:
                        changed = False  # escape the forward/backward selection
                        if verbose:
                            logger.info(
                                'Variable "{:30}" already dropped once, escaping adding/dropping cycle.'.format(
                                    worst_feature
                                )
                            )
                    else:
                        back_changed = True
                        included.remove(worst_feature)
                        drop_history.append(worst_feature)
                        if verbose:
                            logger.info(
                                'Drop {:30} with p-value {:.6}'.format(worst_feature, worst_pval)
                            )
                if not back_changed:
                    break

        if not changed:
            model = learner(y, sm.add_constant(pd.DataFrame(X[included])), **kwargs_model).fit(
                **kwargs_fit
            )
            return model, included


@ignore_warnings(UndefinedMetricWarning)
def logistic_regression(
    data: pd.DataFrame,
    y: ArrayLike | None = None,
    y_name: str | None = None,
    y_values: list | None = None,
    col_drop: Iterable[str] | None = None,
    cv_train: int = 5,
    cv_adapt: bool = True,
    cv_max: int = 10,
    l1_ratios_list: str | list = 'auto',
    split_train_test: bool = True,
    test_size: float = 0.25,
    compare_null_model: bool = True,
    patient_data: ArrayLike | None = None,
    dir_save: str | Path | None = None,
    plot_coefs: bool = True,
    save_plot_coefs: bool = False,
    save_coefs: bool = False,
    save_scores: bool = False,
    save_preds: bool = False,
    plot_confusion_matrix: bool = True,
    save_confusion_matrix: bool = False,
    plot_ROC_curve: bool = False,
    save_ROC_curve: bool = True,
    display_nsamples: bool = True,
    str_prefix: str = '',
    figsize: tuple[float, float] = (8, 8),
    random_state: int | None = 0,
    verbose: int = 1,
) -> dict:
    """
    Train logistic regression models looking for the best hyperparameters
    for the ElasticNet penalization, and dislay or save results and models.

    Parameters
    ----------
    data : DataFrame
        Table containing predictive variables.
    y : array_like, optional
        Response / target variable if it is not included in `data`, aligned
        with the rows of `data`.
    y_name : str, optional
        If `y` is not provided, it is used to extract the response from `data`.
    y_values : list, optional
        List of accepted conditions to extract observations
        If provided, the fist value is set to zero and the second is set to one for prediction.
    col_drop : iterable, optional
        Columns to ignore in `data`, including named index levels, which are
        turned into columns.
    cv_train : int (default=5)
        Number of cross-validation folds used to select the hyperparameters.
    cv_adapt : bool (default=True)
        If training fails (all coefficients are null), retry with one more
        fold, up to `cv_max` folds.
    l1_ratios_list : list or 'auto'
        Grids of l1 ratios, as a list of ``[grid_name, l1_ratios]``, a model is
        trained for each grid. 'auto' uses a default, a naive and an advised grid.
    split_train_test : bool (default=True)
        If True models are evaluated on a test set of `test_size` observations,
        else on the training observations.
    compare_null_model : bool (default=True)
        If True, the performance of a model trained on a permuted response is
        also reported, when the model performs better than chance.
    patient_data : array_like, optional
        Group (patient) of each observation: hyperparameters are selected and
        models evaluated with group-aware cross-validation, so observations of
        a patient are never both in train and test folds.
    dir_save : Path, optional
        Directory where coefficients, scores, predictions and figures are saved.
    plot_coefs, plot_ROC_curve, plot_confusion_matrix : bool
        Make the figures of coefficients, ROC curves and confusion matrices,
        returned in ``models[grid]['figures']``, once all models are trained.
    save_plot_coefs, save_ROC_curve, save_confusion_matrix : bool
        Save the figures that are made in `dir_save`.
    save_coefs, save_scores, save_preds : bool
        Save coefficients, scores and predictions in `dir_save`.
    random_state : None or int (default=0)
        Seed of the train / test split, of the solver and of the response
        permutation of the null model. Use None for non-reproducible results.

    Returns
    -------
    models : dict
        For each grid of l1 ratios, the scikit-learn model ('model'), its
        scores ('score'), coefficients ('coef'), test predictions ('preds'),
        best hyperparameters ('l1_ratio', 'C'), the ROC threshold maximizing
        Youden's J ('best_roc_threshold') and figures ('figures').

    Example
    -------
    >>> col_drop = ['Patients', 'Spots']
    >>> y_name = 'Groups'
    """

    # Elasticnet logistic regression
    # l1_ratio = 0 the penalty is an L2 penalty (Ridge)
    # l1_ratio = 1 the penalty is an L1 penalty (Lasso)
    if l1_ratios_list == 'auto':
        l1_ratios_list = [
            ['default', [0.5]],
            ['naive', np.linspace(0, 1, 21)],  # naive param grid
            [
                'advised',
                [0.1, 0.5, 0.7, 0.9, 0.95, 0.99, 1],
            ],  # advised in scikit-learn documentation
        ]
    X, y = _logreg_X_y(data, y, y_name, y_values, col_drop)
    var_idx = X.columns
    groups = None if patient_data is None else np.asarray(patient_data)
    fit_params = dict(
        cv_train=cv_train, cv_adapt=cv_adapt, cv_max=cv_max, random_state=random_state
    )
    split_params = dict(
        split_train_test=split_train_test, test_size=test_size, random_state=random_state
    )

    start = time()
    models = dict()
    for l1_name, l1_ratios in l1_ratios_list:
        if groups is not None:
            # observations are evaluated by out-of-fold predictions
            clf, training_succeeded, y_test, y_pred_proba = _fit_logreg_groups(
                X, y, groups, l1_ratios, cv_train, random_state
            )
            test_index = X.index
        else:
            X_train, X_test, y_train, y_test, test_index = _split_scale(X, y, **split_params)
            clf, training_succeeded = _fit_logreg_cv(X_train, y_train, l1_ratios, **fit_params)
            if training_succeeded:
                y_pred_proba = clf.predict_proba(X_test)[:, 1]
        models[l1_name] = {'model': clf}

        if training_succeeded:
            evaluation = _evaluate_logreg(clf, var_idx, y_test, y_pred_proba, test_index)
            models[l1_name].update(evaluation)
            score, coef = evaluation['score'], evaluation['coef']
            if save_coefs:
                coef.to_csv(
                    dir_save / f"{str_prefix}logistic_regression_coefficients_grid-{l1_name}.csv"
                )
            if save_preds:
                evaluation['preds'].to_csv(
                    dir_save / f'{str_prefix}logistic_regression_predictions_{l1_name}.csv'
                )
        else:
            score = {'ROC AUC': np.nan, 'AP': np.nan, 'MCC': np.nan}
            coef = None
            logger.warning(f"training failed with cv <= {cv_max}")

        # the null model is only informative if the model is better than chance
        if compare_null_model and not score['ROC AUC'] <= 0.5:
            score.update(_null_model_scores(clf, X, y, **split_params))
        models[l1_name]['score'] = score
        models[l1_name]['coef'] = coef

        if save_scores:
            scores = pd.DataFrame.from_dict(score, orient='index')
            scores.to_csv(dir_save / f'{str_prefix}logistic_regression_scores_grid-{l1_name}.csv')

    # plots are made once all models are trained, they are stored in
    # models[l1_name]['figures'] and saved if requested
    _plot_logistic_regression(
        models,
        plot_coefs=plot_coefs,
        save_plot_coefs=save_plot_coefs,
        plot_ROC_curve=plot_ROC_curve,
        save_ROC_curve=save_ROC_curve,
        plot_confusion_matrix=plot_confusion_matrix,
        save_confusion_matrix=save_confusion_matrix,
        display_nsamples=display_nsamples,
        figsize=figsize,
        dir_save=dir_save,
        str_prefix=str_prefix,
    )

    if verbose > 0:
        logger.info(f"Training took {time() - start:.3f}s")
    return models


def _logreg_X_y(data, y, y_name, y_values, col_drop):
    """Predictive variables and response of :func:`logistic_regression`,
    with aligned (range) indices. Named index levels become columns."""
    if any(name is not None for name in data.index.names):
        X = data.reset_index()
    else:
        X = data.reset_index(drop=True)
    if y is None:
        _, y = extract_X_y(X, y_name, y_values)
        X = X.loc[y.index]
    y = pd.Series(np.asarray(y), index=X.index, name=y_name)
    drop = [col for col in list(col_drop or []) + [y_name] if col in X.columns]
    X = X.drop(columns=drop).reset_index(drop=True)
    y = y.reset_index(drop=True)
    return X, y


def _split_scale(X, y, split_train_test, test_size, random_state):
    """Train / test split (or train = test) and standardization of variables,
    to give them the same weight in the regularization."""
    if split_train_test:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, shuffle=True
        )
    else:
        X_train, X_test, y_train, y_test = X, X, y, y
    test_index = X_test.index
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    return X_train, X_test, y_train, y_test, test_index


def _first_value(x) -> float:
    """First value of a fitted attribute of `LogisticRegressionCV`.

    `C_` and `l1_ratio_` are arrays of shape (1,) for binary problems, and
    floats with the new attributes of scikit-learn >= 1.10.
    """
    return float(np.ravel(x)[0])


def _sklearn_version() -> tuple[int, int]:
    from importlib.metadata import version

    major, minor = version('scikit-learn').split('.')[:2]
    return int(major), int(minor)


def _make_logreg_cv(cv, l1_ratios, random_state, Cs=20):
    # scikit-learn >= 1.8 deprecates `penalty` (removed in 1.10): elastic-net
    # is then selected by `l1_ratios` alone
    version_kwargs = {} if _sklearn_version() >= (1, 8) else {'penalty': 'elasticnet'}
    # opt in the simplified fitted attributes (default from scikit-learn 1.10),
    # `_first_value` reads `C_` and `l1_ratio_` in both forms
    if 'use_legacy_attributes' in inspect.signature(linear_model.LogisticRegressionCV).parameters:
        version_kwargs['use_legacy_attributes'] = False
    return linear_model.LogisticRegressionCV(
        cv=cv,
        Cs=Cs,
        **version_kwargs,
        scoring='roc_auc',
        solver='saga',
        l1_ratios=l1_ratios,
        max_iter=10000,
        n_jobs=-1,  # or n_jobs-1 to leave one core available
        random_state=random_state,
    )


def _fit_logreg_cv(X_train, y_train, l1_ratios, cv_train, cv_adapt, cv_max, random_state):
    """Fit an elastic-net logistic regression with cross-validated
    hyperparameters, adding folds while all coefficients are null."""
    training_succeeded = False
    cv_used = cv_train
    while not training_succeeded and cv_used <= cv_max:
        clf = _make_logreg_cv(cv_used, l1_ratios, random_state).fit(X_train, y_train)
        training_succeeded = not np.all(clf.coef_ == 0)
        if not training_succeeded:
            if cv_adapt:
                cv_used += 1
                logger.warning(f"training failed, trying with cv = {cv_used}")
            else:
                logger.warning("training failed")
                break
    return clf, training_succeeded


def _fit_logreg_groups(X, y, groups, l1_ratios, cv_train, random_state):
    """Fit an elastic-net logistic regression with group-aware
    cross-validation, and predict each observation out of fold."""
    import sklearn

    cv = GroupKFold(n_splits=cv_train)
    sklearn.set_config(enable_metadata_routing=True)
    try:
        clf = _make_logreg_cv(cv, l1_ratios, random_state)
        clf.fit(X, y, groups=groups)
        training_succeeded = not np.all(clf.coef_ == 0)
        y_pred_proba = pd.Series(0.0, index=y.index)
        if training_succeeded:
            for train_idx, test_idx in cv.split(X, y, groups):
                clf_fold = _make_logreg_cv(cv, l1_ratios, None, Cs=[_first_value(clf.C_)])
                clf_fold.fit(X.iloc[train_idx], y.iloc[train_idx], groups=groups[train_idx])
                y_pred_proba.iloc[test_idx] = clf_fold.predict_proba(X.iloc[test_idx])[:, 1]
    finally:
        sklearn.set_config(enable_metadata_routing=False)
    return clf, training_succeeded, y, y_pred_proba


def _best_threshold_predictions(y_test, y_pred_proba):
    """Binary predictions at the ROC threshold maximizing Youden's J."""
    fpr, tpr, roc_thresholds = metrics.roc_curve(y_test, y_pred_proba)
    j_scores = tpr - fpr  # Youden's J = sensitivity - (1 - specificity)
    best_roc_threshold = roc_thresholds[np.argmax(j_scores)]
    y_pred = (y_pred_proba >= best_roc_threshold).astype(int)
    return best_roc_threshold, y_pred, metrics.auc(fpr, tpr)


def _evaluate_logreg(clf, var_idx, y_test, y_pred_proba, test_index):
    """Scores, coefficients and test predictions of a trained model."""
    y_pred_proba = np.asarray(y_pred_proba)
    score = {
        'ROC AUC': metrics.roc_auc_score(y_test, y_pred_proba),
        'AP': metrics.average_precision_score(y_test, y_pred_proba),
        'MCC': metrics.matthews_corrcoef(y_test, (y_pred_proba > 0.5).astype(int)),
    }
    coef = pd.DataFrame({'coef': clf.coef_.flatten()}, index=var_idx)
    coef['abs coef'] = coef['coef'].abs()
    coef = coef.sort_values(by='abs coef', ascending=False)
    coef['% total'] = coef['abs coef'] / coef['abs coef'].sum()
    coef['cum % total'] = coef['% total'].cumsum()
    coef['coef OR'] = np.exp(coef['coef'])

    best_roc_threshold, y_pred, _ = _best_threshold_predictions(y_test, y_pred_proba)
    preds = pd.DataFrame(
        data={'y_pred_proba': y_pred_proba, 'y_pred': y_pred, 'y_test': np.array(y_test)},
        index=test_index,
    )
    return {
        'score': score,
        'coef': coef,
        'preds': preds,
        'l1_ratio': np.round(_first_value(clf.l1_ratio_), decimals=4),
        'C': np.round(_first_value(clf.C_), decimals=4),
        'best_roc_threshold': best_roc_threshold,
    }


def _null_model_scores(clf, X, y, split_train_test, test_size, random_state):
    """Scores of a copy of `clf` trained on a permuted response."""
    y_shuffled = pd.Series(shuffle(np.asarray(y), random_state=random_state), index=y.index)
    X_train, X_test, y_train, y_test, _ = _split_scale(
        X, y_shuffled, split_train_test, test_size, random_state
    )
    null_clf = clone(clf).fit(X_train, y_train)
    y_pred_proba = null_clf.predict_proba(X_test)[:, 1]
    _, y_pred, roc_auc = _best_threshold_predictions(y_test, y_pred_proba)
    return {
        'ROC AUC Null Model': roc_auc,
        'AP Null Model': metrics.average_precision_score(y_test, y_pred_proba),
        'MCC Null Model': metrics.matthews_corrcoef(y_test, y_pred),
    }


def _plot_logistic_regression(
    models,
    plot_coefs,
    save_plot_coefs,
    plot_ROC_curve,
    save_ROC_curve,
    plot_confusion_matrix,
    save_confusion_matrix,
    display_nsamples,
    figsize,
    dir_save,
    str_prefix,
):
    """Plots (and saves) coefficients, ROC curves and confusion matrices of
    the models trained by :func:`logistic_regression`."""
    from .plotting import plot_coefficients, plot_roc_curve
    from .plotting import plot_confusion_matrix as plot_cm

    def save(fig, name, l1_name):
        fig.savefig(
            dir_save / f"{str_prefix}logistic_regression_{name}_grid-{l1_name}.jpg",
            bbox_inches='tight',
            facecolor='white',
            dpi=150,
        )

    for l1_name, model in models.items():
        if 'preds' not in model:
            # training failed
            continue
        preds = model['preds']
        figures = {}
        if plot_coefs:
            title = f" l1_ratio {model['l1_ratio']}, C {model['C']}, AUC {model['score']['ROC AUC']:.3f}"
            figures['coefficients'], _ = plot_coefficients(model['coef'], title=title)
            if save_plot_coefs:
                save(figures['coefficients'], 'coefficients', l1_name)
        if plot_ROC_curve:
            figures['ROC_curve'], _ = plot_roc_curve(
                preds['y_test'],
                preds['y_pred_proba'],
                title=f"ROC curve for {l1_name}",
                display_nsamples=display_nsamples,
                figsize=figsize,
            )
            if save_ROC_curve:
                save(figures['ROC_curve'], 'ROC_curve', l1_name)
        if plot_confusion_matrix:
            figures['confusion_matrix'], _ = plot_cm(
                preds['y_test'], preds['y_pred'], threshold=model['best_roc_threshold']
            )
            if save_confusion_matrix:
                save(figures['confusion_matrix'], 'confusion_matrix', l1_name)
        model['figures'] = figures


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


def relative_risk(
    expo: ArrayLike, nonexpo: ArrayLike, alpha_risk: float = 0.05
) -> tuple[float, np.ndarray]:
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
    eff = np.sqrt(He / (De * Ne) + Hn / (Dn + Nn))
    Z_alpha = np.array(stats.norm.interval(1 - alpha_risk, loc=0, scale=1))
    interv = np.exp(np.log(RR) + Z_alpha * eff)

    return RR, interv


def make_expo(
    control: ArrayLike, test: ArrayLike, filter_obs: ArrayLike | None = None
) -> tuple[ArrayLike, ArrayLike]:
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


def make_risk_ratio_matrix(
    data: pd.DataFrame,
    y_name: str | None = None,
    y_values: list | None = None,
    rows: list[str] | None = None,
    columns: list[str] | None = None,
    alpha_risk: float = 0.5,
    col_filters: dict | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Make the matrices of risk ratio and lower and upper bounds
    of confidence intervals.

    col_filters is a dictionnary to select observations for a given set of columns.
    the keys are the conditionnal columns, values are dictionaries which keys are either
    'all' to apply selector to all target columns of several taret columns names.
    """
    if col_filters is None:
        col_filters = {}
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
                rr.loc[i, j], (rr_low.loc[i, j], rr_high.loc[i, j]) = relative_risk(
                    expo, nonexpo, alpha_risk=alpha_risk
                )
    # significance matrix
    rr_sig = (rr_low > 1) | (rr_high < 1)

    return rr, rr_low, rr_high, rr_sig
