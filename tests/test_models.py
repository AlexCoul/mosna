"""logistic_regression and screen_nas_parameters on small synthetic data."""

import logging

import matplotlib

matplotlib.use("Agg")
import numpy as np
import pandas as pd
import pytest

import mosna as mm
from mosna import _gpu
from mosna.screening import _ScreeningGrid


@pytest.fixture(autouse=True)
def quiet():
    logging.getLogger('mosna').setLevel(logging.WARNING)
    yield
    logging.getLogger('mosna').setLevel(logging.INFO)


@pytest.fixture
def data():
    rng = np.random.default_rng(0)
    n = 120
    X = pd.DataFrame(rng.normal(size=(n, 4)), columns=['v0', 'v1', 'v2', 'v3'])
    y = (X['v0'] - X['v1'] + 0.8 * rng.normal(size=n) > 0).astype(int)
    return X.assign(resp=y, sample=[f's{i}' for i in range(n)]).set_index('sample')


def fit(data, **kwargs):
    kwargs = {
        **dict(
            y_name='resp',
            col_drop=['sample'],
            l1_ratios_list=[['default', [0.5]]],
            plot_coefs=False,
            plot_confusion_matrix=False,
            verbose=0,
        ),
        **kwargs,
    }
    return mm.logistic_regression(data, **kwargs)['default']


def test_logistic_regression_variables(data):
    model = fit(data)
    # the named index is dropped, an unnamed index is not used as a variable
    assert sorted(model['coef'].index) == ['v0', 'v1', 'v2', 'v3']
    assert sorted(fit(data.reset_index(drop=True), col_drop=None)['coef'].index) == [
        'v0',
        'v1',
        'v2',
        'v3',
    ]
    assert model['score']['ROC AUC'] > 0.75
    assert len(model['preds']) == 30


def test_logistic_regression_null_model_keeps_model(data):
    model = fit(data, compare_null_model=True)
    assert 'ROC AUC Null Model' in model['score']
    # the returned model is the one trained on the true response
    np.testing.assert_allclose(
        model['model'].coef_.ravel(), model['coef'].loc[['v0', 'v1', 'v2', 'v3'], 'coef'].values
    )
    assert model['C'] == np.round(np.ravel(model['model'].C_)[0], 4)


def test_logistic_regression_y_values_selects_rows(data):
    data = data.assign(resp=data['resp'].map({0: 'NR', 1: 'R'}))
    data.iloc[:10, data.columns.get_loc('resp')] = 'unknown'
    model = fit(data, y_values=['NR', 'R'], split_train_test=False)
    assert len(model['preds']) == 110
    assert set(model['preds']['y_test']) == {0, 1}


def test_logistic_regression_patient_groups(data):
    patients = np.repeat(np.arange(30), 4)
    model = fit(data, split_train_test=False, patient_data=patients, compare_null_model=False)
    # every observation is predicted out of fold
    assert len(model['preds']) == len(data)
    assert model['score']['ROC AUC'] > 0.75


def test_screening_grid():
    grid = _ScreeningGrid.from_args(
        ['none', 'umap'],
        [2],
        [10, 20],
        ['euclidean'],
        ['leiden'],
        None,
        {'leiden': {'clust_size_param_name': 'resolution', 'iter_clust_size_param': [0.1, 1]}},
        None,
    )
    params = list(grid.cluster_params())
    # reducer 'none' has no dim_clust, k_cluster <= n_neighbors
    assert len(params) == (1 + 1) * (1 + 2) * 2
    assert {p['dim_clust'] for p, _ in params if p['reducer_type'] == 'none'} == {0}
    assert all(p['k_cluster'] <= p['n_neighbors'] for p, _ in params)
    assert all(p['resolution'] == size for p, size in params)
    assert grid.normalize == ['total', 'niche', 'obs', 'clr', 'niche&obs']


def test_screen_nas_parameters_binary(tmp_path, monkeypatch):
    monkeypatch.setattr(_gpu, 'gpu_clustering', False)
    rng = np.random.default_rng(0)
    n_samples, cells = 30, 40
    resp = np.array([0, 1] * (n_samples // 2))
    feats, rows = [], []
    for s in range(n_samples):
        p = [0.4, 0.4, 0.2] if resp[s] == 0 else [0.2, 0.2, 0.6]
        niche = rng.choice(3, size=cells, p=p)
        feats.append(rng.normal(size=(cells, 3)) * 0.3 + np.eye(3)[niche] * 3)
        rows += [(f'p{s}', s)] * cells
    var_aggreg = pd.DataFrame(np.vstack(feats), columns=['m1', 'm2', 'm3'])
    info = pd.DataFrame(rows, columns=['patient', 'sample'])
    status = pd.DataFrame({'resp': resp}, index=pd.Index(np.arange(n_samples), name='sample'))
    kwargs = dict(
        pred_type='binary',
        predict_key='sample',
        group_col='resp',
        var_label='sample',
        sof_dir=tmp_path,
        verbose=0,
        iter_reducer_type=['none'],
        iter_n_neighbors=[10],
        iter_metric=['euclidean'],
        iter_clusterer_type=['spectral'],
        iter_normalize=['total', 'obs'],
        clust_size_params={
            'spectral': {'clust_size_param_name': 'n_clusters', 'iter_clust_size_param': [3]}
        },
    )
    res = mm.screen_nas_parameters(
        status, var_aggreg, info, recompute=True, plot_heatmap=True, min_score_plot=0, **kwargs
    )
    assert len(res) == 2 and (res['n_clusters'] == 3).all()
    # heatmaps of the niches composition, raw and z-scored, for each normalization
    assert len(list(tmp_path.rglob('biclustering_*.jpg'))) == 4
    assert (res['score_roc_auc'] > 0.8).all()
    # results are then loaded
    pd.testing.assert_frame_equal(res, mm.screen_nas_parameters(status, var_aggreg, info, **kwargs))


def test_inputs_are_not_modified(data):
    col_exclude = ['v3']
    mm.extract_X_y(data, 'resp', col_exclude=col_exclude)
    assert col_exclude == ['v3']
    X = data.drop(columns='resp').assign(constant=1)
    columns = list(X.columns)
    mm.stepwise_regression(X, data['resp'])
    assert list(X.columns) == columns


def test_make_clean_dummies():
    data = pd.DataFrame({'sex': ['F', 'M', None, 'F'], 'grade': ['I', 'II', 'III', 'I']})
    dum = mm.make_clean_dummies(data, thresh=0.5, verbose=0)
    # binary variable: first class dropped, missing values kept as NaN
    assert list(dum.columns) == ['sex_M', 'grade_I', 'grade_II', 'grade_III']
    assert np.isnan(dum.loc[2, 'sex_M'])
    np.testing.assert_array_equal(dum['grade_II'], [0, 1, 0, 0])
