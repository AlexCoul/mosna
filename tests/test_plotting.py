"""Plotting functions draw on the axes they are given, return their figures
and never call ``plt.show``; model fitting doesn't display figures."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

import mosna as mm


@pytest.fixture(autouse=True)
def no_show(monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("plt.show() was called")

    monkeypatch.setattr(plt, "show", fail)
    yield
    plt.close("all")


@pytest.fixture
def binary_data():
    rng = np.random.default_rng(0)
    n = 80
    X = pd.DataFrame(rng.normal(size=(n, 4)), columns=['v1', 'v2', 'v3', 'v4'])
    y = (X['v1'] + 0.5 * rng.normal(size=n) > 0).astype(int)
    return X.assign(response=y)


def test_plot_pca_on_given_axes(binary_data):
    fig, ax = plt.subplots()
    fig_out, ax_out, pca, x_reduced = mm.plot_pca(binary_data, group_var='response', ax=ax)
    assert ax_out is ax and fig_out is fig
    assert len(ax.collections) == 2
    # without groups (was raising a NameError)
    _, ax2, _, _ = mm.plot_pca(binary_data.drop(columns='response'))
    assert len(ax2.collections) == 1


def test_plot_clusters_and_niches_on_given_axes():
    rng = np.random.default_rng(1)
    embed = rng.normal(size=(60, 2))
    labels = np.repeat([0, 1, 2], 20)
    fig, axes = plt.subplots(1, 3)
    assert mm.plot_clusters(embed, labels, ax=axes[0]) is axes[0]
    assert len(axes[0].collections) == 3
    cell_types = pd.Series(rng.choice(['A', 'B', 'C'], size=60))
    assert mm.plot_niches_composition(var=cell_types, niches=labels, ax=axes[1]) is axes[1]
    assert mm.plot_niches_histogram(labels, ax=axes[2]) is axes[2]
    assert plt.get_fignums() == [fig.number]


def test_plot_distrib_groups_on_given_axes(binary_data):
    fig, (ax0, ax1) = plt.subplots(1, 2)
    mm.plot_distrib_groups(binary_data, group_var='response', ax=ax1)
    assert len(ax0.collections) == 0 and len(ax1.collections) > 0


def test_model_plots(binary_data):
    coef = pd.DataFrame({'coef': [1.0, -0.5, 0.2]}, index=['a', 'b', 'c'])
    fig, ax = mm.plot_coefficients(coef, title='t')
    assert len(ax.patches) == 3
    y = binary_data['response']
    fig, ax = mm.plot_roc_curve(y, binary_data['v1'])
    assert len(ax.lines) == 2
    fig, ax = mm.plot_confusion_matrix(y, (binary_data['v1'] > 0).astype(int), threshold=0.5)
    assert 'Threshold = 0.50' in ax.get_title()


def test_logistic_regression_returns_figures(binary_data, tmp_path):
    models = mm.logistic_regression(
        binary_data,
        y_name='response',
        col_drop=[],
        l1_ratios_list=[['default', [0.5]]],
        plot_coefs=True,
        save_plot_coefs=True,
        plot_ROC_curve=True,
        save_ROC_curve=True,
        plot_confusion_matrix=True,
        save_confusion_matrix=False,
        compare_null_model=False,
        dir_save=tmp_path,
        verbose=0,
    )
    figures = models['default']['figures']
    assert set(figures) == {'coefficients', 'ROC_curve', 'confusion_matrix'}
    assert all(isinstance(f, plt.Figure) for f in figures.values())
    saved = sorted(p.name for p in tmp_path.iterdir())
    assert saved == [
        'logistic_regression_ROC_curve_grid-default.jpg',
        'logistic_regression_coefficients_grid-default.jpg',
    ]
