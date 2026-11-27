"""Tests of the parallel computation across networks / permutations: worker
count selection, equality of parallel and sequential results, and the
properties that avoid running out of memory (workers don't re-execute the
calling script, importing mosna doesn't load the heavy optional libraries)."""

import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import tysserand as ty
from scipy.sparse import csr_matrix
from scipy.sparse import random as sparse_random

import mosna as mm
from mosna import _parallel

GB = 1024**3
REPO = Path(__file__).resolve().parents[1]


# ------ number of workers ------


@pytest.mark.parametrize(
    "memory, expected",
    [
        ('4GB', 4 * GB),
        ('4 GB', 4 * GB),
        ('512MB', 512 * 1024**2),
        ('2gib', 2 * GB),
        ('1.5G', 1.5 * GB),
        (1000, 1000.0),
    ],
)
def test_parse_memory(memory, expected):
    assert _parallel._parse_memory(memory) == expected


def test_parse_memory_invalid():
    with pytest.raises(ValueError):
        _parallel._parse_memory('lots')


@pytest.fixture
def cores_and_memory(monkeypatch):
    """A machine with 24 CPUs and 31 GB of available memory."""
    monkeypatch.setattr(_parallel, 'cpu_count', lambda: 24)
    monkeypatch.setattr(_parallel, '_available_memory', lambda: 31 * GB)


@pytest.mark.parametrize(
    "parallel, n_tasks, memory_limit, expected",
    [
        (False, 29, 'auto', 1),
        (None, 29, 'auto', 1),
        ('max', 100, None, 24),  # no memory cap
        ('max-1', 100, None, 23),
        (48, 100, None, 24),  # no more workers than CPUs
        (4, 100, None, 4),
        ('max', 3, None, 3),  # no more workers than tasks
        ('max', 100, '6GB', 4),  # 0.9 * 31 GB / 6 GB per worker
        ('max', 100, '64GB', 1),  # always at least one worker
        ('max', 100, 'auto', 13),  # 0.9 * 31 GB / WORKER_MEMORY_DEFAULT (2 GB)
        ('max', 100, 'max', 13),  # legacy value, same as 'auto'
    ],
)
def test_n_parallel_workers(cores_and_memory, parallel, n_tasks, memory_limit, expected):
    assert _parallel._n_parallel_workers(parallel, n_tasks, memory_limit) == expected


def test_n_parallel_workers_unknown_memory(monkeypatch):
    monkeypatch.setattr(_parallel, 'cpu_count', lambda: 8)
    monkeypatch.setattr(_parallel, '_available_memory', lambda: None)
    assert _parallel._n_parallel_workers('max', 100, '4GB') == 8


def test_n_parallel_workers_invalid():
    with pytest.raises(ValueError):
        _parallel._n_parallel_workers('all', 10)


# ------ parallel == sequential ------


def random_network(n, density, seed):
    A = sparse_random(n, n, density=density, random_state=seed, format='csr')
    return csr_matrix(((A + A.T) > 0).astype(float))


def make_nodes(n, seed, n_var=4):
    rng = np.random.default_rng(seed)
    nodes = pd.DataFrame(rng.normal(size=(n, n_var)), columns=[f'm{i}' for i in range(n_var)])
    types = rng.choice(['a', 'b', 'c'], size=n)
    for t in ['a', 'b', 'c']:
        nodes[t] = (types == t).astype(int)
    # the same attributes as single categorical columns
    nodes['cell type'] = np.char.add('t', types)
    nodes['cell code'] = np.searchsorted(['a', 'b', 'c'], types)
    return nodes


@pytest.fixture
def networks_dir(tmp_path):
    """Directory of 5 networks stored as mosna / tysserand files."""
    for k in range(5):
        n = 40 + 10 * k
        str_group = f'patient-{k // 2}_sample-s{k}'
        make_nodes(n, seed=k).to_parquet(tmp_path / f'nodes_{str_group}.parquet')
        ty.save_network(random_network(n, 0.08, seed=10 + k), tmp_path / f'edges_{str_group}.npz')
    return tmp_path


def sort_rows(df, keys):
    return df.sort_values(keys + list(df.columns[:2])).reset_index(drop=True)


@pytest.mark.parametrize("stat_funcs", ['default', 'mean-max-p90-nanmedian'])
def test_spatial_omic_features_parallel_equals_sequential(networks_dir, stat_funcs):
    kwargs = dict(
        method='NAS',
        net_dir=networks_dir,
        use_attributes=['m0', 'm1', 'm2', 'm3'],
        stat_funcs=stat_funcs,
        verbose=0,
    )
    seq = mm.compute_spatial_omic_features_all_networks(parallel_groups=False, **kwargs)
    par = mm.compute_spatial_omic_features_all_networks(
        parallel_groups=2, memory_limit=None, **kwargs
    )
    assert len(seq) == sum(40 + 10 * k for k in range(5))
    keys = ['patient', 'sample']
    pd.testing.assert_frame_equal(sort_rows(seq, keys), sort_rows(par, keys))


def test_groups_assort_mixmat_parallel_equals_sequential(networks_dir):
    kwargs = dict(net_dir=networks_dir, attributes_col=['a', 'b', 'c'], n_shuffle=5, verbose=0)
    seq = mm.groups_assort_mixmat(parallel_groups=False, **kwargs)
    par = mm.groups_assort_mixmat(parallel_groups=2, memory_limit=None, **kwargs)
    pd.testing.assert_frame_equal(
        seq.sort_values('id').reset_index(drop=True), par.sort_values('id').reset_index(drop=True)
    )


def add_dummy_columns(net_dir, column):
    """Store one-hot columns of a categorical column in the nodes files."""
    for path in net_dir.glob('nodes_*.parquet'):
        nodes = pd.read_parquet(path)
        nodes.join(pd.get_dummies(nodes[column], dtype=int)).to_parquet(path)


@pytest.mark.parametrize(
    "attributes_col, make_onehot, names",
    [
        (['a', 'b', 'c'], False, ['a', 'b', 'c']),  # already one-hot encoded columns
        ('cell type', True, ['ta', 'tb', 'tc']),  # categorical column of strings
        (['cell code'], True, ['0', '1', '2']),  # categorical column of integers
        ('cell type', False, ['ta', 'tb', 'tc']),  # categorical column, dummies stored
    ],
)
def test_groups_assort_mixmat_attributes(networks_dir, attributes_col, make_onehot, names):
    # attributes found from `attributes_col` give the same statistics as
    # explicitly given one-hot columns
    kwargs = dict(net_dir=networks_dir, n_shuffle=5, parallel_groups=False, verbose=0)
    ref = mm.groups_assort_mixmat(
        attributes_col=['a', 'b', 'c'], use_attributes=['a', 'b', 'c'], **kwargs
    )
    if attributes_col == 'cell type' and not make_onehot:
        add_dummy_columns(networks_dir, 'cell type')
    res = mm.groups_assort_mixmat(attributes_col=attributes_col, make_onehot=make_onehot, **kwargs)
    assert [c for c in res.columns if c.startswith('% ')] == ['% ' + x for x in names]
    np.testing.assert_allclose(
        res.drop(columns='id').to_numpy(float),
        ref.drop(columns='id').to_numpy(float),
        equal_nan=True,
    )


@pytest.mark.parametrize(
    "attributes_col, names",
    [
        ('cell type', ['ta', 'tb', 'tc']),  # categorical column of strings
        (['cell code'], ['0', '1', '2']),  # categorical column of integers
    ],
)
@pytest.mark.parametrize("extra_category", [False, True])
def test_spatial_omic_features_onehot(networks_dir, attributes_col, names, extra_category):
    # NAS of a categorical column encoded with `make_onehot` equal NAS of the
    # equivalent one-hot columns
    kwargs = dict(method='NAS', net_dir=networks_dir, parallel_groups=False, verbose=0)
    ref = mm.compute_spatial_omic_features_all_networks(
        attributes_col=['a', 'b', 'c'], use_attributes=['a', 'b', 'c'], **kwargs
    )
    # a requested category absent from the data gives a column of zeros
    use_attributes = names + ['absent'] if extra_category else None
    res = mm.compute_spatial_omic_features_all_networks(
        attributes_col=attributes_col, make_onehot=True, use_attributes=use_attributes, **kwargs
    )
    for old, new in zip(['a', 'b', 'c'], names):
        for stat in ['mean', 'std']:
            np.testing.assert_allclose(res[f'{new} {stat}'], ref[f'{old} {stat}'])
    if extra_category:
        assert (res[['absent mean', 'absent std']] == 0).all().all()


def test_randomized_mixmat_parallel_equals_sequential():
    nodes, A = make_nodes(80, seed=0), random_network(80, 0.08, seed=1)
    mix_seq, ac_seq = mm.randomized_mixmat(
        nodes, A, ['a', 'b', 'c'], n_shuffle=6, parallel=False, random_state=0, verbose=0
    )
    mix_par, ac_par = mm.randomized_mixmat(
        nodes,
        A,
        ['a', 'b', 'c'],
        n_shuffle=6,
        parallel=2,
        memory_limit=None,
        random_state=0,
        verbose=0,
    )
    np.testing.assert_allclose(mix_seq, mix_par)
    np.testing.assert_allclose(ac_seq, ac_par)
    # permutations differ between shuffle rounds
    assert len({m.tobytes() for m in mix_seq}) > 1


def test_batch_assort_mixmat_parallel_equals_sequential():
    nodes_1, A_1 = make_nodes(50, seed=0), random_network(50, 0.1, seed=1)
    nodes_2, A_2 = make_nodes(60, seed=2), random_network(60, 0.1, seed=3)
    from scipy.sparse import block_diag

    nodes = pd.concat([nodes_1, nodes_2], ignore_index=True)
    A = csr_matrix(block_diag([A_1, A_2]))
    groups = pd.Series(['g1'] * 50 + ['g2'] * 60)
    seq = mm.batch_assort_mixmat(
        nodes, A, ['a', 'b', 'c'], groups, n_shuffle=4, parallel_groups=False
    )
    par = mm.batch_assort_mixmat(
        nodes, A, ['a', 'b', 'c'], groups, n_shuffle=4, parallel_groups=2, memory_limit=None
    )
    pd.testing.assert_frame_equal(seq.reset_index(drop=True), par.reset_index(drop=True))


# ------ memory footprint of worker processes ------


def run_python(code, cwd):
    res = subprocess.run(
        [sys.executable, '-c', code] if isinstance(code, str) else code,
        cwd=cwd,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert res.returncode == 0, res.stderr[-3000:]
    return res.stdout


def test_import_does_not_load_heavy_libraries(tmp_path):
    heavy = [
        'torch',
        'torchgmm',
        'cupy',
        'cudf',
        'cuml',
        'cugraph',
        'umap',
        'hdbscan',
        'leidenalg',
        'scanorama',
        'sksurv',
        'xgboost',
        'anndata',
    ]
    out = run_python(
        textwrap.dedent(f"""
        import sys
        import mosna
        print([m for m in {heavy!r} if m in sys.modules])
        """),
        cwd=tmp_path,
    )
    assert out.strip() == '[]'


def test_import_does_not_use_deprecated_modules(tmp_path):
    out = run_python(
        textwrap.dedent("""
        import sys, warnings
        warnings.simplefilter('error', FutureWarning)
        import mosna
        print([m for m in ['mosna.mosna', 'tysserand.tysserand'] if m in sys.modules])
        """),
        cwd=tmp_path,
    )
    assert out.strip() == '[]'


def test_legacy_module_is_deprecated_with_same_api():
    import inspect

    sys.modules.pop('mosna.mosna', None)
    vars(mm).pop('mosna', None)
    with pytest.warns(FutureWarning, match='import mosna'):
        from mosna import mosna as legacy
    public = lambda mod: {
        n for n, o in vars(mod).items() if inspect.isfunction(o) and not n.startswith('_')
    }
    assert public(legacy) == public(mm)
    assert legacy.make_features_NAS is mm.make_features_NAS


@pytest.mark.parametrize('namespace', ['mosna', 'mosna.mosna'])
def test_settings_reach_submodules(namespace, monkeypatch):
    import importlib
    import warnings

    from mosna import _gpu

    with warnings.catch_warnings():
        warnings.simplefilter('ignore', FutureWarning)
        ns = importlib.import_module(namespace)
    monkeypatch.setattr(_gpu, 'gpu_clustering', None, raising=False)
    monkeypatch.setattr(_parallel, 'WORKER_MEMORY_DEFAULT', _parallel.WORKER_MEMORY_DEFAULT)
    ns.gpu_clustering = False
    assert _gpu._use_gpu_clustering() is False and mm.gpu_clustering is False
    ns.WORKER_MEMORY_DEFAULT = '3GB'
    assert _parallel.WORKER_MEMORY_DEFAULT == '3GB' == mm.WORKER_MEMORY_DEFAULT


def test_workers_do_not_reexecute_unguarded_script(networks_dir, tmp_path):
    # The CODEX CTCL test script ran out of memory partly because dask's
    # spawned workers re-executed the whole script (no `__main__` guard).
    marker = tmp_path / 'executions.txt'
    script = tmp_path / 'unguarded_script.py'
    script.write_text(
        textwrap.dedent(f"""
        with open({str(marker)!r}, 'a') as f:
            f.write('x')
        import mosna
        nas = mosna.compute_spatial_omic_features_all_networks(
            net_dir={str(networks_dir)!r}, use_attributes=['m0', 'm1'],
            parallel_groups=2, memory_limit=None, verbose=0)
        print(len(nas))
        """)
    )
    out = run_python([sys.executable, str(script)], cwd=tmp_path)
    assert out.strip() == str(sum(40 + 10 * k for k in range(5)))
    assert marker.read_text() == 'x'


def test_import_keeps_warnings_filters():
    # dependencies may add their own filters: compare with them imported first
    code = (
        "import warnings, sklearn.metrics, statsmodels.api, seaborn, tysserand; "
        "before = list(warnings.filters); import mosna; "
        "assert warnings.filters == before, warnings.filters[:len(warnings.filters) - len(before)]"
    )
    run_python(code, cwd=REPO)


def test_logging_goes_through_mosna_logger(caplog):
    import logging

    logger = logging.getLogger('mosna')
    assert logger.level == logging.INFO
    logger.propagate = True  # let caplog capture
    try:
        with caplog.at_level(logging.INFO, logger='mosna'):
            logging.getLogger('mosna.niches').info('hello')
        assert 'hello' in caplog.text
    finally:
        logger.propagate = False
