"""get_clusterer: every backend on CPU, and on GPU when RAPIDS is available."""

import logging

import numpy as np
import pytest

import mosna as mm
from mosna import _gpu

CASES = {
    'leiden': dict(clusterer_type='leiden', resolution=0.5),
    'spectral': dict(clusterer_type='spectral', n_clusters=3),
    'hdbscan': dict(clusterer_type='hdbscan', min_cluster_size=20),
    'hdbscan_noise': dict(clusterer_type='hdbscan', min_cluster_size=20, noise_to_cluster=True),
}


@pytest.fixture(scope="module")
def blobs():
    rng = np.random.default_rng(0)
    return np.vstack([rng.normal(loc=c, scale=0.3, size=(100, 3)) for c in (0, 3, 6)])


def gpu_available():
    try:
        import cuml  # noqa: F401
    except Exception:
        return False
    return True


@pytest.fixture(
    params=[
        'cpu',
        pytest.param(
            'gpu', marks=pytest.mark.skipif(not gpu_available(), reason="RAPIDS not available")
        ),
    ]
)
def device(request, monkeypatch):
    monkeypatch.setattr(_gpu, 'gpu_clustering', request.param == 'gpu')
    logging.getLogger('mosna').setLevel(logging.WARNING)
    yield request.param
    logging.getLogger('mosna').setLevel(logging.INFO)


@pytest.mark.parametrize("case", list(CASES))
def test_get_clusterer_finds_blobs(blobs, tmp_path, device, case):
    kwargs = dict(
        reducer_type='none', dim_clust=3, n_neighbors=10, k_cluster=10, verbose=0, **CASES[case]
    )
    labels, cluster_dir, nb_clust, output = mm.get_clusterer(blobs, tmp_path, **kwargs)
    truth = np.repeat([0, 1, 2], 100)
    from sklearn.metrics import adjusted_rand_score

    assert nb_clust == 3
    assert adjusted_rand_score(truth, labels) == 1
    assert output is not None
    # results are saved, then loaded
    labels_2, cluster_dir_2, nb_clust_2, output_2 = mm.get_clusterer(blobs, tmp_path, **kwargs)
    np.testing.assert_array_equal(labels, labels_2)
    assert cluster_dir_2 == cluster_dir and nb_clust_2 == nb_clust
    assert type(output_2) is type(output)


def test_get_clusterer_ecg_needs_gpu(blobs, tmp_path, monkeypatch):
    monkeypatch.setattr(_gpu, 'gpu_clustering', False)
    with pytest.raises(RuntimeError, match='cugraph'):
        mm.get_clusterer(
            blobs,
            tmp_path,
            reducer_type='none',
            dim_clust=3,
            n_neighbors=10,
            k_cluster=10,
            clusterer_type='ecg',
            verbose=0,
        )


def test_get_clusterer_unknown_type(blobs, tmp_path):
    with pytest.raises(ValueError, match='clusterer_type'):
        mm.get_clusterer(blobs, tmp_path, reducer_type='none', clusterer_type='kmeans', verbose=0)
