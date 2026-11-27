# Changelog

mosna follows [semantic versioning](https://semver.org) from v1.0.0: breaking changes of the public API only happen in major releases.

## v1.0.1 — 2026-11-27

### Fixed
  - compatibility with numpy >= 2.4 (`np.in1d` removed, `float()` of a 1×1 matrix in `attribute_ac`, `fix_imports` argument of `np.save` in `get_reducer`): assortativity, NAS with `order` > 1 and saved reduced coordinates failed with the numpy installed by default on Python >= 3.11
  - `binarize_data` (hence `logistic_regression` with `y_values`) with pandas >= 3 string columns
  - compatibility with scikit-learn >= 1.8: `penalty` is no longer passed to `LogisticRegressionCV` (deprecated, removed in 1.10; results unchanged), and its new fitted attributes (`C_` and `l1_ratio_` as floats, the default from 1.10) are supported
  - `inplace=` of pandas methods, deprecated in pandas 3, is no longer used

### Development
  - lockfile upgraded to the newest dependencies (numpy 2.4, pandas 3, scikit-learn 1.9, scipy 1.18 on Python >= 3.11); a weekly CI job tests the newest releases

## v1.0.0 — 2026-11-27

First stable release, accompanying the [Molecular and Cellular Proteomics article](https://www.mcponline.org/article/S1535-9476(26)00032-0/fulltext).

### Breaking changes
  - networks are `scipy.sparse` CSR adjacency matrices `A` (as returned by tysserand's `build_*` functions) instead of edge-list `pairs` arrays, in all functions taking a network; persist them with `ty.save_network` / `ty.load_network`, and convert legacy `edges_*.parquet/csv` datasets with `ty.migrate_edges_to_npz`
  - requires tysserand >= 1.0 (installed from PyPI) and Python >= 3.10
  - permutation nulls (`randomized_mixmat`, sample / batch / groups assortativity) use `np.random.default_rng`: their values differ from previous versions, for the same seed
  - `logistic_regression` returns its figures in `models[grid]['figures']` instead of showing them; `screen_nas_parameters` and `plot_screened_parameters` save their figures and close them instead of calling `plt.show`
  - messages are logged with the `logging` module (`mosna` logger, INFO to stdout by default) instead of printed
  - `binarize_data` returns integers instead of objects

### Added
  - `random_state` argument of the permutation functions, `logistic_regression` and `make_random_graph_2libs`, for reproducible results independent of parallelization; numpy's global random state is left untouched
  - fast vectorized kernels in `make_features_NAS` for every statistic (sum, count, mean, var, std, min, max, median, percentiles, iqr, mad, skew, kurtosis and their `nan*` variants), computed by memory-bounded chunks (`max_memory_mb`); unknown callables fall back to a per-node loop with a `UserWarning`
  - `plot_coefficients`, `plot_roc_curve` and `plot_confusion_matrix`; `ax` argument of `plot_pca` and `plot_niches_composition`
  - type hints on the whole public API, and an API documentation site ([mosna.readthedocs.io](https://mosna.readthedocs.io))
  - since v0.1.0: null model training, `aggregate_cell_types`, aggregation level option, `plot_survival_coeffs` sorting and p-value filtering, `plot_ROC_curve`, figure size / color / legend options of plotting functions, GPU (RAPIDS) support for UMAP, HDBSCAN and other clustering methods, `screen_nas_parameters`, STAGATE, SCAN-IT and HMRF niches, XGBoost models

### Changed
  - code split into submodules along the pipeline stages (`preprocessing`, `assortativity`, `nas`, `niches`, `models`, `survival`, `plotting`, `screening`, `generators`), all public functions available from `import mosna`
  - parallel computations use joblib (loky) instead of Dask `LocalCluster`s; `memory_limit` is a per-worker budget (`'auto'` by default) and the number of workers is capped by CPUs, tasks and available memory
  - heavy libraries (torch, RAPIDS, umap, hdbscan, leidenalg, scanorama, scikit-survival, xgboost, anndata) are imported only when used: ~1.4 GB → ~270 MB per process, paid by every parallel worker
  - `get_clusterer`, `logistic_regression` and `screen_nas_parameters` rewritten as small helpers (results unchanged, except for the fixes below)
  - plotting functions draw on their own axes instead of pyplot's current figure
  - sklearn warnings are no longer silenced for the whole session
  - GMM clustering uses torchgmm instead of pycave
  - packaging: PEP 621 `pyproject.toml` managed with uv (`setup.py` removed); scipy is no longer pinned to 1.13; dask and igraph dropped, psutil added; the `scanit` extra only installs SCAN-IT's dependencies, SCAN-IT itself (not on PyPI) is installed from GitHub
  - the NAS benchmark moved from `examples/` to `scripts/benchmark/`

### Deprecated
  - `from mosna import mosna`: use `import mosna`; the `mosna.mosna` module still re-exports the whole API but emits a `FutureWarning` and will be removed in v2.0

### Fixed
  - `groups_assort_mixmat` / `make_group_network_stats` with several one-hot encoded attribute columns (their 0/1 values were taken as attribute names); `make_onehot` encodes integer categories too
  - leiden / spectral clustering on CPU, and ecg clustering with recent cugraph
  - saved hdbscan / gmm estimators were never reloaded
  - `logistic_regression`: the null model refitted the returned model, `y_values` misaligned `X` and `y`, the group-aware path failed with a named index and scored test folds with the model trained on all data, the null model was skipped after one weak model, coefficients of every grid were saved in the same file
  - screening heatmaps were never made (hidden by a bare `except`)
  - `plot_pca` without groups, `plot_distrib_groups` ignoring `ax`, `plot_niches_composition` ignoring `var_label`
  - `extract_X_y` and `stepwise_regression` modified the caller's arguments
  - `get_reducer(return_path_coords=True)` with a loaded embedding, `batch_assort_mixmat` not expanding `~`
  - duplicate definition of `make_niches_HMRF`
  - zeros handling in NAS statistics

### Development
  - tests (pytest) of the CSR network functions, NAS statistics, parallel computations, attributes handling and plotting
  - ruff (lint + format), pre-commit hooks, GitHub Actions running the linters, the tests (Python 3.10 and 3.12) and the documentation build; tag pushes publish on PyPI

## v0.1.0 — 2024-08-20

First public version.
