# API reference

Every public function is available from the package namespace (`import mosna`,
then `mosna.mixing_matrix(...)`); the pages below group them by module,
following the stages of the pipeline.

| Module | Content |
| ------ | ------- |
| [preprocessing](preprocessing.md) | data transformations, nodes tables, batch correction |
| [assortativity](assortativity.md) | assortativity and mixing matrices, permutation nulls |
| [nas](nas.md) | Neighbors Aggregation Statistics and spatial omic features |
| [niches](niches.md) | alternative niche methods, dimensionality reduction, clustering |
| [models](models.md) | data cleaning, logistic / stepwise regressions, XGBoost, risk ratios |
| [survival](survival.md) | survival thresholds and plots |
| [plotting](plotting.md) | PCA, heatmaps, distributions, clusters and niches plots |
| [screening](screening.md) | screening of NAS / niches parameters against outcomes |
| [generators](generators.md) | toy networks with known assortativity |

Settings: `mosna.gpu_clustering` (RAPIDS GPU clustering, detected on first use,
set it to `False` to force the CPU path) and `mosna.WORKER_MEMORY_DEFAULT`
(memory budget of a parallel worker).
