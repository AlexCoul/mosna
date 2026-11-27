# mosna: Multi-Omics Spatial Network Analysis

**mosna** analyzes spatial omics data (CODEX, IMC, MERFISH, Visium, CyCIF...) to
extract clinically relevant features from single-cell spatial measurements, and
trains predictive models against clinical outcomes (binary response or
right-censored survival). Spatial networks are built with
[tysserand](https://github.com/VeraPancaldiLab/tysserand), as `scipy.sparse`
CSR adjacency matrices.

The method is published in
[Molecular and Cellular Proteomics](https://www.mcponline.org/article/S1535-9476(26)00032-0/fulltext).

## Pipeline

| Stage | Description | Main functions |
| ----- | ----------- | -------------- |
| 1. Proportions | Global cell-type frequencies | [`transform_data`][mosna.preprocessing.transform_data], [`logistic_regression`][mosna.models.logistic_regression] |
| 2. Composed variables | Ratios of proportions | [`make_composed_variables`][mosna.models.make_composed_variables] |
| 3. Assortativity and mixing matrices | Preferential interactions between cell types | [`mixing_matrix`][mosna.assortativity.mixing_matrix], [`groups_assort_mixmat`][mosna.assortativity.groups_assort_mixmat] |
| 4. Neighbors Aggregation Statistics (NAS) and niches | Cell neighborhoods from local omics data | [`make_features_NAS`][mosna.nas.make_features_NAS], [`get_clusterer`][mosna.niches.get_clusterer], [`screen_nas_parameters`][mosna.screening.screen_nas_parameters] |

Each stage feeds predictive models: elastic-net logistic regression,
XGBoost, and Cox survival models.

## Installation

With [uv](https://docs.astral.sh/uv/), from the repository root:

```bash
uv sync                      # core library (CPU)
uv sync --extra notebooks    # + Jupyter, scanpy... for the example notebooks
uv sync --all-extras         # everything, including RAPIDS GPU acceleration
```

## Usage

All public functions are available from the package namespace:

```python
import tysserand as ty
import mosna

A = ty.build_delaunay(coords)                      # CSR adjacency matrix
mixmat = mosna.mixing_matrix(nodes, A, ['B', 'T', 'tumor'])
nas = mosna.make_features_NAS(X, A, order=2, stat_funcs='mean-std')
```

Messages are logged by the `mosna` logger (INFO level to stdout by default),
silence them with `logging.getLogger('mosna').setLevel(logging.WARNING)`.

Full analyses are in the example notebooks of the
[`examples/`](https://github.com/AlexCoul/mosna/tree/main/examples) directory:
`CODEX_CTCL*.ipynb` for a binary response, `IMC_Breast_cancer*.ipynb` for survival.

## Building this documentation

```bash
uv sync --group docs
uv run mkdocs serve     # or `mkdocs build` for a static site in site/
```
