#! /usr/bin/env python3

"""
Multi-Omics Spatial Network Analysis
====================================

Extract clinically relevant features from spatial omics data, using spatial
networks (``scipy.sparse`` CSR adjacency matrices built with tysserand), and
train predictive models against clinical outcomes.

All public functions are available from the package namespace::

    import mosna
    mixmat = mosna.mixing_matrix(nodes, A, attributes)

``from mosna import mosna`` still works but is deprecated (``FutureWarning``).

Submodules, following the stages of the pipeline:

- ``preprocessing``: data transformations, nodes tables, batch correction
- ``assortativity``: assortativity and mixing matrices, permutation nulls
- ``nas``: Neighbors Aggregation Statistics and spatial omic features
- ``niches``: alternative niche methods, dimensionality reduction, clustering
- ``models``: data cleaning, logistic / stepwise regressions, XGBoost, risk ratios
- ``survival``: survival thresholds and plots
- ``plotting``: PCA, heatmaps, distributions, clusters and niches plots
- ``screening``: screening of NAS / niches parameters against outcomes
- ``generators``: toy networks with known assortativity

Settings: ``mosna.gpu_clustering`` (RAPIDS GPU clustering, detected on first
use, set it to False to force the CPU path) and ``mosna.WORKER_MEMORY_DEFAULT``
(memory budget of a parallel worker).

Messages are logged with the ``logging`` module (``mosna`` logger, INFO level
to stdout by default): silence them with
``logging.getLogger('mosna').setLevel(logging.WARNING)``.

Heavy optional libraries (torch via torchgmm, RAPIDS, umap, hdbscan,
leidenalg, scanorama, sksurv, xgboost) are imported inside the functions that
use them: importing all of them costs ~1.4 GB per process, which is paid again
by every worker process of parallel computations.
"""

import sys

from . import _logging
from ._utils import to_numpy, renormalize
from .generators import *
from .preprocessing import *
from .assortativity import *
from .nas import *
from .niches import *
from .models import *
from .survival import *
from .plotting import *
from .screening import *
from ._settings import SettingsModule

sys.modules[__name__].__class__ = SettingsModule
del sys, SettingsModule
