"""Shared test setup: stub the heavy optional dependencies that mosna imports at
module load but that the tests do not need."""

import sys
import types


def _stub(name, **attrs):
    mod = types.ModuleType(name)
    for k, v in attrs.items():
        setattr(mod, k, v)
    sys.modules[name] = mod
    return mod


if "sksurv" not in sys.modules:
    _stub("sksurv")
    _stub("sksurv.linear_model", CoxnetSurvivalAnalysis=object)
    _stub("sksurv.preprocessing", OneHotEncoder=object)
if "scanorama" not in sys.modules:
    _stub("scanorama")
if "torchgmm" not in sys.modules:
    _stub("torchgmm")
    _stub("torchgmm.bayes", GaussianMixture=object)
