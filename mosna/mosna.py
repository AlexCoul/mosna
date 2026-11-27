"""
Deprecated namespace: ``from mosna import mosna``.

The code lives in the submodules of the package and every public function is
available from the package itself: use ``import mosna``.
This module will be removed in a future release.
"""

import sys
import warnings

# FutureWarning rather than DeprecationWarning: the latter is hidden by default
# when triggered from library code, and users mostly import from notebooks/scripts.
warnings.warn(
    "`from mosna import mosna` is deprecated and will be removed in a future "
    "release, use `import mosna` instead.",
    FutureWarning,
    stacklevel=2,
)

from . import *  # noqa: E402,F401,F403
from ._settings import SettingsModule  # noqa: E402

sys.modules[__name__].__class__ = SettingsModule
del sys, warnings, SettingsModule
