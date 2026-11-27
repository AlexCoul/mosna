"""
Package-level settings, read and set on the ``mosna`` namespace but stored
in the submodule that uses them, so that ``mosna.gpu_clustering = False``
reaches the clustering code.
"""

import importlib
import types

#: setting name -> submodule holding it
SETTINGS = {
    'gpu_clustering': '_gpu',
    'WORKER_MEMORY_DEFAULT': '_parallel',
}


def _home(name):
    return importlib.import_module(f'mosna.{SETTINGS[name]}')


class SettingsModule(types.ModuleType):
    """Module type forwarding the settings to the submodules holding them."""

    def __getattr__(self, name):
        if name in SETTINGS:
            return getattr(_home(name), name)
        raise AttributeError(f"module {self.__name__!r} has no attribute {name!r}")

    def __setattr__(self, name, value):
        if name in SETTINGS:
            setattr(_home(name), name, value)
        else:
            super().__setattr__(name, value)
