"""
Lazy detection of the RAPIDS stack used for GPU clustering.

The flag lives in this module; ``mosna.gpu_clustering`` reads and sets it.
"""


def _detect_gpu_clustering():
    """True if the RAPIDS stack used for GPU clustering can be imported."""
    try:
        import cupy, cugraph, cudf  # noqa: F401
        from cuml import HDBSCAN  # noqa: F401
        return True
    except Exception:
        return False


def _use_gpu_clustering():
    """
    Value of the module flag ``gpu_clustering``, detected on first use. Set
    ``mosna.gpu_clustering = False`` to force the CPU path.
    """
    flag = globals().get('gpu_clustering')
    if flag is None:
        flag = globals()['gpu_clustering'] = _detect_gpu_clustering()
    return flag


def __getattr__(name):
    # `mosna.gpu_clustering` is detected lazily, as importing RAPIDS is costly
    if name == 'gpu_clustering':
        return _use_gpu_clustering()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
