"""
Small array helpers shared by several modules.
"""

import functools
import sys
import warnings

import numpy as np
import pandas as pd


def ignore_warnings(*categories):
    """
    Decorator ignoring warnings of the given categories while the decorated
    function runs, without changing the warnings filters of the caller.
    """

    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            with warnings.catch_warnings():
                for category in categories:
                    warnings.simplefilter('ignore', category)
                return func(*args, **kwargs)

        return wrapper

    return decorator


def to_numpy(data):
    if isinstance(data, (pd.DataFrame, pd.Series)):
        data = data.values.ravel()
    # data can only be a cupy array if cupy has been imported
    cp = sys.modules.get('cupy')
    if cp is not None and isinstance(data, cp.ndarray):
        data = cp.asnumpy(data)
    return data


def renormalize(data, mini, maxi):
    data = data - np.min(data)
    data = data / np.max(data)
    data = data * (maxi - mini)
    data = data + mini
    return data
