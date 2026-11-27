"""
Small array helpers shared by several modules.
"""

import numpy as np
import pandas as pd
import sys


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
