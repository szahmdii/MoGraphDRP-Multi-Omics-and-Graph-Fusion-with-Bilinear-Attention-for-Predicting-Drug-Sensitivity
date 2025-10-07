"""
Module for evaluation metrics.
Computes RMSE, MSE, MAE, R2, Pearson, Spearman, and Concordance Index.
"""

import math
import numpy as np
from scipy import stats
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error

def rmse(y, f):
    return math.sqrt(mean_squared_error(y, f))

def mse(y, f):
    return mean_squared_error(y, f)

def pearson(y, f):
    return np.corrcoef(y, f)[0, 1]

def spearman(y, f):
    return stats.spearmanr(y, f)[0]

def ci(y, f):
    ind = np.argsort(y)
    y = y[ind]
    f = f[ind]
    i = len(y) - 1
    j = i - 1
    z = 0.0
    S = 0.0
    while i > 0:
        while j >= 0:
            if y[i] > y[j]:
                z += 1
                u = f[i] - f[j]
                if u > 0:
                    S += 1
                elif u == 0:
                    S += 0.5
            j -= 1
        i -= 1
        j = i - 1
    return S / z
