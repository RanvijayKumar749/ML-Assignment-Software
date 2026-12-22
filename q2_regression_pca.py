# q2_regression_pca.py
import numpy as np

def linear_regression(x, y, predict_x=None):
    x = np.array(x, dtype=float)
    y = np.array(y, dtype=float)
    if len(x) != len(y) or len(x) < 2:
        raise ValueError("X and Y must have the same length and at least 2 values.")
    slope = np.sum((x-x.mean())*(y-y.mean())) / np.sum((x-x.mean())**2)
    intercept = y.mean() - slope*x.mean()
    prediction = None if predict_x is None else intercept + slope*predict_x
    return slope, intercept, prediction

def pca(data, components=2):
    X = np.array(data, dtype=float)
    if X.shape[0] < 2:
        raise ValueError("At least 2 rows are required.")
    Z = (X-X.mean(axis=0))/X.std(axis=0, ddof=1)
    cov = np.cov(Z, rowvar=False)
    values, vectors = np.linalg.eigh(cov)
    order = np.argsort(values)[::-1]
    values, vectors = values[order], vectors[:, order]
    transformed = Z @ vectors[:, :components]
    return Z, cov, values, vectors, transformed
