"""Functions used in the current Simulation 5 experiment."""
import numpy as np



def hat_coordinates(z, k):
    scaled = np.clip(z, 0, 1)*k
    left = np.minimum(scaled.astype(int), k-1)
    return left, scaled-left


def sufficient_statistics(z, response, k, weights=None):
    """Gram matrix and response products without an m-by-K dense matrix."""
    left, t = hat_coordinates(z, k)
    w = np.ones_like(z) if weights is None else weights
    diagonal = (np.bincount(left, w*(1-t)**2, minlength=k+1)
                + np.bincount(left+1, w*t*t, minlength=k+1))
    off = np.bincount(left, w*t*(1-t), minlength=k)
    rhs = (np.bincount(left, w*(1-t)*response, minlength=k+1)
           + np.bincount(left+1, w*t*response, minlength=k+1))
    return diagonal, off, rhs


def predict(z, knots):
    left, t = hat_coordinates(z, len(knots)-1)
    return knots[left]*(1-t)+knots[left+1]*t
