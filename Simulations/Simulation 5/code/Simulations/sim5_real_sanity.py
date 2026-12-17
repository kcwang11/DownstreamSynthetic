"""Functions used in the current Simulation 5 experiment."""
import numpy as np



def h(z, alpha):
    t = 2*z-1
    return t*np.abs(t) if alpha == 2 else np.abs(t)**alpha
