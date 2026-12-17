"""Functions used in the current Simulation 5 experiment."""
import numpy as np
from scipy.integrate import quad
from Simulations.sim5_real_sanity import h


def coupling_cost(alpha, frequency, mean_scale_sum=0.9):
    """Cost of the within-period coupling; an upper bound, not an OT solve."""
    if frequency == 1:
        change = 0.
        for sign in (1, -1):
            def integrand(v):
                source = v/2 if sign == 1 else (1+v)/2
                return abs(float(h(np.asarray(source), alpha)-h(np.asarray(v), alpha)))
            change += 0.5*quad(integrand, 0, 1, points=[0.25, 1/3, 0.5, 2/3, 0.75], epsabs=1e-11)[0]
    else:
        if frequency % 2:
            raise ValueError('Analytic coupling formula requires even frequencies or frequency=1')
        edges = np.arange(frequency+1)/frequency
        mid = (np.arange(frequency)+0.5)/frequency
        def primitive(z):
            t = 2*z-1
            if alpha == 2:
                return np.abs(t)**3/6
            return np.sign(t)*np.abs(t)**(alpha+1)/(2*(alpha+1))
        change = float(np.sum(np.abs(primitive(edges[1:])-2*primitive(mid)+primitive(edges[:-1]))))
    return 1/(4*frequency)+mean_scale_sum*change
