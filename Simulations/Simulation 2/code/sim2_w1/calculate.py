"""Population W1 for the three releases in the main Simulation 2 table.

Run with: python simulation_reproduction/sim2_w1/calculate.py

The warp keeps each sign pair and transports Z monotonically within the pair.
The four one-dimensional optimal potentials can all be centered at z=1/2.
Each then has absolute value <= 1/2, so together they are 1-Lipschitz for
the paper's joint metric (changing one sign costs 2). Thus the within-pair
transport is optimal for the joint laws. The density of each original pair
contains only Fourier frequencies 0, 1, 2. Summing over the k cells, k >= 3,
cancels the two nonconstant frequencies. The remaining mean displacement is
the area between warp_F and the identity, times the pair mass divided by k.
The inverse map gives the same area. Reflection gives the same area for ++
and --, whose combined mass is 5/8. The opposite signs have mass 3/8.

For the mixture, write l(z) = p_{++}(z) - 1/2, and L' = l. The -- density
is the ++ density shifted by half a period. The target R has density 1/2
on each diagonal pair. Find c < t < d with L(c) = L(t) = L(d), t=(c+d)/2,
surrounding the single interval where l > 0. This positive interval lies in
(0,1/4), where l is strictly concave. Outside that quarter l < 0.

Here is a transport from P0 to R. Keep the diagonal signs. Send all
opposite-sign mass to -- on [c,d], and to ++ on [c+1/2,d+1/2]. Elsewhere
split it to give both diagonals density 1/2. This costs 2 P0(X != Y)=3/4.
Then match Z monotonically within each diagonal. On [c,d] the cumulative
excess on ++ is L(z)-L(c); on -- it is its negative. The translated interval
has the same cost and the excess is zero elsewhere. The additional cost is
4 times the integral of |L(z)-L(c)| from c to d.

For the matching lower bound, let v be the unit-slope tent on [c,d], the
negative of that tent on the translated interval, and zero elsewhere.
On ++, -- and the opposite signs use respectively v, -v and 2-|v| as a
joint 1-Lipschitz potential. Its expectation under P0 minus its expectation
under R is 3/4 + 4 integral(tent * l). Integration by parts gives the
transport cost above: L(z)-L(c) is negative before t and positive after t.
The two expressions are evaluated separately below. For the release
(1-delta)P0 + delta R, duality then gives W1 = delta * W1(P0,R).
"""

import csv
import json
from pathlib import Path
import sys

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq, root


HERE = Path(__file__).resolve().parent
CODE = HERE.parent / "code"
sys.path.insert(0, str(CODE / "plm"))
sys.path.insert(0, str(CODE / "sim"))
from popgrid import warp_F
from sim2_rates import NS_POP


def warp_distance(row):
    a, k = row["a"], row["k"]
    if k < 3:
        raise ValueError("The cell averaging formula requires k >= 3.")

    # Interior zeros of warp_F(u)-u delimit the absolute-value integrals.
    crossing = brentq(lambda u: 4 * np.tan(np.pi * u) - a * np.cos(2 * np.pi * u), 0, 0.25)

    def area(y, zeros):
        return quad(lambda u: abs(warp_F(u, a, 1, y) - u), 0, 1,
                    points=zeros, epsabs=1e-14, epsrel=1e-13)[0]

    return (5 * area(1, [crossing]) + 3 * area(-1, [0.25, 0.5, 0.75])) / (8 * k)


def mixture_constant():
    omega = 2 * np.pi

    def excess(z):
        return ((1 + 0.5 * np.sin(omega * z)) * (1.25 + 0.4 * np.cos(omega * z)) / 4
                - 0.5)

    def primitive(z):
        return (-3 * z / 16 - 5 * np.cos(omega * z) / (32 * omega)
                + np.sin(omega * z) / (10 * omega) - np.cos(2 * omega * z) / (80 * omega))

    def balance(endpoints):
        c, d = endpoints
        midpoint_value = primitive((c + d) / 2)
        return [primitive(c) - midpoint_value, primitive(d) - midpoint_value]

    solution = root(balance, [0.02, 0.26], tol=1e-12)
    c, d = solution.x
    t = (c + d) / 2
    if not (solution.success and 0 < c < t < 0.25 < d < 0.5
            and excess(c) < 0 < excess(t) and excess(d) < 0
            and np.max(np.abs(solution.fun)) < 1e-14):
        raise ArithmeticError("The endpoints did not satisfy the mass-balance conditions.")

    transport = quad(lambda z: abs(primitive(z) - primitive(c)), c, d, points=[t])[0]
    lower_bound = quad(lambda z: min(z - c, d - z) * excess(z), c, d, points=[t])[0]
    if abs(transport - lower_bound) > 1e-14:
        raise ArithmeticError("The transport cost and its lower bound disagree.")
    return 0.75 + 4 * transport


def main():
    source = CODE / "sim" / "results" / "sim2_population.json"
    rows = json.loads(source.read_text())["rows"]
    families = ("warp_0.25", "warp_0.5", "mixture")
    by_family = {f: {r["n"]: r for r in rows if r["fam"] == f} for f in families}
    # Use the same grid as plot.py, including one point for each n.
    ns = NS_POP
    constant = mixture_constant()
    print(f"W1(P0, R) = {constant:.12f}")

    distances = {f: [] for f in families}
    path = HERE / "population_w1.csv"
    with path.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["n", "w1_alpha_1_4", "w1_alpha_1_2", "w1_alpha_1_and_2"])
        for n in ns:
            for family in families:
                row = by_family[family][n]
                value = row["delta"] * constant if family == "mixture" else warp_distance(row)
                distances[family].append(value)
            writer.writerow([n, *(distances[f][-1] for f in families)])

    for family in families:
        fit_rows = [by_family[family][n] for n in ns]
        log_errors = np.log([r["err"] for r in fit_rows])
        log_cert = np.log([r["cert"] for r in fit_rows])
        log_w1 = np.log(distances[family])
        print(f"{family}: cert slope {np.polyfit(log_cert, log_errors, 1)[0]:.9f}, "
              f"W1 slope {np.polyfit(log_w1, log_errors, 1)[0]:.9f}")


if __name__ == "__main__":
    main()
