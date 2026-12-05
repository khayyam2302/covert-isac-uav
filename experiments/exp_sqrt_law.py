"""Experiment 3: covert rate versus Willie's maximum observation length n_max and his
noise-power uncertainty, for the proposed design at 5 m tracking uncertainty.

    python -m experiments.exp_sqrt_law --geoms 10
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from multiprocessing import Pool

import numpy as np

from covert.beamforming import design
from covert.covertness import c_r
from covert.geometry import los_channel
from covert.params import Params
from experiments.common import draw_positions, save


def one(args):
    n, rho, g, q = args
    p = replace(Params(), n_max=n, noise_unc_db=rho)
    gb = los_channel(p.p_bob, p)
    P = np.diag([25.0] * 3 + [4.0] * 3)
    res = design(p, gb, [(1.0, np.r_[q, 10.0, 0, 0], P)], "modes")
    return dict(n_max=n, rho_db=rho, geom=g, rate=res["rate"], c_r=c_r(p.eps, n),
                c_r_approx=2 * p.eps / np.sqrt(n))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--geoms", type=int, default=10)
    ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args()
    pos = draw_positions(np.random.default_rng(7), a.geoms)
    jobs = [(n, r, g, q) for n in [1e3, 1e4, 1e5, 1e6, 1e7] for r in [0.0, 1.0, 3.0]
            for g, q in enumerate(pos)]
    with Pool(a.procs) as pool:
        rows = pool.map(one, jobs)
    save("sqrt_law", {"geoms": a.geoms, "rows": rows})


if __name__ == "__main__":
    main()
