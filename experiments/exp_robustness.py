"""Experiment 2: covert rate and covertness violations of each design versus tracking
uncertainty (single mode) and versus the separation of two IMM modes (manoeuvre onset).

    python -m experiments.exp_robustness --geoms 10 --samples 2000
"""
from __future__ import annotations

import argparse
from multiprocessing import Pool

import numpy as np

from covert.beamforming import design
from covert.geometry import los_channel
from covert.params import Params
from experiments.common import draw_positions, save, violation


def one(args):
    study, val, g, q, method, samples = args
    p = Params()
    rng = np.random.default_rng(10_000 + g)
    gb = los_channel(p.p_bob, p)
    v = np.array([10.0, 0.0, 0.0])
    if study == "sigma":
        P = np.diag([val ** 2] * 3 + [4.0] * 3)
        modes = [(1.0, np.r_[q, v], P)]
        true = q + rng.multivariate_normal(np.zeros(3), P[:3, :3], samples)
    else:  # two equally likely modes separated by val metres, sigma = 3 m each
        P = np.diag([9.0] * 3 + [4.0] * 3)
        off = np.array([0.0, val / 2, 0.0])
        modes = [(0.5, np.r_[q - off, v], P), (0.5, np.r_[q + off, v], P)]
        which = rng.random(samples) < 0.5
        true = np.where(which[:, None], q - off, q + off) + \
            rng.multivariate_normal(np.zeros(3), P[:3, :3], samples)
    if method == "moment":       # mode-aware design applied to one moment-matched ellipsoid
        mu = sum(m for m, _, _ in modes)
        xc = sum(m * x for m, x, _ in modes) / mu
        Pc = sum(m * (Pm + np.outer(x - xc, x - xc)) for m, x, Pm in modes) / mu
        res = design(p, gb, [(1.0, xc, Pc)], "modes")
    elif method == "modes":
        res = design(p, gb, modes, "modes", merge=False)
    elif method == "nomargin":   # ablation: linearised ellipsoid without the remainder margin
        res = design(p, gb, modes, "modes", merge=False, margin=False)
    else:
        res = design(p, gb, modes, method)
    vr, vmax = violation(rng, p, res, true, q)
    return dict(study=study, val=val, geom=g, method=method, rate=res["rate"], viol=vr,
                kl_max=vmax, alpha=res.get("alpha"), solver=res.get("solver"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--geoms", type=int, default=10)
    ap.add_argument("--samples", type=int, default=2000)
    ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args()
    pos = draw_positions(np.random.default_rng(7), a.geoms)
    jobs = []
    for s in [1.0, 2.0, 5.0, 10.0, 15.0]:
        for g, q in enumerate(pos):
            for m in ["point", "ball", "modes", "nomargin"]:
                jobs.append(("sigma", s, g, q, m, a.samples))
    for d in [0.0, 10.0, 20.0, 40.0]:
        for g, q in enumerate(pos):
            for m in ["ball", "moment", "modes"]:
                jobs.append(("separation", d, g, q, m, a.samples))
    with Pool(a.procs) as pool:
        rows = []
        for i, r in enumerate(pool.imap_unordered(one, jobs)):
            rows.append(r)
            if i % 20 == 0:
                print(f"{i}/{len(jobs)}", flush=True)
    save("robustness", {"geoms": a.geoms, "samples": a.samples, "rows": rows})


if __name__ == "__main__":
    main()
