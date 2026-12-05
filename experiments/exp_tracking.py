"""Experiment 1: tracking a manoeuvring warden, CV-EKF (nearest neighbour) vs IMM-PDA,
as a function of clutter rate. Writes results/tracking.json.

    python -m experiments.exp_tracking --runs 50 --T 60
"""
from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from covert.params import Params
from covert.sim import run_tracking
from covert.trajectories import random_manoeuvre_track

TRACKERS = {"CV-EKF (NN)": ("cv", "nn"), "CV-EKF (PDA)": ("cv", "pda"), "IMM-PDA": ("imm", "pda")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=50)
    ap.add_argument("--T", type=float, default=60.0)
    ap.add_argument("--clutter", type=float, nargs="+", default=[0.0, 1.0, 3.0, 5.0])
    ap.add_argument("--rcs", type=float, default=0.01)
    ap.add_argument("--psense", type=float, default=1.0, help="sensing power toward the track (W)")
    a = ap.parse_args()
    base = Params(rcs=a.rcs)
    out = {"params": {"runs": a.runs, "T": a.T, "rcs": a.rcs, "psense": a.psense}, "results": {}}
    for lam in a.clutter:
        p = replace(base, clutter_rate=lam)
        row = {}
        for name, (kind, assoc) in TRACKERS.items():
            rmse, lost, p95 = [], [], []
            for r in range(a.runs):
                rng_traj = np.random.default_rng(1000 + r)        # same trajectories for all
                t, pos, vel = random_manoeuvre_track(rng_traj, p, a.T)
                rng = np.random.default_rng(5000 + r)              # same measurement seeds
                err, lo = run_tracking(rng, p, t, pos, vel, kind, assoc, P_sense=a.psense)
                e = err[1:]
                rmse.append(float(np.sqrt(np.nanmean(e ** 2))))
                p95.append(float(np.nanpercentile(e, 95)))
                lost.append(float(lo.mean()))
            row[name] = {"rmse_median": float(np.median(rmse)), "err_p95_median": float(np.median(p95)),
                         "lost_frac_mean": float(np.mean(lost)), "rmse_all": rmse}
            print(f"clutter={lam:4.1f} {name:14s} RMSE med {np.median(rmse):7.2f} m  "
                  f"p95 {np.median(p95):7.2f} m  lost {np.mean(lost):.3f}", flush=True)
        out["results"][str(lam)] = row
    Path("results").mkdir(exist_ok=True)
    Path(f"results/tracking_p{a.psense:g}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
