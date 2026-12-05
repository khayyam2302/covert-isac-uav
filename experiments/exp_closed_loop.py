"""Experiment 4: closed loop over manoeuvring trajectories.

Schemes (tracker + design):
  perfect   true warden position, point constraint (upper bound, not achievable)
  plugin    IMM-PDA + point constraint at the prediction (non-robust)
  prior     CV-EKF (nearest neighbour) + norm-ball robust design (prior-work approach)
  proposed  IMM-PDA + mode-aware robust design, safe mode when the track is lost
  nosense   no tracking, covertness enforced on a grid over the whole region

    python -m experiments.exp_closed_loop --runs 8 --T 10
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from covert.params import Params
from covert.sim import run_covert
from covert.trajectories import random_manoeuvre_track
from experiments.common import save

OUT = Path("results/closed_loop_runs")

SCHEMES = {"perfect": ("perfect", "imm", "pda"), "plugin": ("point", "imm", "pda"),
           "prior": ("ball", "cv", "nn"), "proposed": ("modes", "imm", "pda"),
           "nosense": ("grid", "imm", "pda")}


def one(args):
    scheme, r, T = args
    p = Params()
    t, pos, vel = random_manoeuvre_track(np.random.default_rng(1000 + r), p, T)
    m, kind, assoc = SCHEMES[scheme]
    t0 = time.time()
    o = run_covert(np.random.default_rng(5000 + r), p, t, pos, vel, m, kind, assoc)
    o = {k: [None if (isinstance(x, float) and np.isnan(x)) else (bool(x) if isinstance(x, np.bool_) else float(x))
             for x in v] for k, v in o.items()}
    print(f"{scheme:9s} run {r} {time.time() - t0:6.0f}s", flush=True)
    row = dict(scheme=scheme, run=r, T=T, seconds=time.time() - t0, **o)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{scheme}_{r}_T{T:g}.json").write_text(json.dumps(row))
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=8)
    ap.add_argument("--T", type=float, default=10.0)
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--schemes", nargs="+", default=list(SCHEMES))
    a = ap.parse_args()
    jobs = [(s, r, a.T) for r in range(a.runs) for s in a.schemes
            if not (OUT / f"{s}_{r}_T{a.T:g}.json").exists()]      # resumable
    with ProcessPoolExecutor(a.procs) as ex:
        futs = [ex.submit(one, j) for j in jobs]
        for f in as_completed(futs):
            f.result()
    rows = [json.loads((OUT / f"{s}_{r}_T{a.T:g}.json").read_text())
            for r in range(a.runs) for s in a.schemes]
    save("closed_loop", {"runs": a.runs, "T": a.T, "rows": rows})


if __name__ == "__main__":
    main()
