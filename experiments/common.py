"""Shared helpers for the experiments."""
from __future__ import annotations

import json
import os
import warnings

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")      # small matrices: BLAS threads only add overhead
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")

from covert.covertness import kl_total  # noqa: E402
from covert.geometry import los_channel  # noqa: E402


def draw_positions(rng, n):
    """Warden positions in front of the array, away from Bob's direction (> 15 deg)."""
    out = []
    while len(out) < n:
        q = np.array([rng.uniform(200, 600), rng.uniform(-250, 250), rng.uniform(50, 150)])
        az = np.degrees(np.arctan2(q[1], q[0]))
        if abs(az - np.degrees(np.arctan2(-150, 350))) > 15:
            out.append(q)
    return out


def violation(rng, p, res, samples_pos, x_true):
    """Share of sampled true positions where the realised KL exceeds 2 eps^2 (1 % tolerance)."""
    from covert.covertness import f_kl
    H = np.array([los_channel(q, p) for q in samples_pos])          # (S, nt)
    lam0 = np.einsum("si,ij,sj->s", H.conj(), res["Z"], H).real + p.sw2_lo
    lam1 = lam0 + np.abs(H.conj() @ res["w"]) ** 2
    D = p.n_max * f_kl(lam1 / lam0) / (2 * p.eps ** 2)
    return float(np.mean(D > 1.01)), float(np.max(D))


def save(name, obj):
    Path("results").mkdir(exist_ok=True)
    Path(f"results/{name}.json").write_text(json.dumps(obj, indent=1))
