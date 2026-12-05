"""Slot-level simulation: predict -> design -> transmit -> radar echo -> track update."""
from __future__ import annotations

import numpy as np

from .beamforming import design
from .covertness import kl_total
from .geometry import los_channel, steering
from .params import Params
from .radar import measure
from .tracker import Tracker
from .trajectories import REGION, bob_track


def init_tracker(rng, p: Params, x_true, kind, assoc):
    P0 = np.diag([5.0 ** 2] * 3 + [2.0 ** 2] * 3)
    x0 = x_true + rng.multivariate_normal(np.zeros(6), P0)
    return Tracker(p, x0, P0, kind=kind, assoc=assoc)


def sensing_beam(p: Params, pos, power):
    a = steering(pos, p)
    return power * np.outer(a, a.conj()) / p.nt


def run_tracking(rng, p: Params, t, pos, vel, kind="imm", assoc="pda", P_sense=None):
    """Tracking only, with a fixed-power sensing beam toward the predicted position."""
    P_sense = p.P_max if P_sense is None else P_sense
    X = np.column_stack([pos, vel])
    trk = init_tracker(rng, p, X[0], kind, assoc)
    err = np.full(len(t), np.nan)
    lost = np.zeros(len(t), bool)
    W0 = np.zeros((p.nt, p.nt), complex)
    for k in range(1, len(t)):
        trk.predict()
        xp, _ = trk.predicted_combined()
        Z = sensing_beam(p, xp[:3], P_sense)
        meas, snr, pd_, sd, dens = measure(rng, X[k], Z, W0, p)
        trk.update(meas, sd, pd_, dens)
        xe, _ = trk.estimate()
        err[k] = np.linalg.norm(xe[:3] - X[k, :3])
        lost[k] = trk.lost
    return err, lost


def region_grid(n_xy=7, n_z=3):
    xs = np.linspace(*REGION["x"], n_xy)
    ys = np.linspace(*REGION["y"], n_xy)
    zs = np.linspace(*REGION["z"], n_z)
    return np.array([(x, y, z) for x in xs for y in ys for z in zs])


_GRID_CACHE = {}


def grid_design(p: Params, g_b, modes):
    """Safe-mode design over the whole region. It does not depend on the track, so it is cached
    per Bob channel (Bob hovers in the experiments)."""
    import hashlib
    from pathlib import Path
    key = hashlib.sha1(np.round(np.r_[g_b.real, g_b.imag] * 1e9).tobytes()
                       + repr((p.P_max, p.eps, p.n_max, p.noise_unc_db)).encode()).hexdigest()[:16]
    if key not in _GRID_CACHE:
        f = Path("results/cache") / f"grid_{key}.npz"
        if f.exists():
            z = np.load(f)
            _GRID_CACHE[key] = dict(w=z["w"], Z=z["Z"], rate=float(z["rate"]), status="cached")
        else:
            r = design(p, g_b, modes, "grid", grid_pts=region_grid(), sense=False)
            f.parent.mkdir(parents=True, exist_ok=True)
            np.savez(f, w=r["w"], Z=r["Z"], rate=r["rate"])
            _GRID_CACHE[key] = r
    return _GRID_CACHE[key]


def run_covert(rng, p: Params, t, pos, vel, method="modes", kind="imm", assoc="pda",
               design_every=1):
    """Closed loop. Returns per-slot covert rate, true KL / (2 eps^2), track error, safe-mode
    flags, and Willie's true received powers lam0 (no covert signal) and lam1 (with it) at the
    smallest noise power, for the detector test."""
    X = np.column_stack([pos, vel])
    B = bob_track(p, t)
    trk = init_tracker(rng, p, X[0], kind, assoc)
    out = {k: np.full(len(t), np.nan) for k in ("rate", "kl_ratio", "err")}
    out["safe"] = np.zeros(len(t), bool)
    out["lam0"] = np.full(len(t), np.nan)
    out["lam1"] = np.full(len(t), np.nan)
    res = None
    for k in range(1, len(t)):
        modes = trk.predict()
        g_b = los_channel(B[k], p)
        safe = trk.lost or method == "grid"
        if res is None or (k - 1) % design_every == 0:
            if safe:
                res = grid_design(p, g_b, modes)
            elif method == "perfect":
                res = design(p, g_b, [(1.0, X[k], np.eye(6) * 1e-6)], "point")
            else:
                res = design(p, g_b, modes, method)
        w, Z = res["w"], res["Z"]
        h_true = los_channel(X[k, :3], p)
        out["kl_ratio"][k] = kl_total(h_true, w, Z, p.sw2_lo, p.n_max) / (2 * p.eps ** 2)
        out["lam0"][k] = float(np.real(h_true.conj() @ Z @ h_true)) + p.sw2_lo
        out["lam1"][k] = out["lam0"][k] + float(np.abs(h_true.conj() @ w) ** 2)
        out["rate"][k] = res["rate"]
        out["safe"][k] = safe
        meas, snr, pd_, sd, dens = measure(rng, X[k], Z, np.outer(w, w.conj()), p)
        trk.update(meas, sd, pd_, dens)
        xe, _ = trk.estimate()
        out["err"][k] = np.linalg.norm(xe[:3] - X[k, :3])
    return out
