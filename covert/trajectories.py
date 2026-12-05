"""Warden (rogue drone) trajectories.

The behaviour classes are transit, probe (turn back) and loiter (circle), in 3D with hover
and climb segments. Each trajectory is a random sequence of
manoeuvre segments, so constant-velocity trackers are stressed by turns and stops.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .params import Params

REGION = dict(x=(150.0, 650.0), y=(-300.0, 300.0), z=(40.0, 160.0))


def random_manoeuvre_track(rng, p: Params, T: float = 60.0, kinds=("cv", "turn", "hover", "climb")):
    """Return t (K,), pos (K,3), vel (K,3) sampled every p.dT."""
    dt = p.dT
    t = np.arange(0.0, T, dt)
    pos = np.zeros((len(t), 3))
    vel = np.zeros((len(t), 3))
    x = np.array([rng.uniform(*REGION["x"]), rng.uniform(-200, 200), rng.uniform(60, 130)])
    speed = rng.uniform(8, 18)
    hd = rng.uniform(-np.pi, np.pi)
    vz = 0.0
    seg_end = 0.0
    kind, omega, target_speed = "cv", 0.0, speed
    for k, tk in enumerate(t):
        if tk >= seg_end:
            kind = rng.choice(kinds, p=_probs(kinds))
            seg_end = tk + rng.uniform(3, 8)
            omega = rng.choice([-1, 1]) * np.deg2rad(rng.uniform(5, 15)) if kind == "turn" else 0.0
            target_speed = 0.0 if kind == "hover" else rng.uniform(8, 20)
            vz = rng.uniform(-2, 3) if kind == "climb" else 0.0
        # keep inside the region in front of the array: steer back toward the centre
        c = np.array([np.mean(REGION["x"]), 0.0])
        if not (REGION["x"][0] < x[0] < REGION["x"][1] and REGION["y"][0] < x[1] < REGION["y"][1]):
            want = np.arctan2(c[1] - x[1], c[0] - x[0])
            err = np.angle(np.exp(1j * (want - hd)))
            omega = np.clip(err, -np.deg2rad(15) * dt, np.deg2rad(15) * dt) / dt
        speed += np.clip(target_speed - speed, -4 * dt, 4 * dt)       # |accel| <= 4 m/s^2
        hd += omega * dt
        if not (REGION["z"][0] < x[2] < REGION["z"][1]):
            vz = -np.sign(x[2] - np.mean(REGION["z"])) * 1.0
        v = np.array([speed * np.cos(hd), speed * np.sin(hd), vz])
        x = x + v * dt
        pos[k], vel[k] = x, v
    return t, pos, vel


def _probs(kinds):
    w = {"cv": 0.35, "turn": 0.35, "hover": 0.15, "climb": 0.15}
    a = np.array([w.get(k, 0.25) for k in kinds])
    return a / a.sum()


def bob_track(p: Params, t):
    """Friendly UAV hovering at p_bob (position known to Alice via GPS)."""
    return np.tile(np.asarray(p.p_bob, float), (len(t), 1))


def load_gps_csv(path, p: Params, origin_xy=(400.0, 0.0), alt_offset=0.0):
    """Load a flight log (timestamp, latitude, longitude, altitude_m), convert to a local ENU frame, re-centre on origin_xy, and resample to p.dT."""
    df = pd.read_csv(path)
    ts = pd.to_datetime(df["timestamp"], utc=True)
    tt = (ts - ts.iloc[0]).dt.total_seconds().to_numpy()
    lat0, lon0 = np.deg2rad(df["latitude"].iloc[0]), np.deg2rad(df["longitude"].iloc[0])
    R = 6_371_000.0
    e = R * (np.deg2rad(df["longitude"]) - lon0) * np.cos(lat0)
    n = R * (np.deg2rad(df["latitude"]) - lat0)
    xyz = np.column_stack([e + origin_xy[0], n + origin_xy[1], df["altitude_m"] + alt_offset])
    t = np.arange(0, tt[-1], p.dT)
    pos = np.column_stack([np.interp(t, tt, xyz[:, k]) for k in range(3)])
    vel = np.gradient(pos, p.dT, axis=0)
    return t, pos, vel
