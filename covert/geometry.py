"""Array geometry and LoS channels."""
from __future__ import annotations

import numpy as np

from .params import Params


def element_positions(p: Params) -> np.ndarray:
    """(nt, 3) element offsets of the half-wavelength UPA in the y-z plane."""
    d = p.lam / 2
    iy, iz = np.meshgrid(np.arange(p.ny) - (p.ny - 1) / 2, np.arange(p.nz) - (p.nz - 1) / 2,
                         indexing="ij")
    return np.column_stack([np.zeros(p.nt), d * iy.ravel(), d * iz.ravel()])


def angles(pos, p: Params):
    """Azimuth and elevation of pos (..., 3) seen from Alice."""
    v = np.asarray(pos, float) - np.asarray(p.p_alice)
    rng = np.linalg.norm(v, axis=-1)
    az = np.arctan2(v[..., 1], v[..., 0])
    el = np.arcsin(v[..., 2] / rng)
    return rng, az, el


def steering(pos, p: Params) -> np.ndarray:
    """Far-field steering vector with unit-modulus entries toward pos (3,)."""
    v = np.asarray(pos, float) - np.asarray(p.p_alice)
    u = v / np.linalg.norm(v)
    ph = 2 * np.pi / p.lam * (element_positions(p) @ u)
    return np.exp(1j * ph)


def los_channel(pos, p: Params) -> np.ndarray:
    """Alice -> single-antenna node channel h (nt,), so that y = h^H x + n."""
    d = np.linalg.norm(np.asarray(pos, float) - np.asarray(p.p_alice))
    return np.sqrt(p.beta0) / d * steering(pos, p)


def channel_jacobian(pos, p: Params, step: float = 0.05) -> np.ndarray:
    """dh/dp (nt, 3) by central differences, used to linearise h around a predicted position."""
    pos = np.asarray(pos, float)
    J = np.zeros((p.nt, 3), complex)
    for k in range(3):
        e = np.zeros(3); e[k] = step
        J[:, k] = (los_channel(pos + e, p) - los_channel(pos - e, p)) / (2 * step)
    return J
