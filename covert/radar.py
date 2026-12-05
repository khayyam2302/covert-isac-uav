"""Monostatic radar at Alice: echo SNR, detection probability, measurements and clutter.

Measurement z = [range, radial velocity, azimuth, elevation]. Noise standard deviations
follow the usual 1/sqrt(2 SNR) scaling of range, Doppler and angle estimates, with floors for
calibration and model errors. Detection uses a square-law detector on a non-fluctuating target
(Swerling 0): P_D = Q_1(sqrt(2 SNR), sqrt(-2 ln P_FA)).
"""
from __future__ import annotations

import numpy as np
from scipy.stats import ncx2

from .geometry import angles, steering
from .params import C0, Params


def echo_snr(pos, Z, W, p: Params) -> float:
    """Post-integration echo SNR of a target at pos. Both the sensing signal Z and the
    covert signal W illuminate the target (they share the transmit array)."""
    a = steering(pos, p)
    Rx = Z + W
    tx_gain = float(np.real(a.conj() @ Rx @ a))          # W of power along the target direction
    d = np.linalg.norm(np.asarray(pos) - np.asarray(p.p_alice))
    rx_gain = p.nt                                         # receive beamforming gain
    k = p.lam ** 2 * p.rcs / ((4 * np.pi) ** 3 * d ** 4)
    return tx_gain * rx_gain * k * p.n_int / p.noise_w


def p_detect(snr: float, pfa: float) -> float:
    b2 = -2 * np.log(pfa)
    return float(ncx2.sf(b2, 2, 2 * snr))


def meas_std(snr: float, p: Params) -> np.ndarray:
    s = np.sqrt(2 * max(snr, 1e-9))
    res_r = C0 / (2 * p.B)
    t_cpi = p.n_int / p.B
    res_v = p.lam / (2 * t_cpi)
    bw = 0.886 * 2 / p.ny, 0.886 * 2 / p.nz                 # 3-dB beamwidths (rad)
    raw = np.array([res_r / s, res_v / s, bw[0] / (1.6 * s), bw[1] / (1.6 * s)])
    return np.sqrt(raw ** 2 + np.asarray(p.sig_floor) ** 2)


def h_meas(x, p: Params) -> np.ndarray:
    """Noise-free measurement of state x = [px, py, pz, vx, vy, vz]."""
    rel = x[:3] - np.asarray(p.p_alice)
    r = np.linalg.norm(rel)
    vr = rel @ x[3:] / r
    az = np.arctan2(rel[1], rel[0])
    el = np.arcsin(rel[2] / r)
    return np.array([r, vr, az, el])


def H_jac(x, p: Params) -> np.ndarray:
    rel = x[:3] - np.asarray(p.p_alice)
    px, py, pz = rel
    v = x[3:]
    r = np.linalg.norm(rel)
    rh2 = px ** 2 + py ** 2
    rh = np.sqrt(rh2)
    H = np.zeros((4, 6))
    H[0, :3] = rel / r
    H[1, :3] = v / r - (rel @ v) * rel / r ** 3
    H[1, 3:] = rel / r
    H[2, :3] = [-py / rh2, px / rh2, 0.0]
    H[3, :3] = [-px * pz / (r ** 2 * rh), -py * pz / (r ** 2 * rh), rh / r ** 2]
    return H


def measure(rng, x_true, Z, W, p: Params):
    """One slot of radar returns: list of measurement vectors (target if detected + clutter),
    plus the SNR, P_D and the noise std used, and the clutter density (per unit volume)."""
    snr = echo_snr(x_true[:3], Z, W, p)
    pd_ = p_detect(snr, p.pfa_radar)
    sd = meas_std(snr, p)
    z_true = h_meas(x_true, p)
    out = []
    if rng.random() < pd_:
        out.append(z_true + rng.normal(0, sd))
    box = np.asarray(p.clutter_box)
    vol = float(np.prod(2 * box))
    nc = rng.poisson(p.clutter_rate)
    for _ in range(nc):
        out.append(z_true + rng.uniform(-box, box))
    return out, snr, pd_, sd, p.clutter_rate / vol
