"""Warden trackers.

IMMPDA: interacting multiple model filter (Blom and Bar-Shalom, 1988) whose mode-matched EKFs
use probabilistic data association (Bar-Shalom and Tse, 1975), so it handles missed detections
and clutter. Modes: constant velocity, two coordinated turns (+/- turn_rate) and a manoeuvre
model with high process noise (stops, climbs, speed changes).

The baseline (CV-EKF with nearest-neighbour association, one mode) matches the trackers used in
prior covert ISAC work, which assume a constant-velocity warden.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import chi2

from .params import Params
from .radar import H_jac, h_meas


def F_cv(T):
    F = np.eye(6)
    F[0, 3] = F[1, 4] = F[2, 5] = T
    return F


def F_ct(T, w):
    F = F_cv(T)
    s, c = np.sin(w * T), np.cos(w * T)
    F[0, 3], F[0, 4] = s / w, -(1 - c) / w
    F[1, 3], F[1, 4] = (1 - c) / w, s / w
    F[3, 3], F[3, 4] = c, -s
    F[4, 3], F[4, 4] = s, c
    return F


def Q_wna(T, q):
    q1 = np.array([[T ** 3 / 3, T ** 2 / 2], [T ** 2 / 2, T]]) * q
    Q = np.zeros((6, 6))
    for k in range(3):
        Q[np.ix_([k, k + 3], [k, k + 3])] = q1
    return Q


@dataclass
class Mode:
    name: str
    F: np.ndarray
    Q: np.ndarray


def make_modes(p: Params, kind="imm"):
    T = p.dT
    if kind == "cv":
        return [Mode("cv", F_cv(T), Q_wna(T, p.q_cv))]
    return [Mode("cv", F_cv(T), Q_wna(T, p.q_cv)),
            Mode("ct+", F_ct(T, p.turn_rate), Q_wna(T, p.q_cv)),
            Mode("ct-", F_ct(T, -p.turn_rate), Q_wna(T, p.q_cv)),
            Mode("man", F_cv(T), Q_wna(T, p.q_man))]


def _wrap(nu):
    nu = nu.copy()
    nu[2:] = np.angle(np.exp(1j * nu[2:]))
    return nu


class Tracker:
    def __init__(self, p: Params, x0, P0, kind="imm", assoc="pda", p_stay=0.95):
        self.p = p
        self.modes = make_modes(p, kind)
        m = len(self.modes)
        self.assoc = assoc
        self.Pi = np.full((m, m), (1 - p_stay) / max(m - 1, 1)) if m > 1 else np.ones((1, 1))
        np.fill_diagonal(self.Pi, p_stay if m > 1 else 1.0)
        self.mu = np.full(m, 1.0 / m)
        self.x = [np.array(x0, float) for _ in range(m)]
        self.P = [np.array(P0, float) for _ in range(m)]
        self.gamma = chi2.ppf(p.gate_prob, 4)
        self.misses = 0
        self.lost = False
        self.pred = None

    # ----------------------------------------------------------------- IMM predict
    def predict(self):
        m = len(self.modes)
        cbar = self.Pi.T @ self.mu                       # predicted mode probabilities
        mix = (self.Pi * self.mu[:, None]) / np.maximum(cbar[None, :], 1e-300)
        xp, Pp = [], []
        for j, md in enumerate(self.modes):
            x0 = sum(mix[i, j] * self.x[i] for i in range(m))
            P0 = sum(mix[i, j] * (self.P[i] + np.outer(self.x[i] - x0, self.x[i] - x0))
                     for i in range(m))
            xp.append(md.F @ x0)
            Pp.append(md.F @ P0 @ md.F.T + md.Q)
        self.pred = (cbar, xp, Pp)
        return self.predicted_modes()

    def predicted_modes(self):
        """List of (prob, mean (6,), cov (6,6)) for the next slot, used by the robust design."""
        cbar, xp, Pp = self.pred
        return [(cbar[j], xp[j], Pp[j]) for j in range(len(xp))]

    def predicted_combined(self):
        cbar, xp, Pp = self.pred
        x = sum(c * xx for c, xx in zip(cbar, xp))
        P = sum(c * (PP + np.outer(xx - x, xx - x)) for c, xx, PP in zip(cbar, xp, Pp))
        return x, P

    # ----------------------------------------------------------------- update
    def update(self, meas, sd, pd_, clutter_density):
        cbar, xp, Pp = self.pred
        R = np.diag(np.asarray(sd) ** 2)
        lam = max(clutter_density, 1e-30)
        pg = self.p.gate_prob
        Lam = np.zeros(len(self.modes))
        any_gated = False
        for j in range(len(self.modes)):
            H = H_jac(xp[j], self.p)
            S = H @ Pp[j] @ H.T + R
            Si = np.linalg.inv(S)
            K = Pp[j] @ H.T @ Si
            zhat = h_meas(xp[j], self.p)
            nus = [_wrap(z - zhat) for z in meas]
            d2 = np.array([nu @ Si @ nu for nu in nus]) if nus else np.zeros(0)
            g = d2 <= self.gamma
            nus = [nu for nu, ok in zip(nus, g) if ok]
            d2 = d2[g]
            any_gated |= bool(len(nus))
            norm = 1.0 / np.sqrt((2 * np.pi) ** 4 * np.linalg.det(S))
            if self.assoc == "nn":
                if nus:
                    i = int(np.argmin(d2))
                    nu = nus[i]
                    self.x[j] = xp[j] + K @ nu
                    self.P[j] = Pp[j] - K @ S @ K.T
                    Lam[j] = norm * np.exp(-0.5 * d2[i])
                else:
                    self.x[j], self.P[j] = xp[j], Pp[j]
                    Lam[j] = 1.0
                continue
            Li = pd_ * norm * np.exp(-0.5 * d2) / lam
            b = 1 - pd_ * pg
            den = b + Li.sum()
            beta = Li / den
            beta0 = b / den
            if nus:
                N = np.array(nus)
                nu = beta @ N
                spread = (N.T * beta) @ N - np.outer(nu, nu)
            else:
                nu = np.zeros(4); spread = np.zeros((4, 4))
            Pc = Pp[j] - K @ S @ K.T
            self.x[j] = xp[j] + K @ nu
            self.P[j] = beta0 * Pp[j] + (1 - beta0) * Pc + K @ spread @ K.T
            Lam[j] = den
        mu = Lam * cbar
        self.mu = mu / mu.sum() if mu.sum() > 0 else cbar
        self.misses = 0 if any_gated else self.misses + 1
        self.lost = self.misses >= self.p.miss_lost

    def estimate(self):
        x = sum(m * xx for m, xx in zip(self.mu, self.x))
        P = sum(m * (PP + np.outer(xx - x, xx - x)) for m, xx, PP in zip(self.mu, self.x, self.P))
        return x, P
