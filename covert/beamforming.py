"""Robust covert beamforming with a dual-function sensing / artificial-noise covariance.

Per slot, solve (semidefinite relaxation, W = w w^H):

    max_{W, Z}  g_b^H W g_b                       (kappa = 0: Bob removes the known sensing signal)
    s.t.        h^H (W - c_r Z) h <= c_r s_lo^2    for all h in the warden uncertainty set   (C1)
                a(p_hat)^H Z a(p_hat) >= G_min       sensing gain toward the predicted warden   (C2)
                tr(W) + tr(Z) <= P_max                                                        (C3)
                W, Z >= 0                                                                     (C4)

Uncertainty sets for C1:
  "modes"  proposed: one ellipsoid per active IMM mode, from the mode-conditioned predicted
           covariance at confidence 1 - delta, steering vector linearised around the mode mean,
           enforced exactly over the linearised set with the S-procedure (3+1 real LMI per mode);
  "ball"   prior work: one norm ball on the channel error, radius from the combined covariance;
  "point"  non-robust: plug in the predicted position;
  "grid"   no sensing / track lost: point constraints on a grid covering the whole region.

Because every quadratic form in "modes", "ball" and "point" involves only a few vectors, the
optimum lies in their span; the problem is solved in that subspace (exact, much faster).
The rank-one extraction w = sqrt(l1) v1 satisfies w w^H <= W, so C1 still holds after it.
"""
from __future__ import annotations

import cvxpy as cp
import numpy as np
from scipy.stats import chi2

from .covertness import c_r
from .geometry import channel_jacobian, los_channel, steering
from .params import Params


def _orth(vecs):
    A = np.column_stack(vecs)
    U, s, _ = np.linalg.svd(A, full_matrices=False)
    return U[:, s > 1e-9 * s[0]]


def _herm(M):
    return (M + M.H) / 2


def _s_lemma(A, hh, T, Qs, rhs, c):
    """LMI that is sufficient for (hh + T v)^H A (hh + T v) <= c for every real v with
    v^T Q_i v <= rhs_i for all i (S-procedure with one multiplier per constraint)."""
    n = T.shape[1]
    M = cp.real(T.conj().T @ A @ T)
    b = cp.real(T.conj().T @ A @ hh)
    a0 = cp.real(hh.conj() @ A @ hh) - c
    mus = [cp.Variable(nonneg=True) for _ in Qs]
    top = sum(mu * Q for mu, Q in zip(mus, Qs)) - M
    corner = -a0 - sum(mu * r for mu, r in zip(mus, rhs))
    L = cp.bmat([[top, -cp.reshape(b, (n, 1), order="C")],
                 [-cp.reshape(b, (1, n), order="C"), cp.reshape(corner, (1, 1), order="C")]])
    return (L + L.T) / 2 >> 0


def _complex_s_lemma(A, hh, Sinv, c):
    """LMI equivalent to (hh + e)^H A (hh + e) <= c for all complex e with e^H Sinv e <= 1."""
    m = len(hh)
    T = np.hstack([np.eye(m), 1j * np.eye(m)])          # e = T v, v real (2m)
    Qr = np.real(T.conj().T @ Sinv @ T)
    return _s_lemma(A, hh, T, [(Qr + Qr.T) / 2], [1.0], c)


def remainder_radius(p0, E, h0, J, p, n_dir=400, safety=1.2, seed=0):
    """Upper estimate of max ||h(p0+u) - h0 - J u|| over the ellipsoid u^T E^-1 u <= 1,
    from directions on its boundary (the remainder grows with |u|)."""
    rng = np.random.default_rng(seed)
    Lc = np.linalg.cholesky(E)
    d = rng.normal(size=(n_dir, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    best = 0.0
    for v in d:
        u = Lc @ v
        best = max(best, np.linalg.norm(los_channel(p0 + u, p) - h0 - J @ u))
    return safety * best


def _merge_modes(modes, thr=1.0):
    """Greedy merge of IMM modes whose predicted positions are statistically indistinguishable
    (Mahalanobis distance of the means below thr under the summed covariances). Merged modes are
    moment-matched. Modes that separate (e.g. during a turn) keep their own ellipsoids."""
    groups = []
    for mu, x, P in sorted(modes, key=lambda t: -t[0]):
        for g in groups:
            mg, xg, Pg = g
            d = x[:3] - xg[:3]
            if d @ np.linalg.solve(P[:3, :3] + Pg[:3, :3], d) < thr ** 2:
                mt = mg + mu
                xn = (mg * xg + mu * x) / mt
                Pn = (mg * (Pg + np.outer(xg - xn, xg - xn)) + mu * (P + np.outer(x - xn, x - xn))) / mt
                g[0], g[1], g[2] = mt, xn, Pn
                break
        else:
            groups.append([mu, x.copy(), P.copy()])
    return [tuple(g) for g in groups]


def _worst_margin(w, Z, hh, Sinv, c):
    """max over mu >= 0 of lambda_min of the S-lemma matrix for fixed (w, Z): >= 0 certifies that
    |(hh+e)^H w|^2 - c_r (hh+e)^H Z (hh+e) <= c for every e with e^H Sinv e <= 1 (exact, S-lemma
    is lossless for one complex quadratic constraint). Inputs are in subspace coordinates; Z here
    is c_r * Z and c = c_r * s^2."""
    from scipy.optimize import minimize_scalar
    A = np.outer(w, w.conj()) - Z
    Ah = A @ hh
    hAh = float(np.real(hh.conj() @ Ah))
    top_c = c - hAh
    if top_c < 0:
        return top_c
    m = len(hh)

    def lmin(mu):
        M = np.zeros((m + 1, m + 1), complex)
        M[:m, :m] = mu * Sinv - A
        M[:m, m] = -Ah
        M[m, :m] = -Ah.conj()
        M[m, m] = -mu + top_c
        return float(np.linalg.eigvalsh((M + M.conj().T) / 2)[0])
    r = minimize_scalar(lambda u: -lmin(u), bounds=(0.0, top_c), method="bounded",
                        options={"xatol": 1e-12 * max(top_c, 1e-30)})
    return max(-r.fun, lmin(0.0), lmin(top_c))


def design(p: Params, g_b, pred_modes, method="modes", grid_pts=None, solver=None, sense=True,
           merge=True, margin=True):
    """pred_modes: list of (prob, mean (6,), cov (6,6)). Returns dict with w, Z, status, rate.

    After solving, the rank-one beam is certified against every ellipsoidal or point constraint
    and scaled down if the solver's tolerance left a violation, so the returned design always
    satisfies C1 on the stated uncertainty set."""
    cr = c_r(p.eps, p.n_max)
    sc = 1.0 / np.sqrt(p.noise_w)          # channels in units of sqrt(noise power)
    s2 = p.sw2_lo / p.noise_w
    g_b_raw = g_b
    g_b = g_b * sc
    ch = lambda q: los_channel(q, p) * sc                 # noqa: E731
    jac = lambda q: channel_jacobian(q, p) * sc            # noqa: E731
    chi = chi2.ppf(1 - p.delta, 3)

    active = [(mu, x, P) for mu, x, P in pred_modes if mu >= p.mode_min] or \
             [max(pred_modes, key=lambda t: t[0])]
    mus = np.array([m for m, _, _ in pred_modes])
    xc = sum(m * x for m, x, _ in pred_modes) / mus.sum()
    Pc = sum(m * (P + np.outer(x - xc, x - xc)) for m, x, P in pred_modes) / mus.sum()
    p_hat = xc[:3]
    a_s = steering(p_hat, p)

    ell, pts = [], []                       # (h0, J, Pu, rho_r) ellipsoids / point channels
    vecs = [g_b, a_s]
    if method == "modes":
        groups = _merge_modes(active) if merge else active
        for mu, x, P in groups:
            Pp = P[:3, :3] + 1e-6 * np.eye(3)
            h0, J = ch(x[:3]), jac(x[:3])
            rho = sc * remainder_radius(x[:3], Pp * chi, h0 / sc, J / sc, p) if margin \
                else 1e-9 * np.linalg.norm(h0)     # ablation: linearised set without margin
            ell.append((h0, J, Pp * chi, rho))
            vecs += [h0] + [J[:, k] for k in range(3)]
    elif method == "ball":
        h0, J = ch(p_hat), jac(p_hat)
        rho2 = chi * float(np.max(np.linalg.eigvalsh(J @ Pc[:3, :3] @ J.conj().T).real))
        ell.append((h0, None, None, np.sqrt(rho2)))
        vecs += [h0] + [J[:, k] for k in range(3)]
    elif method == "point":
        pts.append(ch(p_hat))
        vecs += pts
    elif method == "grid":
        pts = [ch(q) for q in grid_pts]
        vecs = None
    else:
        raise ValueError(method)

    U = np.eye(p.nt, dtype=complex) if vecs is None else _orth(vecs)
    m = U.shape[1]
    proj = lambda v: U.conj().T @ v            # noqa: E731
    sets = []                                   # (hh, Sinv) in subspace coordinates
    for h0, J, Pu, rho in ell:
        hh = proj(h0)
        if J is None:
            Sm = rho ** 2 * np.eye(m)
        else:
            JJ = U.conj().T @ J
            S1 = JJ @ Pu @ JJ.conj().T
            S2 = rho ** 2 * np.eye(m)
            tt = np.sqrt(np.trace(S1).real / max(np.trace(S2).real, 1e-30))
            Sm = (1 + 1 / tt) * S1 + (1 + tt) * S2
        Sinv = np.linalg.inv((Sm + Sm.conj().T) / 2)
        sets.append((hh, (Sinv + Sinv.conj().T) / 2))
    ppts = [proj(h) for h in pts]

    Wt = cp.Variable((m, m), hermitian=True)
    Zt = cp.Variable((m, m), hermitian=True)
    quad = lambda X, u, v: u.conj() @ X @ v    # noqa: E731
    cons = [Wt >> 0, Zt >> 0, cp.real(cp.trace(Wt)) + cp.real(cp.trace(Zt)) <= p.P_max]
    if sense:
        cons.append(cp.real(quad(Zt, proj(a_s), proj(a_s))) >= p.G_sense_min)
    A = Wt - cr * Zt
    for hh, Sinv in sets:
        cons.append(_complex_s_lemma(A, hh, Sinv, cr * s2))
    for hh in ppts:
        cons.append(cp.real(quad(A, hh, hh)) <= cr * s2)
    gb = proj(g_b)
    prob = cp.Problem(cp.Maximize(cp.real(quad(Wt, gb, gb))), cons)
    used = None
    # Clarabel with light static regularisation is fast and reliable on these near-cancelling
    # constraints; default Clarabel and a tight SCS run are fallbacks. Certification below makes
    # the result feasible whichever solver returns it.
    clar_tuned = dict(max_iter=500, tol_feas=1e-7, tol_gap_abs=1e-7, tol_gap_rel=1e-7,
                      static_regularization_constant=1e-7, time_limit=10.0)
    chain = ((solver or cp.CLARABEL, clar_tuned),
             (cp.CLARABEL, dict(time_limit=10.0)),
             (cp.SCS, dict(eps=1e-6, max_iters=20000)))
    if method == "grid":       # full 64-dim problem: interior point is slow and memory hungry
        chain = ((cp.SCS, dict(eps=1e-6, max_iters=20000)),)
    for slv, kw in chain:
        try:
            prob.solve(solver=slv, **kw)
        except cp.SolverError:
            continue
        if prob.status in ("optimal", "optimal_inaccurate") and Wt.value is not None:
            used = str(slv)
            break
    if used is None:
        if sense:
            return design(p, g_b_raw, pred_modes, method, grid_pts, solver, sense=False, merge=merge,
                          margin=margin)
        return dict(w=np.zeros(p.nt, complex), Z=np.zeros((p.nt, p.nt), complex),
                    status=prob.status, rate=0.0, alpha=0.0, n_sets=len(sets), solver=None,
                    sensed=False)

    # ---------- rank-one beam, PSD-projected Z, then certification with back-off
    Wv = (Wt.value + Wt.value.conj().T) / 2
    lam, V = np.linalg.eigh(Wv)
    wt = np.sqrt(max(lam[-1], 0.0)) * V[:, -1]
    lz, Vz = np.linalg.eigh((Zt.value + Zt.value.conj().T) / 2)
    Ztv = (Vz * np.clip(lz, 0, None)) @ Vz.conj().T

    def ok(alpha):
        w_ = alpha * wt
        for hh, Sinv in sets:
            if _worst_margin(w_, cr * Ztv, hh, Sinv, cr * s2) < 0:
                return False
        for hh in ppts:
            if abs(hh.conj() @ w_) ** 2 - cr * np.real(hh.conj() @ Ztv @ hh) > cr * s2:
                return False
        return True

    alpha = 1.0
    if not ok(1.0):
        lo, hi = 0.0, 1.0
        for _ in range(40):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if ok(mid) else (lo, mid)
        alpha = lo
    w = U @ (alpha * wt)
    Z = U @ Ztv @ U.conj().T
    g_b = g_b_raw
    snr_b = np.abs(g_b.conj() @ w) ** 2 / (p.kappa * np.real(g_b.conj() @ Z @ g_b) + p.sb2)
    return dict(w=w, Z=Z, status=prob.status, rate=float(np.log2(1 + snr_b)),
                rank1_ratio=float(lam[-1] / max(lam.clip(0).sum(), 1e-30)), sensed=sense,
                alpha=alpha, n_sets=len(sets), solver=used)
