import numpy as np
import pytest

from covert.beamforming import design
from covert.covertness import c_r, f_kl, kl_total, r_star
from covert.geometry import channel_jacobian, los_channel
from covert.params import Params
from covert.radar import H_jac, h_meas
from covert.tracker import Tracker


def test_r_star_matches_small_eps_law():
    for n in [1e3, 1e5, 1e6]:
        assert c_r(0.1, n) == pytest.approx(2 * 0.1 / np.sqrt(n), rel=2e-2)
        assert f_kl(r_star(0.1, n)) * n == pytest.approx(2 * 0.1 ** 2, rel=1e-6)


def test_kl_constraint_equivalence():
    rng = np.random.default_rng(0)
    p = Params()
    h = rng.normal(size=8) + 1j * rng.normal(size=8)
    Z = np.eye(8) * 1e-3
    cr = c_r(p.eps, p.n_max)
    lam0 = np.real(h.conj() @ Z @ h) + 1.0
    w = h / np.linalg.norm(h) * np.sqrt(cr * lam0) / np.linalg.norm(h)   # on the boundary
    assert kl_total(h, w, Z, 1.0, p.n_max) == pytest.approx(2 * p.eps ** 2, rel=1e-6)


def test_radar_jacobian():
    p = Params()
    x = np.array([400.0, 50.0, 100.0, 10.0, -3.0, 1.0])
    H = H_jac(x, p)
    Hn = np.zeros_like(H)
    for k in range(6):
        e = np.zeros(6); e[k] = 1e-4
        Hn[:, k] = (h_meas(x + e, p) - h_meas(x - e, p)) / 2e-4
    assert np.allclose(H, Hn, atol=1e-6)


def test_channel_jacobian_first_order():
    p = Params()
    x = np.array([400.0, 50.0, 100.0])
    u = np.array([0.5, -0.3, 0.2])
    h0, J = los_channel(x, p), channel_jacobian(x, p)
    lin = np.linalg.norm(los_channel(x + u, p) - h0 - J @ u)
    assert lin < 1e-3 * np.linalg.norm(h0)


def test_tracker_follows_straight_line():
    p = Params(clutter_rate=0.0)
    x = np.array([400.0, 0.0, 100.0, 10.0, 0.0, 0.0])
    trk = Tracker(p, x, np.eye(6))
    rng = np.random.default_rng(1)
    for _ in range(100):
        x = x.copy(); x[:3] += x[3:] * p.dT
        trk.predict()
        z = h_meas(x, p) + rng.normal(0, [0.5, 0.3, 1e-3, 1e-3])
        trk.update([z], [0.5, 0.3, 1e-3, 1e-3], 1.0, 1e-6)
    xe, _ = trk.estimate()
    assert np.linalg.norm(xe[:3] - x[:3]) < 3.0


def test_robust_design_is_covert_and_point_design_is_not():
    p = Params()
    rng = np.random.default_rng(1)
    gb = los_channel(p.p_bob, p)
    x = np.r_[400, 50, 100, 10, 0, 0.0]
    P = np.diag([25, 25, 25, 4, 4, 4.0])
    viol = {}
    for m in ["point", "modes"]:
        r = design(p, gb, [(1.0, x, P)], m)
        D = [kl_total(los_channel(x[:3] + rng.multivariate_normal(np.zeros(3), P[:3, :3]), p),
                      r["w"], r["Z"], p.sw2_lo, p.n_max) for _ in range(300)]
        viol[m] = np.mean(np.array(D) > 2 * p.eps ** 2 * 1.01)
    assert viol["modes"] <= 0.05
    assert viol["point"] > 0.3
