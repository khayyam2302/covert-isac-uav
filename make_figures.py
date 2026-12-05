"""Builds the result figures and a summary of key numbers from results/*.json.

    python make_figures.py      -> figures/*.pdf, figures/*.png, results/summary.json
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

warnings.filterwarnings("ignore")
R = Path("results")
F = Path("figures")
F.mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3, "figure.dpi": 150,
                     "savefig.bbox": "tight", "axes.spines.top": False, "axes.spines.right": False})
COL = {"point": "#d62728", "plugin": "#d62728", "ball": "#1f77b4", "prior": "#1f77b4",
       "modes": "#2ca02c", "proposed": "#2ca02c", "moment": "#9467bd", "perfect": "#7f7f7f",
       "nosense": "#ff7f0e"}
LAB = {"point": "Plug-in point null", "ball": "Norm ball (prior work)", "modes": "Proposed (mode-aware)",
       "moment": "Proposed, single moment-matched ellipsoid", "perfect": "Perfect warden position",
       "plugin": "IMM-PDA + plug-in null", "prior": "CV-EKF + norm ball (prior work)",
       "proposed": "IMM-PDA + mode-aware (proposed)", "nosense": "No sensing (region grid)"}
summary = {}


def load(name):
    f = R / f"{name}.json"
    return json.loads(f.read_text()) if f.exists() else None


def save(fig, name):
    axes = [a for a in fig.axes if a.get_label() != "<colorbar>"]
    fig.tight_layout(w_pad=1.5)
    if len(axes) > 1:  # panel labels a, b, ... as required for multi-panel figures
        for i, a in enumerate(axes):
            a.text(-0.14, 1.06, chr(97 + i), transform=a.transAxes, fontsize=11,
                   fontweight="bold", va="bottom", ha="left")
    fig.savefig(F / f"{name}.pdf")
    fig.savefig(F / f"{name}.png", dpi=300)
    plt.close(fig)


# ------------------------------------------------------------------ Fig 1: scenario
def fig_scenario():
    from covert.params import Params
    from covert.trajectories import REGION, random_manoeuvre_track
    p = Params()
    fig, ax = plt.subplots(figsize=(3.4, 2.8))
    ax.add_patch(plt.Rectangle((REGION["x"][0], REGION["y"][0]), np.ptp(REGION["x"]),
                               np.ptp(REGION["y"]), fill=False, ls="--", color="0.5", lw=0.8))
    for k in range(3):
        _, pos, _ = random_manoeuvre_track(np.random.default_rng(1000 + k), p, 30.0)
        ax.plot(pos[:, 0], pos[:, 1], lw=1.0, label="Warden trajectories" if k == 0 else None,
                color=["#d62728", "#e377c2", "#8c564b"][k])
        ax.plot(*pos[0, :2], "o", ms=3, color="k")
    ax.plot(0, 0, "s", color="k", ms=6, label="Alice (ISAC station)")
    ax.plot(p.p_bob[0], p.p_bob[1], "^", color="#2ca02c", ms=7, label="Bob (friendly UAV)")
    ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
    ax.set_xlim(-30, 700); ax.set_aspect("equal")
    ax.legend(fontsize=7, loc="lower right")
    save(fig, "fig1_scenario")


# ------------------------------------------------------------------ Fig 2: tracking
def fig_tracking():
    names = ["CV-EKF (NN)", "CV-EKF (PDA)", "IMM-PDA"]
    cols = ["#1f77b4", "#17becf", "#2ca02c"]
    found = [(ps, load(f"tracking_p{ps}")) for ps in ["0.05", "0.2"]]
    found = [(ps, d) for ps, d in found if d]
    if not found:
        return
    fig, axes = plt.subplots(1, len(found), figsize=(3.4 * len(found), 2.6), squeeze=False)
    for ax, (ps, d) in zip(axes[0], found):
        lam = sorted(d["results"], key=float)
        for n, c in zip(names, cols):
            med = [d["results"][l][n]["rmse_median"] for l in lam]
            q = [np.percentile(d["results"][l][n]["rmse_all"], [25, 75]) for l in lam]
            x = [float(l) for l in lam]
            ax.plot(x, med, "o-", color=c, label=n, ms=3)
            ax.fill_between(x, [a for a, _ in q], [b for _, b in q], color=c, alpha=0.12)
        ax.set_title(f"Sensing power {ps} W", fontsize=9)
        ax.set_xlabel("False returns per slot"); ax.set_ylabel("Position RMSE per run (m)")
        ax.set_yscale("log")
        summary[f"tracking_p{ps}"] = {l: {n: d["results"][l][n]["rmse_median"] for n in names} for l in lam}
        summary[f"tracking_p{ps}_lost"] = {l: {n: d["results"][l][n]["lost_frac_mean"] for n in names} for l in lam}
    axes[0][0].legend(fontsize=7)
    save(fig, "fig2_tracking")


# ------------------------------------------------------------------ Fig 3/4: robustness
def _agg(rows, study, methods):
    out = {}
    for m in methods:
        vals = sorted({r["val"] for r in rows if r["study"] == study})
        rate = [np.mean([r["rate"] for r in rows if r["study"] == study and r["method"] == m and r["val"] == v]) for v in vals]
        viol = [np.mean([r["viol"] for r in rows if r["study"] == study and r["method"] == m and r["val"] == v]) for v in vals]
        out[m] = (vals, rate, viol)
    return out


def fig_robust():
    d = load("robustness")
    if not d:
        return
    for study, methods, name, xl in [("sigma", ["point", "ball", "modes"], "fig3_uncertainty",
                                      "Position uncertainty per axis, sigma (m)"),
                                     ("separation", ["ball", "moment", "modes"], "fig4_modes",
                                      "Separation of the two mode predictions (m)")]:
        agg = _agg(d["rows"], study, methods)
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.8, 2.6))
        for m in methods:
            v, r, vi = agg[m]
            a1.plot(v, r, "o-", color=COL[m], label=LAB[m], ms=3)
            a2.plot(v, np.array(vi) * 100, "o-", color=COL[m], ms=3)
        a1.set_xlabel(xl); a1.set_ylabel("Covert rate (bit/s/Hz)")
        a2.set_xlabel(xl); a2.set_ylabel("Covertness violations (%)")
        a2.axhline(100 * 0.05, color="k", lw=0.7, ls=":")
        a1.legend(fontsize=7)
        save(fig, name)
        summary[study] = {m: {"x": agg[m][0], "rate": agg[m][1], "viol": agg[m][2]} for m in methods}


# ------------------------------------------------------------------ Fig 5: square-root law
def fig_sqrt():
    d = load("sqrt_law")
    if not d:
        return
    rows = d["rows"]
    ns = sorted({r["n_max"] for r in rows})
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.8, 2.6))
    for rho, c in zip([0.0, 1.0, 3.0], ["#2ca02c", "#1f77b4", "#d62728"]):
        rate = [np.mean([r["rate"] for r in rows if r["n_max"] == n and r["rho_db"] == rho]) for n in ns]
        a1.semilogx(ns, rate, "o-", color=c, ms=3, label=f"noise uncertainty {rho:g} dB")
        summary.setdefault("sqrt_law", {})[f"rho{rho:g}"] = dict(zip([f"{n:g}" for n in ns], rate))
    a1.set_xlabel("Willie's maximum observation length n_max"); a1.set_ylabel("Covert rate (bit/s/Hz)")
    a1.legend(fontsize=7)
    cr = [next(r["c_r"] for r in rows if r["n_max"] == n) for n in ns]
    ap = [next(r["c_r_approx"] for r in rows if r["n_max"] == n) for n in ns]
    a2.loglog(ns, cr, "o", color="k", ms=4, label="exact c_r")
    a2.loglog(ns, ap, "-", color="0.5", label="2 eps / sqrt(n_max)")
    a2.set_xlabel("n_max"); a2.set_ylabel("Leakage budget c_r"); a2.legend(fontsize=7)
    summary["c_r"] = dict(zip([f"{n:g}" for n in ns], cr))
    save(fig, "fig5_sqrt_law")


# ------------------------------------------------------------------ Fig 6/7: closed loop
def _radiometer_min_error(lam0, lam1, n, rng, trials=4000):
    from covert.covertness import radiometer_error
    return radiometer_error(rng, lam0, lam1, n, trials)


def fig_closed_loop():
    d = load("closed_loop")
    if not d:
        return
    from covert.params import Params
    p = Params()
    rows = d["rows"]
    schemes = [s for s in ["perfect", "plugin", "prior", "proposed", "nosense"]
               if any(r["scheme"] == s for r in rows)]
    stats = {}
    for s in schemes:
        rr = [r for r in rows if r["scheme"] == s]
        rate = np.concatenate([np.array(r["rate"][1:], float) for r in rr])
        kl = np.concatenate([np.array(r["kl_ratio"][1:], float) for r in rr])
        err = np.concatenate([np.array(r["err"][1:], float) for r in rr])
        safe = np.concatenate([np.array(r["safe"][1:], float) for r in rr])
        stats[s] = dict(rate_mean=float(np.nanmean(rate)), viol=float(np.nanmean(kl > 1.01)),
                        kl_p99=float(np.nanpercentile(kl, 99)), err_median=float(np.nanmedian(err)),
                        safe_frac=float(np.nanmean(safe)), slots=int(np.isfinite(kl).sum()),
                        runs=len(rr))
    summary["closed_loop"] = stats
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.8, 2.6))
    x = np.arange(len(schemes))
    a1.bar(x, [stats[s]["rate_mean"] for s in schemes], color=[COL[s] for s in schemes])
    a1.set_xticks(x, [s for s in schemes], rotation=20); a1.set_ylabel("Mean covert rate (bit/s/Hz)")
    a2.bar(x, [100 * stats[s]["viol"] for s in schemes], color=[COL[s] for s in schemes])
    a2.set_xticks(x, [s for s in schemes], rotation=20); a2.set_ylabel("Slots violating covertness (%)")
    a2.axhline(5, color="k", lw=0.7, ls=":")
    save(fig, "fig6_closed_loop")

    # detector test: empirical minimum P_FA + P_MD of the energy detector (optimal here) at n_max
    rng = np.random.default_rng(0)
    n = int(p.n_max)
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    det = {}
    for s in schemes:
        rr = [r for r in rows if r["scheme"] == s]
        l0 = np.concatenate([np.array(r["lam0"][1:], float) for r in rr])
        l1 = np.concatenate([np.array(r["lam1"][1:], float) for r in rr])
        ok = np.isfinite(l0)
        idx = rng.choice(np.flatnonzero(ok), size=min(300, ok.sum()), replace=False)
        e = np.array([_radiometer_min_error(l0[i], l1[i], n, rng) for i in idx])
        det[s] = dict(median=float(np.median(e)), share_below=float(np.mean(e < 1 - p.eps)),
                      n_slots=len(idx))
        xs = np.sort(e)
        ax.plot(xs, np.arange(1, len(xs) + 1) / len(xs), color=COL[s], label=LAB[s])
    ax.axvline(1 - p.eps, color="k", lw=0.7, ls=":")
    ax.set_xlabel("Willie's min P_FA + P_MD (energy detector, n = n_max)")
    ax.set_ylabel("CDF over slots"); ax.legend(fontsize=6)
    summary["detector"] = det
    save(fig, "fig7_detector")


if __name__ == "__main__":
    fig_scenario()
    fig_tracking()
    fig_robust()
    fig_sqrt()
    fig_closed_loop()
    (R / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1)[:4000])
