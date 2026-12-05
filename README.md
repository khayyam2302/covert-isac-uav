# covert-isac-uav

Simulation code and results for the article "Robust Covert Drone Communication against a Manoeuvring Warden under Imperfect Radar Tracking" by Muhammad Asghar Khan.

A ground ISAC station (Alice, 8 x 8 planar array, 3.5 GHz, 20 MHz) sends covert data to a friendly
UAV (Bob) while tracking a rogue drone (Willie) from radar echoes. Alice shapes the covert beam and
a dual-function sensing / artificial-noise signal around the tracked warden so that any detector
Willie uses has total error at least 1 - eps.

## What is in the code

| Module | Content |
|---|---|
| `covert/covertness.py` | Closed-form, detector-agnostic covertness constraint: `|h^H w|^2 <= c_r (h^H Z h + s_lo^2)`, `c_r ~ 2 eps / sqrt(n_max)`. Covers unknown warden noise power and observation length |
| `covert/radar.py` | Echo SNR, Swerling-0 detection probability, SNR-dependent range / Doppler / angle noise, Poisson clutter |
| `covert/tracker.py` | IMM-PDA tracker (CV, two coordinated turns, manoeuvre model) and the CV-EKF baseline |
| `covert/beamforming.py` | SDR beamforming with robust covertness: mode-aware ellipsoids with a linearisation-remainder margin (proposed), norm ball (prior work), plug-in point, region grid (track lost) |
| `covert/trajectories.py` | Manoeuvring warden trajectories and a GPS-log loader |
| `covert/sim.py` | Tracking-only and closed-loop slot simulations |
| `experiments/exp_tracking.py` | Experiment 1: tracker comparison vs clutter rate |

## Run

```bash
pip install -r requirements.txt
python -m pytest -q tests
./run_all.sh          # all experiments and figures (about 30 min on 4 cores)
```

| Output | Made by |
|---|---|
| `results/robustness.json` | `experiments/exp_robustness.py` (rate and violations vs position uncertainty and mode separation; no-margin ablation) |
| `results/sqrt_law.json` | `experiments/exp_sqrt_law.py` (rate vs warden observation length and noise uncertainty) |
| `results/tracking_p0.05.json`, `results/tracking_p0.2.json` | `experiments/exp_tracking.py` (tracker RMSE vs clutter rate) |
| `results/closed_loop.json`, `results/closed_loop_runs/` | `experiments/exp_closed_loop.py` (closed-loop rate, violations and detector test) |
| `figures/` (generated, not tracked), `results/summary.json` | `make_figures.py` |

## Real flight logs

`covert/trajectories.load_gps_csv` reads GNSS flight logs, for example those of Rodrigues et al.
(Sci. Data 8, 155, 2021), and converts them into warden trajectories.

## Known limitations

- Simulation only, line-of-sight channels, single-antenna warden, Gaussian signalling.
- The linearisation-remainder margin is estimated from 400 boundary points with a 1.2 safety
  factor, not proven.
- Safe mode enforces covertness on a 7 x 7 x 3 grid, not between grid points.
- About 0.12 s per slot in Python, more than the 50 ms slot.

## Licence

MIT, see `LICENSE`.
