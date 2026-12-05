"""Scenario parameters. All powers in watts, distances in metres, angles in radians."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

C0 = 299_792_458.0


@dataclass
class Params:
    # radio
    fc: float = 3.5e9                 # carrier (Hz), 5G NR band n78
    B: float = 20e6                   # bandwidth (Hz)
    nf_db: float = 6.0                # receiver noise figure (dB)
    # Alice: ground ISAC station, uniform planar array in the y-z plane facing +x
    p_alice: tuple = (0.0, 0.0, 25.0)
    ny: int = 8
    nz: int = 8
    P_max: float = 1.0                # total transmit power (W), 30 dBm
    # Bob: friendly UAV, shares GPS so its LoS channel is known
    p_bob: tuple = (350.0, -150.0, 100.0)
    sigma_b2: float | None = None     # Bob noise power (W); None -> thermal
    kappa: float = 0.0                # fraction of sensing/AN power Bob cannot cancel
    # Willie: rogue drone, single antenna
    rcs: float = 0.01                 # radar cross section (m^2), small multirotor
    noise_unc_db: float = 1.0         # Willie noise power lies in [s2/rho, s2*rho], rho in dB
    n_max: float = 1e5                # largest number of samples Willie can observe
    eps: float = 0.1                  # covertness level: P_FA + P_MD >= 1 - eps
    # sensing
    dT: float = 0.05                  # slot length (s)
    n_int: int = 10_000               # coherently integrated samples per slot
    pfa_radar: float = 1e-4           # per-cell false-alarm probability of the radar detector
    clutter_rate: float = 1.0         # mean number of false returns per slot in the clutter box
    clutter_box: tuple = (200.0, 20.0, np.deg2rad(10), np.deg2rad(10))  # half-widths (r, vr, az, el)
    sig_floor: tuple = (0.5, 0.2, np.deg2rad(0.1), np.deg2rad(0.1))     # measurement-noise floors
    G_sense_min: float = 0.2          # min transmit beampattern gain toward predicted warden (W)
    # tracker
    turn_rate: float = np.deg2rad(10) # turn rate of the coordinated-turn IMM modes
    q_cv: float = 0.5                 # CV process noise spectral density (m^2/s^3)
    q_man: float = 4.0                # manoeuvre-model process noise
    gate_prob: float = 0.99
    miss_lost: int = 10               # consecutive misses that declare the track lost
    # robust design
    delta: float = 0.05               # chance-constraint risk level
    mode_min: float = 0.05            # IMM modes below this probability are ignored
    seed: int = 0

    # ------------------------------------------------------------------ derived
    @property
    def lam(self) -> float:
        return C0 / self.fc

    @property
    def nt(self) -> int:
        return self.ny * self.nz

    @property
    def noise_w(self) -> float:
        return 10 ** ((-174 + 10 * np.log10(self.B) + self.nf_db - 30) / 10)

    @property
    def sb2(self) -> float:
        return self.noise_w if self.sigma_b2 is None else self.sigma_b2

    @property
    def sw2_lo(self) -> float:
        return self.noise_w / 10 ** (self.noise_unc_db / 10)

    @property
    def sw2_hi(self) -> float:
        return self.noise_w * 10 ** (self.noise_unc_db / 10)

    @property
    def beta0(self) -> float:
        """Free-space channel power gain at 1 m."""
        return (self.lam / (4 * np.pi)) ** 2
