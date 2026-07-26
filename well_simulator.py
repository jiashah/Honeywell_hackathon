"""
well_simulator.py
------------------
A physics-lite "digital twin" of the naturally flowing oil well described in the
hackathon brief, calibrated against the provided reference CSV
(Autonomous_Choke_Control_Simulated_Dataset.csv).

WHY THIS EXISTS
The reference CSV only contains 5 choke levels (30, 40, 45, 55, 65%), each held
flat for 20-30 hours. That's not enough excitation to identify a control-oriented
model without overfitting -- especially near the operating envelope edges (near
0% and 100%) where safety constraints actually bind. This module reconstructs a
plausible underlying simulator using standard petroleum nodal-analysis equations,
calibrates its parameters to match the reference CSV's steady-state behavior and
transient time constant, and can then be used to generate as much well-designed,
persistently-exciting data as needed (step tests, PRBS, multilevel sequences).

PHYSICS (nodal analysis: reservoir -> tubing -> choke -> flowline)
  IPR (reservoir inflow):      Q = PI * (Pres - BHP)
  Tubing (vertical lift):      BHP = WHP + a_tub + b_tub * Q
  Choke (Gilbert-type, ~critical/sonic flow): Q = C_choke * u^n * WHP
  Flowline:                    FLP = a_flp + b_flp * WHP

Solving the first three simultaneously for a given choke position u gives a
closed-form steady-state Q(u); WHP, BHP, FLP follow directly. A first-order lag
(tau ~ 6 hr, matched to the reference CSV's rise time) represents wellbore
storage / transient dynamics, and Gaussian measurement noise (std matched to the
CSV's settled-block noise) is added on top.

IMPORTANT ASSUMPTION - SAFE OPERATING LIMITS
The problem statement does not supply numeric WHP / FLP / BHP safety limits (the
real simulator would define these). SAFE_LIMITS below are a reasonable envelope
inferred from the reference data's observed range plus margin. State this
explicitly as an assumption in your presentation, and swap in the real limits if
your actual course-provided simulator publishes them.
"""

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Calibrated parameters (fit via least squares against the reference CSV)
# ---------------------------------------------------------------------------
PI_RES   = 0.2664      # productivity index, bbl/hr per psi drawdown
PRES     = 3486.6      # reservoir pressure, psi (Q=0 intercept)
A_TUB    = 3140.50     # tubing loss intercept, psi
B_TUB    = -2.9366     # tubing loss slope, psi per (bbl/hr)   [net effect incl. GLR/density trends]
C_CHOKE  = 0.01296      # choke coefficient
N_CHOKE  = 0.958         # choke exponent (~1 -> near-linear critical flow)
A_FLP    = 14.08        # flowline intercept, psi
B_FLP    = 0.6476       # flowline slope (fraction of WHP)

TAU_HR   = 6.0          # first-order time constant, hours (matched to CSV 63% rise time)
DT_HR    = 1.0          # control interval, hours

NOISE_STD = dict(Q=1.00, WHP=1.10, FLP=0.45, BHP=7.30)   # matched to CSV settled-block std

# Assumed safe operating envelope (see docstring note above)
SAFE_LIMITS = dict(
    WHP_min=150.0, WHP_max=320.0,
    FLP_min=145.0, FLP_max=220.0,   # binds first, around u~78-80% -> max safe Q ~170-175 bbl/hr
    BHP_min=2500.0, BHP_max=3450.0,
)

CHOKE_MIN, CHOKE_MAX = 0.0, 100.0
MAX_RAMP_PCT = 5.0   # max |choke change| per control interval


def steady_state(u):
    """Closed-form steady-state (Q, WHP, FLP, BHP) for a given choke position u (%)."""
    u = np.clip(u, 1e-3, 100.0)   # avoid divide-by-zero at u=0
    denom = 1.0 + PI_RES / (C_CHOKE * u ** N_CHOKE) + PI_RES * B_TUB
    Q = PI_RES * (PRES - A_TUB) / denom
    Q = max(Q, 0.0)
    WHP = Q / (C_CHOKE * u ** N_CHOKE)
    BHP = WHP + A_TUB + B_TUB * Q
    FLP = A_FLP + B_FLP * WHP
    return Q, WHP, FLP, BHP


class WellSimulator:
    """
    Stateful simulator matching the brief's interface:
        Q, WHP, FLP, BHP = simulator.step(choke_position)

    Internally advances a first-order lag toward the new steady-state each hour
    and adds measurement noise. Call .reset(u0) to initialize.
    """

    def __init__(self, u0=30.0, add_noise=True, seed=None):
        self.rng = np.random.default_rng(seed)
        self.add_noise = add_noise
        self.reset(u0)

    def reset(self, u0=30.0):
        self.u = float(np.clip(u0, CHOKE_MIN, CHOKE_MAX))
        Q, WHP, FLP, BHP = steady_state(self.u)
        self._true = dict(Q=Q, WHP=WHP, FLP=FLP, BHP=BHP)
        self.t = -1.0   # so first step() lands on t=0, matching reference CSV's t=0 row
        self.history = []
        return self._measure()

    def step(self, u_cmd):
        """Advance one control interval (DT_HR) toward the choke position u_cmd.
        NOTE: this does NOT enforce the ramp-rate limit -- that is the
        controller's responsibility (per the brief, the controller must respect
        it). During open-loop step-testing for system identification you may
        intentionally violate it to get richer data faster."""
        self.u = float(np.clip(u_cmd, CHOKE_MIN, CHOKE_MAX))
        Q_ss, WHP_ss, FLP_ss, BHP_ss = steady_state(self.u)
        alpha = 1.0 - np.exp(-DT_HR / TAU_HR)
        for k, ss in zip(self._true, (Q_ss, WHP_ss, FLP_ss, BHP_ss)):
            self._true[k] += alpha * (ss - self._true[k])
        self.t += DT_HR
        self._log(u_applied=self.u)
        return self._measure()

    def _measure(self):
        out = {}
        for k, v in self._true.items():
            noise = self.rng.normal(0, NOISE_STD[k]) if self.add_noise else 0.0
            out[k] = v + noise
        return out['Q'], out['WHP'], out['FLP'], out['BHP']

    def _log(self, u_applied):
        Q, WHP, FLP, BHP = self._measure()
        self.history.append(dict(Time_hr=self.t, Choke_pct=u_applied,
                                  OilRate_bbl_hr=Q, WHP_psi=WHP, FLP_psi=FLP, BHP_psi=BHP))

    def history_df(self):
        return pd.DataFrame(self.history)


# ---------------------------------------------------------------------------
# Data-generation helpers for system identification
# ---------------------------------------------------------------------------

def generate_step_test_data(levels, hold_hours=20, u0=None, seed=0):
    """Classic sequential step test, e.g. levels=[30,40,55,45,65]."""
    sim = WellSimulator(u0=u0 if u0 is not None else levels[0], seed=seed)
    for lvl in levels:
        for _ in range(hold_hours):
            sim.step(lvl)
    return sim.history_df()


def generate_prbs_data(n_hours=400, u_min=5, u_max=95, min_hold=2, max_hold=15,
                        u0=30, seed=1):
    """Pseudo-random multilevel sequence: random choke level, held for a random
    duration, repeated until n_hours elapsed. This is the standard way to get
    persistently-exciting data for system identification -- covers the full
    operating range, many step sizes (small and large), both directions."""
    rng = np.random.default_rng(seed)
    sim = WellSimulator(u0=u0, seed=seed)
    elapsed = 0
    while elapsed < n_hours:
        level = rng.uniform(u_min, u_max)
        hold = int(rng.integers(min_hold, max_hold + 1))
        for _ in range(hold):
            if elapsed >= n_hours:
                break
            sim.step(level)
            elapsed += 1
    return sim.history_df()


def generate_doublet_data(u_center=50, amplitudes=(2, 5, 10, 20), hold_hours=8, seed=2):
    """Small-and-large up/down doublets around an operating point -- good for
    isolating local gain/time-constant behavior used by FOPDT fitting."""
    sim = WellSimulator(u0=u_center, seed=seed)
    for amp in amplitudes:
        for _ in range(hold_hours):
            sim.step(u_center + amp)
        for _ in range(hold_hours):
            sim.step(u_center - amp)
        for _ in range(hold_hours):
            sim.step(u_center)
    return sim.history_df()


if __name__ == "__main__":
    # quick self-check
    df = generate_step_test_data([30, 40, 55, 45, 65], hold_hours=20)
    print(df.tail())