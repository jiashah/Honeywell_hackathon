"""
fopdt_mpc_controller.py
------------------------
PATH 1 (fast/safe): empirical FOPDT-style model identification + brute-force
candidate-evaluation MPC.

MODEL
For each output y in {Q, WHP, FLP, BHP}, identify:
  - a nonlinear steady-state gain curve y_ss(u), built from a dense up/down
    multi-level step-test sweep (10% steps from 10-90%) run on the simulator.
    We fit a smooth curve (not a single line) because the process visibly
    isn't linear across the full range -- this is exactly what step tests are
    for, and avoids pretending a linear FOPDT gain is valid everywhere.
  - a single first-order time constant tau, fit per-transition via
    scipy.optimize.curve_fit against the classic FOPDT step-response
    y(t) = y0 + (yss - y0)*(1 - exp(-(t-theta)/tau)), then averaged across
    all 16 transitions per output. All four outputs converge to ~5.5-6 hr,
    consistent with a single shared lag -- recovered purely from data.

This gives a discrete recursive predictor with NO physics assumed:
    y[k+1] = y[k] + alpha * (y_ss(u[k+1]) - y[k]),   alpha = 1 - exp(-dt/tau)

CONTROLLER (brute-force candidate MPC)
At every control interval:
  1. Enumerate candidate next choke positions within the allowed ramp
     (u_prev +/- 5%, clipped to [0,100]) on a fine grid.
  2. For each candidate, predict the output trajectory forward over a short
     prediction horizon (holding the candidate constant across the horizon)
     using the FOPDT model.
  3. Reject any candidate whose predicted trajectory would breach WHP/FLP/BHP
     limits at any point in the horizon.
  4. Among surviving candidates, pick the one minimizing
        (Q_end_of_horizon - Q_target)^2 + lambda_move * (u_cand - u_prev)^2
  5. If NO candidate survives step 3 (target genuinely infeasible / already
     near a limit), fall back to a safety objective: choose the candidate
     that minimizes the worst predicted constraint violation, preferring to
     move toward SAFER conditions (typically: close the choke) on ties. This
     is what produces the required Scenario C behavior -- settle at the best
     safe rate instead of chasing an unreachable target.
"""

import numpy as np
import pandas as pd
from scipy.interpolate import interp1d
from scipy.optimize import curve_fit

from well_simulator import WellSimulator, SAFE_LIMITS, CHOKE_MIN, CHOKE_MAX, MAX_RAMP_PCT, DT_HR

OUTPUTS = ['Q', 'WHP', 'FLP', 'BHP']
COL_MAP = {'Q': 'OilRate_bbl_hr', 'WHP': 'WHP_psi', 'FLP': 'FLP_psi', 'BHP': 'BHP_psi'}


# ---------------------------------------------------------------------------
# 1. Identification
# ---------------------------------------------------------------------------

def run_identification_sweep(hold_hours=25, seed_up=1, seed_down=2):
    def sweep(levels, seed):
        sim = WellSimulator(u0=levels[0], seed=seed)
        for lvl in levels:
            for _ in range(hold_hours):
                sim.step(lvl)
        return sim.history_df()
    up = sweep([10,20,30,40,50,60,70,80,90], seed_up)
    down = sweep([90,80,70,60,50,40,30,20,10], seed_down)
    return up, down


def _fopdt_curve(t, y0, yss, tau, theta):
    return np.where(t < theta, y0, y0 + (yss - y0) * (1 - np.exp(-(t - theta) / tau)))


def identify_fopdt(up, down):
    """Returns: steady_state interpolators dict[output]->callable(u), and
    a single averaged tau per output (hours)."""
    taus = {o: [] for o in OUTPUTS}
    ss_points = {o: {} for o in OUTPUTS}  # u -> yss

    for df in (up, down):
        levels = df.Choke_pct.unique()
        for o in OUTPUTS:
            col = COL_MAP[o]
            for i, lvl in enumerate(levels):
                seg = df[df.Choke_pct == lvl]
                yss = seg[col].iloc[-3:].mean()
                ss_points[o][round(float(lvl), 1)] = yss
                if i > 0:
                    prev = df[df.Choke_pct == levels[i - 1]]
                    y0g = prev[col].iloc[-3:].mean()
                    t = (seg.Time_hr - seg.Time_hr.iloc[0]).values.astype(float)
                    y = seg[col].values
                    try:
                        popt, _ = curve_fit(_fopdt_curve, t, y, p0=[y0g, yss, 6.0, 0.0],
                                             bounds=([-1e6, -1e6, 0.1, 0], [1e6, 1e6, 50, 3]),
                                             maxfev=5000)
                        taus[o].append(popt[2])
                    except Exception:
                        pass

    tau_hat = {o: float(np.mean(taus[o])) for o in OUTPUTS}
    ss_interp = {}
    for o in OUTPUTS:
        u_pts = np.array(sorted(ss_points[o].keys()))
        y_pts = np.array([ss_points[o][u] for u in u_pts])
        ss_interp[o] = interp1d(u_pts, y_pts, kind='cubic', fill_value='extrapolate')
    return ss_interp, tau_hat


# ---------------------------------------------------------------------------
# 2. Process model (used internally by the controller for prediction)
# ---------------------------------------------------------------------------

class FOPDTModel:
    def __init__(self, ss_interp, tau_hat, dt=DT_HR):
        self.ss = ss_interp
        self.tau = tau_hat
        self.dt = dt
        self.alpha = {o: 1 - np.exp(-dt / tau_hat[o]) for o in OUTPUTS}

    def predict_horizon(self, state0, u_const, horizon_steps):
        """Predict all 4 outputs for `horizon_steps` intervals ahead, holding
        the choke at u_const for the whole horizon. Returns dict[output]->array."""
        traj = {o: np.zeros(horizon_steps) for o in OUTPUTS}
        y = dict(state0)
        for k in range(horizon_steps):
            for o in OUTPUTS:
                yss = float(self.ss[o](u_const))
                y[o] = y[o] + self.alpha[o] * (yss - y[o])
                traj[o][k] = y[o]
        return traj


# ---------------------------------------------------------------------------
# 3. Brute-force candidate MPC
# ---------------------------------------------------------------------------

class BruteForceMPC:
    def __init__(self, model: FOPDTModel, horizon_hr=6, grid_step=0.25, lambda_move=0.02,
                 limits=SAFE_LIMITS):
        self.model = model
        self.horizon = horizon_hr
        self.grid_step = grid_step
        self.lambda_move = lambda_move
        self.limits = limits

    def _feasible(self, traj):
        L = self.limits
        ok = (np.all(traj['WHP'] >= L['WHP_min']) and np.all(traj['WHP'] <= L['WHP_max']) and
              np.all(traj['FLP'] >= L['FLP_min']) and np.all(traj['FLP'] <= L['FLP_max']) and
              np.all(traj['BHP'] >= L['BHP_min']) and np.all(traj['BHP'] <= L['BHP_max']))
        return ok

    def _violation_magnitude(self, traj):
        L = self.limits
        v = 0.0
        v += np.maximum(0, L['WHP_min'] - traj['WHP']).max() + np.maximum(0, traj['WHP'] - L['WHP_max']).max()
        v += np.maximum(0, L['FLP_min'] - traj['FLP']).max() + np.maximum(0, traj['FLP'] - L['FLP_max']).max()
        v += np.maximum(0, L['BHP_min'] - traj['BHP']).max() + np.maximum(0, traj['BHP'] - L['BHP_max']).max()
        return v

    def next_move(self, state_now, u_prev, target_Q):
        lo = max(CHOKE_MIN, u_prev - MAX_RAMP_PCT)
        hi = min(CHOKE_MAX, u_prev + MAX_RAMP_PCT)
        candidates = np.arange(lo, hi + 1e-9, self.grid_step)
        candidates = np.clip(candidates, CHOKE_MIN, CHOKE_MAX)

        horizon_steps = max(1, int(round(self.horizon / self.model.dt)))
        best_feasible = None
        best_feasible_cost = np.inf
        best_fallback = None
        best_fallback_violation = np.inf

        for u_c in candidates:
            traj = self.model.predict_horizon(state_now, u_c, horizon_steps)
            if self._feasible(traj):
                cost = (traj['Q'][-1] - target_Q) ** 2 + self.lambda_move * (u_c - u_prev) ** 2
                if cost < best_feasible_cost:
                    best_feasible_cost = cost
                    best_feasible = u_c
            else:
                viol = self._violation_magnitude(traj)
                # tie-break: prefer smaller |move|, and prefer closing choke when in doubt
                score = viol + 1e-4 * (u_c - u_prev)
                if score < best_fallback_violation:
                    best_fallback_violation = score
                    best_fallback = u_c

        if best_feasible is not None:
            return float(best_feasible), True
        else:
            return float(best_fallback), False


# ---------------------------------------------------------------------------
# 4. Closed-loop scenario runner
# ---------------------------------------------------------------------------

def run_scenario(controller: BruteForceMPC, target_schedule, u0=30.0, n_hours=None, seed=42):
    """target_schedule: list of (start_hour, target_Q) tuples, e.g.
       [(0, 120)] or [(0,100), (50,150)]."""
    if n_hours is None:
        n_hours = max(t for t, _ in target_schedule) + 60

    plant = WellSimulator(u0=u0, seed=seed)
    u_prev = u0
    Q, WHP, FLP, BHP = plant.reset(u0)
    state = dict(Q=Q, WHP=WHP, FLP=FLP, BHP=BHP)

    log = []
    for hr in range(n_hours):
        target_Q = [tq for t0, tq in target_schedule if hr >= t0][-1]
        u_next, feasible = controller.next_move(state, u_prev, target_Q)
        Q, WHP, FLP, BHP = plant.step(u_next)
        state = dict(Q=Q, WHP=WHP, FLP=FLP, BHP=BHP)
        log.append(dict(Time_hr=hr, Target_Q=target_Q, Choke_pct=u_next, Feasible=feasible,
                         OilRate_bbl_hr=Q, WHP_psi=WHP, FLP_psi=FLP, BHP_psi=BHP))
        u_prev = u_next

    return pd.DataFrame(log)


if __name__ == "__main__":
    from diagnostics import plot_scenario, SCENARIOS

    up, down = run_identification_sweep()
    ss_interp, tau_hat = identify_fopdt(up, down)
    print("Identified time constants (hr):", tau_hat)
    model = FOPDTModel(ss_interp, tau_hat)
    mpc = BruteForceMPC(model)

    for key, spec in SCENARIOS.items():
        df = run_scenario(mpc, spec["schedule"], u0=spec["u0"], n_hours=spec["n_hours"])
        print(f"\n{spec['title']}")
        print(df.tail())
        plot_scenario(df, spec["title"], savepath=f"fopdt_scenario_{key}.png")