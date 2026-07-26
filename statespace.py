import numpy as np
import pandas as pd
from scipy.optimize import minimize

from well_simulator import WellSimulator, SAFE_LIMITS, CHOKE_MIN, CHOKE_MAX, MAX_RAMP_PCT, generate_prbs_data

OUTPUTS = ['Q', 'WHP', 'FLP', 'BHP']
COL_MAP = {'Q': 'OilRate_bbl_hr', 'WHP': 'WHP_psi', 'FLP': 'FLP_psi', 'BHP': 'BHP_psi'}


   
# 1. Identification
   

def identify_arx(id_df):
    """Fit y[k] = a*y[k-1] + b*u[k-1] + c per output via least squares.
    Returns dict[output] -> dict(a=..., b=..., c=..., r2=...)."""
    u = id_df.Choke_pct.values
    model = {}
    for name, col in COL_MAP.items():
        y = id_df[col].values
        y_k, y_km1, u_km1 = y[1:], y[:-1], u[:-1]
        X = np.column_stack([y_km1, u_km1, np.ones_like(y_km1)])
        coef, *_ = np.linalg.lstsq(X, y_k, rcond=None)
        a, b, c = coef
        y_pred = X @ coef
        r2 = 1 - np.sum((y_k - y_pred) ** 2) / np.sum((y_k - y_k.mean()) ** 2)
        model[name] = dict(a=float(a), b=float(b), c=float(c), r2=float(r2))
    return model


   
# 2. Linear state-space prediction
   

class StateSpaceModel:
    def __init__(self, arx_model):
        self.m = arx_model

    def predict_horizon(self, x0, u_prev, du, Np, Nc):
        """x0: dict of current state. du: array length Nc.
        Returns dict[output] -> array length Np (predictions for k=1..Np),
        and the applied u_path (length Np)."""
        cum_du = np.cumsum(du)
        u_moves = np.clip(u_prev + cum_du, CHOKE_MIN, CHOKE_MAX)  # length Nc
        if Np > Nc:
            u_path = np.concatenate([u_moves, np.full(Np - Nc, u_moves[-1])])
        else:
            u_path = u_moves[:Np]

        traj = {}
        for o in OUTPUTS:
            a, b, c = self.m[o]['a'], self.m[o]['b'], self.m[o]['c']
            x = np.zeros(Np)
            prev = x0[o]
            for k in range(Np):
                prev = a * prev + b * u_path[k] + c
                x[k] = prev
            traj[o] = x
        return traj, u_path


   
# 3. QP-based MPC (solved via SLSQP)
   

class QPMPC:
    def __init__(self, model: StateSpaceModel, Np=8, Nc=4, wQ=1.0, lambda_u=0.05,
                 M=1e5, limits=SAFE_LIMITS, backoff=None):
        """backoff: dict adding a safety margin to each *_min limit used
        internally by the optimizer, to stay robust against linear-model /
        nonlinear-plant mismatch (a standard 'constraint tightening' idea in
        robust MPC). e.g. {'WHP_min':5,'FLP_min':5,'BHP_min':20} means the
        controller treats the floor as 5/5/20 psi higher than the plant's
        true limit, leaving margin for model error. Defaults to a modest
        automatic back-off if not supplied."""
        self.model = model
        self.Np, self.Nc = Np, Nc
        self.wQ, self.lambda_u, self.M = wQ, lambda_u, M
        self.limits = dict(limits)
        if backoff is None:
            backoff = {'WHP_min': 5.0, 'FLP_min': 5.0, 'BHP_min': 20.0}
        for k, v in backoff.items():
            self.limits[k] = self.limits[k] + v
        self.n_slack = 3 * Np   # WHP, FLP, BHP lower-bound slacks
        self.n_z = Nc + self.n_slack

    def _unpack(self, z):
        du = z[:self.Nc]
        s = z[self.Nc:].reshape(3, self.Np)
        return du, s[0], s[1], s[2]   # du, sWHP, sFLP, sBHP

    def _objective(self, z, x0, u_prev, target_Q):
        du, sWHP, sFLP, sBHP = self._unpack(z)
        traj, _ = self.model.predict_horizon(x0, u_prev, du, self.Np, self.Nc)
        track_cost = self.wQ * np.sum((traj['Q'] - target_Q) ** 2)
        move_cost = self.lambda_u * np.sum(du ** 2)
        slack_cost = self.M * (np.sum(sWHP ** 2) + np.sum(sFLP ** 2) + np.sum(sBHP ** 2))
        return track_cost + move_cost + slack_cost

    def _build_constraints(self, x0, u_prev):
        L = self.limits

        def make_lower(output, limit_key, slack_idx):
            def c(z):
                du, sWHP, sFLP, sBHP = self._unpack(z)
                traj, _ = self.model.predict_horizon(x0, u_prev, du, self.Np, self.Nc)
                slack = [sWHP, sFLP, sBHP][slack_idx]
                return traj[output] - L[limit_key] + slack   # >= 0
            return c

        def make_upper(output, limit_key):
            def c(z):
                du, *_ = self._unpack(z)
                traj, _ = self.model.predict_horizon(x0, u_prev, du, self.Np, self.Nc)
                return L[limit_key] - traj[output]           # >= 0
            return c

        def make_u_bounds():
            def c_lo(z):
                du, *_ = self._unpack(z)
                cum = u_prev + np.cumsum(du)
                return cum - CHOKE_MIN
            def c_hi(z):
                du, *_ = self._unpack(z)
                cum = u_prev + np.cumsum(du)
                return CHOKE_MAX - cum
            return c_lo, c_hi

        cons = []
        for idx, (o, key) in enumerate([('WHP', 'WHP_min'), ('FLP', 'FLP_min'), ('BHP', 'BHP_min')]):
            cons.append({'type': 'ineq', 'fun': make_lower(o, key, idx)})
        for o, key in [('WHP', 'WHP_max'), ('FLP', 'FLP_max'), ('BHP', 'BHP_max')]:
            cons.append({'type': 'ineq', 'fun': make_upper(o, key)})
        c_lo, c_hi = make_u_bounds()
        cons.append({'type': 'ineq', 'fun': c_lo})
        cons.append({'type': 'ineq', 'fun': c_hi})
        return cons

    def next_move(self, state_now, u_prev, target_Q, z_warm=None):
        bounds = [(-MAX_RAMP_PCT, MAX_RAMP_PCT)] * self.Nc + [(0, 1e5)] * self.n_slack
        z0 = z_warm if z_warm is not None else np.zeros(self.n_z)
        cons = self._build_constraints(state_now, u_prev)
        res = minimize(self._objective, z0, args=(state_now, u_prev, target_Q),
                        method='SLSQP', bounds=bounds, constraints=cons,
                        options={'maxiter': 150, 'ftol': 1e-6})
        du, sWHP, sFLP, sBHP = self._unpack(res.x)
        u_next = float(np.clip(u_prev + du[0], CHOKE_MIN, CHOKE_MAX))
        max_slack = max(sWHP.max(), sFLP.max(), sBHP.max())
        feasible = max_slack < 1e-3
        return u_next, feasible, res.x   # return z for warm-starting next call


   
# 4. Closed-loop scenario runner (plant = full nonlinear simulator)
   

def run_scenario(controller: QPMPC, target_schedule, u0=30.0, n_hours=None, seed=42):
    if n_hours is None:
        n_hours = max(t for t, _ in target_schedule) + 60

    plant = WellSimulator(u0=u0, seed=seed)
    u_prev = u0
    Q, WHP, FLP, BHP = plant.reset(u0)
    state = dict(Q=Q, WHP=WHP, FLP=FLP, BHP=BHP)

    log = []
    z_warm = None
    for hr in range(n_hours):
        target_Q = [tq for t0, tq in target_schedule if hr >= t0][-1]
        u_next, feasible, z_warm = controller.next_move(state, u_prev, target_Q, z_warm)
        Q, WHP, FLP, BHP = plant.step(u_next)
        state = dict(Q=Q, WHP=WHP, FLP=FLP, BHP=BHP)
        log.append(dict(Time_hr=hr, Target_Q=target_Q, Choke_pct=u_next, Feasible=feasible,
                         OilRate_bbl_hr=Q, WHP_psi=WHP, FLP_psi=FLP, BHP_psi=BHP))
        u_prev = u_next
        # shift warm-start for next iteration (drop first move, repeat last)
        du_prev = z_warm[:controller.Nc]
        z_warm = z_warm.copy()
        z_warm[:controller.Nc] = np.concatenate([du_prev[1:], du_prev[-1:]])

    return pd.DataFrame(log)


if __name__ == "__main__":
    from diagnostics import plot_scenario, SCENARIOS
    import time

    id_df = generate_prbs_data(n_hours=800, u_min=5, u_max=95, min_hold=2, max_hold=12, seed=21)
    arx = identify_arx(id_df)
    for o, p in arx.items():
        print(o, p)
    model = StateSpaceModel(arx)
    mpc = QPMPC(model, Np=8, Nc=4)

    for key, spec in SCENARIOS.items():
        t0 = time.time()
        df = run_scenario(mpc, spec["schedule"], u0=spec["u0"], n_hours=spec["n_hours"])
        print(f"\n{spec['title']}  ({time.time()-t0:.2f}s)")
        print(df.tail())
        plot_scenario(df, spec["title"], savepath=f"statespace_scenario_{key}.png")