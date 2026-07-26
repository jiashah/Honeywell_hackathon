import json
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit, least_squares

from well_simulator import WellSimulator, generate_prbs_data, DT_HR

OUTPUTS = ['Q', 'WHP', 'FLP', 'BHP']
COL_MAP = {'Q': 'OilRate_bbl_hr', 'WHP': 'WHP_psi', 'FLP': 'FLP_psi', 'BHP': 'BHP_psi'}


   
# 1. Identification data
   

def run_dense_sweep(hold_hours=25, seed_up=101, seed_down=102):
    levels_up = list(range(5, 96, 5))
    levels_down = list(reversed(levels_up))

    def sweep(levels, seed):
        sim = WellSimulator(u0=levels[0], seed=seed)
        for lvl in levels:
            for _ in range(hold_hours):
                sim.step(lvl)
        return sim.history_df()

    return sweep(levels_up, seed_up), sweep(levels_down, seed_down)


def _steady_points(df, tail_n=6):
    pts = []
    for lvl, g in df.groupby('Choke_pct'):
        tail = g.tail(tail_n)
        pts.append((lvl, tail.OilRate_bbl_hr.mean(), tail.WHP_psi.mean(),
                    tail.FLP_psi.mean(), tail.BHP_psi.mean()))
    return pd.DataFrame(pts, columns=['u', 'Q', 'WHP', 'FLP', 'BHP']).sort_values('u')


   
# 2. Physics parameter identification
   

def _nodal_residuals(theta, u, Qd, WHPd, FLPd, BHPd):
    PI, Pres, a_tub, b_tub, C, n, a_flp, b_flp = theta
    denom = 1 + PI / (C * u ** n) + PI * b_tub
    Qm = PI * (Pres - a_tub) / denom
    WHPm = Qm / (C * u ** n)
    BHPm = WHPm + a_tub + b_tub * Qm
    FLPm = a_flp + b_flp * WHPm
    return np.concatenate([(Qm - Qd) / 100, (WHPm - WHPd) / 250,
                            (FLPm - FLPd) / 170, (BHPm - BHPd) / 3000])


def identify_nodal_params(up, down):
    ss_all = pd.concat([_steady_points(up), _steady_points(down)]).groupby('u', as_index=False).mean()

    # Stage 1: sequential linear / log-linear regressions
    A = np.vstack([ss_all.Q, np.ones(len(ss_all))]).T
    slope, Pres0 = np.linalg.lstsq(A, ss_all.BHP, rcond=None)[0]
    PI0 = -1 / slope

    dP_tub = ss_all.BHP - ss_all.WHP
    A2 = np.vstack([ss_all.Q, np.ones(len(ss_all))]).T
    b_tub0, a_tub0 = np.linalg.lstsq(A2, dP_tub, rcond=None)[0]

    y = np.log(ss_all.Q / ss_all.WHP); x = np.log(ss_all.u)
    A3 = np.vstack([x, np.ones(len(ss_all))]).T
    n0, lnC0 = np.linalg.lstsq(A3, y, rcond=None)[0]
    C0 = np.exp(lnC0)

    A4 = np.vstack([ss_all.WHP, np.ones(len(ss_all))]).T
    b_flp0, a_flp0 = np.linalg.lstsq(A4, ss_all.FLP, rcond=None)[0]

    theta0 = [PI0, Pres0, a_tub0, b_tub0, C0, n0, a_flp0, b_flp0]

    # Stage 2: joint nonlinear refinement over all 8 params simultaneously
    res = least_squares(_nodal_residuals, theta0,
                         args=(ss_all.u.values, ss_all.Q.values, ss_all.WHP.values,
                               ss_all.FLP.values, ss_all.BHP.values),
                         method='lm', max_nfev=20000)
    PI, Pres, a_tub, b_tub, C, n, a_flp, b_flp = res.x

    return dict(PI=PI, Pres=Pres, a_tub=a_tub, b_tub=b_tub, C=C, n=n, a_flp=a_flp, b_flp=b_flp,
                stage1=dict(PI=PI0, Pres=Pres0, a_tub=a_tub0, b_tub=b_tub0, C=C0, n=n0,
                            a_flp=a_flp0, b_flp=b_flp0),
                fit_cost_before=float(0.5 * np.sum(_nodal_residuals(theta0, ss_all.u.values, ss_all.Q.values,
                                                                      ss_all.WHP.values, ss_all.FLP.values,
                                                                      ss_all.BHP.values) ** 2)),
                fit_cost_after=float(0.5 * np.sum(res.fun ** 2)),
                ss_points=ss_all)


def identify_time_constants(up, down):
    def fopdt_curve(t, y0, yss, tau):
        return y0 + (yss - y0) * (1 - np.exp(-t / tau))

    taus = {o: [] for o in OUTPUTS}
    for df in (up, down):
        levels = df.Choke_pct.unique()
        for i in range(1, len(levels)):
            seg = df[df.Choke_pct == levels[i]]
            prev = df[df.Choke_pct == levels[i - 1]]
            t = (seg.Time_hr - seg.Time_hr.iloc[0]).values.astype(float)
            for o in OUTPUTS:
                col = COL_MAP[o]
                y0g = prev[col].iloc[-3:].mean()
                yssg = seg[col].iloc[-3:].mean()
                y = seg[col].values
                try:
                    popt, _ = curve_fit(fopdt_curve, t, y, p0=[y0g, yssg, 6.0], maxfev=5000)
                    taus[o].append(popt[2])
                except Exception:
                    pass
    return {o: float(np.mean(taus[o])) for o in OUTPUTS}


   
# 3. Physics-lite dynamic model (same predict_horizon interface as Path 1)
   

class PhysicsNodalModel:
    def __init__(self, params, tau_hat, dt=DT_HR):
        self.p = params
        self.tau = tau_hat
        self.dt = dt
        self.alpha = {o: 1 - np.exp(-dt / tau_hat[o]) for o in OUTPUTS}

    def steady_state(self, u):
        u = np.clip(u, 1e-3, 100.0)
        p = self.p
        denom = 1 + p['PI'] / (p['C'] * u ** p['n']) + p['PI'] * p['b_tub']
        Q = max(p['PI'] * (p['Pres'] - p['a_tub']) / denom, 0.0)
        WHP = Q / (p['C'] * u ** p['n'])
        BHP = WHP + p['a_tub'] + p['b_tub'] * Q
        FLP = p['a_flp'] + p['b_flp'] * WHP
        return dict(Q=Q, WHP=WHP, FLP=FLP, BHP=BHP)

    def predict_horizon(self, state0, u_const, horizon_steps):
        yss = self.steady_state(u_const)
        traj = {o: np.zeros(horizon_steps) for o in OUTPUTS}
        y = dict(state0)
        for k in range(horizon_steps):
            for o in OUTPUTS:
                y[o] = y[o] + self.alpha[o] * (yss[o] - y[o])
                traj[o][k] = y[o]
        return traj

    def step_open_loop(self, y_prev, u):
        """Single-step prediction used for open-loop validation against held-out data."""
        yss = self.steady_state(u)
        return {o: y_prev[o] + self.alpha[o] * (yss[o] - y_prev[o]) for o in OUTPUTS}


   
# 4. Held-out accuracy validation
   

def validate_on_holdout(model: PhysicsNodalModel, holdout_df):
    """Drives the model open-loop with the SAME choke sequence as the held-out
    trajectory (which the model never saw during fitting) and compares
    predicted vs. true plant response. Returns a dict of RMSE/R2/MAPE per
    output plus the prediction dataframe."""
    u_seq = holdout_df.Choke_pct.values
    y = dict(Q=holdout_df.OilRate_bbl_hr.iloc[0], WHP=holdout_df.WHP_psi.iloc[0],
             FLP=holdout_df.FLP_psi.iloc[0], BHP=holdout_df.BHP_psi.iloc[0])
    preds = {o: [y[o]] for o in OUTPUTS}
    for k in range(1, len(u_seq)):
        y = model.step_open_loop(y, u_seq[k])
        for o in OUTPUTS:
            preds[o].append(y[o])

    metrics = {}
    pred_df = pd.DataFrame({f'{o}_pred': preds[o] for o in OUTPUTS})
    pred_df['Time_hr'] = holdout_df.Time_hr.values
    for o in OUTPUTS:
        true = holdout_df[COL_MAP[o]].values
        pred = pred_df[f'{o}_pred'].values
        rmse = np.sqrt(np.mean((true - pred) ** 2))
        r2 = 1 - np.sum((true - pred) ** 2) / np.sum((true - true.mean()) ** 2)
        mape = np.mean(np.abs((true - pred) / true)) * 100
        metrics[o] = dict(RMSE=rmse, R2=r2, MAPE_pct=mape)
    return metrics, pred_df


if __name__ == "__main__":
    from diagnostics import plot_scenario, SCENARIOS
    from fopdt import BruteForceMPC, run_scenario

    up, down = run_dense_sweep()
    fit = identify_nodal_params(up, down)
    tau_hat = identify_time_constants(up, down)
    params = {k: fit[k] for k in ['PI', 'Pres', 'a_tub', 'b_tub', 'C', 'n', 'a_flp', 'b_flp']}
    print("Fitted physics parameters:", params)
    print("Time constants:", tau_hat)

    model = PhysicsNodalModel(params, tau_hat)
    holdout = generate_prbs_data(n_hours=300, u_min=5, u_max=95, min_hold=3, max_hold=14, seed=999)
    metrics, pred_df = validate_on_holdout(model, holdout)
    print("\nHeld-out validation accuracy:")
    for o, m in metrics.items():
        print(f"  {o}: RMSE={m['RMSE']:.3f}  R2={m['R2']:.5f}  MAPE={m['MAPE_pct']:.2f}%")

    mpc = BruteForceMPC(model)
    for key, spec in SCENARIOS.items():
        df = run_scenario(mpc, spec["schedule"], u0=spec["u0"], n_hours=spec["n_hours"])
        print(f"\n{spec['title']}")
        print(df.tail())
        plot_scenario(df, spec["title"], savepath=f"physics_scenario_{key}.png")