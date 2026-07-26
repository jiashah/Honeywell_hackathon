"""
compare_all.py
--------------
Runs all 3 paths under IDENTICAL conditions, PRINTS the metrics tables, and
saves comparison graphs (PNG) into ./final_res/ so the three models can be
judged side-by-side:

  1. Identification accuracy   -> open-loop prediction on a common held-out
                                   PRBS trajectory each model never trained on
  2. Closed-loop control perf  -> same 3 scenarios, same plant seed, for each
                                   controller:
        A: feasible moderate target   (target_Q = 120)
        B: feasible but near-limit    (target_Q = 165)
        C: infeasible / above ceiling (target_Q = 250)
  3. Compute cost               -> wall-clock time per control step

Run: python3 compare_all.py
Output: ./final_res/*.png  (+ *.csv with the raw numbers behind each graph)
"""
import os
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from well_simulator import SAFE_LIMITS, generate_prbs_data

import fopdt
import statespace
import physics

pd.set_option("display.width", 140)

OUTDIR = "final_res"
os.makedirs(OUTDIR, exist_ok=True)

SEED_PLANT = 42
SCENARIOS = {
    "A_feasible_120":   [(0, 120)],
    "B_near_limit_165": [(0, 165)],
    "C_infeasible_250": [(0, 250)],
}
N_HOURS = 80

MODEL_NAMES = ["Path1_FOPDT", "Path2_StateSpace_QP", "Path3_Physics"]
MODEL_COLORS = {"Path1_FOPDT": "tab:blue", "Path2_StateSpace_QP": "tab:purple", "Path3_Physics": "tab:green"}


def opath(fname):
    return os.path.join(OUTDIR, fname)


# ---------------------------------------------------------------------------
# 1. Fit all three models once
# ---------------------------------------------------------------------------
print("=" * 70)
print("IDENTIFICATION")
print("=" * 70)

t0 = time.time()
up1, down1 = fopdt.run_identification_sweep()
ss_interp, tau1 = fopdt.identify_fopdt(up1, down1)
model1 = fopdt.FOPDTModel(ss_interp, tau1)
print(f"[Path1 FOPDT]      fit in {time.time()-t0:.1f}s   tau={tau1}")

t0 = time.time()
id_df = generate_prbs_data(n_hours=800, u_min=5, u_max=95, min_hold=2, max_hold=12, seed=21)
arx = statespace.identify_arx(id_df)
model2 = statespace.StateSpaceModel(arx)
print(f"[Path2 StateSpace] fit in {time.time()-t0:.1f}s   " +
      "  ".join(f"{o}:R2={arx[o]['r2']:.4f}" for o in arx))

t0 = time.time()
up3, down3 = physics.run_dense_sweep()
fit3 = physics.identify_nodal_params(up3, down3)
tau3 = physics.identify_time_constants(up3, down3)
params3 = {k: fit3[k] for k in ['PI', 'Pres', 'a_tub', 'b_tub', 'C', 'n', 'a_flp', 'b_flp']}
model3 = physics.PhysicsNodalModel(params3, tau3)
print(f"[Path3 Physics]    fit in {time.time()-t0:.1f}s   tau={tau3}")


# ---------------------------------------------------------------------------
# 2. Common held-out open-loop validation (fair comparison of model accuracy)
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("OPEN-LOOP HELD-OUT ACCURACY (same trajectory, unseen by all 3 fits)")
print("=" * 70)

holdout = generate_prbs_data(n_hours=300, u_min=5, u_max=95, min_hold=3, max_hold=14, seed=999)
u_seq = holdout.Choke_pct.values
col_map = {'Q': 'OilRate_bbl_hr', 'WHP': 'WHP_psi', 'FLP': 'FLP_psi', 'BHP': 'BHP_psi'}


def openloop_predict(step_fn, y0):
    y = dict(y0)
    out = {o: [y[o]] for o in y}
    for k in range(1, len(u_seq)):
        y = step_fn(y, u_seq[k])
        for o in y:
            out[o].append(y[o])
    return out


def metrics_vs_true(preds):
    rows = {}
    for o in ['Q', 'WHP', 'FLP', 'BHP']:
        true = holdout[col_map[o]].values
        pred = np.array(preds[o])
        rmse = np.sqrt(np.mean((true - pred) ** 2))
        r2 = 1 - np.sum((true - pred) ** 2) / np.sum((true - true.mean()) ** 2)
        mape = np.mean(np.abs((true - pred) / true)) * 100
        rows[o] = dict(RMSE=rmse, R2=r2, MAPE_pct=mape)
    return rows


y0 = dict(Q=holdout.OilRate_bbl_hr.iloc[0], WHP=holdout.WHP_psi.iloc[0],
          FLP=holdout.FLP_psi.iloc[0], BHP=holdout.BHP_psi.iloc[0])


def step1(y, u):
    out = {}
    for o in ['Q', 'WHP', 'FLP', 'BHP']:
        yss = float(model1.ss[o](u))
        out[o] = y[o] + model1.alpha[o] * (yss - y[o])
    return out


def step2(y, u):
    out = {}
    for o in ['Q', 'WHP', 'FLP', 'BHP']:
        a, b, c = arx[o]['a'], arx[o]['b'], arx[o]['c']
        out[o] = a * y[o] + b * u + c
    return out


def step3(y, u):
    return model3.step_open_loop(y, u)


acc = {}
for name, fn in [("Path1_FOPDT", step1), ("Path2_StateSpace_QP", step2), ("Path3_Physics", step3)]:
    preds = openloop_predict(fn, y0)
    acc[name] = metrics_vs_true(preds)

acc_rows = []
for name, m in acc.items():
    for o, v in m.items():
        acc_rows.append(dict(Model=name, Output=o, **v))
acc_df = pd.DataFrame(acc_rows)
print(acc_df.pivot(index="Model", columns="Output", values="R2").round(4).to_string())
print("\nRMSE:")
print(acc_df.pivot(index="Model", columns="Output", values="RMSE").round(2).to_string())
print("\nMAPE %:")
print(acc_df.pivot(index="Model", columns="Output", values="MAPE_pct").round(2).to_string())

acc_df.to_csv(opath("identification_accuracy.csv"), index=False)


# ---------------------------------------------------------------------------
# 2b. Identification comparison graphs
# ---------------------------------------------------------------------------
def grouped_bar(pivot_df, ylabel, title, fname, ylim=None):
    outputs = list(pivot_df.columns)
    models = list(pivot_df.index)
    x = np.arange(len(outputs))
    width = 0.8 / len(models)

    fig, ax = plt.subplots(figsize=(8, 5.5))
    for i, m in enumerate(models):
        ax.bar(x + i * width, pivot_df.loc[m].values, width, label=m, color=MODEL_COLORS.get(m))
    ax.set_xticks(x + width * (len(models) - 1) / 2)
    ax.set_xticklabels(outputs)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    if ylim:
        ax.set_ylim(*ylim)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(opath(fname), dpi=130)
    plt.close(fig)
    print(f"  saved {opath(fname)}")


grouped_bar(acc_df.pivot(index="Model", columns="Output", values="R2"),
            "R\u00B2 (open-loop, held-out)", "Identification Accuracy: R\u00B2 by Output",
            "identification_r2.png", ylim=(0.9, 1.0))
grouped_bar(acc_df.pivot(index="Model", columns="Output", values="RMSE"),
            "RMSE", "Identification Accuracy: RMSE by Output", "identification_rmse.png")
grouped_bar(acc_df.pivot(index="Model", columns="Output", values="MAPE_pct"),
            "MAPE (%)", "Identification Accuracy: MAPE by Output", "identification_mape.png")


# ---------------------------------------------------------------------------
# 3. Closed-loop control performance metrics
# ---------------------------------------------------------------------------
def control_metrics(df, target_Q, limits=SAFE_LIMITS):
    q = df.OilRate_bbl_hr.values
    t = df.Time_hr.values
    ss_err = float(q[-10:].mean() - target_Q)
    overshoot = max(0.0, (q.max() - target_Q) / target_Q * 100) if target_Q > 0 else 0.0

    band = max(0.05 * abs(target_Q), 5.0)
    settled = np.abs(q - target_Q) < band
    settle_t = None
    for i in range(len(settled)):
        if settled[i:].all():
            settle_t = t[i]
            break

    viol_count = 0
    viol_mag = 0.0
    for key_min, key_max, col in [('WHP_min', 'WHP_max', 'WHP_psi'),
                                   ('FLP_min', 'FLP_max', 'FLP_psi'),
                                   ('BHP_min', 'BHP_max', 'BHP_psi')]:
        vals = df[col].values
        under = np.maximum(0, limits[key_min] - vals)
        over = np.maximum(0, vals - limits[key_max])
        viol_count += int(np.sum((under > 0) | (over > 0)))
        viol_mag += float((under + over).max())

    move_effort = float(np.sum(np.abs(np.diff(df.Choke_pct.values))))
    return dict(SS_Error=ss_err, Overshoot_pct=overshoot,
                Settle_Time_hr=settle_t, Constraint_Violations=viol_count,
                Max_Violation_Mag=round(viol_mag, 2), Move_Effort=round(move_effort, 1))


print("\n" + "=" * 70)
print("CLOSED-LOOP SCENARIOS (identical plant, identical seed, per controller)")
print("=" * 70)

results = []
trajectories = {}  # (scenario, model) -> df, for overlay plots

mpc1 = fopdt.BruteForceMPC(model1)
mpc2 = statespace.QPMPC(model2)
mpc3 = fopdt.BruteForceMPC(model3)  # physics reuses fopdt's brute-force MPC

for scen_name, sched in SCENARIOS.items():
    target = sched[0][1]

    t0 = time.time()
    df1 = fopdt.run_scenario(mpc1, sched, u0=30, n_hours=N_HOURS, seed=SEED_PLANT)
    dt1 = (time.time() - t0) / N_HOURS

    t0 = time.time()
    df2 = statespace.run_scenario(mpc2, sched, u0=30, n_hours=N_HOURS, seed=SEED_PLANT)
    dt2 = (time.time() - t0) / N_HOURS

    t0 = time.time()
    df3 = fopdt.run_scenario(mpc3, sched, u0=30, n_hours=N_HOURS, seed=SEED_PLANT)
    dt3 = (time.time() - t0) / N_HOURS

    for name, df, dt in [("Path1_FOPDT", df1, dt1), ("Path2_StateSpace_QP", df2, dt2),
                          ("Path3_Physics", df3, dt3)]:
        m = control_metrics(df, target)
        m.update(Scenario=scen_name, Model=name, Sec_per_step=round(dt, 4))
        results.append(m)
        trajectories[(scen_name, name)] = df

res_df = pd.DataFrame(results)[["Scenario", "Model", "SS_Error", "Overshoot_pct",
                                 "Settle_Time_hr", "Constraint_Violations",
                                 "Max_Violation_Mag", "Move_Effort", "Sec_per_step"]]
print(res_df.to_string(index=False))
res_df.to_csv(opath("comparison_results.csv"), index=False)


# ---------------------------------------------------------------------------
# 3b. Closed-loop comparison graphs (Scenarios A & B: feasible)
# ---------------------------------------------------------------------------
feasible_scens = ["A_feasible_120", "B_near_limit_165"]
metrics_to_plot = [("SS_Error", "SS Error (bbl/hr)"), ("Overshoot_pct", "Overshoot (%)"),
                    ("Settle_Time_hr", "Settling Time (hr)"), ("Move_Effort", "Total Choke Movement (%)")]

fig, axes = plt.subplots(2, 2, figsize=(11, 8.5))
for ax, (col, label) in zip(axes.flat, metrics_to_plot):
    sub = res_df[res_df.Scenario.isin(feasible_scens)]
    x = np.arange(len(feasible_scens))
    width = 0.8 / len(MODEL_NAMES)
    for i, model in enumerate(MODEL_NAMES):
        vals = [sub[(sub.Scenario == s) & (sub.Model == model)][col].values[0] for s in feasible_scens]
        ax.bar(x + i * width, vals, width, label=model, color=MODEL_COLORS[model])
    ax.set_xticks(x + width)
    ax.set_xticklabels(["A (120)", "B (165)"])
    ax.set_ylabel(label)
    ax.set_title(label)
    ax.grid(axis="y", alpha=0.3)
axes[0, 0].legend(fontsize=8)
fig.suptitle("Closed-Loop Performance \u2014 Feasible Scenarios (A, B)", fontsize=14)
fig.tight_layout(rect=[0, 0, 1, 0.96])
fig.savefig(opath("scenario_AB_metrics.png"), dpi=130)
plt.close(fig)
print(f"  saved {opath('scenario_AB_metrics.png')}")


# ---------------------------------------------------------------------------
# 3c. Scenario C (infeasible) — safety/constraint comparison
# ---------------------------------------------------------------------------
sub_c = res_df[res_df.Scenario == "C_infeasible_250"]
fig, axes = plt.subplots(1, 2, figsize=(11, 5))
x = np.arange(len(MODEL_NAMES))
colors = [MODEL_COLORS[m] for m in MODEL_NAMES]

vals_count = [sub_c[sub_c.Model == m]["Constraint_Violations"].values[0] for m in MODEL_NAMES]
axes[0].bar(x, vals_count, color=colors)
axes[0].set_xticks(x); axes[0].set_xticklabels(MODEL_NAMES, rotation=15)
axes[0].set_ylabel("Timesteps in violation")
axes[0].set_title("Scenario C: Constraint Violation Count")
axes[0].grid(axis="y", alpha=0.3)

vals_mag = [sub_c[sub_c.Model == m]["Max_Violation_Mag"].values[0] for m in MODEL_NAMES]
axes[1].bar(x, vals_mag, color=colors)
axes[1].set_xticks(x); axes[1].set_xticklabels(MODEL_NAMES, rotation=15)
axes[1].set_ylabel("Max violation magnitude (psi)")
axes[1].set_title("Scenario C: Max Sustained Violation")
axes[1].grid(axis="y", alpha=0.3)

fig.suptitle("Safety Behavior on an Infeasible Target (Q=250)", fontsize=14)
fig.tight_layout(rect=[0, 0, 1, 0.94])
fig.savefig(opath("scenario_C_violations.png"), dpi=130)
plt.close(fig)
print(f"  saved {opath('scenario_C_violations.png')}")


# ---------------------------------------------------------------------------
# 3d. Compute cost comparison
# ---------------------------------------------------------------------------
avg_sec = res_df.groupby("Model")["Sec_per_step"].mean().reindex(MODEL_NAMES)
fig, ax = plt.subplots(figsize=(7, 5))
ax.bar(MODEL_NAMES, avg_sec.values, color=[MODEL_COLORS[m] for m in MODEL_NAMES])
ax.set_ylabel("Seconds / control step (avg across scenarios)")
ax.set_title("Compute Cost per Control Step")
ax.grid(axis="y", alpha=0.3)
plt.setp(ax.get_xticklabels(), rotation=15)
fig.tight_layout()
fig.savefig(opath("compute_cost.png"), dpi=130)
plt.close(fig)
print(f"  saved {opath('compute_cost.png')}")


# ---------------------------------------------------------------------------
# 3e. Overlay trajectory comparison — all 3 models on the same axes, per scenario
# ---------------------------------------------------------------------------
def overlay_scenario(scen_name, target, limits=SAFE_LIMITS):
    fig, axes = plt.subplots(3, 2, figsize=(14, 11))
    fig.suptitle(f"Model Comparison \u2014 {scen_name} (target={target})", fontsize=15)

    panels = [("OilRate_bbl_hr", "Oil Rate (bbl/hr)", "Oil Rate Tracking", axes[0, 0], None),
              ("Choke_pct", "Choke (%)", "Choke Position", axes[0, 1], None),
              ("WHP_psi", "WHP (psi)", "Wellhead Pressure", axes[1, 0], limits["WHP_min"]),
              ("FLP_psi", "FLP (psi)", "Flowline Pressure", axes[1, 1], limits["FLP_min"]),
              ("BHP_psi", "BHP (psi)", "Bottom Hole Pressure", axes[2, 0], limits["BHP_min"])]

    for col, ylabel, title, ax, limit in panels:
        for model in MODEL_NAMES:
            df = trajectories[(scen_name, model)]
            ax.plot(df.Time_hr, df[col], label=model, color=MODEL_COLORS[model], linewidth=1.6)
        if col == "OilRate_bbl_hr":
            ax.axhline(target, color="gray", linestyle="--", linewidth=1, label="Target")
        if limit is not None:
            ax.axhline(limit, color="red", linestyle=":", linewidth=1, label="limit")
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3)

    axes[2, 0].set_xlabel("Time (hr)")
    axes[2, 1].axis("off")
    axes[0, 0].legend(fontsize=8, loc="lower right")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fname = f"overlay_{scen_name}.png"
    fig.savefig(opath(fname), dpi=130)
    plt.close(fig)
    print(f"  saved {opath(fname)}")


for scen_name, sched in SCENARIOS.items():
    overlay_scenario(scen_name, sched[0][1])

print(f"\nAll graphs + CSVs saved to ./{OUTDIR}/")