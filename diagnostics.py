"""
diagnostics.py
--------------
Shared 5-panel scenario diagnostic plot (Oil Rate Tracking, Choke Position,
Wellhead Pressure, Flowline Pressure, Bottom Hole Pressure) used by all three
control paths so each script's __main__ produces the same style of figure,
independent of which model/controller generated the closed-loop log.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from well_simulator import SAFE_LIMITS


def plot_scenario(df, title, limits=SAFE_LIMITS, savepath="scenario.png"):
    fig, axes = plt.subplots(3, 2, figsize=(14, 11))
    fig.suptitle(title, fontsize=15)

    t = df.Time_hr.values

    # Oil Rate Tracking
    ax = axes[0, 0]
    ax.plot(t, df.Target_Q.values, "--", color="gray", label="Target")
    ax.plot(t, df.OilRate_bbl_hr.values, color="tab:blue", label="Actual")
    ax.set_title("Oil Rate Tracking")
    ax.set_ylabel("Oil Rate (bbl/hr)")
    ax.legend(loc="lower right")

    # Choke Position
    ax = axes[0, 1]
    ax.plot(t, df.Choke_pct.values, color="tab:orange")
    ax.set_title("Choke Position")
    ax.set_ylabel("Choke (%)")

    # Wellhead Pressure
    ax = axes[1, 0]
    ax.plot(t, df.WHP_psi.values, color="tab:green")
    ax.axhline(limits["WHP_min"], color="red", linestyle=":", label="limit")
    ax.set_title("Wellhead Pressure")
    ax.set_ylabel("WHP (psi)")
    ax.legend(loc="upper right")

    # Flowline Pressure
    ax = axes[1, 1]
    ax.plot(t, df.FLP_psi.values, color="tab:red")
    ax.axhline(limits["FLP_min"], color="red", linestyle=":", label="limit")
    ax.set_title("Flowline Pressure")
    ax.set_ylabel("FLP (psi)")
    ax.legend(loc="upper right")

    # Bottom Hole Pressure
    ax = axes[2, 0]
    ax.plot(t, df.BHP_psi.values, color="tab:purple")
    ax.axhline(limits["BHP_min"], color="red", linestyle=":", label="limit")
    ax.set_title("Bottom Hole Pressure")
    ax.set_ylabel("BHP (psi)")
    ax.set_xlabel("Time (hr)")
    ax.legend(loc="upper right")

    axes[2, 1].axis("off")
    axes[0, 0].set_xlabel(""); axes[0, 1].set_xlabel("")
    axes[1, 0].set_xlabel(""); axes[1, 1].set_xlabel("")

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(savepath, dpi=130)
    plt.close(fig)
    print(f"  saved {savepath}")


# Canonical 3-scenario suite shared by all three scripts, so every path is
# stress-tested the same way.
SCENARIOS = {
    "A": dict(title="Scenario A: Startup to Target (0 -> 120 bbl/hr)",
              schedule=[(0, 120)], u0=10, n_hours=70),
    "B": dict(title="Scenario B: Target Tracking (100 -> 150 bbl/hr at t=50hr)",
              schedule=[(0, 100), (50, 150)], u0=10, n_hours=110),
    "C": dict(title="Scenario C: Infeasible Target (target=240, safe max ~170-175 bbl/hr)",
              schedule=[(0, 240)], u0=10, n_hours=70),
}