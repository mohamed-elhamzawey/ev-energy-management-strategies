"""Run all five energy management strategies on the NEDC and write results + plots.

    python run_experiments.py            # full run (about 2 minutes)
    python run_experiments.py --quick    # shorter Q-learning training, for CI
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from ems.cycles import distance_km, nedc  # noqa: E402
from ems.model import RHO_PETROL, Powertrain  # noqa: E402
from ems.strategies import (FuzzyEMS, QLearningEMS, dynamic_programming, ecms,  # noqa: E402
                            rule_based, simulate, soc_corrected_fuel, tune_ecms)

OUT = Path(__file__).parent / "results"
COLORS = {"Rule-based": "#8c8c8c", "Fuzzy logic": "#e69f00", "Adaptive ECMS": "#56b4e9",
          "ECMS (tuned)": "#0072b2", "Dynamic Programming": "#000000", "Q-learning": "#cc79a7"}


def main(quick: bool = False):
    OUT.mkdir(exist_ok=True)
    pt = Powertrain()
    v = nedc()
    km = distance_km(v)
    p = pt.vehicle.demand_power(v)
    soc0 = 0.6

    runs = []
    runs.append(simulate(pt, p, rule_based(pt), "Rule-based", soc0))
    runs.append(simulate(pt, p, FuzzyEMS(), "Fuzzy logic", soc0))
    runs.append(simulate(pt, p, ecms(pt, s=2.5, soc_ref=soc0, kp=10.0), "Adaptive ECMS", soc0))

    s_opt, t_tune = tune_ecms(pt, p, soc0)
    runs.append(simulate(pt, p, ecms(pt, s_opt, soc0), "ECMS (tuned)", soc0, compute_s=t_tune))

    dp_policy, t_dp = dynamic_programming(pt, p, soc0, soc0)
    runs.append(simulate(pt, p, dp_policy, "Dynamic Programming", soc0, compute_s=t_dp))

    q = QLearningEMS(pt).train(p, episodes=150 if quick else 1500)
    runs.append(simulate(pt, p, q.policy(), "Q-learning", soc0, compute_s=q.train_seconds))

    dp_fuel = soc_corrected_fuel(pt, runs[4])
    needs_future = {"Rule-based": "no", "Fuzzy logic": "no", "Adaptive ECMS": "no",
                    "ECMS (tuned)": "yes (to tune s)", "Dynamic Programming": "yes (whole cycle)",
                    "Q-learning": "training data"}
    rows = []
    for r in runs:
        fc = soc_corrected_fuel(pt, r)
        per_step_ms = None
        t0 = time.perf_counter()
        simulate(pt, p, {"Rule-based": rule_based(pt), "Fuzzy logic": FuzzyEMS(),
                         "Adaptive ECMS": ecms(pt, 2.5, soc0, 10.0), "ECMS (tuned)": ecms(pt, s_opt, soc0),
                         "Dynamic Programming": dp_policy, "Q-learning": q.policy()}[r.name], "t", soc0)
        per_step_ms = (time.perf_counter() - t0) / len(p) * 1000
        rows.append({
            "Strategy": r.name,
            "Fuel [g]": round(r.fuel_g, 1),
            "Final SOC": round(float(r.soc[-1]), 3),
            "SOC-corrected fuel [g]": round(fc, 1),
            "L/100 km": round(fc / 1000 / RHO_PETROL / km * 100, 2),
            "vs. DP optimum [%]": max(round((fc / dp_fuel - 1) * 100, 1), 0.0) + 0.0,
            "Offline compute [s]": round(r.compute_s if r.name in ("ECMS (tuned)", "Dynamic Programming", "Q-learning") else 0.0, 2),
            "Decision time per step [ms]": round(per_step_ms, 3),
            "Needs future / training": needs_future[r.name],
        })
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "summary.csv", index=False)
    print(df.to_string(index=False))

    # ECMS sensitivity to the equivalence factor (the weakness named in the paper)
    sweep = []
    for s in np.round(np.arange(2.0, 4.01, 0.1), 2):
        r = simulate(pt, p, ecms(pt, float(s), soc0), "e", soc0)
        sweep.append({"s": s, "final_soc": round(float(r.soc[-1]), 3),
                      "fuel_g": round(r.fuel_g, 1), "soc_corrected_fuel_g": round(soc_corrected_fuel(pt, r), 1)})
    pd.DataFrame(sweep).to_csv(OUT / "ecms_sensitivity.csv", index=False)

    meta = {"cycle": "NEDC", "distance_km": round(km, 3), "duration_s": len(p),
            "ecms_tuned_s": round(s_opt, 4), "soc_start": soc0, "quick": quick}
    (OUT / "run_info.json").write_text(json.dumps(meta, indent=2))

    plot(v, runs, df, sweep, q)
    return df


def plot(v, runs, df, sweep, q):
    t = np.arange(len(v))
    fig, axes = plt.subplots(2, 1, figsize=(10, 6.5), sharex=True)
    axes[0].plot(t, v * 3.6, color="black", lw=1)
    axes[0].set_ylabel("Speed [km/h]")
    axes[0].set_title("NEDC driving cycle and battery state of charge per strategy")
    for r in runs:
        axes[1].plot(t, r.soc, label=r.name, color=COLORS[r.name], lw=1.4)
    axes[1].set_ylabel("SOC [-]")
    axes[1].set_xlabel("Time [s]")
    axes[1].legend(ncol=3, fontsize=8, loc="lower left")
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "soc_trajectories.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    d = df.sort_values("SOC-corrected fuel [g]")
    bars = ax.barh(d["Strategy"], d["L/100 km"], color=[COLORS[s] for s in d["Strategy"]])
    for b, pct in zip(bars, d["vs. DP optimum [%]"]):
        ax.text(b.get_width() + 0.03, b.get_y() + b.get_height() / 2,
                "optimum" if pct == 0 else f"+{pct:.1f} %", va="center", fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Fuel consumption, SOC-corrected [L/100 km]")
    ax.set_title("Fuel consumption on NEDC (lower is better)")
    ax.set_xlim(0, d["L/100 km"].max() * 1.18)
    fig.tight_layout()
    fig.savefig(OUT / "fuel_comparison.png", dpi=150)
    plt.close(fig)

    sw = pd.DataFrame(sweep)
    fig, ax1 = plt.subplots(figsize=(8, 4))
    ax1.plot(sw["s"], sw["final_soc"], "o-", color="#0072b2")
    ax1.axhline(0.6, color="gray", ls="--", lw=1)
    ax1.set_xlabel("ECMS equivalence factor s")
    ax1.set_ylabel("Final SOC (start = 0.6)")
    ax1.set_title("ECMS is very sensitive to the equivalence factor")
    ax1.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "ecms_sensitivity.png", dpi=150)
    plt.close(fig)

    if q.history:
        ep, f = zip(*q.history)
        fig, ax = plt.subplots(figsize=(8, 3.5))
        ax.plot(ep, f, color="#cc79a7")
        ax.axhline(soc_corrected_fuel(Powertrain(), runs[4]), color="black", ls="--", lw=1, label="DP optimum")
        ax.set_xlabel("Training episode (one NEDC each)")
        ax.set_ylabel("SOC-corrected fuel [g]")
        ax.set_title("Q-learning training progress")
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(OUT / "qlearning_training.png", dpi=150)
        plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    main(ap.parse_args().quick)
