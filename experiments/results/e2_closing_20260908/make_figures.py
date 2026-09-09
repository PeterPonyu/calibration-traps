#!/usr/bin/env python3
"""Figures for the 2026-09-08 E2 closing battery (E-A / E-B1)."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
FIG = HERE / "figures"  # deposit layout: figures live beside the verdict JSON
FIG.mkdir(parents=True, exist_ok=True)
V = json.loads((HERE / "ea_eb1_verdict.json").read_text())


def save(fig, name):
    p = FIG / name
    fig.savefig(p, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("wrote", p)


# --- E-A: fold-wise K and held-out FPR ---
fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.4), sharey=False)
for ax, key, title in (
    (axes[0], "EA_strided", "Strided 5-fold"),
    (axes[1], "EA_contiguous", "Contiguous 5-fold"),
    (axes[2], "EA_loo_opt", "Leave-one-optimizer-out"),
):
    rows = V[key]["rows"]
    xs = np.arange(len(rows))
    nte = np.array([r["n_test"] for r in rows])
    obs = np.array([r["obs_Ksel"] for r in rows]) / nte
    pred = np.array([r["pred_Ksel"] for r in rows]) / nte
    ksel = [r["K_sel"] for r in rows]
    ax.bar(xs - 0.18, obs, 0.36, color="#4c78a8", label="held-out FPR")
    ax.bar(xs + 0.18, pred, 0.36, color="#f58518", label="mixture pred.")
    ax.axhline(0.05, color="black", ls="--", lw=1, label=r"$\alpha=0.05$")
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{r['fold']}\nK={k}" for r, k in zip(rows, ksel)],
                       fontsize=7)
    ax.set_ylim(0, 1.05)
    ax.set_title(title, fontsize=10)
    ax.set_ylabel("per-fold held-out rate")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
axes[0].legend(fontsize=7, loc="upper right")
fig.suptitle(r"E-A: mixture $K$ selected on train folds, evaluated at $\tau=0.70$",
             fontsize=11)
fig.tight_layout()
save(fig, "e2_EA_heldout_fpr.png")

# --- E-B1 traces ---
GL = HERE.parents[2] / "experiments" / "results" / "icrl_td_gamma_ladder"  # repo-relative
seeds = V["EB1"]["seeds"]
learners = [s for s in seeds if s["L"] >= 5]
others = [s for s in seeds if s["L"] < 5]

fig, ax = plt.subplots(figsize=(7.2, 3.6))
for s in others:
    p = GL / f"{s['name']}.jsonl"
    acc, step = [], []
    for line in p.read_text().splitlines():
        rec = json.loads(line)
        if "val_acc" in rec and "_summary" not in rec and "_gamma_summary" not in rec:
            acc.append(rec["val_acc"])
            step.append(rec.get("step", 50 * len(acc)))
    ax.plot(step, acc, color="#b0b0b0", lw=0.6, alpha=0.55)
for s in learners:
    p = GL / f"{s['name']}.jsonl"
    acc, step = [], []
    for line in p.read_text().splitlines():
        rec = json.loads(line)
        if "val_acc" in rec and "_summary" not in rec and "_gamma_summary" not in rec:
            acc.append(rec["val_acc"])
            step.append(rec.get("step", 50 * len(acc)))
    ax.plot(step, acc, lw=1.4, label=s["name"].replace("gamma0p0_M801_T40_", ""))
ax.axhline(0.70, color="#d62728", ls="--", lw=1, label=r"$\tau=0.70$")
ax.set_xlabel("step")
ax.set_ylabel("val acc")
ax.set_ylim(0, 1.02)
ax.set_title(r"E-B1: $\gamma=0$ $M=801$ lookup — 4 late transitions at $\tau=0.70$")
ax.legend(fontsize=7, ncol=2, loc="upper left")
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
fig.tight_layout()
save(fig, "e2_EB1_gamma0_M801.png")

print("done")
