#!/usr/bin/env python3
"""E-B2 pre-registered solvable-lookup cell (2026-09-08 E2 closing battery).

Same SeqTransformer + MRP evaluator as the headline TD grid.
gamma=0 (in-context reward lookup), n_states=4, T=16, 20k steps, N=32,
AdamW, seeds 100..104 (disjoint from all prior icrl_td seeds).

Hypothesis H-B2: median late-window (last fifth) mean val_acc >= 0.70.
Do not extend steps / change n_states / add seeds after seeing the outcome.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
THIS = ROOT / "experiments" / "icrl_td"
if str(THIS) in sys.path:
    sys.path.remove(str(THIS))
sys.path.insert(0, str(THIS))
sys.path.append(str(ROOT / "experiments"))

import data as D  # noqa: E402  patch BEFORE train_icrl/probes


def set_gamma(g: float):
    D.GAMMA = g
    D.V_MAX = 1.0 if g == 0.0 else 1.0 / (1.0 - g)
    if "probes" in sys.modules:
        import probes as PR
        PR.GAMMA = g
        PR.td_trace.__defaults__ = (0.2, g)
        PR.bellman_residual.__defaults__ = (g,)


GAMMA = 0.0
N_STATES = 4
T = 16
STEPS = 20000
EVAL_EVERY = 50
SEEDS = (100, 101, 102, 103, 104)
TAU = 0.70
OUT = ROOT / "experiments" / "results" / "e2_closing_20260908" / "eb2_lookup"


def cell_done(path: Path) -> bool:
    if not path.exists():
        return False
    last = ""
    for line in path.read_text().splitlines():
        if line.strip():
            last = line
    try:
        rec = json.loads(last)
    except json.JSONDecodeError:
        return False
    return "_eb2_summary" in rec or "_summary" in rec


def main():
    set_gamma(GAMMA)
    import train_icrl as TI  # noqa: E402

    OUT.mkdir(parents=True, exist_ok=True)
    summaries = []
    for seed in SEEDS:
        name = f"gamma0p0_ns{N_STATES}_T{T}_s{seed}.jsonl"
        out = OUT / name
        if cell_done(out):
            print(f"skip {name} (complete)", flush=True)
            continue
        set_gamma(GAMMA)
        cfg = TI.Config(
            optimizer="adamw",
            seed=seed,
            n_states=N_STATES,
            T=T,
            steps=STEPS,
            eval_every=EVAL_EVERY,
            eval_mrps=32,
            acc_thresh=TAU,
            weight_decay=0.01,
            lr=1e-3,
        )
        t0 = time.time()
        print(f"run {name} device={cfg.device}", flush=True)
        summary, history = TI.train(cfg, out_path=str(out))
        accs = [r["val_acc"] for r in history]
        fifth = max(1, len(accs) // 5)

        def run_len(tau):
            best = cur = 0
            for a in accs:
                cur = cur + 1 if a >= tau else 0
                best = max(best, cur)
            return best

        rec = {
            "_eb2_summary": {
                "protocol": "E-B2 2026-09-08",
                "gamma": GAMMA,
                "n_states": N_STATES,
                "T": T,
                "steps": STEPS,
                "seed": seed,
                "device": cfg.device,
                "final_val_acc": summary["final_val_acc"],
                "max_val_acc": max(accs) if accs else None,
                "late_mean": float(sum(accs[-fifth:]) / fifth) if accs else None,
                "early_mean": float(sum(accs[:fifth]) / fifth) if accs else None,
                "L_0p7": run_len(0.70),
                "single_0p7": bool(any(a >= 0.70 for a in accs)),
                "sustain5_0p7": run_len(0.70) >= 5,
                "emergence_step": summary.get("emergence_step"),
                "elapsed_min": round((time.time() - t0) / 60, 2),
            }
        }
        with open(out, "a") as fh:
            fh.write(json.dumps(rec) + "\n")
        summaries.append(rec["_eb2_summary"])
        s = rec["_eb2_summary"]
        print(
            f"  done {name}: final={s['final_val_acc']:.3f} "
            f"late={s['late_mean']:.3f} max={s['max_val_acc']:.3f} "
            f"L={s['L_0p7']} K5={s['sustain5_0p7']} "
            f"({s['elapsed_min']} min)",
            flush=True,
        )

    if not summaries:
        print("all cells already complete", flush=True)
        return
    lates = [s["late_mean"] for s in summaries if s["late_mean"] is not None]
    lates_sorted = sorted(lates)
    mid = lates_sorted[len(lates_sorted) // 2] if lates_sorted else None
    verdict = {
        "protocol": "E-B2 2026-09-08",
        "n": len(summaries),
        "median_late_mean": mid,
        "success": bool(mid is not None and mid >= 0.70),
        "summaries": summaries,
    }
    (OUT / "eb2_verdict.json").write_text(json.dumps(verdict, indent=2) + "\n")
    print(json.dumps(verdict, indent=2), flush=True)
    print("H-B2", "PASS" if verdict["success"] else "FAIL",
          f"median_late={mid}", flush=True)


if __name__ == "__main__":
    main()
