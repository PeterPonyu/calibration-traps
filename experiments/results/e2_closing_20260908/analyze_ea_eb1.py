#!/usr/bin/env python3
"""E-A / E-B1 pre-registered analysis for the 2026-09-08 E2 closing battery.

Reads locked logs only. Does not rewrite paper numerals.
See docs/superpowers/plans/2026-09-08-e2-closing-experiments.md.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[3]
TD = ROOT / "experiments/results/icrl_td"
GL = ROOT / "experiments/results/icrl_td_gamma_ladder"
OUT = Path(__file__).resolve().parent

TAU = 0.70
ALPHA = 0.05
KMAX = 8
M_GRID = 201


def clopper_pearson(k: int, n: int, alpha: float = 0.05):
    if n == 0:
        return (float("nan"), float("nan"))
    lo = 0.0 if k == 0 else float(stats.beta.ppf(alpha / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(stats.beta.ppf(1 - alpha / 2, k + 1, n - k))
    return lo, hi


def run_length(acc, tau: float) -> int:
    best = cur = 0
    for a in acc:
        cur = cur + 1 if a >= tau else 0
        best = max(best, cur)
    return best


def mixture_n(qs, K: int, M: int) -> float:
    qs = np.asarray(qs, dtype=float)
    return float(np.sum(1.0 - np.exp(-(M - K + 1) * np.power(qs, K))))


def select_K(qs, n: int, M: int, alpha: float = ALPHA, kmax: int = KMAX):
    for K in range(1, kmax + 1):
        pred = mixture_n(qs, K, M) / n
        if pred <= alpha:
            return K, pred
    return kmax, mixture_n(qs, kmax, M) / n


def load_td_run(path: Path):
    accs, meta = [], None
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if "_meta" in rec:
            meta = rec["_meta"]
        elif "val_acc" in rec and "_summary" not in rec and "_gamma_summary" not in rec:
            accs.append(float(rec["val_acc"]))
    acc = np.array(accs)
    meta = meta or {}
    return {
        "name": path.stem,
        "acc": acc,
        "M": len(acc),
        "qhat": float((acc >= TAU).mean()),
        "L": run_length(acc, TAU),
        "opt": meta.get("optimizer", path.stem.split("_")[0]),
        "T": meta.get("T"),
        "seed": meta.get("seed"),
        "final_acc": float(acc[-1]),
        "max_acc": float(acc.max()),
        "mean_acc": float(acc.mean()),
    }


def load_gl(path: Path):
    accs, steps, meta = [], [], None
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if "_meta" in rec:
            meta = rec["_meta"]
        elif "_gamma_summary" in rec or "_summary" in rec:
            continue
        elif "val_acc" in rec:
            accs.append(float(rec["val_acc"]))
            steps.append(int(rec.get("step", len(steps) * 50)))
    acc = np.array(accs)
    st = np.array(steps)
    M = len(acc)
    fifth = max(1, M // 5)

    def first_K(K):
        run = 0
        for i, a in enumerate(acc):
            run = run + 1 if a >= TAU else 0
            if run >= K:
                return int(st[i])
        return None

    late = float(acc[-fifth:].mean())
    early = float(acc[:fifth].mean())
    return {
        "name": path.stem,
        "acc": acc,
        "steps": st,
        "M": M,
        "qhat": float((acc >= TAU).mean()),
        "L": run_length(acc, TAU),
        "final": float(acc[-1]),
        "max": float(acc.max()),
        "late_mean": late,
        "early_mean": early,
        "genuine": bool(late >= TAU and (late - early) >= 0.15),
        "first_single": first_K(1),
        "first_K2": first_K(2),
        "first_K5": first_K(5),
        "meta": meta or {},
    }


def eval_folds(folds, label: str):
    rows = []
    print(f"\n=== {label} ===")
    for name, tr, te in folds:
        qs = [r["qhat"] for r in tr]
        M = tr[0]["M"]
        Ksel, pred_tr = select_K(qs, len(tr), M)
        qs_te = [r["qhat"] for r in te]
        pred_te = {K: mixture_n(qs_te, K, M) for K in sorted({1, Ksel, 5})}
        obs_te = {K: sum(r["L"] >= K for r in te) for K in sorted({1, Ksel, 5})}
        row = {
            "split": label,
            "fold": name,
            "n_train": len(tr),
            "n_test": len(te),
            "K_sel": Ksel,
            "pred_rate_train": pred_tr,
            "obs_K1": obs_te[1],
            "obs_Ksel": obs_te[Ksel],
            "obs_K5": obs_te[5],
            "pred_K1": pred_te[1],
            "pred_Ksel": pred_te[Ksel],
            "pred_K5": pred_te[5],
        }
        rows.append(row)
        print(
            f"  {name}: Ksel={Ksel} nte={len(te)} "
            f"obs K1/Ksel/K5={obs_te[1]}/{obs_te[Ksel]}/{obs_te[5]} "
            f"pred Ksel={pred_te[Ksel]:.2f}"
        )
    n = sum(r["n_test"] for r in rows)
    obs_k1 = sum(r["obs_K1"] for r in rows)
    obs_ks = sum(r["obs_Ksel"] for r in rows)
    obs_k5 = sum(r["obs_K5"] for r in rows)
    pred_ks = sum(r["pred_Ksel"] for r in rows)
    pooled = {
        "n": n,
        "obs_K1": obs_k1,
        "obs_Ksel": obs_ks,
        "obs_K5": obs_k5,
        "pred_Ksel": pred_ks,
        "rate_K1": obs_k1 / n,
        "rate_Ksel": obs_ks / n,
        "rate_K5": obs_k5 / n,
        "ci_K1": clopper_pearson(obs_k1, n),
        "ci_Ksel": clopper_pearson(obs_ks, n),
        "ci_K5": clopper_pearson(obs_k5, n),
        "K_sels": [r["K_sel"] for r in rows],
    }
    print(
        f"POOLED {label}: n={n} Ksel={pooled['K_sels']}\n"
        f"  K=1  {obs_k1}/{n}={obs_k1/n:.3f} CI={pooled['ci_K1']}\n"
        f"  Ksel {obs_ks}/{n}={obs_ks/n:.3f} CI={pooled['ci_Ksel']} pred={pred_ks:.2f}\n"
        f"  K=5  {obs_k5}/{n}={obs_k5/n:.3f} CI={pooled['ci_K5']}"
    )
    return {"rows": rows, "pooled": pooled}


def cv_strided(runs, n_folds=5):
    return [
        (f"stride_{i}",
         [r for j, r in enumerate(runs) if j % n_folds != i],
         [r for j, r in enumerate(runs) if j % n_folds == i])
        for i in range(n_folds)
    ]


def cv_contiguous(runs, n_folds=5):
    n = len(runs)
    folds = []
    for i in range(n_folds):
        lo, hi = i * n // n_folds, (i + 1) * n // n_folds
        folds.append((f"contig_{i}", runs[:lo] + runs[hi:], runs[lo:hi]))
    return folds


def cv_loo_opt(runs):
    opts = sorted({r["opt"] for r in runs})
    return [
        (f"loo_{o}", [r for r in runs if r["opt"] != o], [r for r in runs if r["opt"] == o])
        for o in opts
    ]


def conv(o):
    if isinstance(o, dict):
        return {str(k): conv(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [conv(x) for x in o]
    if isinstance(o, (np.floating, np.integer)):
        return float(o) if isinstance(o, np.floating) else int(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return o


def main():
    runs = [load_td_run(p) for p in sorted(TD.glob("*.jsonl"))]
    assert len(runs) == 45, len(runs)
    assert all(r["M"] == M_GRID for r in runs)

    obs = {K: sum(r["L"] >= K for r in runs) for K in (1, 2, 3, 4, 5)}
    qs_all = [r["qhat"] for r in runs]
    pred_all = {K: mixture_n(qs_all, K, M_GRID) for K in (1, 2, 3, 4, 5)}
    K_in, pred_in = select_K(qs_all, 45, M_GRID)
    print("[DATA] 45-run TD grid, M=201, tau=0.70")
    print("[LOCKED CHECK] obs K=1..5", [obs[K] for K in (1, 2, 3, 4, 5)])
    print("[LOCKED CHECK] pred", {K: round(pred_all[K], 2) for K in (1, 2, 3, 4, 5)})
    print("[LOCKED CHECK] in-sample K", K_in, "pred_rate", round(pred_in, 4))
    print("median final acc", float(np.median([r["final_acc"] for r in runs])))
    print("qhat span", min(qs_all), max(qs_all), "mean", float(np.mean(qs_all)))

    ea_stride = eval_folds(cv_strided(runs), "strided")
    ea_contig = eval_folds(cv_contiguous(runs), "contiguous")
    ea_loo = eval_folds(cv_loo_opt(runs), "loo_opt")

    g0 = [load_gl(p) for p in sorted(GL.glob("gamma0p0_M801_T40_s*.jsonl"))]
    print("\n[DATA] E-B1 gamma0p0_M801 n=", len(g0), "M=", {r["M"] for r in g0})
    late_med = float(np.median([r["late_mean"] for r in g0]))
    n_gen = sum(r["genuine"] for r in g0)
    n_L = {K: sum(r["L"] >= K for r in g0) for K in (1, 2, 3, 5)}
    print("late-window median acc", late_med)
    print("genuine", n_gen, "/", len(g0))
    print("fires", n_L)
    print("final median", float(np.median([r["final"] for r in g0])),
          "max median", float(np.median([r["max"] for r in g0])))
    for r in g0:
        print(
            f"  {r['name']}: early={r['early_mean']:.3f} late={r['late_mean']:.3f} "
            f"max={r['max']:.3f} L={r['L']} genuine={r['genuine']} "
            f"first1={r['first_single']} firstK5={r['first_K5']}"
        )
    plat = [r for r in g0 if not r["genuine"]]
    gen = [r for r in g0 if r["genuine"]]
    plat_block = None
    if plat:
        Kp, pr = select_K([r["qhat"] for r in plat], len(plat), plat[0]["M"])
        n_plat_fire = sum(r["L"] >= Kp for r in plat)
        plat_block = {"n": len(plat), "K_sel": Kp, "pred_rate": pr, "obs_fires": n_plat_fire}
        print(f"plateau n={len(plat)} Ksel={Kp} pred={pr:.4f} obs={n_plat_fire}")
    print(
        f"genuine n={len(gen)} K5={sum(r['L']>=5 for r in gen)} "
        f"K2={sum(r['L']>=2 for r in gen)}"
    )
    ci_gen = clopper_pearson(n_gen, len(g0))
    print("genuine rate CI", ci_gen)

    payload = {
        "tau": TAU,
        "alpha": ALPHA,
        "locked_obs": obs,
        "locked_pred": pred_all,
        "in_sample_K": K_in,
        "EA_strided": ea_stride,
        "EA_contiguous": ea_contig,
        "EA_loo_opt": ea_loo,
        "EB1": {
            "n": len(g0),
            "late_median": late_med,
            "n_genuine": n_gen,
            "ci_genuine": ci_gen,
            "fires": n_L,
            "plateau": plat_block,
            "seeds": [
                {k: v for k, v in r.items() if k not in ("acc", "steps", "meta")}
                for r in g0
            ],
        },
    }
    out = OUT / "ea_eb1_verdict.json"
    out.write_text(json.dumps(conv(payload), indent=2) + "\n")
    print("wrote", out)


if __name__ == "__main__":
    main()
