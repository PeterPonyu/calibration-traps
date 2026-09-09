# Closing experiments (2026-09-08): E-A, E-B1, E-B2

Pre-registered before the run (plan text is reproduced at the bottom); the
manuscript reports these in Methods ("Metrics and statistical precision")
and in the Results subsection on stress tests. E-C was pre-registered and
then skipped for the reason given below. No locked numeral from the earlier
grids was rewritten.

## What each arm tests

| Arm | Question | Data | Compute |
|---|---|---|---|
| E-A | Is the mixture-prescribed sustained-run length K = 5 stable when chosen on training folds and scored on held-out runs, at the headline bar tau = 0.7? | The locked 45-run in-context TD grid (`../icrl_td/*.jsonl`, M = 201, N = 32) | CPU, seconds |
| E-B1 | Does the same detector catch the four late learners in the locked 20-seed gamma = 0, M = 801 lookup arm, and stay silent on the 16 plateau seeds, at tau = 0.7 and K = 5? | `../icrl_td_gamma_ladder/gamma0p0_M801_T40_s*.jsonl` | CPU, seconds |
| E-B2 | A trained solved-reference cell in the same architecture whose seed-median late-window accuracy exceeds tau = 0.7 | New: five seeds (100-104), gamma = 0, 4 states, T = 16, 20,000 steps, M = 401 | GPU, ~12 min per seed on one RTX 5090 |
| E-C | A BIG-Bench audit under the detector of the original emergent-abilities paper | Not run | -- |

E-C was skipped because that paper publishes no operational threshold-crossing
rule (no tau, no K, no binomial null, no released detector code), so there is
nothing to reproduce; inventing a rule and attributing it to the source paper
would be a straw man. The manuscript says so explicitly.

## Outputs (recorded)

`ea_eb1_verdict.json` -- E-A: every training fold of every split (strided
five-fold, contiguous five-fold, leave-one-optimizer-out) selects K = 5; the
pooled held-out false-positive count at K = 5 is 1/45 against 1.53 predicted
(Clopper-Pearson 95% CI [0.0006, 0.118]). Because the folds partition the same
45 runs, what is out of sample is the stability of the K choice, not a new
false-positive denominator. E-B1: sustained-5 fires on exactly the four locked
late learners (seeds 1, 6, 7, 10; first crossings at steps 31,000-38,300,
sustained-5 confirmations at 32,000-38,500) and on 0/16 plateau seeds; seed
17 is a near miss (L = 3) that K = 5 rejects. Seed-median
late-window accuracy of that arm is 0.319, which is why E-B2 was launched.

`eb2_lookup/eb2_verdict.json` -- E-B2: per-seed late-window means 0.848,
0.375, 0.845, 0.802, 0.834; median 0.834 (>= 0.70, pre-registered PASS).
Four of five seeds cross tau = 0.7 and are caught by sustained-5 (onsets
8,300-15,750); seed 101 never crosses and the detector is silent (L = 0).
Emergence rate 4/5, Clopper-Pearson 95% CI [0.28, 0.99].

`eb2_lookup/gamma0p0_ns4_T16_s10{0..4}.jsonl` -- per-checkpoint logs (401
checkpoints each). `eb2_lookup/run.log` -- the training transcript.
`figures/` -- two diagnostic plots from the analysis script (not used in the
manuscript).

Scope note that the manuscript preserves: E-B2 is a gamma = 0 lookup cell
(in-context retrieval). It shows that the detector catches real transitions
in this architecture at the headline bar; it is not a positive control for
the 10-state gamma = 0.9 TD task of the 45-run grid, which remains the
no-transition null.

## Re-run

From the repository root:

```bash
# E-A and E-B1 (CPU; rewrites ea_eb1_verdict.json in place; must be identical)
python3 experiments/results/e2_closing_20260908/analyze_ea_eb1.py

# E-B2 (GPU recommended; ~1 h for five seeds; rewrites eb2_lookup/)
python3 experiments/results/e2_closing_20260908/run_eb2_lookup.py

# diagnostic figures
python3 experiments/results/e2_closing_20260908/make_figures.py
```

The scripts locate the repository root as `parents[3]` of their own path and
import the training code from `experiments/icrl_td/` (which in turn loads
`experiments/induction_emergence/model.py` and `experiments/grokking/`).
E-B2 is seeded. GPU kernels are not bit-reproducible across hardware, so
individual late-window means may differ in the last digits on another GPU
class; the pre-registered success criterion is the seed-median PASS/FAIL
(>= 0.70), which those differences do not move.

## Locked numerals this arm must not change

42/45 (single crossing at tau = 0.7), 24/45, 14/45, 4/45, 1/45 (sustained-2
through -5); mixture predictions 40.6, 24.5, 13.6, 5.5, 1.53; in-sample
selected K = 5; median final accuracy 0.5625; late gamma = 0 learners 4/20.

## Pre-registration (abridged)

- E-A success: selected K identical across all folds; held-out FPR CI at the
  selected K includes alpha = 0.05; observed held-out count <= predicted +
  2 sqrt(predicted).
- E-B1 success: the locked 4/20 learners all produce a sustained-5 fire at
  tau = 0.7; plateau seeds 0 fires.
- E-B2 success: seed-median late-window accuracy >= 0.70 on five fresh seeds
  of the pre-specified easier lookup cell; no retuning after launch.
- E-C: run only if the source paper's detector can be recovered verbatim.
