# Calibration Traps

Project page: https://peterponyu.github.io/calibration-traps/

Code, result logs, and reproducibility materials for calibrating threshold-crossing emergence detectors using exact run and scan statistics, a K-selection nomogram, and solved-reference checks. The project page holds the working nomogram: set the number of looks, the chance per look and the risk you accept, and read *K*.

- GitHub: https://github.com/PeterPonyu/calibration-traps
- Zenodo: https://doi.org/10.5281/zenodo.21020386

## What's here
- `experiments/` — runners and per-run logs. Training runners under
  `icrl_td/`, `induction_emergence/`, `curriculum_order/`, `fourier_boundary/`
  import the shared transformer and Muon optimizer from `experiments/grokking/`
  and the Walsh probe from `experiments/degree_staircase/`; both are included.
- `experiments/results/e2_closing_20260908/` — the 2026-09-08 closing
  experiments (held-out K-selection on the 45-run TD grid; rescored gamma=0
  lookup arm; five-seed solved-reference lookup cell), with their own README.
- `experiments/tools/audit_bigbench_emergence.py` — the BIG-Bench
  scan-statistic audit and adjudication table.
- `papers/` — article LaTeX sources and the figure generators (R + Python),
  including the hand-authored scheme figure.
- `portal/` — the project page: plain HTML, CSS and JavaScript in `portal/site/`, no framework

## Versions
- **1.7.0 (2026-09-09)** — adds the closing experiments above; adds the
  `grokking/` and `degree_staircase/` modules the runners import (earlier
  packs shipped the runners without them); refreshes the article sources and
  the figure generators; unifies the author contact address.
- Version DOI: https://doi.org/10.5281/zenodo.22671166
- 1.6.0 (2026-08-01) — n=60 gamma=0.9 ladder calibration set, M-axis /
  horizon-axis / eval-size cells, gradual-emergence latency control, detector
  validation over the genuine emergences, BIG-Bench audit.

## Reproduce
The committed per-run logs are the recorded outputs. To re-run a study from
scratch (GPU recommended): `python experiments/<study>/run_*.py`. Runs are seeded.
Dependencies: Python 3.11+, PyTorch, NumPy and SciPy; Matplotlib for diagnostic plots and R with the packages named in the figure scripts for publication figures. Inputs are synthetic and specified
in the runners, except large standard datasets (MNIST / WikiText) which are not bundled.

Local preview of the project page:

```
python -m pip install -r requirements-ci.txt
bash portal/build.sh
mkdir -p /tmp/ct-pages/calibration-traps
cp -a _site/. /tmp/ct-pages/calibration-traps/
python -m http.server -d /tmp/ct-pages 8000
# open http://127.0.0.1:8000/calibration-traps/
```

## License
Code: MIT (`LICENSE`). Result logs and figures: CC BY 4.0. See `CITATION.cff`.
`portal/` and `_site/` are omitted from Zenodo `git archive` packs.
