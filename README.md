****# Symbolic Regression for Rediscovering Physical Laws Under Noise

At what noise level does symbolic regression (via [PySR](https://github.com/MilesCranmer/PySR))
stop recovering the correct algebraic form of a known physical law — and does that
threshold depend on the law's structure, not just how much noise is added?

17 physical laws (Hooke's law, Ohm's law, the ideal gas law, Coulomb's law, pendulum
period, radioactive decay, a damped oscillator, projectile range under drag, and several
structural variants of these — see `src/data_gen.py`) were fit at 8 Gaussian noise levels
× 3 sample sizes × 15 repetitions each (6120 runs total), scored for both exact
algebraic recovery (SymPy equivalence) and approximate fit quality (R²).

**Full results, methodology, and every finding: [WRITEUP.md](WRITEUP.md).**

## Headline findings

- Recovery collapses fast, not gradually, past a noise threshold — and that threshold
  scales strongly with sample size (up to ~13x higher at n=1000 vs. n=50 for the same
  equation).
- **Whether an equation's true form requires fitting a non-trivial numeric constant
  turns out to be a bigger driver of noise sensitivity than equation complexity/tier.**
  Constant-free equations (e.g. Ohm's law, or Coulomb's law rewritten in natural units)
  stay near-perfectly recoverable across the whole tested noise range; equations with a
  fitted constant degrade at roughly **11x the noise-sensitivity slope** of constant-free
  ones, confirmed across 6 controlled same-physics ablations (paired test, p=0.016) and
  as a Bonferroni-significant, outlier-robust predictor across all 16 equations
  (p=0.00004).
- Some equations are structurally unrecoverable in exact form regardless of noise or
  data volume (e.g. a damped oscillator's nested exp×cos form) — PySR still finds an
  excellent numerical fit (R²>0.99), just not the exact symbolic expression.

## Repo layout

```
src/
├── data_gen.py            # equation definitions + noise injection
├── recovery.py             # SymPy-based exact/approximate recovery scoring
├── run_experiment.py       # full sweep runner — resumable, checkpointed, parallelizable
├── analysis.py              # stats (logistic regression, dose-response curves, EC50 fits) + plots
├── structural_features.py  # per-equation AST feature extraction (op counts, nesting, constants)
└── structural_analysis.py  # correlates structural features against recovery outcomes
results/
├── sweep.csv                 # full experimental results (one row per run)
└── structural_features.csv   # per-equation structural features + recovery outcomes
figures/                     # generated plots (dose-response curves, thresholds, etc.)
notebooks/                   # exploratory single-equation checks
WRITEUP.md                   # full write-up: methodology, results, all findings
CLAUDE.md                    # project brief / instructions for AI-assisted development
```

## Setup

Developed and tested on Python 3.14; Julia is auto-installed on first PySR import via
`juliapkg`, no separate Julia install needed.

```bash
python -m venv .venv
.venv/Scripts/activate   # or source .venv/bin/activate on Linux/macOS
pip install -r requirements.txt
```

## Reproducing

```bash
# Full sweep (long — hours; resumable, checkpoints to results/sweep.csv)
python src/run_experiment.py --sample-sizes 50 200 1000 --workers 8

# Stats + figures
python src/analysis.py
python src/structural_analysis.py
```

See `src/run_experiment.py --help` for scoping a smaller run (specific equations, noise
levels, or rep counts) rather than the full sweep.

## License

MIT — see [LICENSE](LICENSE).
********
