"""Does an equation's mathematical structure predict its noise robustness?

Builds structural features per equation (structural_features.py: operation
counts, nesting depth, transcendental function usage, constant-fitting
burden) and correlates them against recovery outcomes from results/sweep.csv
at n_samples=1000.

Statistical power note, read before trusting any single number here: there
are only ~16 equations with a closed form to characterize (projectile_range_
drag is excluded - no sympy_expr to walk). That is a small n for
correlation testing, let alone the ~10 candidate features below - this
script runs each feature as an independent univariate Spearman correlation
(appropriate for small, possibly-nonlinear, bounded-outcome data) rather
than fitting any multivariate model, which this n could not support without
just memorizing the data. Treat every result here as exploratory /
hypothesis-generating unless it survives both the Bonferroni-adjusted
significance threshold printed at the end AND a leave-one-out outlier
sensitivity check (see WRITEUP.md for why that check matters - some
correlations here look significant purely because of one extreme point).

Output: results/structural_features.csv (the merged feature + outcome table
printed below), regenerated each run.
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from data_gen import EQUATIONS
from structural_features import build_feature_table

RESULTS_PATH = os.path.join(os.path.dirname(__file__), "..", "results", "sweep.csv")
FEATURES_OUTPUT_PATH = os.path.join(os.path.dirname(__file__), "..", "results", "structural_features.csv")
FIGURES_DIR = os.path.join(os.path.dirname(__file__), "..", "figures")

FEATURE_COLS = [
    "n_variables", "total_ops", "n_add", "n_mul", "n_div",
    "n_pow_nonnative", "n_sqrt", "n_transcendental",
    "max_nesting_depth", "n_float_const",
]


def build_outcomes(sweep_path=RESULTS_PATH, n_samples=1000):
    df = pd.read_csv(sweep_path)
    df = df[df["n_samples"] == n_samples]
    g = df.groupby("equation")
    return pd.DataFrame({
        "mean_recovery_rate": g["exact_recovery"].mean(),
        "recovery_rate_noise0": df[df["noise_pct"] == 0].groupby("equation")["exact_recovery"].mean(),
        "mean_approx_recovery": g["approx_recovery"].mean(),
    }).reset_index()


def correlate_features(data, feature_cols, outcome_col):
    rows = []
    for col in feature_cols:
        sub = data[[col, outcome_col]].dropna()
        if sub[col].nunique() < 2 or len(sub) < 4:
            rows.append({"feature": col, "n": len(sub), "rho": np.nan, "p": np.nan})
            continue
        rho, p = stats.spearmanr(sub[col], sub[outcome_col])
        rows.append({"feature": col, "n": len(sub), "rho": rho, "p": p})
    result = pd.DataFrame(rows).sort_values("p")
    n_tests = result["p"].notna().sum()
    result["bonferroni_alpha"] = 0.05 / max(n_tests, 1)
    result["significant_bonferroni"] = result["p"] < result["bonferroni_alpha"]
    return result


def plot_top_features(data, feature_cols, outcome_col, save_path=None, n_panels=6):
    corr = correlate_features(data, feature_cols, outcome_col).dropna(subset=["rho"])
    top = corr.reindex(corr["rho"].abs().sort_values(ascending=False).index).head(n_panels)

    n_cols = 3
    n_rows = -(-len(top) // n_cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4 * n_cols, 3.5 * n_rows), squeeze=False)
    for ax, (_, row) in zip(axes.flat, top.iterrows()):
        col = row["feature"]
        sub = data[[col, outcome_col, "equation"]].dropna()
        ax.scatter(sub[col], sub[outcome_col])
        for _, r in sub.iterrows():
            ax.annotate(r["equation"], (r[col], r[outcome_col]), fontsize=6,
                        xytext=(3, 3), textcoords="offset points")
        ax.set_title(f"{col}\nrho={row['rho']:.2f}, p={row['p']:.3f}", fontsize=9)
        ax.set_xlabel(col, fontsize=8)
        ax.set_ylabel(outcome_col, fontsize=8)
    for ax in axes.flat[len(top):]:
        ax.axis("off")

    fig.suptitle(f"Structural features vs. {outcome_col} (n_samples=1000)", y=1.02)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, bbox_inches="tight", dpi=150)
    return fig


def main():
    features = build_feature_table(EQUATIONS)
    outcomes = build_outcomes()
    data = features.merge(outcomes, on="equation", how="inner")

    print(f"=== Structural feature table (n={len(data)} equations with a closed form) ===")
    print(data.to_string(index=False))

    data.to_csv(FEATURES_OUTPUT_PATH, index=False)
    print(f"\nWrote {FEATURES_OUTPUT_PATH}")

    for outcome_col in ["mean_recovery_rate", "recovery_rate_noise0"]:
        print(f"\n=== Spearman correlations vs. {outcome_col} ===")
        corr = correlate_features(data, FEATURE_COLS, outcome_col)
        print(corr.to_string(index=False))

    # Constant magnitude only meaningful among equations that have one.
    has_const = data[data["has_constant"]].copy()
    has_const["log10_max_const_magnitude"] = np.log10(has_const["max_const_magnitude"])
    print(f"\n=== log10(constant magnitude) vs. mean_recovery_rate, "
          f"among the {len(has_const)} equations with a fitted constant ===")
    corr_mag = correlate_features(has_const, ["log10_max_const_magnitude"], "mean_recovery_rate")
    print(corr_mag.to_string(index=False))

    print(
        f"\nNote: n={len(data)} equations, {len(FEATURE_COLS)} candidate features tested "
        "independently (Spearman, not a multivariate model - this n could not support one "
        "without overfitting). Bonferroni-adjusted alpha for the main feature set is shown "
        "per-table above; treat any result here as hypothesis-generating unless it survives "
        "that correction AND an outlier-removal sensitivity check."
    )

    os.makedirs(FIGURES_DIR, exist_ok=True)
    plot_top_features(
        data, FEATURE_COLS, "mean_recovery_rate",
        save_path=os.path.join(FIGURES_DIR, "structural_features_vs_recovery.png"),
    )
    plt.close("all")

    return data


if __name__ == "__main__":
    main()
