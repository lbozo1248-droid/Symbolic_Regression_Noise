"""Stats + plots over results/sweep.csv:
- logistic regression of exact recovery ~ noise + tier + sample size
- per-equation noise thresholds (interpolated 50% recovery-rate crossing)
- Kruskal-Wallis test of whether thresholds differ by tier (H2)
- recovery-rate-vs-noise dose-response plots, faceted by tier
- exact-test handling (Clopper-Pearson CI + Fisher's exact) for any tier
  whose recovery rate is degenerate (all-0 or all-1), since those cause
  quasi-separation in the MLE logistic fit rather than a real effect size
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.stats.proportion import proportion_confint

from data_gen import EQUATIONS
from structural_features import build_feature_table

RESULTS_PATH = os.path.join(os.path.dirname(__file__), "..", "results", "sweep.csv")
FIGURES_DIR = os.path.join(os.path.dirname(__file__), "..", "figures")


def load_results(path=RESULTS_PATH):
    df = pd.read_csv(path)
    # statsmodels' formula parser treats bool columns as 2-level categorical
    # rather than 0/1, which breaks their use as a logit endog.
    df["exact_recovery"] = df["exact_recovery"].astype(int)
    df["approx_recovery"] = df["approx_recovery"].astype(int)
    return df


def degenerate_groups(df, by="tier"):
    """Values of column `by` where exact_recovery is constant (all-0 or
    all-1). Including these in an MLE logistic fit causes quasi-separation —
    that group's coefficient diverges rather than converging to a real
    effect size, since a perfectly-predicted category has no finite
    maximum-likelihood estimate.
    """
    rates = df.groupby(by)["exact_recovery"].mean()
    return sorted(rates[(rates == 0) | (rates == 1)].index.tolist())


def fit_logistic(df, exclude_tiers=()):
    """exact_recovery ~ noise_pct + C(tier) [+ n_samples, if it varies]

    Pass exclude_tiers=degenerate_groups(df, "tier") to drop tiers with
    constant exact_recovery before fitting — otherwise those tiers'
    coefficients are quasi-separated (see degenerate_groups) and the fit
    won't converge to meaningful values for them or reliably for anything
    else in the model.
    """
    fit_df = df[~df["tier"].isin(exclude_tiers)] if exclude_tiers else df
    base_formula = "exact_recovery ~ noise_pct + C(tier)"

    if fit_df["n_samples"].nunique() <= 1:
        return smf.logit(base_formula, data=fit_df).fit(disp=0)

    # Try including n_samples, but don't trust it blindly: if the sweep at
    # a given n_samples doesn't cover the same tiers as the rest (e.g. a
    # partial secondary-axis run), n_samples ends up confounded with tier
    # and the fit fails to converge / produces divergent coefficients. Check
    # convergence and back off to the tier+noise-only model if so, rather
    # than reporting a fit that silently didn't work.
    with_n = smf.logit(base_formula + " + n_samples", data=fit_df).fit(disp=0)
    if with_n.mle_retvals.get("converged", False):
        return with_n

    print(
        "Note: logistic fit with n_samples did not converge (likely confounded "
        "with tier in a partial sample-size sweep) — dropping n_samples."
    )
    return smf.logit(base_formula, data=fit_df).fit(disp=0)


def add_has_constant(df):
    """Merge has_constant (does the equation's true expression require a
    fitted numeric constant? see structural_features.py) onto df. Rows for
    equations with no closed form (has_constant undefined — currently just
    projectile_range_drag) are dropped, since the question doesn't apply."""
    features = build_feature_table(EQUATIONS)[["equation", "has_constant"]]
    merged = df.merge(features, on="equation", how="inner")
    dropped = set(df["equation"]) - set(merged["equation"])
    if dropped:
        print(f"Note: dropping equations with no closed form (has_constant undefined): {sorted(dropped)}")
    return merged


def fit_constant_interaction_model(df):
    """exact_recovery ~ noise_pct * C(has_constant) + n_samples

    Tests whether constant-fitting burden changes noise *sensitivity* (the
    noise_pct:C(has_constant) interaction slope) rather than just baseline
    recovery (the C(has_constant) main effect alone) — i.e. does having no
    constant to fit just start the curve higher, or does it also make
    recovery fall off more slowly as noise increases?

    Equations with a degenerate (constant 0 or 1) outcome across the whole
    dataset are excluded from the MLE fit for the same reason tier 4 is
    excluded from fit_logistic — quasi-separation — and reported separately
    via exact_group_comparison.
    """
    data = add_has_constant(df)

    degenerate = degenerate_groups(data, "equation")
    if degenerate:
        print(f"Degenerate equations (constant exact_recovery, excluded from MLE fit): {degenerate}")
        for eq in degenerate:
            r = exact_group_comparison(data, "equation", eq)
            print(
                f"  {r['equation']}: {r['successes']}/{r['n']} exact recoveries "
                f"(rate={r['rate']:.3f}, 95% CI [{r['ci_low']:.4f}, {r['ci_high']:.4f}]), "
                f"Fisher's exact vs. all other equations: p={r['fisher_p_vs_rest']:.2e}"
            )
        print()
    fit_data = data[~data["equation"].isin(degenerate)]

    formula = "exact_recovery ~ noise_pct * C(has_constant) + n_samples"
    model = smf.logit(formula, data=fit_data).fit(disp=0)
    if not model.mle_retvals.get("converged", False):
        print("Note: interaction model with n_samples did not converge — dropping n_samples.")
        formula = "exact_recovery ~ noise_pct * C(has_constant)"
        model = smf.logit(formula, data=fit_data).fit(disp=0)
    return model


def exact_group_comparison(df, by, value, alpha=0.05):
    """For a degenerate group (see degenerate_groups): exact Clopper-Pearson
    CI on its pooled recovery rate, plus a Fisher's exact test against every
    other value of `by` pooled together. Both handle all-0/all-1 cells
    natively, unlike the asymptotic MLE logistic fit."""
    is_group = df[by] == value
    successes, n = int(df.loc[is_group, "exact_recovery"].sum()), int(is_group.sum())
    ci_low, ci_high = proportion_confint(successes, n, alpha=alpha, method="beta")

    table = [
        [successes, n - successes],
        [
            int(df.loc[~is_group, "exact_recovery"].sum()),
            int((~is_group).sum() - df.loc[~is_group, "exact_recovery"].sum()),
        ],
    ]
    _, p_value = stats.fisher_exact(table)
    return {
        by: value,
        "n": n,
        "successes": successes,
        "rate": successes / n,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "fisher_p_vs_rest": p_value,
    }


def recovery_curve(df, group_cols=("equation", "tier")):
    """Mean exact-recovery rate per (group, noise_pct)."""
    return (
        df.groupby(list(group_cols) + ["noise_pct"])["exact_recovery"]
        .mean()
        .reset_index()
        .rename(columns={"exact_recovery": "recovery_rate"})
    )


def estimate_noise_thresholds(df, criterion=0.5, group_cols=("equation", "tier", "n_samples")):
    """Noise level at which the recovery-rate curve crosses `criterion`, via
    linear interpolation between adjacent noise levels, for each combination
    of group_cols (by default: per equation, per sample size — so a sweep
    covering multiple n_samples gets one threshold per size rather than one
    blended across all of them, which would understate the threshold at
    large n and overstate it at small n). Groups that never cross (always
    above or always below) get NaN.
    """
    curve = recovery_curve(df, group_cols=group_cols)
    rows = []
    for key, g in curve.groupby(list(group_cols)):
        g = g.sort_values("noise_pct")
        x, y = g["noise_pct"].to_numpy(), g["recovery_rate"].to_numpy()
        threshold = np.nan
        for i in range(len(x) - 1):
            if y[i] >= criterion >= y[i + 1]:
                # linear interpolation between (x[i], y[i]) and (x[i+1], y[i+1])
                span = y[i] - y[i + 1]
                threshold = x[i] if span == 0 else x[i] + (y[i] - criterion) / span * (x[i + 1] - x[i])
                break
        key = key if isinstance(key, tuple) else (key,)
        row = dict(zip(group_cols, key))
        row["noise_threshold"] = threshold
        rows.append(row)
    return pd.DataFrame(rows)


def fit_dose_response(df, group_cols=("equation", "n_samples"), alpha=0.05):
    """Fit a per-group logistic dose-response curve, exact_recovery ~ noise_pct,
    and report the noise level at 50% predicted recovery (ec50) with a
    confidence interval via Fieller's theorem - the standard method for
    ratio-type estimates like ED50/LD50 in bioassay, and more robust than a
    delta-method approximation when the slope isn't precisely known (it
    correctly reports an unbounded/undefined interval rather than a falsely
    narrow one when the slope's CI includes zero).

    ec50 solves b0 + b1*x = 0, i.e. x = -b0/b1 = N/D with N=-b0, D=b1. Given
    the fitted (b0, b1) are asymptotically joint-normal with covariance
    matrix from the MLE, Fieller's theorem gives exact-form confidence limits
    as the roots of A*theta^2 - 2*B*theta + C = 0, where:
        A = D^2 - z^2*Var(D)
        B = N*D - z^2*Cov(N,D)
        C = N^2 - z^2*Var(N)
    (A <= 0 means D is not significantly different from 0 at this alpha, so
    no finite CI exists - the curve's slope itself is too uncertain.)

    A single 2-parameter logistic is a global fit across all tested noise
    levels; for an equation whose recovery crashes very early and then sits
    near a floor for the rest of the (unevenly-spaced) noise range, the
    best-fit curve's crossing point can land below 0 or beyond the highest
    tested noise level. That's a real extrapolation, not a data point - it's
    flagged in `note` (ec50_in_range=False) rather than reported silently.
    """
    z = stats.norm.ppf(1 - alpha / 2)
    rows = []
    for key, g in df.groupby(list(group_cols)):
        key = key if isinstance(key, tuple) else (key,)
        row = dict(zip(group_cols, key))
        x_lo, x_hi = g["noise_pct"].min(), g["noise_pct"].max()
        row.update(
            n=len(g), intercept=np.nan, slope=np.nan, ec50=np.nan,
            ec50_ci_low=np.nan, ec50_ci_high=np.nan, ec50_in_range=False,
            converged=False, note="",
        )

        if g["exact_recovery"].nunique() < 2:
            row["note"] = "constant outcome - no dose-response curve to fit"
            rows.append(row)
            continue
        try:
            model = smf.logit("exact_recovery ~ noise_pct", data=g).fit(disp=0)
        except Exception as e:
            row["note"] = f"fit failed: {e}"
            rows.append(row)
            continue

        b0, b1 = model.params["Intercept"], model.params["noise_pct"]
        row["intercept"], row["slope"] = b0, b1
        row["converged"] = bool(model.mle_retvals.get("converged", False))
        if not row["converged"] or b1 == 0:
            row["note"] = "did not converge, or zero slope - no finite ec50"
            rows.append(row)
            continue

        cov = model.cov_params()
        var_b0 = cov.loc["Intercept", "Intercept"]
        var_b1 = cov.loc["noise_pct", "noise_pct"]
        cov_b0b1 = cov.loc["Intercept", "noise_pct"]

        N, D = -b0, b1
        var_N, var_D, cov_ND = var_b0, var_b1, -cov_b0b1
        ec50 = N / D
        row["ec50"] = ec50
        row["ec50_in_range"] = x_lo <= ec50 <= x_hi
        notes = [] if row["ec50_in_range"] else [
            f"ec50 falls outside the tested noise range [{x_lo:g}, {x_hi:g}] - "
            "extrapolated from a global 2-parameter fit, not interpolated between "
            "tested points; treat as directional, not precise"
        ]

        A = D**2 - z**2 * var_D
        B = N * D - z**2 * cov_ND
        C = N**2 - z**2 * var_N
        if A <= 0:
            notes.append("slope not significant at this alpha - ec50 CI is unbounded")
        else:
            disc = B**2 - A * C
            if disc < 0:
                notes.append("Fieller CI undefined (negative discriminant)")
            else:
                lo, hi = (B - np.sqrt(disc)) / A, (B + np.sqrt(disc)) / A
                row["ec50_ci_low"], row["ec50_ci_high"] = min(lo, hi), max(lo, hi)
        row["note"] = "; ".join(notes)
        rows.append(row)
    return pd.DataFrame(rows)


def kruskal_wallis_by(thresholds_df, by):
    """Kruskal-Wallis test of whether noise_threshold differs across the
    groups of column `by` (e.g. "tier" for H2, or "n_samples" to test
    whether more data raises the noise ceiling)."""
    groups = [
        g["noise_threshold"].dropna().to_numpy()
        for _, g in thresholds_df.groupby(by)
        if g["noise_threshold"].notna().any()
    ]
    if len(groups) < 2:
        return None
    return stats.kruskal(*groups)


def plot_dose_response(df, save_path=None):
    """Recovery rate vs. noise, faceted by tier. Expects df pre-filtered to
    a single n_samples — mixing sample sizes here would silently average
    over them via seaborn's line aggregation, the same trap that used to
    affect estimate_noise_thresholds."""
    curve = recovery_curve(df)
    g = sns.relplot(
        data=curve, x="noise_pct", y="recovery_rate",
        hue="equation", col="tier", col_wrap=2,
        kind="line", marker="o", facet_kws={"sharex": True, "sharey": True},
    )
    g.set_axis_labels("Noise level (% of signal std)", "Exact recovery rate")
    g.fig.suptitle("Recovery rate vs. noise, by equation tier", y=1.02)
    if save_path:
        g.savefig(save_path, bbox_inches="tight", dpi=150)
    return g


def plot_threshold_vs_samplesize(thresholds_df, save_path=None):
    """Noise threshold vs. sample size, one line per equation, faceted by
    tier — the direct visualization of whether more data raises the noise
    ceiling. Equations whose threshold is undefined (NaN) at every n_samples
    drop out entirely rather than plotting as an empty/flat line."""
    valid = thresholds_df.dropna(subset=["noise_threshold"])
    valid = valid[valid.groupby("equation")["noise_threshold"].transform("count") > 0]
    g = sns.relplot(
        data=valid, x="n_samples", y="noise_threshold",
        hue="equation", col="tier", col_wrap=2,
        kind="line", marker="o", facet_kws={"sharex": True, "sharey": False},
    )
    g.set(xscale="log")
    g.set_axis_labels("Sample size (n, log scale)", "Noise threshold (% of signal std)")
    g.fig.suptitle("Noise threshold vs. sample size, by equation tier", y=1.02)
    if save_path:
        g.savefig(save_path, bbox_inches="tight", dpi=150)
    return g


def plot_fitted_dose_response(df, fits, n_samples=1000, save_path=None):
    """Empirical recovery-rate points plus fitted logistic dose-response
    curves and ec50 (with Fieller CI, where defined), faceted by tier.
    Single sample size only — fitting across mixed n_samples would blend
    distinct curves, the same trap handled elsewhere in this module."""
    sub_df = df[df["n_samples"] == n_samples]
    sub_fits = fits[fits["n_samples"] == n_samples].set_index("equation")
    curve = recovery_curve(sub_df, group_cols=("equation", "tier"))
    tiers = sorted(sub_df["tier"].unique())
    equations = sorted(sub_df["equation"].unique())
    colors = dict(zip(equations, sns.color_palette("tab10", len(equations))))
    x_max = sub_df["noise_pct"].max()

    fig, axes = plt.subplots(2, 2, figsize=(13, 10), sharex=True, sharey=True)
    for ax, tier in zip(axes.flat, tiers):
        tier_eqs = sorted(curve.loc[curve["tier"] == tier, "equation"].unique())
        for eq in tier_eqs:
            color = colors[eq]
            pts = curve[curve["equation"] == eq].sort_values("noise_pct")
            ax.scatter(pts["noise_pct"], pts["recovery_rate"], color=color, s=25, zorder=3)

            if eq not in sub_fits.index:
                continue
            f = sub_fits.loc[eq]
            if pd.notna(f["intercept"]) and pd.notna(f["slope"]):
                xs = np.linspace(0, x_max, 200)
                ys = 1 / (1 + np.exp(-(f["intercept"] + f["slope"] * xs)))
                ax.plot(xs, ys, color=color, label=eq, zorder=2)
            else:
                ax.plot([], [], color=color, label=eq)  # legend entry only

            if pd.notna(f["ec50"]) and bool(f["ec50_in_range"]):
                ax.scatter([f["ec50"]], [0.5], color=color, marker="x", s=60, zorder=4)
                if pd.notna(f["ec50_ci_low"]) and pd.notna(f["ec50_ci_high"]):
                    lo = max(f["ec50_ci_low"], 0)
                    hi = min(f["ec50_ci_high"], x_max * 1.5)
                    ax.hlines(0.5, lo, hi, color=color, alpha=0.5, linewidth=2, zorder=1)

        ax.set_title(f"tier = {tier}")
        ax.axhline(0.5, color="gray", linewidth=0.5, linestyle=":")
        ax.legend(fontsize=8, loc="upper right")

    fig.supxlabel("Noise level (% of signal std)")
    fig.supylabel("Exact recovery rate")
    fig.suptitle(
        f"Fitted dose-response curves (n_samples={n_samples}): points = empirical rate, "
        f"line = logistic fit, × = ec50, bar = Fieller 95% CI",
        y=1.0,
    )
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, bbox_inches="tight", dpi=150)
    return fig


def main():
    df = load_results()

    degenerate = degenerate_groups(df, "tier")
    if degenerate:
        print(f"Degenerate tiers (constant exact_recovery, excluded from MLE fit): {degenerate}")
        for tier in degenerate:
            r = exact_group_comparison(df, "tier", tier)
            print(
                f"  tier {r['tier']}: {r['successes']}/{r['n']} exact recoveries "
                f"(rate={r['rate']:.3f}, 95% CI [{r['ci_low']:.4f}, {r['ci_high']:.4f}]), "
                f"Fisher's exact vs. all other tiers: p={r['fisher_p_vs_rest']:.2e}"
            )
        print()

    logit_model = fit_logistic(df, exclude_tiers=degenerate)
    print(f"=== Logistic regression (excludes degenerate tiers {list(degenerate)}): {logit_model.model.formula} ===")
    print(logit_model.summary())

    thresholds = estimate_noise_thresholds(df)
    print("\n=== Per-equation noise thresholds (50% recovery crossing), by sample size ===")
    print(thresholds.sort_values(["tier", "equation", "n_samples"]).to_string(index=False))

    kw_tier = kruskal_wallis_by(thresholds, "tier")
    if kw_tier is not None:
        print(f"\n=== Kruskal-Wallis across tiers (H2): H={kw_tier.statistic:.3f}, p={kw_tier.pvalue:.4f} ===")
    else:
        print("\nNot enough tiers with valid thresholds for Kruskal-Wallis.")

    kw_n = kruskal_wallis_by(thresholds, "n_samples")
    if kw_n is not None:
        print(f"=== Kruskal-Wallis across sample sizes (does more data raise the threshold?): "
              f"H={kw_n.statistic:.3f}, p={kw_n.pvalue:.4f} ===")
    else:
        print("Not enough sample sizes with valid thresholds for Kruskal-Wallis.")

    interaction_model = fit_constant_interaction_model(df)
    print(f"\n=== Constant-fitting interaction model: {interaction_model.model.formula} ===")
    print(interaction_model.summary())

    dose_response_fits = fit_dose_response(df)
    print("\n=== Fitted dose-response curves: ec50 (noise % at 50% predicted recovery), "
          "95% Fieller CI ===")
    print(
        dose_response_fits[
            ["equation", "n_samples", "slope", "ec50", "ec50_in_range",
             "ec50_ci_low", "ec50_ci_high", "note"]
        ]
        .sort_values(["equation", "n_samples"])
        .to_string(index=False)
    )

    os.makedirs(FIGURES_DIR, exist_ok=True)
    plot_dose_response(
        df[df["n_samples"] == 1000], save_path=os.path.join(FIGURES_DIR, "dose_response.png")
    )
    plot_threshold_vs_samplesize(
        thresholds, save_path=os.path.join(FIGURES_DIR, "threshold_vs_samplesize.png")
    )
    plot_fitted_dose_response(
        df, dose_response_fits, n_samples=1000,
        save_path=os.path.join(FIGURES_DIR, "dose_response_fitted.png"),
    )
    plt.close("all")


if __name__ == "__main__":
    main()
