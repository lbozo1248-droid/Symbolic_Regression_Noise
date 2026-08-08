"""Scoring: exact recovery via SymPy equivalence, approximate recovery via
held-out R^2, and expression complexity for the overfitting check."""

import numpy as np
import sympy as sp

# Numeric equivalence is used as the primary check (robust for trig/exp
# forms where sp.simplify(a - b) fails to reduce to 0 even when a == b).
# Symbolic simplification is attempted first as a fast, exact short-circuit.
N_EQUIV_SAMPLES = 200
REL_TOL = 1e-3


def _numeric_equivalence(true_expr, cand_expr, symbols_, var_ranges, rng):
    true_fn = sp.lambdify(symbols_, true_expr, "numpy")
    cand_fn = sp.lambdify(symbols_, cand_expr, "numpy")

    samples = [
        rng.uniform(var_ranges[str(s)][0], var_ranges[str(s)][1], N_EQUIV_SAMPLES)
        for s in symbols_
    ]
    try:
        y_true = np.asarray(true_fn(*samples), dtype=float)
        y_cand = np.asarray(cand_fn(*samples), dtype=float)
    except Exception:
        return False

    if not (np.all(np.isfinite(y_true)) and np.all(np.isfinite(y_cand))):
        finite = np.isfinite(y_true) & np.isfinite(y_cand)
        if finite.sum() < N_EQUIV_SAMPLES * 0.5:
            return False
        y_true, y_cand = y_true[finite], y_cand[finite]

    scale = np.maximum(np.abs(y_true), 1e-12)
    rel_err = np.abs(y_true - y_cand) / scale
    return bool(np.max(rel_err) < REL_TOL)


def exact_recovery(true_expr, candidate_expr, symbols_, var_ranges, rng):
    """Check whether candidate_expr is algebraically equivalent to
    true_expr over the variables' physical ranges.

    true_expr, candidate_expr: sympy expressions in the same symbols.
    symbols_: ordered list of sympy Symbols shared by both expressions.
    var_ranges: dict[var_name -> (low, high)] used to sample equivalence checks.
    Returns True/False. Returns False (not raises) if true_expr is None
    (no closed form to recover, e.g. tier-4 projectile-with-drag).
    """
    if true_expr is None:
        return False

    diff = sp.simplify(true_expr - candidate_expr)
    if diff == 0:
        return True

    return _numeric_equivalence(true_expr, candidate_expr, symbols_, var_ranges, rng)


def approximate_recovery(y_pred, y_true, threshold=0.99):
    """R^2 on held-out clean data; returns (r2, passed_threshold)."""
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("-inf")
    return r2, r2 > threshold


def expression_complexity(expr):
    """Node count as a simple complexity proxy for the overfitting check."""
    return sp.count_ops(expr, visual=False)
