"""Structural/mathematical feature extraction from each equation's true SymPy
expression: operation-type counts, nesting depth, transcendental function
usage, and numeric-constant characteristics. Used by structural_analysis.py
to test whether these features predict noise robustness.

Feature counts are AST-node counts on the true (clean, un-recovered)
expression, walked directly rather than relying on sp.count_ops's visual
breakdown — that has quirks for this purpose (e.g. it reports a DIV for the
internal Rational(1, 2) exponent inside sqrt(), which isn't an actual "/"
node in the expression). total_ops still uses sp.count_ops for consistency
with the complexity metric already used elsewhere in this project
(recovery.py's expression_complexity).

Two features are deliberately tied to *this study's specific PySR operator
set* (binary: + - * /, unary: exp cos sin sqrt — no general power operator):
- n_pow_nonnative: Pow nodes whose exponent isn't -1 (native via "/") or 1/2
  (native via unary "sqrt") — e.g. x**2 has no matching operator, so PySR
  must reconstruct it via repeated multiplication (x*x). Division and sqrt
  are natively representable and excluded from this count.
- n_float_const: count of Float/pi-type numeric atoms — i.e. constants PySR
  must search for and fit, as opposed to structural integer/rational
  exponents it represents natively as operators.
"""

import sympy as sp


def _tree_depth(expr):
    if not expr.args:
        return 0
    return 1 + max(_tree_depth(a) for a in expr.args)


def extract_features(expr):
    """Walk expr's AST and return a dict of structural feature counts."""
    counts = dict(
        n_add=0, n_mul=0, n_div=0, n_pow_nonnative=0, n_sqrt=0,
        n_exp=0, n_cos=0, n_sin=0, n_float_const=0,
    )
    max_const_magnitude = 0.0

    for node in sp.preorder_traversal(expr):
        if isinstance(node, sp.Add):
            counts["n_add"] += 1
        elif isinstance(node, sp.Mul):
            counts["n_mul"] += 1
        elif isinstance(node, sp.Pow):
            _, exponent = node.args
            if exponent == -1:
                counts["n_div"] += 1
            elif exponent == sp.Rational(1, 2):
                counts["n_sqrt"] += 1
            else:
                counts["n_pow_nonnative"] += 1
        elif isinstance(node, sp.exp):
            counts["n_exp"] += 1
        elif isinstance(node, sp.cos):
            counts["n_cos"] += 1
        elif isinstance(node, sp.sin):
            counts["n_sin"] += 1
        elif isinstance(node, sp.Float):
            counts["n_float_const"] += 1
            max_const_magnitude = max(max_const_magnitude, abs(float(node)))
        elif node == sp.pi:
            # No pi constant in this study's operator set, so PySR must fit
            # its numeric value like any other constant.
            counts["n_float_const"] += 1
            max_const_magnitude = max(max_const_magnitude, float(sp.pi))

    counts["n_transcendental"] = counts["n_exp"] + counts["n_cos"] + counts["n_sin"] + counts["n_sqrt"]
    counts["total_ops"] = sp.count_ops(expr)
    counts["max_nesting_depth"] = _tree_depth(expr)
    counts["has_constant"] = counts["n_float_const"] > 0
    counts["max_const_magnitude"] = max_const_magnitude if max_const_magnitude > 0 else None
    return counts


def build_feature_table(equations):
    """equations: the EQUATIONS dict from data_gen.py. Returns a DataFrame,
    one row per equation with a closed form (sympy_expr is not None)."""
    import pandas as pd

    rows = []
    for name, spec in equations.items():
        if spec["sympy_expr"] is None:
            continue
        row = {"equation": name, "tier": spec["tier"], "n_variables": len(spec["sympy_vars"])}
        row.update(extract_features(spec["sympy_expr"]))
        rows.append(row)
    return pd.DataFrame(rows)
