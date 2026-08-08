"""Equation definitions and noise injection for the symbolic regression sweep.

Each entry in EQUATIONS defines a physical law: its input variable ranges,
fixed constants, a numeric compute function, and (where a closed form
exists) a SymPy expression used by recovery.py for exact-match scoring.
"""

import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp


def _sample_uniform(rng, low, high, n):
    return rng.uniform(low, high, size=n)


# ---------------------------------------------------------------------------
# Tier 1: simple, 1-2 vars, polynomial
# ---------------------------------------------------------------------------

def _hookes_law_compute(v, c):
    return c["k"] * v["x"]


def _free_fall_compute(v, c):
    return 0.5 * c["g"] * v["t"] ** 2


_FREE_FALL_NATURAL_UNIT = np.sqrt(0.5 * 9.81)  # so d = t_nat^2 exactly


def _free_fall_natural_compute(v, c):
    """Same physics (d = 0.5 g t^2), with time rescaled so the leading
    constant is 1: t_nat = t*sqrt(0.5g), giving d = t_nat^2. Unlike
    hookes_law (single-variable linear — rescaling collapses it to the
    trivial identity y=x), this keeps a real structural task: PySR still has
    to find the squaring, just with no constant to fit alongside it."""
    return v["t_nat"] ** 2


# ---------------------------------------------------------------------------
# Tier 2: 2-3 vars, ratios/products
# ---------------------------------------------------------------------------

def _ohms_law_compute(v, c):
    return v["i"] * v["R"]


def _ideal_gas_law_compute(v, c):
    # P = n R T / V
    return v["n"] * c["R"] * v["T"] / v["V"]


def _ideal_gas_law_natural_compute(v, c):
    """Same physics (P = n R T / V), with n rescaled to absorb R:
    n_nat = R*n, giving P = n_nat * T / V — the same 3-variable
    multiplicative/divisive structure as the original, no constant left."""
    return v["n_nat"] * v["T"] / v["V"]


def _coulombs_law_compute(v, c):
    return c["k"] * v["q1"] * v["q2"] / v["r"] ** 2


def _coulombs_law_rescaled_compute(v, c):
    """Same physics as coulombs_law (F = k q1 q2 / r^2), but with charge
    expressed in microcoulombs so both the constant and the variable ranges
    sit near O(1)-O(1000) instead of spanning ~15 orders of magnitude.
    F values are numerically identical to coulombs_law (Q = q * 1e6, so
    k * 1e-12 * Q1 * Q2 = k * q1 * q2). Isolates whether coulombs_law's poor
    recovery is genuine noise-sensitivity or a numerical-conditioning
    artifact of its SI-unit magnitudes."""
    return c["k_scaled"] * v["Q1"] * v["Q2"] / v["r"] ** 2


# Charge unit under which k * Q0^2 = 1, so F = q1n * q2n / r^2 exactly — no
# multiplicative constant for PySR to search for or fit at all. Goes further
# than coulombs_law_rescaled (which still leaves a non-trivial 8.99e-3
# constant) to remove PySR's own constant-optimization power as a variable
# entirely, isolating pure noise/structure sensitivity.
_COULOMB_NATURAL_UNIT = 1.0 / np.sqrt(8.99e9)


def _coulombs_law_natural_compute(v, c):
    return v["q1n"] * v["q2n"] / v["r"] ** 2


# ---------------------------------------------------------------------------
# Tier 3: nonlinear / transcendental
# ---------------------------------------------------------------------------

def _pendulum_period_compute(v, c):
    return 2 * np.pi * np.sqrt(v["L"] / c["g"])


_PENDULUM_NATURAL_SCALE = (2 * np.pi / np.sqrt(9.81)) ** 2  # so T = sqrt(L_nat) exactly


def _pendulum_period_natural_compute(v, c):
    """Same physics (T = 2*pi*sqrt(L/g)), with L rescaled to absorb the
    (2*pi/sqrt(g))^2 factor: L_nat = L*(2*pi/sqrt(g))^2, giving T=sqrt(L_nat)
    — keeps the sqrt structure, no constant (and no pi) left to fit."""
    return np.sqrt(v["L_nat"])


def _drag_equation_compute(v, c):
    return 0.5 * c["rho"] * v["v"] ** 2 * c["Cd"] * v["A"]


def _drag_equation_natural_compute(v, c):
    """Same physics (F = 0.5 rho Cd A v^2), with A rescaled to absorb the
    constant: A_nat = 0.5*rho*Cd*A, giving F = A_nat * v^2 — keeps the
    squaring and the two-variable product, no constant left."""
    return v["A_nat"] * v["v"] ** 2


def _radioactive_decay_compute(v, c):
    return v["N0"] * np.exp(-c["lam"] * v["t"])


def _radioactive_decay_natural_compute(v, c):
    """Same physics (N = N0 exp(-lambda t)), with time rescaled to absorb
    the decay constant: tau = lambda*t (elapsed time in half-life-ish
    units), giving N = N0*exp(-tau) — keeps the exponential and the N0
    multiplication, no constant left."""
    return v["N0"] * np.exp(-v["tau"])


# ---------------------------------------------------------------------------
# Tier 4: compound / nested
# ---------------------------------------------------------------------------

def _damped_oscillator_compute(v, c):
    omega = np.sqrt(c["omega0"] ** 2 - v["b"] ** 2)
    return c["A"] * np.exp(-v["b"] * v["t"]) * np.cos(omega * v["t"] + c["phi"])


def _projectile_range_drag_compute(v, c):
    """Range of a projectile under quadratic air drag. No closed form —
    solved numerically per sample via ODE integration."""
    g = c["g"]
    n = len(v["v0"])
    ranges = np.empty(n)
    for i in range(n):
        v0, angle_deg, k = v["v0"][i], v["angle"][i], v["k"][i]
        theta = np.radians(angle_deg)
        vx0, vy0 = v0 * np.cos(theta), v0 * np.sin(theta)

        def rhs(t, state):
            x, y, vx, vy = state
            speed = np.hypot(vx, vy)
            return [vx, vy, -k * speed * vx, -g - k * speed * vy]

        def hit_ground(t, state):
            return state[1]
        hit_ground.terminal = True
        hit_ground.direction = -1

        sol = solve_ivp(
            rhs, [0, 100], [0.0, 0.0, vx0, vy0],
            events=hit_ground, max_step=0.01, rtol=1e-8, atol=1e-10,
        )
        ranges[i] = sol.y[0, -1] if sol.t_events[0].size else np.nan
    return ranges


# ---------------------------------------------------------------------------
# Equation registry
# ---------------------------------------------------------------------------

(x, t, i_sym, R, n_, T, V, q1, q2, r, L, v, A_, N0, b, v0, angle, k_sym, Q1, Q2, q1n, q2n,
 t_nat, n_nat, A_nat, tau, L_nat) = sp.symbols(
    "x t i R n T V q1 q2 r L v A N0 b v0 angle k Q1 Q2 q1n q2n "
    "t_nat n_nat A_nat tau L_nat"
)

EQUATIONS = {
    "hookes_law": {
        "tier": 1,
        "variables": {"x": (0.0, 10.0)},
        "constants": {"k": 5.0},
        "compute": _hookes_law_compute,
        "sympy_expr": 5.0 * x,
        "sympy_vars": [x],
    },
    "free_fall": {
        "tier": 1,
        "variables": {"t": (0.0, 10.0)},
        "constants": {"g": 9.81},
        "compute": _free_fall_compute,
        "sympy_expr": 0.5 * 9.81 * t ** 2,
        "sympy_vars": [t],
    },
    "free_fall_natural": {
        "tier": 1,
        "variables": {"t_nat": (0.0, 10.0 * _FREE_FALL_NATURAL_UNIT)},
        "constants": {},
        "compute": _free_fall_natural_compute,
        "sympy_expr": t_nat ** 2,
        "sympy_vars": [t_nat],
    },
    "ohms_law": {
        "tier": 2,
        "variables": {"i": (0.01, 10.0), "R": (0.1, 1000.0)},
        "constants": {},
        "compute": _ohms_law_compute,
        "sympy_expr": i_sym * R,
        "sympy_vars": [i_sym, R],
    },
    "ideal_gas_law": {
        "tier": 2,
        "variables": {"n": (0.1, 5.0), "T": (200.0, 400.0), "V": (0.5, 20.0)},
        "constants": {"R": 8.314},
        "compute": _ideal_gas_law_compute,
        "sympy_expr": n_ * 8.314 * T / V,
        "sympy_vars": [n_, T, V],
    },
    "ideal_gas_law_natural": {
        "tier": 2,
        "variables": {"n_nat": (0.1 * 8.314, 5.0 * 8.314), "T": (200.0, 400.0), "V": (0.5, 20.0)},
        "constants": {},
        "compute": _ideal_gas_law_natural_compute,
        "sympy_expr": n_nat * T / V,
        "sympy_vars": [n_nat, T, V],
    },
    "coulombs_law": {
        "tier": 2,
        "variables": {
            "q1": (1e-6, 1e-3),
            "q2": (1e-6, 1e-3),
            "r": (0.01, 5.0),
        },
        "constants": {"k": 8.99e9},
        "compute": _coulombs_law_compute,
        "sympy_expr": 8.99e9 * q1 * q2 / r ** 2,
        "sympy_vars": [q1, q2, r],
    },
    "coulombs_law_rescaled": {
        "tier": 2,
        "variables": {
            "Q1": (1.0, 1000.0),
            "Q2": (1.0, 1000.0),
            "r": (0.01, 5.0),
        },
        "constants": {"k_scaled": 8.99e9 * 1e-12},
        "compute": _coulombs_law_rescaled_compute,
        "sympy_expr": 8.99e9 * 1e-12 * Q1 * Q2 / r ** 2,
        "sympy_vars": [Q1, Q2, r],
    },
    "coulombs_law_natural": {
        "tier": 2,
        "variables": {
            "q1n": (1e-6 / _COULOMB_NATURAL_UNIT, 1e-3 / _COULOMB_NATURAL_UNIT),
            "q2n": (1e-6 / _COULOMB_NATURAL_UNIT, 1e-3 / _COULOMB_NATURAL_UNIT),
            "r": (0.01, 5.0),
        },
        "constants": {},
        "compute": _coulombs_law_natural_compute,
        "sympy_expr": q1n * q2n / r ** 2,
        "sympy_vars": [q1n, q2n, r],
    },
    "pendulum_period": {
        "tier": 3,
        "variables": {"L": (0.1, 5.0)},
        "constants": {"g": 9.81},
        "compute": _pendulum_period_compute,
        "sympy_expr": 2 * sp.pi * sp.sqrt(L / 9.81),
        "sympy_vars": [L],
    },
    "pendulum_period_natural": {
        "tier": 3,
        "variables": {"L_nat": (0.1 * _PENDULUM_NATURAL_SCALE, 5.0 * _PENDULUM_NATURAL_SCALE)},
        "constants": {},
        "compute": _pendulum_period_natural_compute,
        "sympy_expr": sp.sqrt(L_nat),
        "sympy_vars": [L_nat],
    },
    "drag_equation": {
        "tier": 3,
        "variables": {"v": (0.1, 50.0), "A": (0.01, 2.0)},
        "constants": {"rho": 1.225, "Cd": 0.47},
        "compute": _drag_equation_compute,
        "sympy_expr": 0.5 * 1.225 * v ** 2 * 0.47 * A_,
        "sympy_vars": [v, A_],
    },
    "drag_equation_natural": {
        "tier": 3,
        "variables": {"v": (0.1, 50.0), "A_nat": (0.01 * 0.5 * 1.225 * 0.47, 2.0 * 0.5 * 1.225 * 0.47)},
        "constants": {},
        "compute": _drag_equation_natural_compute,
        "sympy_expr": A_nat * v ** 2,
        "sympy_vars": [v, A_nat],
    },
    "radioactive_decay": {
        "tier": 3,
        "variables": {"N0": (1.0, 1000.0), "t": (0.0, 20.0)},
        "constants": {"lam": 0.15},
        "compute": _radioactive_decay_compute,
        "sympy_expr": N0 * sp.exp(-0.15 * t),
        "sympy_vars": [N0, t],
    },
    "radioactive_decay_natural": {
        "tier": 3,
        "variables": {"N0": (1.0, 1000.0), "tau": (0.0, 0.15 * 20.0)},
        "constants": {},
        "compute": _radioactive_decay_natural_compute,
        "sympy_expr": N0 * sp.exp(-tau),
        "sympy_vars": [N0, tau],
    },
    "damped_oscillator": {
        "tier": 4,
        "variables": {"t": (0.0, 10.0), "b": (0.01, 0.9)},
        "constants": {"A": 2.0, "omega0": 1.0, "phi": 0.3},
        "compute": _damped_oscillator_compute,
        "sympy_expr": 2.0 * sp.exp(-b * t) * sp.cos(sp.sqrt(1.0 - b ** 2) * t + 0.3),
        "sympy_vars": [t, b],
    },
    "projectile_range_drag": {
        "tier": 4,
        "variables": {
            "v0": (5.0, 50.0),
            "angle": (10.0, 80.0),
            "k": (0.0001, 0.01),
        },
        "constants": {"g": 9.81},
        "compute": _projectile_range_drag_compute,
        "sympy_expr": None,  # no closed form — tests graceful failure
        "sympy_vars": [v0, angle, k_sym],
    },
}


def generate_clean_data(equation_name, n_samples, rng):
    """Sample inputs uniformly over each variable's range and compute the
    noise-free output. Returns (inputs: dict[str, np.ndarray], y_clean: np.ndarray)."""
    spec = EQUATIONS[equation_name]
    inputs = {
        var: _sample_uniform(rng, low, high, n_samples)
        for var, (low, high) in spec["variables"].items()
    }
    y_clean = spec["compute"](inputs, spec["constants"])
    return inputs, y_clean


def add_noise(y_clean, noise_pct, rng):
    """Add Gaussian noise with std = noise_pct/100 * std(y_clean)."""
    if noise_pct == 0:
        return y_clean.copy()
    noise_std = (noise_pct / 100.0) * np.std(y_clean)
    return y_clean + rng.normal(0.0, noise_std, size=y_clean.shape)


def generate_dataset(equation_name, n_samples, noise_pct, rng):
    """Full pipeline: sample inputs, compute clean output, inject noise.
    Returns (inputs, y_clean, y_noisy)."""
    inputs, y_clean = generate_clean_data(equation_name, n_samples, rng)
    y_noisy = add_noise(y_clean, noise_pct, rng)
    return inputs, y_clean, y_noisy
