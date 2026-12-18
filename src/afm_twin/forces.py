"""Tip-sample contact mechanics and viscoelastic dissipation models (Numba-JIT).

Models implemented (strict SI units):
- Conservative contact mechanics:
  0. Hertz (non-adhesive): F = (4/3) * E* * sqrt(R) * delta^(3/2), delta = max(0, -d)
     (or delta = max(0, a0 - d) when include_vdw=True; with pure Hertz default a0=0 offset).
  1. DMT (Derjaguin-Muller-Toporov):
     - Non-contact (d > a0): F = -H*R / (6*d^2) = -2*pi*R*w * (a0/d)^2
     - Contact (d <= a0, delta = a0 - d >= 0): F = (4/3)*E**sqrt(R)*delta^(3/2) - 2*pi*R*w
     Strictly C0-continuous across d = a0 via Israelachvili relation H = 12*pi*a0^2*w.
  2. JKR (Johnson-Kendall-Roberts, 1971):
     Exact parametric JKR solution with displacement-controlled adhesion hysteresis!
     - Contact radius a satisfies:
       delta(a) = a^2 / R - sqrt(2*pi*w*a / E*)
       F(a)     = (4*E* / (3*R)) * a^3 - sqrt(8*pi*w*E* * a^3)
     - Snap-in on approach at d <= a0 (delta >= 0), neck persists on retract down to
       delta_min = -3/4 * (pi^2 * w^2 * R / E*^2)^(1/3) where a_dc = (pi*R^2*w / (8*E*))^(1/3)
       and F(a_dc) = -(5/6)*pi*R*w; force-controlled pull-off minimum is F_min = -(3/2)*pi*R*w.
- Viscoelastic dissipation:
  0. None (purely conservative)
  1. Kelvin-Voigt (García & Gómez, PRL 2006): F_visc = -eta * sqrt(R * delta) * v_z
     Guarantees E_diss = -oint F_visc dz = oint eta * sqrt(R * delta) * v_z^2 dt >= 0.
  2. Standard Linear Solid (SLS / Zener):
     Equilibrium modulus E_inf = E*, Maxwell arm spring E_1 = sls_ratio * E*,
     dashpot eta -> relaxation time tau = eta / E_1, internal indentation state delta_v:
     F_sls = F_elastic + (4/3) * E_1 * sqrt(R * delta) * (delta - delta_v),
     d(delta_v)/dt = (delta - delta_v) / tau  (in contact),  -delta_v / tau (out of contact).
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit

MODEL_HERTZ = 0
MODEL_DMT = 1
MODEL_JKR = 2

VISC_NONE = 0
VISC_KELVIN_VOIGT = 1
VISC_SLS = 2


def model_name_to_code(name: str) -> int:
    key = name.lower().strip()
    if key == "hertz":
        return MODEL_HERTZ
    if key == "dmt":
        return MODEL_DMT
    if key == "jkr":
        return MODEL_JKR
    raise ValueError(f"Unknown contact model: {name!r} (expected 'hertz', 'dmt', or 'jkr')")


def visc_name_to_code(name: str) -> int:
    key = name.lower().strip()
    if key == "none":
        return VISC_NONE
    if key == "kelvin_voigt":
        return VISC_KELVIN_VOIGT
    if key == "sls":
        return VISC_SLS
    raise ValueError(f"Unknown viscoelastic model: {name!r} (expected 'none', 'kelvin_voigt', 'sls')")


@njit(cache=True, fastmath=False)
def jkr_limits(R: float, E_star: float, w: float) -> tuple[float, float, float]:
    """Return (a_dc, delta_min, f_pulloff_fc) for JKR contact.

    - a_dc: displacement-controlled critical contact radius [m]
    - delta_min: minimum (most negative) indentation before neck snap-off [m]
    - f_pulloff_fc: force-controlled pull-off force = -1.5*pi*R*w [N]
    """
    if w <= 0.0 or E_star <= 0.0 or R <= 0.0:
        return 0.0, 0.0, 0.0
    a_dc = ((math.pi * R * R * w) / (8.0 * E_star)) ** (1.0 / 3.0)
    delta_min = -3.0 * (a_dc * a_dc) / R
    f_pulloff_fc = -1.5 * math.pi * R * w
    return a_dc, delta_min, f_pulloff_fc


@njit(cache=True, fastmath=False)
def jkr_contact_radius(delta: float, R: float, E_star: float, w: float) -> float:
    """Solve delta = a^2/R - sqrt(2*pi*w*a/E*) for the stable JKR branch a >= a_dc.

    Returns 0.0 if delta < delta_min (detached).
    Uses Newton-Raphson in u = sqrt(a) where g(u) = u^4/R - c0*u - delta is strictly
    increasing and convex for all u >= u_dc.
    """
    if w <= 0.0:
        if delta <= 0.0:
            return 0.0
        return math.sqrt(R * delta)

    a_dc, delta_min, _ = jkr_limits(R, E_star, w)
    if delta < delta_min:
        return 0.0
    if delta <= delta_min * (1.0 - 1e-12):
        return a_dc

    c0 = math.sqrt(2.0 * math.pi * w / E_star)
    u_dc = math.sqrt(a_dc)
    # Initial guess strictly above u_dc where g'(u) > 0 and g''(u) > 0
    u_hertz = (R * max(delta, 0.0)) ** 0.25
    u_zero = (R * c0) ** (1.0 / 3.0)
    u = max(u_dc * 1.05, max(u_hertz, u_zero))

    for _ in range(16):
        u2 = u * u
        u3 = u2 * u
        f_val = (u3 * u) / R - c0 * u - delta
        df_val = 4.0 * u3 / R - c0
        if df_val <= 0.0:
            u = u_dc * 1.01
            continue
        step = f_val / df_val
        u_new = u - step
        if u_new < u_dc:
            u_new = 0.5 * (u + u_dc)
        if abs(u_new - u) <= 1e-14 * max(u_new, 1e-18):
            u = u_new
            break
        u = u_new

    return u * u


@njit(cache=True, fastmath=False)
def jkr_force_from_radius(a: float, R: float, E_star: float, w: float) -> float:
    """Exact JKR normal force F(a) = (4*E*/(3*R))*a^3 - sqrt(8*pi*w*E* * a^3)."""
    if a <= 0.0:
        return 0.0
    a3 = a * a * a
    return (4.0 * E_star / (3.0 * R)) * a3 - math.sqrt(8.0 * math.pi * w * E_star * a3)


@njit(cache=True, fastmath=False)
def tip_sample_force_step(
    d: float,
    vz: float,
    R: float,
    E_star: float,
    w: float,
    eta: float,
    a0: float,
    model_code: int,
    visc_code: int,
    sls_ratio: float,
    include_vdw: bool,
    in_contact: bool,
    delta_v: float,
) -> tuple[float, float, bool, float]:
    """Evaluate total tip-sample normal force F_ts(d, vz) [N].

    Sign convention:
        d = z_tip - h_eff: tip-sample separation [m]
        vz = dz_tip / dt: tip vertical velocity [m/s] (vz < 0 moves toward sample)
        F_ts > 0: repulsive upward force on tip; F_ts < 0: attractive downward force.

    Returns:
        (F_total, contact_radius_a, new_in_contact, delta_for_sls)
    """
    f_cons = 0.0
    a_contact = 0.0
    delta_eff = 0.0
    new_in_contact = in_contact

    if model_code == MODEL_HERTZ:
        # Pure Hertz: contact starts at d <= 0 (or d <= a0 if vdW enabled)
        d_onset = a0 if (include_vdw and w > 0.0) else 0.0
        if d < d_onset:
            delta_eff = d_onset - d
            a_contact = math.sqrt(R * delta_eff)
            f_cons = (4.0 / 3.0) * E_star * math.sqrt(R) * (delta_eff**1.5)
            new_in_contact = True
        else:
            new_in_contact = False
            if include_vdw and w > 0.0:
                ratio = a0 / max(d, a0)
                f_cons = -2.0 * math.pi * R * w * ratio * ratio

    elif model_code == MODEL_DMT:
        f_adh = 2.0 * math.pi * R * w
        if d <= a0:
            delta_eff = a0 - d
            a_contact = math.sqrt(R * delta_eff)
            f_cons = (4.0 / 3.0) * E_star * math.sqrt(R) * (delta_eff**1.5) - f_adh
            new_in_contact = True
        else:
            new_in_contact = False
            if include_vdw and w > 0.0:
                # H = 12*pi*a0^2*w => -H*R/(6*d^2) = -2*pi*R*w*(a0/d)^2 (C0 at d=a0)
                ratio = a0 / d
                f_cons = -f_adh * ratio * ratio

    else:  # MODEL_JKR
        delta_raw = a0 - d
        _, delta_min, _ = jkr_limits(R, E_star, w)
        if not in_contact:
            if delta_raw >= 0.0:
                new_in_contact = True
        else:
            if delta_raw < delta_min:
                new_in_contact = False

        if new_in_contact:
            a_contact = jkr_contact_radius(delta_raw, R, E_star, w)
            f_cons = jkr_force_from_radius(a_contact, R, E_star, w)
            delta_eff = max(delta_raw, 0.0)
        else:
            if include_vdw and w > 0.0 and d > a0:
                ratio = a0 / d
                f_cons = -2.0 * math.pi * R * w * ratio * ratio

    # Viscoelastic dissipation contribution
    f_visc = 0.0
    if new_in_contact and delta_eff > 0.0 and eta > 0.0:
        if visc_code == VISC_KELVIN_VOIGT:
            # F_visc = -eta * sqrt(R * delta) * vz  (vz < 0 -> repulsive; vz > 0 -> dissipative)
            f_visc = -eta * math.sqrt(R * delta_eff) * vz
        elif visc_code == VISC_SLS:
            # Maxwell arm spring E_1 = sls_ratio * E_star in series with dashpot eta
            e1 = sls_ratio * E_star
            f_visc = (4.0 / 3.0) * e1 * math.sqrt(R * delta_eff) * (delta_eff - delta_v)

    return f_cons + f_visc, a_contact, new_in_contact, delta_eff


@njit(cache=True, fastmath=False)
def advance_sls_state(
    delta_v: float,
    delta_eff: float,
    in_contact: bool,
    dt: float,
    E_star: float,
    eta: float,
    sls_ratio: float,
) -> float:
    """Exact exponential Euler update for SLS internal indentation variable delta_v."""
    e1 = sls_ratio * E_star
    if eta <= 0.0 or e1 <= 0.0:
        return delta_eff if in_contact else 0.0
    tau = eta / e1
    if tau <= 1e-15:
        return delta_eff if in_contact else 0.0
    target = delta_eff if in_contact else 0.0
    alpha = math.exp(-dt / tau)
    return target + (delta_v - target) * alpha


def eval_force_curve_conservative(
    distances: np.ndarray,
    R: float,
    E_star: float,
    w: float,
    a0: float = 0.2e-9,
    model: str = "dmt",
    include_vdw: bool = True,
    retract: bool = False,
) -> np.ndarray:
    """Vectorized helper evaluating static tip-sample force F(d) [N] for analysis/tests."""
    mcode = model_name_to_code(model)
    d_arr = np.asarray(distances, dtype=np.float64)
    out = np.empty_like(d_arr)
    in_contact = bool(retract)
    for i in range(d_arr.size):
        f, _, in_contact, _ = tip_sample_force_step(
            float(d_arr[i]),
            0.0,
            float(R),
            float(E_star),
            float(w),
            0.0,
            float(a0),
            mcode,
            VISC_NONE,
            0.0,
            bool(include_vdw),
            in_contact,
            0.0,
        )
        out[i] = f
    return out
