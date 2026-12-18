"""Innovation-Gated Cross-Line Predictive Z-Pre-Shaping, Asymmetric Control Barrier
Function (CBF) Velocity Control, and Coupled Sample/Instrument Pre-Flight Risk Rollout.

Implements:
1. **Asymmetric Control Barrier Function (CBF) Velocity Controller**:
   - Separate signed directional causal slopes ``(s+, s-)`` over dynamic braking
     lookahead ``L_brake(v) = clip(ceil(1.5 * v * tau_brake / dx), 2, 24)`` px on
     strictly causal already-measured prior-line memory.
   - Simultaneous closed-form zero-parachuting downward barrier ``v_CBF_down`` and
     zero-tip-crash upward force barrier ``v_CBF_up``.
2. **Innovation-Gated Causal Cross-Line Predictive Z-Pre-Shaping**:
   - Zero-phase causal prior-line reference ``0.5 * (trace[y-1] + retrace[y-1])``
     driving bumpless incremental Z-feedforward + actuator lead pre-shaping
     ``u_ff(x) = beta_ff * rho_line * (h_prev(x + d) - h_prev(x))``.
   - Live prediction innovation gate ``rho_line = rho_row * exp(-(nu / sigma_gate)^2)``
     that instantaneously collapses to 0 on novel/unexpected defects and snaps back
     to pure conservative CBF braking.
3. **Coupled Sample/Instrument Pre-Flight Risk Rollout (`predict_scan_risk`)**:
   - Draws ``n_mc`` spatially correlated topography realizations from a Sample Twin's
     posterior ``(sample_mean, sample_std)``, rolls them through the Instrument Twin,
     and outputs ``P(parachuting > 0)``, ``P(F_peak > F_max)``, tracking RMSE mean +/- std,
     and the closed-form CBF safe speed ceiling.

All physical quantities are strictly in SI units. Zero ground-truth lookahead.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field, replace
from typing import Any, Literal

import numpy as np
from numba import njit

from .contact import solve_contact_equilibrium
from .forces import (
    MODEL_HERTZ,
    VISC_KELVIN_VOIGT,
    VISC_SLS,
    advance_sls_state,
    model_name_to_code,
    visc_name_to_code,
)
from .instrument import (
    adaptive_speed_update,
    bilinear_sample,
    causal_memory_slope,
    convolve_tip_2d,
    thermal_deflection_noise_std,
)
from .params import (
    CantileverParams,
    ContactModelParams,
    FeedbackParams,
    Sample2D,
    ScanParams,
    ScanResult,
    TipParams,
)
from .twin import AFMDigitalTwin

CTRL_CONST_SLOW = 0
CTRL_CONST_FAST = 1
CTRL_REACTIVE_ADAPTIVE = 2
CTRL_ASYMMETRIC_CBF = 3
CTRL_CBF_PRESHAPING = 4


def controller_mode_to_code(mode: str) -> int:
    key = mode.lower().strip()
    mapping = {
        "const_slow": CTRL_CONST_SLOW,
        "const_fast": CTRL_CONST_FAST,
        "reactive_adaptive": CTRL_REACTIVE_ADAPTIVE,
        "asymmetric_cbf": CTRL_ASYMMETRIC_CBF,
        "cbf_preshaping": CTRL_CBF_PRESHAPING,
    }
    if key not in mapping:
        raise ValueError(
            f"Unknown controller_mode {mode!r}; expected one of {tuple(mapping.keys())}"
        )
    return mapping[key]


@dataclass
class CBFControlParams:
    """Configuration for Asymmetric CBF Velocity Control + Innovation-Gated Z-Pre-Shaping."""

    controller_mode: Literal[
        "const_slow",
        "const_fast",
        "reactive_adaptive",
        "asymmetric_cbf",
        "cbf_preshaping",
    ] = "cbf_preshaping"
    v_min: float = 2.0e-6  # [m/s] nominal slow reference speed (speedup denominator)
    v_max: float = 30.0e-6  # [m/s] maximum cruise velocity ceiling
    v_floor_ratio: float = 1.0  # [-] CBF lower velocity floor v_floor = v_floor_ratio * v_min
    f_max: float = 15.0e-9  # [N] hard tip-crash / sample-wear force barrier
    alpha_down: float = 0.55  # [-] downward zero-parachuting CBF safety margin in (0, 1)
    alpha_up: float = 0.50  # [-] upward zero-tip-crash CBF safety margin in (0, 1)
    gamma_cbf: float = 1.0  # [-] barrier decay weight on live tracking error
    tau_brake: float = 2.0e-4  # [s] XY scanner fast braking time constant
    tau_accel: float = 1.5e-3  # [s] XY scanner smooth acceleration time constant
    beta_ff: float = 0.90  # [-] innovation-gated cross-line Z-feedforward gain in [0, 1]
    beta_lead: float = 0.85  # [-] actuator lead-inversion gain in [0, 1]
    sigma_gate: float = 3.0e-9  # [m] innovation gating scale (snaps ff->0 when |nu| >> sigma_gate)
    min_residual_slope_factor: float = 0.25  # [-] conservative floor on feedforward slope discount
    scout_first_line: bool = True  # scan row 0 trace at v_min to initialize causal line memory
    midpoint_sampling: bool = True  # midpoint substep sampling (zero ZOH right-endpoint advance)
    # Reactive baseline params (for exact parity comparison with instrument.adaptive_speed_update)
    reactive_error_ref: float | None = None
    reactive_slope_ref: float = 0.08
    reactive_slew_tau: float = 5e-4
    reactive_lookahead_px: int = 3


@dataclass
class ScanRiskReport:
    """Pre-flight risk assessment for a coupled Sample-Twin + Instrument-Twin rollout."""

    p_parachuting: float
    p_force_violation: float
    tracking_rmse_mean: float
    tracking_rmse_std: float
    tracking_rmse_p95: float
    parachuting_fraction_mean: float
    parachuting_fraction_p95: float
    peak_force_mean: float
    peak_force_p95: float
    peak_force_max: float
    cbf_safe_speed_ceiling_m_s: float
    cbf_down_ceiling_m_s: float
    cbf_up_ceiling_m_s: float
    slope_down_p95: float
    slope_up_p95: float
    physical_scan_time_mean_s: float
    n_mc: int
    f_max: float
    controller_mode: str
    recommended_action: str
    wall_time_s: float
    per_rollout: list[dict[str, float]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "p_parachuting": self.p_parachuting,
            "p_force_violation": self.p_force_violation,
            "tracking_rmse_mean": self.tracking_rmse_mean,
            "tracking_rmse_std": self.tracking_rmse_std,
            "tracking_rmse_p95": self.tracking_rmse_p95,
            "parachuting_fraction_mean": self.parachuting_fraction_mean,
            "parachuting_fraction_p95": self.parachuting_fraction_p95,
            "peak_force_mean": self.peak_force_mean,
            "peak_force_p95": self.peak_force_p95,
            "peak_force_max": self.peak_force_max,
            "cbf_safe_speed_ceiling_m_s": self.cbf_safe_speed_ceiling_m_s,
            "cbf_down_ceiling_m_s": self.cbf_down_ceiling_m_s,
            "cbf_up_ceiling_m_s": self.cbf_up_ceiling_m_s,
            "slope_down_p95": self.slope_down_p95,
            "slope_up_p95": self.slope_up_p95,
            "physical_scan_time_mean_s": self.physical_scan_time_mean_s,
            "n_mc": self.n_mc,
            "f_max": self.f_max,
            "controller_mode": self.controller_mode,
            "recommended_action": self.recommended_action,
            "wall_time_s": self.wall_time_s,
        }

    def __getitem__(self, key: str) -> Any:
        """Dict-style access supporting both canonical SI keys and legacy summary aliases."""
        aliases: dict[str, Any] = {
            "prob_parachuting": round(self.p_parachuting, 4),
            "prob_tip_damage": round(self.p_force_violation, 4),
            "expected_rmse_nm": round(self.tracking_rmse_mean * 1e9, 4),
            "std_rmse_nm": round(self.tracking_rmse_std * 1e9, 4),
            "mean_parachuting_pct": round(self.parachuting_fraction_mean * 100.0, 3),
            "p95_peak_force_nN": round(self.peak_force_p95 * 1e9, 4),
            "max_peak_force_nN": round(self.peak_force_max * 1e9, 4),
            "f_max_limit_nN": round(self.f_max * 1e9, 4),
            "mode": self.controller_mode,
        }
        if key in aliases:
            return aliases[key]
        d = self.to_dict()
        if key in d:
            return d[key]
        raise KeyError(key)

    def get(self, key: str, default: Any = None) -> Any:
        try:
            return self[key]
        except KeyError:
            return default


# ---------------------------------------------------------------------------
# Numba-JIT Causal Slope, CBF Velocity, and Feedforward-Augmented PID Kernels
# ---------------------------------------------------------------------------


@njit(cache=True, fastmath=False)
def _interp_1d_clamped(arr: np.ndarray, idx: float) -> float:
    n = arr.size
    if idx <= 0.0:
        return arr[0]
    if idx >= n - 1:
        return arr[n - 1]
    i0 = int(idx)
    i1 = i0 + 1 if i0 + 1 < n else i0
    f = idx - i0
    return arr[i0] * (1.0 - f) + arr[i1] * f


@njit(cache=True, fastmath=False)
def compute_dynamic_lookahead_px(v_curr: float, tau_brake: float, dx: float) -> int:
    """Dynamic braking lookahead L_brake(v) = clip(ceil(1.5 * v * tau_brake / dx), 2, 24) [px]."""
    if dx <= 0.0 or tau_brake <= 0.0:
        return 2
    raw = int(math.ceil(1.5 * v_curr * tau_brake / dx - 1e-12))
    if raw < 2:
        return 2
    if raw > 24:
        return 24
    return raw


@njit(cache=True, fastmath=False)
def causal_signed_memory_slopes(
    prev_line: np.ndarray,
    has_prev: bool,
    x_px: int,
    direction: int,
    lookahead_px: int,
    dx: float,
) -> tuple[float, float]:
    """Compute separate signed causal slopes ``(s_pos, s_neg)`` along scan direction
    over already-measured ``prev_line`` within ``offset in [-1, lookahead_px]``.

    - ``s_pos >= 0``: maximum rising slope ``dh/dx_scan > 0`` (tip-crash risk)
    - ``s_neg >= 0``: maximum falling slope ``-dh/dx_scan > 0`` (parachuting risk)
    Strictly causal: accesses ONLY ``prev_line`` (already-measured row y-1 or trace row y).
    """
    if (not has_prev) or lookahead_px <= 0 or dx <= 0.0:
        return 0.0, 0.0
    nx = prev_line.size
    max_pos = 0.0
    max_neg = 0.0

    for offset in range(-1, lookahead_px + 1):
        i = x_px + direction * offset
        i_next = i + direction
        if i < 0:
            i = 0
        elif i >= nx:
            i = nx - 1
        if i_next < 0:
            i_next = 0
        elif i_next >= nx:
            i_next = nx - 1
        if i_next != i:
            s_dir = (prev_line[i_next] - prev_line[i]) / dx
            if s_dir > max_pos:
                max_pos = s_dir
            elif -s_dir > max_neg:
                max_neg = -s_dir
    return max_pos, max_neg


@njit(cache=True, fastmath=False)
def cbf_velocity_ceiling(
    err: float,
    s_pos: float,
    s_neg: float,
    ki_eff: float,
    e_sat_down: float,
    e_max_up: float,
    alpha_down: float,
    alpha_up: float,
    gamma_cbf: float,
    v_min: float,
    v_max: float,
) -> tuple[float, float, float]:
    """Closed-form asymmetric Control Barrier Function velocity ceilings:

    - Zero-parachuting barrier:
        v_CBF_down = K_i * max(alpha_down * e_sat_down + gamma_cbf * min(e, 0), 0) / max(s-, eps)
    - Zero-tip-crash force barrier:
        v_CBF_up   = K_i * max(alpha_up * e_max_up - gamma_cbf * max(e, 0), 0) / max(s+, eps)

    Returns ``(v_target, v_cbf_down, v_cbf_up)``.
    """
    eps = 1e-12
    e_neg = err if err < 0.0 else 0.0
    e_pos = err if err > 0.0 else 0.0

    margin_down = alpha_down * e_sat_down + gamma_cbf * e_neg
    if margin_down < 0.0:
        margin_down = 0.0
    v_down = (ki_eff * margin_down / s_neg) if s_neg > eps else v_max

    margin_up = alpha_up * e_max_up - gamma_cbf * e_pos
    if margin_up < 0.0:
        margin_up = 0.0
    v_up = (ki_eff * margin_up / s_pos) if s_pos > eps else v_max

    v_tgt = v_max
    if v_down < v_tgt:
        v_tgt = v_down
    if v_up < v_tgt:
        v_tgt = v_up

    # Live error safety backstop even if local slope estimate is transient/small
    if e_sat_down > 1e-15 and e_neg < -0.65 * alpha_down * e_sat_down:
        frac_d = max(0.0, 1.0 + e_neg / max(alpha_down * e_sat_down, 1e-15))
        v_err_d = v_min + (v_max - v_min) * (frac_d * frac_d)
        if v_err_d < v_tgt:
            v_tgt = v_err_d
    if e_max_up > 1e-15 and e_pos > 0.65 * alpha_up * e_max_up:
        frac_u = max(0.0, 1.0 - e_pos / max(alpha_up * e_max_up, 1e-15))
        v_err_u = v_min + (v_max - v_min) * (frac_u * frac_u)
        if v_err_u < v_tgt:
            v_tgt = v_err_u

    if v_tgt < v_min:
        v_tgt = v_min
    elif v_tgt > v_max:
        v_tgt = v_max
    return v_tgt, v_down, v_up


@njit(cache=True, fastmath=False)
def _pid_piezo_step_with_ff(
    error: float,
    local_gain: float,
    z_engage: float,
    u_ff_lead: float,
    dt: float,
    kp: float,
    ki: float,
    kd: float,
    omega_c: float,
    piezo_order: int,
    piezo_zeta: float,
    creep_alpha: float,
    creep_tau: float,
    z_min: float,
    z_max: float,
    z_p0: float,
    integ: float,
    prev_error: float,
    d_filt: float,
    z_p: float,
    v_p: float,
    z_creep: float,
) -> tuple[float, float, float, float, float, float]:
    """RK4 coupled PID + 1st/2nd-order piezo + creep step with causal feedforward ``u_ff_lead``.

    When ``u_ff_lead == 0.0``, reproduces ``instrument.pid_piezo_step`` identically.
    """
    if dt <= 0.0:
        return integ, error, d_filt, z_p, v_p, z_creep

    if kd > 0.0:
        raw_d = (error - prev_error) / dt
        alpha_d = math.exp(-4.0 * omega_c * dt)
        d_filt_new = alpha_d * d_filt + (1.0 - alpha_d) * raw_d
    else:
        d_filt_new = 0.0

    rate_fb = max(ki, 1.0) * (1.0 + kp)
    n_sub = int(math.ceil(dt * max(omega_c / 0.15, rate_fb / 0.12)))
    if n_sub < 1:
        n_sub = 1
    elif n_sub > 256:
        n_sub = 256
    h = dt / n_sub

    zp = z_p
    vp = v_p
    ig = integ
    zc = z_creep
    zp_start = z_p
    w2 = omega_c * omega_c
    two_zw = 2.0 * piezo_zeta * omega_c
    inv_ctau = (1.0 / creep_tau) if (creep_alpha != 0.0 and creep_tau > 1e-12) else 0.0

    for _ in range(n_sub):
        # Stage 1
        if local_gain > 0.0:
            e1 = error - local_gain * (zp - zp_start)
        elif zp < z_engage:
            e1 = error - (zp - z_engage)
        else:
            e1 = error
        u1 = kp * e1 + ig + kd * d_filt_new + u_ff_lead
        if u1 < z_min:
            u1 = z_min
        elif u1 > z_max:
            u1 = z_max
        k1_ig = ki * e1
        if (ig >= z_max and k1_ig > 0.0) or (ig <= z_min and k1_ig < 0.0):
            k1_ig = 0.0
        if piezo_order == 1:
            k1_z = omega_c * (u1 - zp)
            k1_v = 0.0
        else:
            k1_z = vp
            k1_v = w2 * (u1 - zp) - two_zw * vp
        k1_c = (creep_alpha * (zp - z_p0) - zc) * inv_ctau if inv_ctau > 0.0 else 0.0

        # Stage 2
        zp2 = zp + 0.5 * h * k1_z
        vp2 = vp + 0.5 * h * k1_v
        ig2 = ig + 0.5 * h * k1_ig
        zc2 = zc + 0.5 * h * k1_c
        if local_gain > 0.0:
            e2 = error - local_gain * (zp2 - zp_start)
        elif zp2 < z_engage:
            e2 = error - (zp2 - z_engage)
        else:
            e2 = error
        u2 = kp * e2 + ig2 + kd * d_filt_new + u_ff_lead
        if u2 < z_min:
            u2 = z_min
        elif u2 > z_max:
            u2 = z_max
        k2_ig = ki * e2
        if (ig2 >= z_max and k2_ig > 0.0) or (ig2 <= z_min and k2_ig < 0.0):
            k2_ig = 0.0
        if piezo_order == 1:
            k2_z = omega_c * (u2 - zp2)
            k2_v = 0.0
        else:
            k2_z = vp2
            k2_v = w2 * (u2 - zp2) - two_zw * vp2
        k2_c = (creep_alpha * (zp2 - z_p0) - zc2) * inv_ctau if inv_ctau > 0.0 else 0.0

        # Stage 3
        zp3 = zp + 0.5 * h * k2_z
        vp3 = vp + 0.5 * h * k2_v
        ig3 = ig + 0.5 * h * k2_ig
        zc3 = zc + 0.5 * h * k2_c
        if local_gain > 0.0:
            e3 = error - local_gain * (zp3 - zp_start)
        elif zp3 < z_engage:
            e3 = error - (zp3 - z_engage)
        else:
            e3 = error
        u3 = kp * e3 + ig3 + kd * d_filt_new + u_ff_lead
        if u3 < z_min:
            u3 = z_min
        elif u3 > z_max:
            u3 = z_max
        k3_ig = ki * e3
        if (ig3 >= z_max and k3_ig > 0.0) or (ig3 <= z_min and k3_ig < 0.0):
            k3_ig = 0.0
        if piezo_order == 1:
            k3_z = omega_c * (u3 - zp3)
            k3_v = 0.0
        else:
            k3_z = vp3
            k3_v = w2 * (u3 - zp3) - two_zw * vp3
        k3_c = (creep_alpha * (zp3 - z_p0) - zc3) * inv_ctau if inv_ctau > 0.0 else 0.0

        # Stage 4
        zp4 = zp + h * k3_z
        vp4 = vp + h * k3_v
        ig4 = ig + h * k3_ig
        zc4 = zc + h * k3_c
        if local_gain > 0.0:
            e4 = error - local_gain * (zp4 - zp_start)
        elif zp4 < z_engage:
            e4 = error - (zp4 - z_engage)
        else:
            e4 = error
        u4 = kp * e4 + ig4 + kd * d_filt_new + u_ff_lead
        if u4 < z_min:
            u4 = z_min
        elif u4 > z_max:
            u4 = z_max
        k4_ig = ki * e4
        if (ig4 >= z_max and k4_ig > 0.0) or (ig4 <= z_min and k4_ig < 0.0):
            k4_ig = 0.0
        if piezo_order == 1:
            k4_z = omega_c * (u4 - zp4)
            k4_v = 0.0
        else:
            k4_z = vp4
            k4_v = w2 * (u4 - zp4) - two_zw * vp4
        k4_c = (creep_alpha * (zp4 - z_p0) - zc4) * inv_ctau if inv_ctau > 0.0 else 0.0

        zp += (h / 6.0) * (k1_z + 2.0 * k2_z + 2.0 * k3_z + k4_z)
        vp += (h / 6.0) * (k1_v + 2.0 * k2_v + 2.0 * k3_v + k4_v)
        ig += (h / 6.0) * (k1_ig + 2.0 * k2_ig + 2.0 * k3_ig + k4_ig)
        zc += (h / 6.0) * (k1_c + 2.0 * k2_c + 2.0 * k3_c + k4_c)

        if zp < z_min:
            zp = z_min
            vp = 0.0
        elif zp > z_max:
            zp = z_max
            vp = 0.0
        if ig < z_min:
            ig = z_min
        elif ig > z_max:
            ig = z_max

    return ig, error, d_filt_new, zp, vp, zc


@njit(cache=True, fastmath=False)
def _row_correlation_causal(row_a: np.ndarray, row_b: np.ndarray) -> float:
    """Strictly causal Pearson correlation clamped to [0, 1] between two completed rows."""
    n = row_a.size
    if n < 2:
        return 1.0
    ma = 0.0
    mb = 0.0
    for i in range(n):
        ma += row_a[i]
        mb += row_b[i]
    ma /= n
    mb /= n
    va = 0.0
    vb = 0.0
    cov = 0.0
    for i in range(n):
        da = row_a[i] - ma
        db = row_b[i] - mb
        va += da * da
        vb += db * db
        cov += da * db
    denom = math.sqrt(va * vb)
    if denom <= 1e-24:
        return 1.0
    r = cov / denom
    if r < 0.0:
        return 0.0
    if r > 1.0:
        return 1.0
    return r


@njit(cache=True, fastmath=False)
def _scan_cbf_contact_2d_kernel(
    h_eff: np.ndarray,
    modulus: np.ndarray,
    adhesion: np.ndarray,
    viscosity: np.ndarray,
    friction_mu: np.ndarray,
    friction_tau: np.ndarray,
    dx: float,
    dy: float,
    trace_retrace: bool,
    k: float,
    k_lat: float,
    R: float,
    a0: float,
    model_code: int,
    visc_code: int,
    sls_ratio: float,
    include_vdw: bool,
    kp: float,
    ki: float,
    kd: float,
    omega_c: float,
    piezo_order: int,
    piezo_zeta: float,
    creep_alpha: float,
    creep_tau: float,
    q_sp: float,
    z_min: float,
    z_max: float,
    drift_vx: float,
    drift_vy: float,
    drift_vz: float,
    noise_trace: np.ndarray,
    noise_retrace: np.ndarray,
    substeps: int,
    ctrl_code: int,
    v_min: float,
    v_max: float,
    v_floor: float,
    f_max: float,
    alpha_down: float,
    alpha_up: float,
    gamma_cbf: float,
    tau_brake: float,
    tau_accel: float,
    beta_ff: float,
    beta_lead: float,
    sigma_gate: float,
    min_res_factor: float,
    scout_first_line: bool,
    midpoint_sampling: bool,
    reactive_err_ref: float,
    reactive_slope_ref: float,
    reactive_slew_tau: float,
    reactive_lookahead_px: int,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    int,
    int,
    float,
]:
    """Full 2D contact-mode AFM kernel racing all 5 controllers under identical physics:
    0=const_slow, 1=const_fast, 2=reactive_adaptive, 3=asymmetric_cbf, 4=cbf_preshaping.
    """
    ny, nx = h_eff.shape
    tr_h = np.empty((ny, nx), dtype=np.float64)
    rt_h = np.empty((ny, nx), dtype=np.float64)
    tr_err = np.empty((ny, nx), dtype=np.float64)
    rt_err = np.empty((ny, nx), dtype=np.float64)
    tr_fmax = np.empty((ny, nx), dtype=np.float64)
    rt_fmax = np.empty((ny, nx), dtype=np.float64)
    tr_fmin = np.empty((ny, nx), dtype=np.float64)
    rt_fmin = np.empty((ny, nx), dtype=np.float64)
    tr_flat = np.empty((ny, nx), dtype=np.float64)
    rt_flat = np.empty((ny, nx), dtype=np.float64)
    tr_spd = np.empty((ny, nx), dtype=np.float64)
    rt_spd = np.empty((ny, nx), dtype=np.float64)
    tr_rho = np.zeros((ny, nx), dtype=np.float64)

    dx_sub = dx / substeps
    if ctrl_code == CTRL_CONST_FAST:
        v_curr = v_max
    else:
        v_curr = v_min

    # Strictly causal prior-line buffers (populated ONLY after completing prior passes)
    prev_ref_row = np.zeros(nx, dtype=np.float64)
    prev_prev_ref_row = np.zeros(nx, dtype=np.float64)
    curr_trace_row = np.zeros(nx, dtype=np.float64)

    # Physical CBF margins
    f_sp = k * q_sp
    e_sat_down = max(q_sp, 1e-12)
    e_max_up = max((f_max - f_sp) / k, 1e-12)
    ki_eff = ki if ki < 0.75 * omega_c else 0.75 * omega_c
    # Exact low-frequency actuator group delay: 1/omega_c (1st order) or 2*zeta/omega_c (2nd order)
    tau_lead = (1.0 / max(omega_c, 1.0)) if piezo_order == 1 else ((2.0 * piezo_zeta) / max(omega_c, 1.0))
    use_preshaping = (ctrl_code == CTRL_CBF_PRESHAPING) and (beta_ff > 0.0)
    use_cbf = (ctrl_code == CTRL_ASYMMETRIC_CBF) or (ctrl_code == CTRL_CBF_PRESHAPING)

    # Engage piezo at (0, 0) at setpoint deflection q_sp
    E0 = modulus[0, 0]
    w0 = adhesion[0, 0]
    f_adh0 = (2.0 * math.pi * R * w0) if model_code != MODEL_HERTZ else 0.0
    delta_init = (max(f_sp + f_adh0, 0.0) / max((4.0 / 3.0) * E0 * math.sqrt(R), 1e-30)) ** (2.0 / 3.0)
    d_onset = a0 if (model_code != MODEL_HERTZ or (include_vdw and w0 > 0.0)) else 0.0
    z_p0 = h_eff[0, 0] + d_onset - delta_init - q_sp
    z_p = z_p0
    v_p = 0.0
    integ = z_p0
    prev_err = 0.0
    d_filt = 0.0
    z_creep = 0.0
    in_contact = True
    delta_prev = delta_init
    delta_v = delta_init
    x_tip = 0.0
    t_sim = 0.0
    parachute_count = 0
    force_viol_count = 0

    for y in range(ny):
        has_prev_tr = y > 0
        rho_row_tr = (
            _row_correlation_causal(prev_ref_row, prev_prev_ref_row) if y >= 2 else (1.0 if y == 1 else 0.0)
        )
        # Keep causal innovation EMA fresh at start of each line
        nu_ema = 0.0
        h_lead_prev = prev_ref_row[0] if has_prev_tr else 0.0

        # -------------------- TRACE (x = 0 -> nx-1) --------------------
        for x in range(nx):
            f_pk = -1e30
            f_mn = 1e30
            q_last = 0.0
            flat_last = 0.0
            rho_last = 0.0
            detached_px = False
            x_prev_px = float(x - 1) if x > 0 else 0.0

            # Strictly causal memory slopes evaluated over dynamic braking lookahead
            if ctrl_code == CTRL_REACTIVE_ADAPTIVE:
                mem_s_abs = causal_memory_slope(
                    prev_ref_row, has_prev_tr, x, 1, reactive_lookahead_px, dx
                )
                s_mem_pos = 0.0
                s_mem_neg = 0.0
            elif use_cbf:
                mem_s_abs = 0.0
                L_br = compute_dynamic_lookahead_px(v_curr, tau_brake, dx)
                s_mem_pos, s_mem_neg = causal_signed_memory_slopes(
                    prev_ref_row, has_prev_tr, x, 1, L_br, dx
                )
            else:
                mem_s_abs = 0.0
                s_mem_pos = 0.0
                s_mem_neg = 0.0

            for s in range(substeps):
                dt = dx_sub / v_curr
                frac = (s + 0.5) / substeps if midpoint_sampling else (s + 1.0) / substeps
                x_nom_idx = x_prev_px + frac * (float(x) - x_prev_px) if x > 0 else 0.0
                t_sim += dt

                x_idx = x_nom_idx + (drift_vx * t_sim) / dx
                y_idx = float(y) + (drift_vy * t_sim) / dy

                h_loc = bilinear_sample(h_eff, x_idx, y_idx) + drift_vz * t_sim
                E_loc = bilinear_sample(modulus, x_idx, y_idx)
                w_loc = bilinear_sample(adhesion, x_idx, y_idx)
                eta_loc = bilinear_sample(viscosity, x_idx, y_idx)
                mu_loc = bilinear_sample(friction_mu, x_idx, y_idx)
                tau_loc = bilinear_sample(friction_tau, x_idx, y_idx)

                z_actual = z_p + z_creep
                q_eq, f_eq, d_eq, a_c, in_contact = solve_contact_equilibrium(
                    z_actual, h_loc, k, R, E_loc, w_loc, a0, model_code, include_vdw, in_contact
                )

                delta_now = max(d_onset - d_eq, 0.0) if in_contact else 0.0
                f_visc = 0.0
                if in_contact and delta_now > 0.0 and eta_loc > 0.0:
                    if visc_code == VISC_KELVIN_VOIGT:
                        v_ind = (delta_now - delta_prev) / dt
                        f_visc = eta_loc * math.sqrt(R * delta_now) * v_ind
                    elif visc_code == VISC_SLS:
                        e1 = sls_ratio * E_loc
                        f_visc = (4.0 / 3.0) * e1 * math.sqrt(R * delta_now) * (delta_now - delta_v)
                        delta_v = advance_sls_state(
                            delta_v, delta_now, True, dt, E_loc, eta_loc, sls_ratio
                        )
                elif visc_code == VISC_SLS:
                    delta_v = advance_sls_state(delta_v, 0.0, False, dt, E_loc, eta_loc, sls_ratio)
                delta_prev = delta_now

                f_tot = f_eq + f_visc
                q_meas = q_eq + f_visc / k
                if s == substeps - 1:
                    q_meas += noise_trace[y, x]

                if f_tot > f_pk:
                    f_pk = f_tot
                if f_tot < f_mn:
                    f_mn = f_tot
                if not in_contact:
                    detached_px = True

                # Lateral stick-slip friction
                x_scan_m = x_nom_idx * dx
                if in_contact:
                    f_adh_loc = (2.0 * math.pi * R * w_loc) if model_code != MODEL_HERTZ else 0.0
                    f_load = max(f_tot + f_adh_loc, 0.0)
                    f_static_max = mu_loc * f_load + tau_loc * math.pi * a_c * a_c
                    f_lat = k_lat * (x_scan_m - x_tip)
                    if abs(f_lat) > f_static_max:
                        f_kinetic = 0.85 * f_static_max
                        sign_f = 1.0 if f_lat >= 0.0 else -1.0
                        f_lat = sign_f * f_kinetic
                        x_tip = x_scan_m - f_lat / k_lat
                else:
                    x_tip = x_scan_m
                    f_lat = 0.0

                q_last = q_meas
                flat_last = f_lat
                err = q_meas - q_sp
                loc_gain = 1.0 if in_contact else 0.0
                z_eng = h_loc + d_onset - z_creep

                # Innovation-gated causal prior-line Z-pre-shaping
                # True zero-lag surface estimate in contact: z_p + q_meas - d_onset
                # cleanly separates genuine cross-line sample novelty from piezo tracking lag!
                du_ff = 0.0
                u_lead = 0.0
                rho_live = 0.0
                if use_preshaping and has_prev_tr and x > 0:
                    h_prev_now = _interp_1d_clamped(prev_ref_row, x_nom_idx)
                    h_tip_now = (z_p + q_meas - d_onset) if in_contact else (z_p + q_sp - d_onset)
                    nu_now = abs(h_tip_now - h_prev_now)
                    # Instant upward attack on novel defect, smooth recovery
                    decayed = 0.72 * nu_ema + 0.28 * nu_now
                    nu_ema = nu_now if nu_now > decayed else decayed
                    inv_sg = nu_ema / max(sigma_gate, 1e-12)
                    rho_live = rho_row_tr * math.exp(-(inv_sg * inv_sg))

                    lead_px = min(max(v_curr * tau_lead / max(dx, 1e-12), 0.0), 4.0)
                    h_lead_now = _interp_1d_clamped(prev_ref_row, x_nom_idx + lead_px)
                    if in_contact:
                        cand_du = beta_ff * rho_live * (h_prev_now - h_lead_prev)
                        cand_ul = beta_lead * beta_ff * rho_live * (h_lead_now - h_prev_now)
                        # Directional CBF veto: never allow feedforward to push AGAINST barrier relief
                        if (err > 0.45 * alpha_up * e_max_up and cand_du < 0.0) or (
                            err < -0.45 * alpha_down * e_sat_down and cand_du > 0.0
                        ):
                            cand_du = 0.0
                            cand_ul = 0.0
                            rho_live = 0.0
                        du_ff = cand_du
                        u_lead = cand_ul
                        integ += du_ff
                        if integ < z_min:
                            integ = z_min
                        elif integ > z_max:
                            integ = z_max
                    h_lead_prev = h_prev_now
                elif has_prev_tr and x == 0:
                    h_lead_prev = prev_ref_row[0]
                rho_last = rho_live

                z_p_before = z_p
                integ, prev_err, d_filt, z_p, v_p, z_creep = _pid_piezo_step_with_ff(
                    err,
                    loc_gain,
                    z_eng,
                    u_lead,
                    dt,
                    kp,
                    ki,
                    kd,
                    omega_c,
                    piezo_order,
                    piezo_zeta,
                    creep_alpha,
                    creep_tau,
                    z_min,
                    z_max,
                    z_p0,
                    integ,
                    prev_err,
                    d_filt,
                    z_p,
                    v_p,
                    z_creep,
                )

                # Velocity controller update
                if ctrl_code == CTRL_REACTIVE_ADAPTIVE:
                    abs_slp = abs(z_p - z_p_before) / max(dx_sub, 1e-12)
                    v_curr = adaptive_speed_update(
                        v_curr,
                        abs(err),
                        abs_slp,
                        mem_s_abs,
                        not in_contact,
                        dt,
                        v_min,
                        v_max,
                        reactive_err_ref,
                        reactive_slope_ref,
                        reactive_slew_tau,
                    )
                elif use_cbf:
                    # Uncompensated residual slope when feedforward is active
                    dz_uncomp = (z_p - z_p_before) - du_ff
                    s_loc_signed = dz_uncomp / max(dx_sub, 1e-12)
                    s_loc_pos = s_loc_signed if s_loc_signed > 0.0 else 0.0
                    s_loc_neg = -s_loc_signed if s_loc_signed < 0.0 else 0.0

                    # Scout first line caps cruise at v_min while STILL allowing CBF braking to v_floor on ultra-steep cliffs!
                    v_cap_line = v_min if ((not has_prev_tr) and scout_first_line) else v_max

                    # Recompute dynamic lookahead slopes if velocity grew
                    L_br_sub = compute_dynamic_lookahead_px(v_curr, tau_brake, dx)
                    if L_br_sub != L_br:
                        s_mem_pos, s_mem_neg = causal_signed_memory_slopes(
                            prev_ref_row, has_prev_tr, x, 1, L_br_sub, dx
                        )
                        L_br = L_br_sub

                    res_factor = 1.0
                    if use_preshaping and has_prev_tr:
                        # Quadratic trust weighting keeps 2D curving walls conservative while flying on coherent steps
                        rf = 1.0 - beta_ff * (rho_live * rho_live)
                        res_factor = rf if rf > min_res_factor else min_res_factor

                    s_eff_pos = max(s_loc_pos, res_factor * s_mem_pos)
                    s_eff_neg = max(s_loc_neg, res_factor * s_mem_neg)

                    v_tgt, _, _ = cbf_velocity_ceiling(
                        err,
                        s_eff_pos,
                        s_eff_neg,
                        ki_eff,
                        e_sat_down,
                        e_max_up,
                        alpha_down,
                        alpha_up,
                        gamma_cbf,
                        v_floor,
                        v_cap_line,
                    )
                    if not in_contact:
                        v_curr = v_floor
                    else:
                        # Emergency fast-brake tightening when approaching either CBF barrier
                        near_barrier = (
                            err > 0.40 * alpha_up * e_max_up
                            or err < -0.40 * alpha_down * e_sat_down
                        )
                        if near_barrier and v_tgt < v_curr:
                            tau_s = 0.20 * tau_brake
                        else:
                            tau_s = tau_brake if v_tgt < v_curr else tau_accel
                        if tau_s <= 1e-12:
                            v_curr = v_tgt
                        else:
                            decay = math.exp(-dt / tau_s)
                            v_curr = v_tgt + (v_curr - v_tgt) * decay
                            if v_curr < v_floor:
                                v_curr = v_floor
                            elif v_curr > v_cap_line:
                                v_curr = v_cap_line

            tr_h[y, x] = z_p + q_sp - d_onset
            tr_err[y, x] = q_last - q_sp
            tr_fmax[y, x] = f_pk
            tr_fmin[y, x] = f_mn
            tr_flat[y, x] = flat_last
            tr_spd[y, x] = v_curr
            tr_rho[y, x] = rho_last
            curr_trace_row[x] = tr_h[y, x]
            if detached_px:
                parachute_count += 1
            if f_pk > f_max:
                force_viol_count += 1

        # -------------------- RETRACE (x = nx-1 -> 0) --------------------
        if trace_retrace:
            nu_ema_rt = 0.0
            h_lead_prev_rt = curr_trace_row[nx - 1]
            for xi in range(nx):
                x = nx - 1 - xi
                f_pk = -1e30
                f_mn = 1e30
                q_last = 0.0
                flat_last = 0.0
                x_prev_px = float(x + 1) if xi > 0 else float(nx - 1)

                if ctrl_code == CTRL_REACTIVE_ADAPTIVE:
                    mem_s_abs = causal_memory_slope(
                        curr_trace_row, True, x, -1, reactive_lookahead_px, dx
                    )
                    s_mem_pos = 0.0
                    s_mem_neg = 0.0
                elif use_cbf:
                    mem_s_abs = 0.0
                    L_br = compute_dynamic_lookahead_px(v_curr, tau_brake, dx)
                    s_mem_pos, s_mem_neg = causal_signed_memory_slopes(
                        curr_trace_row, True, x, -1, L_br, dx
                    )
                else:
                    mem_s_abs = 0.0
                    s_mem_pos = 0.0
                    s_mem_neg = 0.0

                for s in range(substeps):
                    dt = dx_sub / v_curr
                    frac = (s + 0.5) / substeps if midpoint_sampling else (s + 1.0) / substeps
                    x_nom_idx = (
                        x_prev_px + frac * (float(x) - x_prev_px) if xi > 0 else float(nx - 1)
                    )
                    t_sim += dt

                    x_idx = x_nom_idx + (drift_vx * t_sim) / dx
                    y_idx = float(y) + (drift_vy * t_sim) / dy

                    h_loc = bilinear_sample(h_eff, x_idx, y_idx) + drift_vz * t_sim
                    E_loc = bilinear_sample(modulus, x_idx, y_idx)
                    w_loc = bilinear_sample(adhesion, x_idx, y_idx)
                    eta_loc = bilinear_sample(viscosity, x_idx, y_idx)
                    mu_loc = bilinear_sample(friction_mu, x_idx, y_idx)
                    tau_loc = bilinear_sample(friction_tau, x_idx, y_idx)

                    z_actual = z_p + z_creep
                    q_eq, f_eq, d_eq, a_c, in_contact = solve_contact_equilibrium(
                        z_actual, h_loc, k, R, E_loc, w_loc, a0, model_code, include_vdw, in_contact
                    )

                    delta_now = max(d_onset - d_eq, 0.0) if in_contact else 0.0
                    f_visc = 0.0
                    if in_contact and delta_now > 0.0 and eta_loc > 0.0:
                        if visc_code == VISC_KELVIN_VOIGT:
                            v_ind = (delta_now - delta_prev) / dt
                            f_visc = eta_loc * math.sqrt(R * delta_now) * v_ind
                        elif visc_code == VISC_SLS:
                            e1 = sls_ratio * E_loc
                            f_visc = (
                                (4.0 / 3.0) * e1 * math.sqrt(R * delta_now) * (delta_now - delta_v)
                            )
                            delta_v = advance_sls_state(
                                delta_v, delta_now, True, dt, E_loc, eta_loc, sls_ratio
                            )
                    elif visc_code == VISC_SLS:
                        delta_v = advance_sls_state(
                            delta_v, 0.0, False, dt, E_loc, eta_loc, sls_ratio
                        )
                    delta_prev = delta_now

                    f_tot = f_eq + f_visc
                    q_meas = q_eq + f_visc / k
                    if s == substeps - 1:
                        q_meas += noise_retrace[y, x]

                    if f_tot > f_pk:
                        f_pk = f_tot
                    if f_tot < f_mn:
                        f_mn = f_tot

                    x_scan_m = x_nom_idx * dx
                    if in_contact:
                        f_adh_loc = (2.0 * math.pi * R * w_loc) if model_code != MODEL_HERTZ else 0.0
                        f_load = max(f_tot + f_adh_loc, 0.0)
                        f_static_max = mu_loc * f_load + tau_loc * math.pi * a_c * a_c
                        f_lat = k_lat * (x_scan_m - x_tip)
                        if abs(f_lat) > f_static_max:
                            f_kinetic = 0.85 * f_static_max
                            sign_f = 1.0 if f_lat >= 0.0 else -1.0
                            f_lat = sign_f * f_kinetic
                            x_tip = x_scan_m - f_lat / k_lat
                    else:
                        x_tip = x_scan_m
                        f_lat = 0.0

                    q_last = q_meas
                    flat_last = f_lat
                    err = q_meas - q_sp
                    loc_gain = 1.0 if in_contact else 0.0
                    z_eng = h_loc + d_onset - z_creep

                    du_ff = 0.0
                    u_lead = 0.0
                    rho_live = 0.0
                    if use_preshaping and xi > 0:
                        h_prev_now = _interp_1d_clamped(curr_trace_row, x_nom_idx)
                        h_tip_now = (z_p + q_meas - d_onset) if in_contact else (z_p + q_sp - d_onset)
                        nu_now = abs(h_tip_now - h_prev_now)
                        decayed = 0.72 * nu_ema_rt + 0.28 * nu_now
                        nu_ema_rt = nu_now if nu_now > decayed else decayed
                        inv_sg = nu_ema_rt / max(sigma_gate, 1e-12)
                        rho_live = math.exp(-(inv_sg * inv_sg))

                        lead_px = min(max(v_curr * tau_lead / max(dx, 1e-12), 0.0), 4.0)
                        h_lead_now = _interp_1d_clamped(curr_trace_row, x_nom_idx - lead_px)
                        if in_contact:
                            cand_du = beta_ff * rho_live * (h_prev_now - h_lead_prev_rt)
                            cand_ul = beta_lead * beta_ff * rho_live * (h_lead_now - h_prev_now)
                            if (err > 0.45 * alpha_up * e_max_up and cand_du < 0.0) or (
                                err < -0.45 * alpha_down * e_sat_down and cand_du > 0.0
                            ):
                                cand_du = 0.0
                                cand_ul = 0.0
                                rho_live = 0.0
                            du_ff = cand_du
                            u_lead = cand_ul
                            integ += du_ff
                            if integ < z_min:
                                integ = z_min
                            elif integ > z_max:
                                integ = z_max
                        h_lead_prev_rt = h_prev_now
                    elif xi == 0:
                        h_lead_prev_rt = curr_trace_row[nx - 1]

                    z_p_before = z_p
                    integ, prev_err, d_filt, z_p, v_p, z_creep = _pid_piezo_step_with_ff(
                        err,
                        loc_gain,
                        z_eng,
                        u_lead,
                        dt,
                        kp,
                        ki,
                        kd,
                        omega_c,
                        piezo_order,
                        piezo_zeta,
                        creep_alpha,
                        creep_tau,
                        z_min,
                        z_max,
                        z_p0,
                        integ,
                        prev_err,
                        d_filt,
                        z_p,
                        v_p,
                        z_creep,
                    )

                    if ctrl_code == CTRL_REACTIVE_ADAPTIVE:
                        abs_slp = abs(z_p - z_p_before) / max(dx_sub, 1e-12)
                        v_curr = adaptive_speed_update(
                            v_curr,
                            abs(err),
                            abs_slp,
                            mem_s_abs,
                            not in_contact,
                            dt,
                            v_min,
                            v_max,
                            reactive_err_ref,
                            reactive_slope_ref,
                            reactive_slew_tau,
                        )
                    elif use_cbf:
                        dz_uncomp = (z_p - z_p_before) - du_ff
                        s_loc_signed = dz_uncomp / max(dx_sub, 1e-12)
                        s_loc_pos = s_loc_signed if s_loc_signed > 0.0 else 0.0
                        s_loc_neg = -s_loc_signed if s_loc_signed < 0.0 else 0.0

                        L_br_sub = compute_dynamic_lookahead_px(v_curr, tau_brake, dx)
                        if L_br_sub != L_br:
                            s_mem_pos, s_mem_neg = causal_signed_memory_slopes(
                                curr_trace_row, True, x, -1, L_br_sub, dx
                            )
                            L_br = L_br_sub

                        res_factor = 1.0
                        if use_preshaping:
                            rf = 1.0 - beta_ff * (rho_live * rho_live)
                            res_factor = rf if rf > min_res_factor else min_res_factor

                        s_eff_pos = max(s_loc_pos, res_factor * s_mem_pos)
                        s_eff_neg = max(s_loc_neg, res_factor * s_mem_neg)

                        v_tgt, _, _ = cbf_velocity_ceiling(
                            err,
                            s_eff_pos,
                            s_eff_neg,
                            ki_eff,
                            e_sat_down,
                            e_max_up,
                            alpha_down,
                            alpha_up,
                            gamma_cbf,
                            v_floor,
                            v_max,
                        )
                        if not in_contact:
                            v_curr = v_floor
                        else:
                            near_barrier = (
                                err > 0.40 * alpha_up * e_max_up
                                or err < -0.40 * alpha_down * e_sat_down
                            )
                            if near_barrier and v_tgt < v_curr:
                                tau_s = 0.20 * tau_brake
                            else:
                                tau_s = tau_brake if v_tgt < v_curr else tau_accel
                            if tau_s <= 1e-12:
                                v_curr = v_tgt
                            else:
                                decay = math.exp(-dt / tau_s)
                                v_curr = v_tgt + (v_curr - v_tgt) * decay
                                if v_curr < v_floor:
                                    v_curr = v_floor
                                elif v_curr > v_max:
                                    v_curr = v_max

                rt_h[y, x] = z_p + q_sp - d_onset
                rt_err[y, x] = q_last - q_sp
                rt_fmax[y, x] = f_pk
                rt_fmin[y, x] = f_mn
                rt_flat[y, x] = flat_last
                rt_spd[y, x] = v_curr

        # Shift causal zero-phase prior-line reference buffers
        for x in range(nx):
            prev_prev_ref_row[x] = prev_ref_row[x]
            if trace_retrace:
                prev_ref_row[x] = 0.5 * (tr_h[y, x] + rt_h[y, x])
            else:
                prev_ref_row[x] = tr_h[y, x]

    return (
        tr_h,
        rt_h,
        tr_err,
        rt_err,
        tr_fmax,
        rt_fmax,
        tr_fmin,
        rt_fmin,
        tr_flat,
        rt_flat,
        tr_spd,
        rt_spd,
        tr_rho,
        parachute_count,
        force_viol_count,
        t_sim,
    )


def run_cbf_contact_scan(
    sample: Sample2D,
    cantilever: CantileverParams,
    tip: TipParams,
    contact_model: ContactModelParams,
    feedback: FeedbackParams,
    scan: ScanParams,
    cbf: CBFControlParams,
) -> ScanResult:
    """Execute a 2D contact-mode AFM scan using the selected controller policy."""
    t0 = time.perf_counter()
    height, modulus, adhesion, viscosity, mu, tau_s = sample.as_fields()

    if scan.include_tip_convolution:
        h_eff = convolve_tip_2d(height, sample.dx, sample.dy, tip)
    else:
        h_eff = height.copy()

    rng = np.random.default_rng(scan.seed)
    sigma_th = (
        thermal_deflection_noise_std(cantilever, feedback, "contact")
        if scan.include_thermal_noise
        else 0.0
    )
    sigma_tot = math.hypot(sigma_th, scan.noise_floor_z)
    if sigma_tot > 0.0:
        noise_tr = rng.normal(0.0, sigma_tot, size=sample.shape)
        noise_rt = rng.normal(0.0, sigma_tot, size=sample.shape)
    else:
        noise_tr = np.zeros(sample.shape, dtype=np.float64)
        noise_rt = np.zeros(sample.shape, dtype=np.float64)

    q_sp = feedback.setpoint_force / cantilever.k
    reactive_err_ref = (
        float(cbf.reactive_error_ref)
        if cbf.reactive_error_ref is not None
        else max(0.10 * q_sp, 0.2e-9)
    )
    mcode = model_name_to_code(contact_model.model)
    vcode = visc_name_to_code(contact_model.viscoelastic_model)
    ctrl_code = controller_mode_to_code(cbf.controller_mode)

    (
        tr_h,
        rt_h,
        tr_err,
        rt_err,
        tr_fmax,
        rt_fmax,
        tr_fmin,
        rt_fmin,
        tr_flat,
        rt_flat,
        tr_spd,
        rt_spd,
        tr_rho,
        parachute_count,
        force_viol_count,
        t_sim_actual,
    ) = _scan_cbf_contact_2d_kernel(
        h_eff,
        modulus,
        adhesion,
        viscosity,
        mu,
        tau_s,
        sample.dx,
        sample.dy,
        scan.trace_retrace,
        cantilever.k,
        cantilever.k_lateral,
        tip.radius,
        tip.intermolecular_a0,
        mcode,
        vcode,
        contact_model.sls_modulus_ratio,
        contact_model.include_vdw,
        feedback.kp,
        feedback.ki,
        feedback.kd,
        2.0 * math.pi * feedback.bandwidth_hz,
        int(feedback.piezo_order),
        feedback.piezo_damping,
        feedback.creep_alpha,
        feedback.creep_tau,
        q_sp,
        feedback.z_min,
        feedback.z_max,
        scan.drift_rate_xy[0],
        scan.drift_rate_xy[1],
        scan.drift_rate_z,
        noise_tr,
        noise_rt,
        max(int(scan.substeps_per_pixel), 1),
        ctrl_code,
        float(cbf.v_min),
        float(cbf.v_max),
        float(cbf.v_min * max(min(cbf.v_floor_ratio, 1.0), 0.05)),
        float(cbf.f_max),
        float(cbf.alpha_down),
        float(cbf.alpha_up),
        float(cbf.gamma_cbf),
        float(cbf.tau_brake),
        float(cbf.tau_accel),
        float(cbf.beta_ff),
        float(cbf.beta_lead),
        float(cbf.sigma_gate),
        float(cbf.min_residual_slope_factor),
        bool(cbf.scout_first_line),
        bool(cbf.midpoint_sampling),
        reactive_err_ref,
        float(cbf.reactive_slope_ref),
        float(cbf.reactive_slew_tau),
        max(int(cbf.reactive_lookahead_px), 0),
    )

    elapsed = time.perf_counter() - t0
    n_px = sample.nx * sample.ny * (2 if scan.trace_retrace else 1)
    baseline_time = n_px * (sample.dx / max(cbf.v_min, 1e-12))
    speedup = baseline_time / max(t_sim_actual, 1e-12)

    diff_tr = tr_h - height
    tracking_rmse_tr = float(np.sqrt(np.mean((diff_tr - np.mean(diff_tr)) ** 2)))
    diff_conv = tr_h - h_eff
    tracking_rmse_conv = float(np.sqrt(np.mean((diff_conv - np.mean(diff_conv)) ** 2)))
    tr_rt_rmse = float(np.sqrt(np.mean((tr_h - rt_h) ** 2))) if scan.trace_retrace else 0.0

    n_tr_px = float(sample.nx * sample.ny)
    return ScanResult(
        mode="contact_cbf",
        trace_height=tr_h,
        retrace_height=rt_h if scan.trace_retrace else None,
        trace_error=tr_err,
        retrace_error=rt_err if scan.trace_retrace else None,
        trace_peak_force=tr_fmax,
        retrace_peak_force=rt_fmax if scan.trace_retrace else None,
        trace_min_force=tr_fmin,
        retrace_min_force=rt_fmin if scan.trace_retrace else None,
        trace_lateral_force=tr_flat,
        retrace_lateral_force=rt_flat if scan.trace_retrace else None,
        trace_scan_speed=tr_spd,
        retrace_scan_speed=rt_spd if scan.trace_retrace else None,
        convolved_height=h_eff,
        metadata={
            "controller_mode": cbf.controller_mode,
            "wall_time_s": elapsed,
            "pixels_per_s": n_px / max(elapsed, 1e-9),
            "physical_scan_time_s": t_sim_actual,
            "baseline_slow_time_s": baseline_time,
            "speedup_vs_vmin": speedup,
            "mean_scan_speed_m_s": float(np.mean(tr_spd)),
            "tracking_rmse_trace": tracking_rmse_tr,
            "tracking_rmse_vs_convolved": tracking_rmse_conv,
            "trace_retrace_rmse": tr_rt_rmse,
            "parachuting_fraction": parachute_count / n_tr_px,
            "parachuting_pixels": int(parachute_count),
            "force_violation_fraction": force_viol_count / n_tr_px,
            "force_violation_pixels": int(force_viol_count),
            "peak_force_max": float(np.max(tr_fmax)),
            "peak_force_p95": float(np.percentile(tr_fmax, 95)),
            "mean_innovation_gate_rho": float(np.mean(tr_rho[1:, :])) if sample.ny > 1 else 0.0,
            "f_max_barrier_N": float(cbf.f_max),
        },
    )


# ---------------------------------------------------------------------------
# Coupled Sample-Twin + Instrument-Twin Pre-Flight Risk Rollout
# ---------------------------------------------------------------------------


def _sample_correlated_gaussian_field(
    shape: tuple[int, int],
    corr_length_px: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Draw a zero-mean unit-variance 2D spatially correlated Gaussian random field."""
    ny, nx = shape
    white = rng.standard_normal((ny, nx))
    if corr_length_px <= 0.0:
        return white
    kx = np.fft.fftfreq(nx)
    ky = np.fft.fftfreq(ny)
    kxx, kyy = np.meshgrid(kx, ky)
    # Gaussian spatial correlation kernel in Fourier space
    filt = np.exp(-2.0 * (math.pi * corr_length_px) ** 2 * (kxx * kxx + kyy * kyy))
    field = np.fft.ifft2(np.fft.fft2(white) * filt).real
    std = float(np.std(field))
    return field / std if std > 1e-12 else field


def predict_scan_risk(
    sample_mean: Sample2D | np.ndarray,
    sample_std: np.ndarray | float,
    controls: dict[str, Any] | CBFControlParams,
    n_mc: int = 16,
    *,
    twin: AFMDigitalTwin | None = None,
    scan_size_x: float = 2.0e-6,
    scan_size_y: float = 2.0e-6,
    f_max: float | None = None,
    corr_length_px: float = 3.0,
    seed: int = 42,
) -> ScanRiskReport:
    """Coupled Sample-Twin + Instrument-Twin pre-flight scan risk rollout.

    Given a Sample Digital Twin's posterior height estimate ``(sample_mean, sample_std)``
    and candidate instrument ``controls``, executes ``n_mc`` paired Monte Carlo rollouts
    through the Instrument Digital Twin to predict:
    - ``p_parachuting = P(parachuting > 0)``
    - ``p_force_violation = P(F_peak > F_max)``
    - ``tracking_rmse_mean +/- tracking_rmse_std``
    - Analytical posterior-conservative CBF safe speed ceiling ``cbf_safe_speed_ceiling_m_s``
      matching UTK/Slautin open-decision-making coupled Sample+Instrument twin architecture.
    """
    t0 = time.perf_counter()

    if isinstance(sample_mean, Sample2D):
        base_sample = sample_mean
        h_mean = base_sample.height.copy()
        sx = base_sample.scan_size_x
        sy = base_sample.scan_size_y
    else:
        h_mean = np.ascontiguousarray(np.asarray(sample_mean, dtype=np.float64))
        sx = float(scan_size_x)
        sy = float(scan_size_y)
        base_sample = Sample2D(height=h_mean, scan_size_x=sx, scan_size_y=sy)

    h_std = (
        np.full_like(h_mean, float(sample_std))
        if np.ndim(sample_std) == 0
        else np.ascontiguousarray(np.asarray(sample_std, dtype=np.float64))
    )
    if h_std.shape != h_mean.shape:
        raise ValueError(f"sample_std shape {h_std.shape} != sample_mean shape {h_mean.shape}")

    tw = twin if twin is not None else AFMDigitalTwin.soft_contact()
    cant = tw.cantilever
    tip = tw.tip
    cmod = tw.contact_model
    fb = tw.feedback
    sc = tw.scan

    if isinstance(controls, CBFControlParams):
        cbf = controls
    else:
        c = dict(controls)
        # Allow convenient feedback/scan/cbf overrides in controls dict
        fb_overrides = {
            k: c[k] for k in ("kp", "ki", "kd", "bandwidth_hz", "setpoint_force") if k in c
        }
        if fb_overrides:
            fb = replace(fb, **fb_overrides)
        v_scan = float(c.get("scan_speed", sc.scan_speed))
        mode = str(c.get("controller_mode", "const_fast"))
        cbf = CBFControlParams(
            controller_mode=mode,  # type: ignore[arg-type]
            v_min=float(c.get("v_min", min(v_scan, 2.0e-6))),
            v_max=float(c.get("v_max", v_scan)),
            f_max=float(c.get("f_max", f_max if f_max is not None else 15.0e-9)),
            alpha_down=float(c.get("alpha_down", 0.55)),
            alpha_up=float(c.get("alpha_up", 0.50)),
            gamma_cbf=float(c.get("gamma_cbf", 1.0)),
            tau_brake=float(c.get("tau_brake", 2.0e-4)),
            tau_accel=float(c.get("tau_accel", 1.5e-3)),
            beta_ff=float(c.get("beta_ff", 0.90)),
            beta_lead=float(c.get("beta_lead", 0.85)),
            sigma_gate=float(c.get("sigma_gate", 3.0e-9)),
            scout_first_line=bool(c.get("scout_first_line", True)),
        )
    if f_max is not None:
        cbf = replace(cbf, f_max=float(f_max))

    rng = np.random.default_rng(seed)
    n_runs = max(int(n_mc), 1)
    dx = base_sample.dx

    parachuted_flags = np.zeros(n_runs, dtype=np.float64)
    force_viol_flags = np.zeros(n_runs, dtype=np.float64)
    para_fracs = np.zeros(n_runs, dtype=np.float64)
    rmses = np.zeros(n_runs, dtype=np.float64)
    f_peaks = np.zeros(n_runs, dtype=np.float64)
    phys_times = np.zeros(n_runs, dtype=np.float64)
    slope_ups = np.zeros(n_runs, dtype=np.float64)
    slope_downs = np.zeros(n_runs, dtype=np.float64)
    per_rollout: list[dict[str, float]] = []

    for m in range(n_runs):
        xi = _sample_correlated_gaussian_field(h_mean.shape, corr_length_px, rng)
        h_draw = h_mean + h_std * xi
        samp_m = Sample2D(
            height=h_draw,
            scan_size_x=sx,
            scan_size_y=sy,
            modulus=base_sample.modulus,
            adhesion=base_sample.adhesion,
            viscosity=base_sample.viscosity,
            friction_coeff=base_sample.friction_coeff,
            friction_shear_stress=base_sample.friction_shear_stress,
            name=f"{base_sample.name}_mc{m}",
        )
        sc_m = replace(sc, seed=seed + 1009 * (m + 1), trace_retrace=True)
        res = run_cbf_contact_scan(samp_m, cant, tip, cmod, fb, sc_m, cbf)

        p_frac = float(res.metadata["parachuting_fraction"])
        f_pk = float(res.metadata["peak_force_max"])
        rmse = float(res.metadata["tracking_rmse_vs_convolved"])
        t_phys = float(res.metadata["physical_scan_time_s"])

        parachuted_flags[m] = 1.0 if p_frac > 0.0 else 0.0
        force_viol_flags[m] = 1.0 if f_pk > cbf.f_max else 0.0
        para_fracs[m] = p_frac
        rmses[m] = rmse
        f_peaks[m] = f_pk
        phys_times[m] = t_phys

        # Posterior-ensemble high-quantile slopes (from tip-convolved effective topography)
        h_eff_m = res.convolved_height if res.convolved_height is not None else h_draw
        dh_dx = np.diff(h_eff_m, axis=1) / max(dx, 1e-12)
        slope_ups[m] = float(np.percentile(np.maximum(dh_dx, 0.0), 99.0))
        slope_downs[m] = float(np.percentile(np.maximum(-dh_dx, 0.0), 99.0))

        per_rollout.append(
            {
                "rollout": float(m),
                "parachuting_fraction": p_frac,
                "peak_force_max": f_pk,
                "tracking_rmse_vs_convolved": rmse,
                "physical_scan_time_s": t_phys,
            }
        )

    # Analytical posterior-conservative CBF safe constant-speed ceiling
    q_sp = fb.setpoint_force / cant.k
    e_sat_down = max(q_sp, 1e-12)
    e_max_up = max((cbf.f_max - fb.setpoint_force) / cant.k, 1e-12)
    omega_c = 2.0 * math.pi * fb.bandwidth_hz
    ki_eff = min(fb.ki, 0.75 * omega_c)

    s_up_95 = float(np.percentile(slope_ups, 95))
    s_down_95 = float(np.percentile(slope_downs, 95))
    v_down_ceil = (ki_eff * cbf.alpha_down * e_sat_down) / max(s_down_95, 1e-9)
    v_up_ceil = (ki_eff * cbf.alpha_up * e_max_up) / max(s_up_95, 1e-9)
    v_safe_ceil = min(v_down_ceil, v_up_ceil)

    p_para = float(np.mean(parachuted_flags))
    p_fviol = float(np.mean(force_viol_flags))
    if p_para == 0.0 and p_fviol == 0.0:
        rec = "SAFE_EXECUTE"
    elif cbf.controller_mode in ("const_fast", "const_slow", "reactive_adaptive"):
        rec = "ENABLE_CBF_PRESHAPING"
    else:
        rec = "REDUCE_SPEED_TO_CBF_CEILING"

    elapsed = time.perf_counter() - t0
    return ScanRiskReport(
        p_parachuting=p_para,
        p_force_violation=p_fviol,
        tracking_rmse_mean=float(np.mean(rmses)),
        tracking_rmse_std=float(np.std(rmses)),
        tracking_rmse_p95=float(np.percentile(rmses, 95)),
        parachuting_fraction_mean=float(np.mean(para_fracs)),
        parachuting_fraction_p95=float(np.percentile(para_fracs, 95)),
        peak_force_mean=float(np.mean(f_peaks)),
        peak_force_p95=float(np.percentile(f_peaks, 95)),
        peak_force_max=float(np.max(f_peaks)),
        cbf_safe_speed_ceiling_m_s=float(v_safe_ceil),
        cbf_down_ceiling_m_s=float(v_down_ceil),
        cbf_up_ceiling_m_s=float(v_up_ceil),
        slope_down_p95=s_down_95,
        slope_up_p95=s_up_95,
        physical_scan_time_mean_s=float(np.mean(phys_times)),
        n_mc=n_runs,
        f_max=float(cbf.f_max),
        controller_mode=cbf.controller_mode,
        recommended_action=rec,
        wall_time_s=elapsed,
        per_rollout=per_rollout,
    )
