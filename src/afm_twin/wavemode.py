"""First-Principles Nanosurf DriveAFM WaveMode (Off-Resonance Photothermal Force-Curve)
2D AFM Physics Engine (Numba-JIT).

Physical model (CleanDrive photothermal off-resonance excitation, f_wave << f0):
    m * z_rel'' + (m * omega0 / Q) * z_rel' + k * z_rel
        = k * A_wave * cos(omega_w * t) + F_ts(z_c + z_rel - h_eff, z_rel') + F_th(t)

Unlike resonant AC tapping (f_d = f0 ~ 350 kHz), DriveAFM WaveMode modulates the cantilever
off-resonance (f_wave ~ 10 kHz << f0), executing a complete approach-indent-retract
force-distance curve at every cycle and feeding back directly on peak repulsive force F_sp
(e.g. 0.45-0.54 nN on the Nanosurf DriveAFM WM0.3PTD dataset).

Two verified backends:
- `quasistatic`: Exact per-cycle equilibrium approach/retract force-distance curve
  (Hertz/DMT/JKR + Kelvin-Voigt/SLS viscoelasticity) with experimental retract-curve
  DMT modulus, adhesion, deformation, and hysteresis dissipation extraction (>100k px/s).
- `ode_direct`: Full-time Float64 dynamic cantilever ODE RK4 (capturing dynamic snap-in,
  peak force, pull-off, and 352 kHz post-pull-off cantilever ringing!) with exact parity
  against `quasistatic` in the adiabatic limit f_wave << f0.
"""

from __future__ import annotations

import math
import time

import numpy as np
from numba import njit, prange

from .contact import solve_contact_equilibrium
from .forces import (
    MODEL_HERTZ,
    VISC_KELVIN_VOIGT,
    VISC_SLS,
    advance_sls_state,
    model_name_to_code,
    tip_sample_force_step,
    visc_name_to_code,
)
from .instrument import (
    adaptive_speed_update,
    bilinear_sample,
    causal_memory_slope,
    causal_signed_slopes_and_ff,
    cbf_adaptive_speed_update,
    convolve_tip_2d,
    pid_piezo_step,
    thermal_deflection_noise_std,
)
from .params import (
    K_BOLTZMANN,
    CantileverParams,
    ContactModelParams,
    FeedbackParams,
    ForceCurveResult,
    Sample2D,
    ScanParams,
    ScanResult,
    TipParams,
)


@njit(cache=True, fastmath=False)
def _extract_dmt_modulus_from_retract(
    z_tip_ret: np.ndarray,
    f_ret: np.ndarray,
    n_ret: int,
    f_peak: float,
    f_min: float,
    R: float,
) -> tuple[float, float]:
    """Experimental DMT modulus & deformation extraction purely from measured retract curve.

    Uses linear least squares of y = (F - F_min)^(2/3) vs z_tip on repulsive retract points
    between 15% and 90% of (F_peak - F_min), where:
        (F - F_min)^(2/3) = ((4/3) * E* * sqrt(R))^(2/3) * (z_contact - z_tip)
    Invariant to unknown true surface height h_eff!

    Returns:
        (E_star_est [Pa], deformation_est [m])
    """
    span_f = f_peak - f_min
    if span_f <= 1e-13 or f_peak <= 0.0 or n_ret < 3:
        return 0.0, 0.0

    # Find peak index (minimum z_tip) and pull-off index (minimum force after peak)
    idx_peak = 0
    f_hi = -1e30
    for i in range(n_ret):
        if f_ret[i] > f_hi:
            f_hi = f_ret[i]
            idx_peak = i

    idx_pull = idx_peak
    f_lo = f_ret[idx_peak]
    for i in range(idx_peak, n_ret):
        if f_ret[i] <= f_lo:
            f_lo = f_ret[i]
            idx_pull = i

    delta_meas = z_tip_ret[idx_pull] - z_tip_ret[idx_peak]
    if delta_meas < 0.0:
        delta_meas = 0.0

    # Linear regression on retract segment [idx_peak .. idx_pull]
    f_lo_cut = f_lo + 0.15 * (f_hi - f_lo)
    f_hi_cut = f_lo + 0.92 * (f_hi - f_lo)
    sum_x = 0.0
    sum_y = 0.0
    sum_xx = 0.0
    sum_xy = 0.0
    count = 0

    for i in range(idx_peak, idx_pull + 1):
        fi = f_ret[i]
        if fi >= f_lo_cut and fi <= f_hi_cut:
            xi = z_tip_ret[i]
            yi = (fi - f_lo) ** (2.0 / 3.0)
            sum_x += xi
            sum_y += yi
            sum_xx += xi * xi
            sum_xy += xi * yi
            count += 1

    if count >= 2:
        denom = count * sum_xx - sum_x * sum_x
        if denom > 1e-34:
            slope = -(count * sum_xy - sum_x * sum_y) / denom
            if slope > 0.0:
                e_est = (0.75 / math.sqrt(R)) * (slope**1.5)
                return e_est, delta_meas

    # Fallback: 2-point peak-to-pull-off DMT estimate
    if delta_meas > 1e-13:
        e_est = (0.75 * max(f_hi - f_lo, 0.0)) / (math.sqrt(R) * (delta_meas**1.5))
        return e_est, delta_meas
    return 0.0, delta_meas


@njit(cache=True, fastmath=False)
def _wavemode_cycle_quasistatic(
    z_c: float,
    h_eff: float,
    A_wave: float,
    f_wave: float,
    n_samples: int,
    k: float,
    R: float,
    E_star: float,
    w: float,
    eta: float,
    a0: float,
    model_code: int,
    visc_code: int,
    sls_ratio: float,
    include_vdw: bool,
) -> tuple[float, float, float, float, float, float, float, bool]:
    """Execute one complete off-resonance sinusoidal WaveMode force-distance cycle.

    Returns:
        (f_peak [N], f_min [N], adhesion [N], deformation [m], E_est [Pa], E_diss [J/cyc],
         baseline_defl [m], contacted)
    """
    n_half = n_samples // 2
    if n_half < 6:
        n_half = 6
    n_tot = 2 * n_half
    dt_step = (1.0 / f_wave) / n_tot
    d_onset = a0 if (model_code != MODEL_HERTZ or (include_vdw and w > 0.0)) else 0.0
    f_adh_ref = (2.0 * math.pi * R * w) if (w > 0.0 and model_code != MODEL_HERTZ) else 0.0

    z_tip_ret = np.empty(n_half + 2, dtype=np.float64)
    f_ret = np.empty(n_half + 2, dtype=np.float64)
    n_ret_pts = 0

    in_contact = False
    contacted = False
    delta_prev = 0.0
    delta_v = 0.0
    f_peak = -1e30
    f_min = 1e30
    work_diss = 0.0
    z_tip_prev = z_c + A_wave
    z_base_prev = z_c + A_wave
    f_prev = 0.0
    bl_sum = 0.0
    bl_cnt = 0

    for i in range(n_tot + 1):
        phase_frac = float(i) / float(n_tot)
        theta = 2.0 * math.pi * phase_frac
        z_base = z_c + A_wave * math.cos(theta)
        was_in_contact = in_contact

        # Exact coupled implicit Kelvin-Voigt contact balance with viscous damping guard:
        # F_el(delta) + (k + c_v/dt)*delta = k*delta0 + (c_v/dt)*delta_prev
        if (
            visc_code == VISC_KELVIN_VOIGT
            and was_in_contact
            and delta_prev > 0.0
            and eta > 0.0
            and i > 0
        ):
            c_v_dt = eta * math.sqrt(R * delta_prev) / dt_step
            k_eff = k + c_v_dt
            delta0 = h_eff + d_onset - z_base
            delta0_eff = (k * delta0 + c_v_dt * delta_prev) / k_eff
            z_base_eff = h_eff + d_onset - delta0_eff
            _, f_eq, d_eq, _, in_contact = solve_contact_equilibrium(
                z_base_eff, h_eff, k_eff, R, E_star, w, a0, model_code, include_vdw, True
            )
            delta_now = max(d_onset - d_eq, 0.0) if in_contact else 0.0
            f_visc = c_v_dt * (delta_now - delta_prev) if in_contact else 0.0
            # Implicit viscoelastic damping guard: |f_visc| <= 0.8 * max(|f_eq| + f_adh, 1e-11)
            f_cap = 0.8 * max(abs(f_eq) + f_adh_ref, 1e-11)
            if f_visc > f_cap:
                f_visc = f_cap
            elif f_visc < -f_cap:
                f_visc = -f_cap
            f_tot = f_eq + f_visc
            z_tip = (h_eff + d_onset - delta_now) if in_contact else (z_base + f_eq / k)
        else:
            q_eq, f_eq, d_eq, _, in_contact = solve_contact_equilibrium(
                z_base, h_eff, k, R, E_star, w, a0, model_code, include_vdw, in_contact
            )
            delta_now = max(d_onset - d_eq, 0.0) if in_contact else 0.0
            f_visc = 0.0
            if visc_code == VISC_SLS:
                if in_contact and delta_now > 0.0 and eta > 0.0:
                    e1 = sls_ratio * E_star
                    f_visc = (4.0 / 3.0) * e1 * math.sqrt(R * delta_now) * (delta_now - delta_v)
                    delta_v = advance_sls_state(
                        delta_v, delta_now, True, dt_step, E_star, eta, sls_ratio
                    )
                else:
                    delta_v = advance_sls_state(delta_v, 0.0, False, dt_step, E_star, eta, sls_ratio)
            f_tot = f_eq + f_visc
            z_tip = (h_eff + d_onset - delta_now) if in_contact else (z_base + q_eq)

        # Accumulate DriveAFM retracted baseline phase window [0.929..1.0] U [0..0.229]
        if phase_frac >= 0.929 or phase_frac <= 0.229:
            bl_sum += f_tot / k
            bl_cnt += 1

        # Refine exact retract pull-off point when detaching between z_base_prev and z_base
        if was_in_contact and (not in_contact) and i > n_half:
            lo_z = z_base_prev
            hi_z = z_base
            q_po = 0.0
            f_po = f_prev
            z_po = lo_z
            for _ in range(10):
                mid_z = 0.5 * (lo_z + hi_z)
                qm, fm, _, _, icm = solve_contact_equilibrium(
                    mid_z, h_eff, k, R, E_star, w, a0, model_code, include_vdw, True
                )
                if icm:
                    lo_z = mid_z
                    q_po = qm
                    f_po = fm
                    z_po = mid_z + q_po
                else:
                    hi_z = mid_z
            if f_po < f_min:
                f_min = f_po
            if n_ret_pts < n_half + 2:
                z_tip_ret[n_ret_pts] = z_po
                f_ret[n_ret_pts] = f_po
                n_ret_pts += 1

        if in_contact:
            contacted = True
        delta_prev = delta_now

        if f_tot > f_peak:
            f_peak = f_tot
        if f_tot < f_min:
            f_min = f_tot

        if i > 0:
            # Hysteresis dissipation work = -integral F_ts dz_tip over closed cycle
            work_diss -= 0.5 * (f_prev + f_tot) * (z_tip - z_tip_prev)

        if i >= n_half and n_ret_pts < n_half + 2:
            z_tip_ret[n_ret_pts] = z_tip
            f_ret[n_ret_pts] = f_tot
            n_ret_pts += 1

        z_tip_prev = z_tip
        z_base_prev = z_base
        f_prev = f_tot

    adhesion = max(-f_min, 0.0) if contacted else 0.0
    e_est, delta_est = _extract_dmt_modulus_from_retract(
        z_tip_ret, f_ret, n_ret_pts, f_peak, f_min, R
    )
    bl_defl = bl_sum / float(bl_cnt) if bl_cnt > 0 else 0.0
    return f_peak, f_min, adhesion, delta_est, e_est, work_diss, bl_defl, contacted


@njit(cache=True, fastmath=False)
def _wavemode_cycle_ode_kernel(
    z_c: float,
    h_eff: float,
    A_wave: float,
    f_wave: float,
    omega0: float,
    Q: float,
    k: float,
    R: float,
    E_star: float,
    w: float,
    eta: float,
    a0: float,
    model_code: int,
    visc_code: int,
    sls_ratio: float,
    include_vdw: bool,
    sigma_F_th: float,
    n_steps: int,
    record_waveform: bool,
    photodiode_lp_hz: float = 100e3,
    include_squeeze_film: bool = False,
) -> tuple[
    float,
    float,
    float,
    float,
    float,
    float,
    float,
    float,
    bool,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Full-time Float64 dynamic cantilever ODE for one CleanDrive photothermal WaveMode cycle.

    Captures dynamic snap-in, elastic+viscoelastic indentation, optional hydrodynamic air
    squeeze-film drag, pull-off, 100 kHz photodiode LP separation (F_meas_lp vs raw true F_ts),
    40 Hz retracted baseline sample, and post-pull-off free cantilever ringing at f0 (~350 kHz).
    """
    omega_w = 2.0 * math.pi * f_wave
    T_w = 1.0 / f_wave
    dt = T_w / n_steps
    w0_2 = omega0 * omega0
    damp = omega0 / Q
    inv_k = 1.0 / k
    r_w = omega_w / omega0
    free_gain = 1.0 / math.hypot(1.0 - r_w * r_w, r_w / Q)
    free_phi = math.atan2(r_w / Q, 1.0 - r_w * r_w)
    # 100 kHz photodiode LP filter alpha separating F_meas from 352 kHz ringing
    alpha_lp = (
        1.0 - math.exp(-2.0 * math.pi * photodiode_lp_hz * dt)
        if photodiode_lp_hz > 0.0
        else 1.0
    )
    # Hydrodynamic squeeze-film coefficient 6 * pi * mu_air * R^2
    sq_coeff = 6.0 * math.pi * 1.85e-5 * R * R if include_squeeze_film else 0.0

    z_rel = A_wave * free_gain * math.cos(-free_phi)
    v_rel = -A_wave * free_gain * omega_w * math.sin(-free_phi)
    t = 0.0
    in_contact = False
    contacted = False
    delta_v = 0.0
    is_sls = visc_code == VISC_SLS and eta > 0.0 and sls_ratio > 0.0 and E_star > 0.0
    inv_tau_sls = (sls_ratio * E_star) / eta if is_sls else 0.0

    rec_len = n_steps + 1 if record_waveform else 1
    t_arr = np.empty(rec_len, dtype=np.float64)
    zbase_arr = np.empty(rec_len, dtype=np.float64)
    ztip_arr = np.empty(rec_len, dtype=np.float64)
    f_arr = np.empty(rec_len, dtype=np.float64)

    n_half = n_steps // 2
    z_tip_ret = np.empty(n_steps - n_half + 1, dtype=np.float64)
    f_ret = np.empty(n_steps - n_half + 1, dtype=np.float64)

    f_peak = -1e30
    f_min = 1e30
    f_ts_peak = -1e30
    f_lp = 0.0
    work_diss = 0.0
    bl_sum = 0.0
    bl_cnt = 0

    for step in range(n_steps):
        phase_frac = float(step) / float(n_steps)
        z_free_now = A_wave * free_gain * math.cos(omega_w * t - free_phi)
        f_meas_now = k * (z_rel - z_free_now)
        if record_waveform:
            t_arr[step] = t
            zbase_arr[step] = z_c + z_free_now
            ztip_arr[step] = z_c + z_rel
            f_arr[step] = f_meas_now
        if phase_frac >= 0.929 or phase_frac <= 0.229:
            bl_sum += z_rel - z_free_now
            bl_cnt += 1

        # Adaptive contact sub-stepping for stiff silicon / soft DriveAFM probe stability
        d_now = (z_c + z_rel) - h_eff
        n_sub = 1
        if d_now < a0 + 3.0e-9 or (d_now + v_rel * dt) < a0 + 2.0e-9:
            delta_est = max(a0 - min(d_now, d_now + v_rel * dt), 0.2e-9)
            k_loc = 2.0 * E_star * math.sqrt(R * delta_est)
            omega_loc = omega0 * math.sqrt(1.0 + k_loc / k)
            req = int(math.ceil(omega_loc * dt / 0.12))
            if req > 1:
                n_sub = req if req <= 64 else 64

        h = dt / n_sub
        f_th = sigma_F_th * np.random.standard_normal() if sigma_F_th > 0.0 else 0.0

        for _ in range(n_sub):
            # Stage 1
            f1_ts, _, ic1, d1_eff = tip_sample_force_step(
                z_c + z_rel - h_eff,
                v_rel,
                R,
                E_star,
                w,
                eta,
                a0,
                model_code,
                visc_code,
                sls_ratio,
                include_vdw,
                in_contact,
                delta_v,
            )
            f1_sq = -(sq_coeff / max(z_c + z_rel - h_eff, 1.0e-9)) * v_rel if sq_coeff > 0.0 else 0.0
            a1 = w0_2 * (A_wave * math.cos(omega_w * t) + (f1_ts + f1_sq + f_th) * inv_k - z_rel) - damp * v_rel
            k1_dv = ((d1_eff if ic1 else 0.0) - delta_v) * inv_tau_sls if is_sls else 0.0

            # Stage 2
            zr2 = z_rel + 0.5 * h * v_rel
            vr2 = v_rel + 0.5 * h * a1
            dv2 = delta_v + 0.5 * h * k1_dv
            t2 = t + 0.5 * h
            f2_ts, _, ic2, d2_eff = tip_sample_force_step(
                z_c + zr2 - h_eff,
                vr2,
                R,
                E_star,
                w,
                eta,
                a0,
                model_code,
                visc_code,
                sls_ratio,
                include_vdw,
                ic1,
                dv2,
            )
            f2_sq = -(sq_coeff / max(z_c + zr2 - h_eff, 1.0e-9)) * vr2 if sq_coeff > 0.0 else 0.0
            a2 = w0_2 * (A_wave * math.cos(omega_w * t2) + (f2_ts + f2_sq + f_th) * inv_k - zr2) - damp * vr2
            k2_dv = ((d2_eff if ic2 else 0.0) - dv2) * inv_tau_sls if is_sls else 0.0

            # Stage 3
            zr3 = z_rel + 0.5 * h * vr2
            vr3 = v_rel + 0.5 * h * a2
            dv3 = delta_v + 0.5 * h * k2_dv
            f3_ts, _, ic3, d3_eff = tip_sample_force_step(
                z_c + zr3 - h_eff,
                vr3,
                R,
                E_star,
                w,
                eta,
                a0,
                model_code,
                visc_code,
                sls_ratio,
                include_vdw,
                ic2,
                dv3,
            )
            f3_sq = -(sq_coeff / max(z_c + zr3 - h_eff, 1.0e-9)) * vr3 if sq_coeff > 0.0 else 0.0
            a3 = w0_2 * (A_wave * math.cos(omega_w * t2) + (f3_ts + f3_sq + f_th) * inv_k - zr3) - damp * vr3
            k3_dv = ((d3_eff if ic3 else 0.0) - dv3) * inv_tau_sls if is_sls else 0.0

            # Stage 4
            zr4 = z_rel + h * vr3
            vr4 = v_rel + h * a3
            dv4 = delta_v + h * k3_dv
            t4 = t + h
            f4_ts, _, ic4, d4_eff = tip_sample_force_step(
                z_c + zr4 - h_eff,
                vr4,
                R,
                E_star,
                w,
                eta,
                a0,
                model_code,
                visc_code,
                sls_ratio,
                include_vdw,
                ic3,
                dv4,
            )
            f4_sq = -(sq_coeff / max(z_c + zr4 - h_eff, 1.0e-9)) * vr4 if sq_coeff > 0.0 else 0.0
            a4 = w0_2 * (A_wave * math.cos(omega_w * t4) + (f4_ts + f4_sq + f_th) * inv_k - zr4) - damp * vr4
            if f1_ts > f_ts_peak:
                f_ts_peak = f1_ts
            if f4_ts > f_ts_peak:
                f_ts_peak = f4_ts
            k4_dv = ((d4_eff if ic4 else 0.0) - dv4) * inv_tau_sls if is_sls else 0.0

            work_diss -= (h / 6.0) * (f1_ts * v_rel + 2.0 * f2_ts * vr2 + 2.0 * f3_ts * vr3 + f4_ts * vr4)
            z_rel += (h / 6.0) * (v_rel + 2.0 * vr2 + 2.0 * vr3 + vr4)
            v_rel += (h / 6.0) * (a1 + 2.0 * a2 + 2.0 * a3 + a4)
            if is_sls:
                if inv_tau_sls * h <= 0.5:
                    delta_v += (h / 6.0) * (k1_dv + 2.0 * k2_dv + 2.0 * k3_dv + k4_dv)
                else:
                    delta_v = advance_sls_state(delta_v, d4_eff, ic4, h, E_star, eta, sls_ratio)
            in_contact = ic4
            if in_contact:
                contacted = True
            t = t4

        # Optical-lever measured cantilever deflection force F_meas = k * (z_rel - z_free)
        # 100 kHz photodiode LP separates F_meas_lp from 352 kHz post-pull-off ringing!
        z_free_end = A_wave * free_gain * math.cos(omega_w * t - free_phi)
        f_meas_end = k * (z_rel - z_free_end)
        f_lp = f_lp + alpha_lp * (f_meas_end - f_lp)
        if in_contact:
            if f_lp > f_peak:
                f_peak = f_lp
            if f_lp < f_min:
                f_min = f_lp

        if step >= n_half:
            idx_r = step - n_half
            z_tip_ret[idx_r] = z_c + z_rel
            f_ret[idx_r] = f_lp

    if not contacted:
        f_peak = 0.0
        f_min = 0.0
        f_ts_peak = 0.0

    z_free_fin = A_wave * free_gain * math.cos(omega_w * t - free_phi)
    f_fin = k * (z_rel - z_free_fin)
    f_lp = f_lp + alpha_lp * (f_fin - f_lp)
    if record_waveform:
        t_arr[n_steps] = t
        zbase_arr[n_steps] = z_c + z_free_fin
        ztip_arr[n_steps] = z_c + z_rel
        f_arr[n_steps] = f_fin
    z_tip_ret[n_steps - n_half] = z_c + z_rel
    f_ret[n_steps - n_half] = f_lp

    adhesion = max(-f_min, 0.0) if contacted else 0.0
    e_est, delta_est = _extract_dmt_modulus_from_retract(
        z_tip_ret, f_ret, n_steps - n_half + 1, f_peak, f_min, R
    )
    bl_defl = bl_sum / float(bl_cnt) if bl_cnt > 0 else 0.0
    return (
        f_peak,
        f_min,
        adhesion,
        delta_est,
        e_est,
        work_diss,
        bl_defl,
        f_ts_peak,
        contacted,
        t_arr,
        zbase_arr,
        ztip_arr,
        f_arr,
    )


@njit(cache=True, fastmath=False)
def _scan_wavemode_quasistatic_kernel(
    h_eff: np.ndarray,
    modulus: np.ndarray,
    adhesion: np.ndarray,
    viscosity: np.ndarray,
    dx: float,
    dy: float,
    scan_speed: float,
    trace_retrace: bool,
    k: float,
    R: float,
    a0: float,
    model_code: int,
    visc_code: int,
    sls_ratio: float,
    include_vdw: bool,
    A_wave: float,
    f_wave: float,
    n_wave_samples: int,
    kp: float,
    ki: float,
    kd: float,
    omega_c: float,
    piezo_order: int,
    piezo_zeta: float,
    creep_alpha: float,
    creep_tau: float,
    f_sp: float,
    z_min: float,
    z_max: float,
    drift_vx: float,
    drift_vy: float,
    drift_vz: float,
    noise_tr: np.ndarray,
    noise_rt: np.ndarray,
    substeps: int,
    adaptive_speed: bool,
    v_min: float,
    v_max: float,
    err_ref: float,
    slope_ref: float,
    slew_tau: float,
    use_line_mem: bool,
    lookahead_px: int,
    midpoint_sampling: bool,
    baseline_bw_hz: float,
    use_cbf: bool,
    cbf_gamma: float,
    cbf_alpha_down: float,
    cbf_e_max_ratio: float,
    cbf_ff_gain: float,
    cbf_innov_ref: float,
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
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    int,
    float,
]:
    """Full 2D DriveAFM WaveMode scan (quasistatic force-curve per substep + optional adaptive v(x))."""
    ny, nx = h_eff.shape
    tr_h = np.empty((ny, nx), dtype=np.float64)
    rt_h = np.empty((ny, nx), dtype=np.float64)
    tr_err = np.empty((ny, nx), dtype=np.float64)
    rt_err = np.empty((ny, nx), dtype=np.float64)
    tr_fpk = np.empty((ny, nx), dtype=np.float64)
    rt_fpk = np.empty((ny, nx), dtype=np.float64)
    tr_fmn = np.empty((ny, nx), dtype=np.float64)
    rt_fmn = np.empty((ny, nx), dtype=np.float64)
    tr_adh = np.empty((ny, nx), dtype=np.float64)
    rt_adh = np.empty((ny, nx), dtype=np.float64)
    tr_mod = np.empty((ny, nx), dtype=np.float64)
    rt_mod = np.empty((ny, nx), dtype=np.float64)
    tr_def = np.empty((ny, nx), dtype=np.float64)
    rt_def = np.empty((ny, nx), dtype=np.float64)
    tr_ed = np.empty((ny, nx), dtype=np.float64)
    rt_ed = np.empty((ny, nx), dtype=np.float64)
    tr_bl = np.empty((ny, nx), dtype=np.float64)
    rt_bl = np.empty((ny, nx), dtype=np.float64)
    tr_spd = np.empty((ny, nx), dtype=np.float64)
    rt_spd = np.empty((ny, nx), dtype=np.float64)

    q_sp = f_sp / k
    e_sat_down = max(q_sp, 1e-10)
    e_max_up = max(cbf_e_max_ratio * q_sp, 1e-10)
    bl_state = 0.0
    rho_line = 0.85
    E0 = modulus[0, 0]
    w0 = adhesion[0, 0]
    f_adh0 = (2.0 * math.pi * R * w0) if model_code != MODEL_HERTZ else 0.0
    delta_init = (max(f_sp + f_adh0, 0.0) / max((4.0 / 3.0) * E0 * math.sqrt(R), 1e-30)) ** (2.0 / 3.0)
    d_onset = a0 if (model_code != MODEL_HERTZ or (include_vdw and w0 > 0.0)) else 0.0

    # At peak force (theta=pi): z_base_min = z_p - A_wave -> equilibrium z_p0 = h0 + A_wave + d_onset - delta - q_sp
    z_p0 = h_eff[0, 0] + A_wave + d_onset - delta_init - q_sp
    z_p = z_p0
    v_p = 0.0
    integ = z_p0
    prev_err = 0.0
    d_filt = 0.0
    z_creep = 0.0
    t_sim = 0.0
    parachute_count = 0
    v_curr = v_min if adaptive_speed else scan_speed
    dx_sub = dx / substeps
    z_p_prev = z_p0
    prev_trace_row = np.zeros(nx, dtype=np.float64)

    for y in range(ny):
        # Trace: x = 0 -> nx-1
        for x in range(nx):
            fpk_px = -1e30
            fmn_px = 1e30
            adh_last = 0.0
            mod_last = 0.0
            def_last = 0.0
            ed_last = 0.0
            err_last = 0.0
            para_px = False
            x_prev_px = float(x - 1) if x > 0 else 0.0

            mem_s = 0.0
            s_up = 0.0
            s_down = 0.0
            u_ff = 0.0
            if adaptive_speed:
                if use_cbf:
                    h_cur_est = z_p - A_wave + q_sp - d_onset
                    s_up, s_down, u_ff, rho_line = causal_signed_slopes_and_ff(
                        prev_trace_row,
                        y > 0 and use_line_mem,
                        x,
                        1,
                        v_curr,
                        slew_tau,
                        dx,
                        h_cur_est,
                        rho_line,
                        cbf_ff_gain,
                        cbf_innov_ref,
                    )
                elif use_line_mem:
                    mem_s = causal_memory_slope(prev_trace_row, y > 0, x, 1, lookahead_px, dx)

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

                z_actual = z_p + z_creep
                fpk, fmn, adh, dfm, e_est, ediss, bl_cyc, contacted = _wavemode_cycle_quasistatic(
                    z_actual,
                    h_loc,
                    A_wave,
                    f_wave,
                    n_wave_samples,
                    k,
                    R,
                    E_loc,
                    w_loc,
                    eta_loc,
                    a0,
                    model_code,
                    visc_code,
                    sls_ratio,
                    include_vdw,
                )
                alpha_bl = 1.0 - math.exp(-2.0 * math.pi * baseline_bw_hz * dt) if baseline_bw_hz > 0.0 else 0.0
                bl_state = bl_state + alpha_bl * (bl_cyc - bl_state)

                q_pk_meas = (fpk / k) + (noise_tr[y, x] if s == substeps - 1 else 0.0)
                err = q_pk_meas - q_sp
                is_para = (not contacted) or (fpk <= 0.1 * f_sp)
                if is_para:
                    para_px = True
                if fpk > fpk_px:
                    fpk_px = fpk
                if fmn < fmn_px:
                    fmn_px = fmn

                adh_last = adh
                mod_last = e_est
                def_last = dfm
                ed_last = ediss
                err_last = err

                loc_gain = 1.0 if contacted else 0.0
                z_eng = h_loc + A_wave + d_onset - z_creep
                z_p_before = z_p
                integ, prev_err, d_filt, z_p, v_p, z_creep = pid_piezo_step(
                    err,
                    loc_gain,
                    z_eng,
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
                    u_ff,
                )

                if adaptive_speed:
                    abs_slp = abs(z_p - z_p_before) / max(dx_sub, 1e-12)
                    if use_cbf:
                        v_curr = cbf_adaptive_speed_update(
                            v_curr,
                            err,
                            abs_slp,
                            s_up,
                            s_down,
                            is_para,
                            dt,
                            ki,
                            e_sat_down,
                            e_max_up,
                            cbf_gamma,
                            cbf_alpha_down,
                            v_min,
                            v_max,
                            err_ref,
                            slope_ref,
                            slew_tau,
                        )
                    else:
                        v_curr = adaptive_speed_update(
                            v_curr,
                            abs(err),
                            abs_slp,
                            mem_s,
                            is_para,
                            dt,
                            v_min,
                            v_max,
                            err_ref,
                            slope_ref,
                            slew_tau,
                        )
                z_p_prev = z_p

            h_meas = z_p - A_wave + q_sp - d_onset
            tr_h[y, x] = h_meas
            tr_err[y, x] = err_last
            tr_fpk[y, x] = fpk_px
            tr_fmn[y, x] = fmn_px
            tr_adh[y, x] = adh_last
            tr_mod[y, x] = mod_last
            tr_def[y, x] = def_last
            tr_ed[y, x] = ed_last
            tr_bl[y, x] = bl_state
            tr_spd[y, x] = v_curr
            if para_px:
                parachute_count += 1

        for x in range(nx):
            prev_trace_row[x] = tr_h[y, x]

        # Retrace: x = nx-1 -> 0
        if trace_retrace:
            for xi in range(nx):
                x = nx - 1 - xi
                fpk_px = -1e30
                fmn_px = 1e30
                adh_last = 0.0
                mod_last = 0.0
                def_last = 0.0
                ed_last = 0.0
                err_last = 0.0
                x_prev_px = float(x + 1) if xi > 0 else float(nx - 1)

                mem_s = 0.0
                s_up = 0.0
                s_down = 0.0
                u_ff = 0.0
                if adaptive_speed:
                    if use_cbf:
                        h_cur_est = z_p - A_wave + q_sp - d_onset
                        s_up, s_down, u_ff, rho_line = causal_signed_slopes_and_ff(
                            prev_trace_row,
                            use_line_mem,
                            x,
                            -1,
                            v_curr,
                            slew_tau,
                            dx,
                            h_cur_est,
                            rho_line,
                            cbf_ff_gain,
                            cbf_innov_ref,
                        )
                    elif use_line_mem:
                        mem_s = causal_memory_slope(prev_trace_row, True, x, -1, lookahead_px, dx)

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

                    z_actual = z_p + z_creep
                    fpk, fmn, adh, dfm, e_est, ediss, bl_cyc, contacted = _wavemode_cycle_quasistatic(
                        z_actual,
                        h_loc,
                        A_wave,
                        f_wave,
                        n_wave_samples,
                        k,
                        R,
                        E_loc,
                        w_loc,
                        eta_loc,
                        a0,
                        model_code,
                        visc_code,
                        sls_ratio,
                        include_vdw,
                    )
                    alpha_bl = (
                        1.0 - math.exp(-2.0 * math.pi * baseline_bw_hz * dt)
                        if baseline_bw_hz > 0.0
                        else 0.0
                    )
                    bl_state = bl_state + alpha_bl * (bl_cyc - bl_state)

                    q_pk_meas = (fpk / k) + (noise_rt[y, x] if s == substeps - 1 else 0.0)
                    err = q_pk_meas - q_sp
                    is_para = (not contacted) or (fpk <= 0.1 * f_sp)
                    if fpk > fpk_px:
                        fpk_px = fpk
                    if fmn < fmn_px:
                        fmn_px = fmn

                    adh_last = adh
                    mod_last = e_est
                    def_last = dfm
                    ed_last = ediss
                    err_last = err

                    loc_gain = 1.0 if contacted else 0.0
                    z_eng = h_loc + A_wave + d_onset - z_creep
                    z_p_before = z_p
                    integ, prev_err, d_filt, z_p, v_p, z_creep = pid_piezo_step(
                        err,
                        loc_gain,
                        z_eng,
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
                        u_ff,
                    )

                    if adaptive_speed:
                        abs_slp = abs(z_p - z_p_before) / max(dx_sub, 1e-12)
                        if use_cbf:
                            v_curr = cbf_adaptive_speed_update(
                                v_curr,
                                err,
                                abs_slp,
                                s_up,
                                s_down,
                                is_para,
                                dt,
                                ki,
                                e_sat_down,
                                e_max_up,
                                cbf_gamma,
                                cbf_alpha_down,
                                v_min,
                                v_max,
                                err_ref,
                                slope_ref,
                                slew_tau,
                            )
                        else:
                            v_curr = adaptive_speed_update(
                                v_curr,
                                abs(err),
                                abs_slp,
                                mem_s,
                                is_para,
                                dt,
                                v_min,
                                v_max,
                                err_ref,
                                slope_ref,
                                slew_tau,
                            )
                    z_p_prev = z_p

                rt_h[y, x] = z_p - A_wave + q_sp - d_onset
                rt_err[y, x] = err_last
                rt_fpk[y, x] = fpk_px
                rt_fmn[y, x] = fmn_px
                rt_adh[y, x] = adh_last
                rt_mod[y, x] = mod_last
                rt_def[y, x] = def_last
                rt_ed[y, x] = ed_last
                rt_bl[y, x] = bl_state
                rt_spd[y, x] = v_curr

    _ = z_p_prev
    return (
        tr_h,
        rt_h,
        tr_err,
        rt_err,
        tr_fpk,
        rt_fpk,
        tr_fmn,
        rt_fmn,
        tr_adh,
        rt_adh,
        tr_mod,
        rt_mod,
        tr_def,
        rt_def,
        tr_ed,
        rt_ed,
        tr_bl,
        rt_bl,
        tr_spd,
        rt_spd,
        parachute_count,
        t_sim,
    )


@njit(parallel=True, cache=True, fastmath=False)
def _scan_wavemode_ode_2d_kernel(
    h_eff: np.ndarray,
    modulus: np.ndarray,
    adhesion: np.ndarray,
    viscosity: np.ndarray,
    dx: float,
    dy: float,
    scan_speed: float,
    trace_retrace: bool,
    omega0: float,
    Q: float,
    k: float,
    R: float,
    a0: float,
    model_code: int,
    visc_code: int,
    sls_ratio: float,
    include_vdw: bool,
    sigma_F_th: float,
    A_wave: float,
    f_wave: float,
    ode_steps_per_wave: int,
    kp: float,
    ki: float,
    kd: float,
    omega_c: float,
    piezo_order: int,
    piezo_zeta: float,
    creep_alpha: float,
    creep_tau: float,
    f_sp: float,
    z_min: float,
    z_max: float,
    drift_vx: float,
    drift_vy: float,
    drift_vz: float,
    noise_tr: np.ndarray,
    noise_rt: np.ndarray,
    substeps: int,
    adaptive_speed: bool,
    v_min: float,
    v_max: float,
    err_ref: float,
    slope_ref: float,
    slew_tau: float,
    midpoint_sampling: bool,
    baseline_bw_hz: float,
    photodiode_lp_hz: float,
    include_squeeze_film: bool,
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
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Row-parallel 2D DriveAFM WaveMode scan using full dynamic cantilever ODE per substep."""
    ny, nx = h_eff.shape
    tr_h = np.empty((ny, nx), dtype=np.float64)
    rt_h = np.empty((ny, nx), dtype=np.float64)
    tr_err = np.empty((ny, nx), dtype=np.float64)
    rt_err = np.empty((ny, nx), dtype=np.float64)
    tr_fpk = np.empty((ny, nx), dtype=np.float64)
    rt_fpk = np.empty((ny, nx), dtype=np.float64)
    tr_fmn = np.empty((ny, nx), dtype=np.float64)
    rt_fmn = np.empty((ny, nx), dtype=np.float64)
    tr_adh = np.empty((ny, nx), dtype=np.float64)
    rt_adh = np.empty((ny, nx), dtype=np.float64)
    tr_mod = np.empty((ny, nx), dtype=np.float64)
    rt_mod = np.empty((ny, nx), dtype=np.float64)
    tr_def = np.empty((ny, nx), dtype=np.float64)
    rt_def = np.empty((ny, nx), dtype=np.float64)
    tr_ed = np.empty((ny, nx), dtype=np.float64)
    rt_ed = np.empty((ny, nx), dtype=np.float64)
    tr_bl = np.empty((ny, nx), dtype=np.float64)
    rt_bl = np.empty((ny, nx), dtype=np.float64)
    tr_spd = np.empty((ny, nx), dtype=np.float64)
    rt_spd = np.empty((ny, nx), dtype=np.float64)
    para_row = np.zeros(ny, dtype=np.int64)
    time_row = np.zeros(ny, dtype=np.float64)

    q_sp = f_sp / k
    dx_sub = dx / substeps
    t_line_nom = nx * (dx / scan_speed) * (2.0 if trace_retrace else 1.0)

    for y in prange(ny):
        t_sim = y * t_line_nom
        t_elapsed_row = 0.0
        E0 = modulus[y, 0]
        w0 = adhesion[y, 0]
        f_adh0 = (2.0 * math.pi * R * w0) if model_code != MODEL_HERTZ else 0.0
        delta_init = (max(f_sp + f_adh0, 0.0) / max((4.0 / 3.0) * E0 * math.sqrt(R), 1e-30)) ** (
            2.0 / 3.0
        )
        d_onset = a0 if (model_code != MODEL_HERTZ or (include_vdw and w0 > 0.0)) else 0.0
        z_p0 = h_eff[y, 0] + A_wave + d_onset - delta_init - q_sp
        z_p = z_p0
        v_p = 0.0
        integ = z_p0
        prev_err = 0.0
        d_filt = 0.0
        z_creep = 0.0
        v_curr = v_min if adaptive_speed else scan_speed
        bl_state = 0.0

        for x in range(nx):
            fpk_px = -1e30
            fmn_px = 1e30
            adh_last = 0.0
            mod_last = 0.0
            def_last = 0.0
            ed_last = 0.0
            err_last = 0.0
            para_px = False
            x_prev_px = float(x - 1) if x > 0 else 0.0

            for s in range(substeps):
                dt = dx_sub / v_curr
                frac = (s + 0.5) / substeps if midpoint_sampling else (s + 1.0) / substeps
                x_nom_idx = x_prev_px + frac * (float(x) - x_prev_px) if x > 0 else 0.0
                t_sim += dt
                t_elapsed_row += dt

                x_idx = x_nom_idx + (drift_vx * t_sim) / dx
                y_idx = float(y) + (drift_vy * t_sim) / dy
                h_loc = bilinear_sample(h_eff, x_idx, y_idx) + drift_vz * t_sim
                E_loc = bilinear_sample(modulus, x_idx, y_idx)
                w_loc = bilinear_sample(adhesion, x_idx, y_idx)
                eta_loc = bilinear_sample(viscosity, x_idx, y_idx)

                fpk, fmn, adh, dfm, e_est, ediss, bl_cyc, _, contacted, _, _, _, _ = (
                    _wavemode_cycle_ode_kernel(
                        z_p + z_creep,
                        h_loc,
                        A_wave,
                        f_wave,
                        omega0,
                        Q,
                        k,
                        R,
                        E_loc,
                        w_loc,
                        eta_loc,
                        a0,
                        model_code,
                        visc_code,
                        sls_ratio,
                        include_vdw,
                        sigma_F_th,
                        ode_steps_per_wave,
                        False,
                        photodiode_lp_hz,
                        include_squeeze_film,
                    )
                )
                alpha_bl = 1.0 - math.exp(-2.0 * math.pi * baseline_bw_hz * dt) if baseline_bw_hz > 0.0 else 0.0
                bl_state = bl_state + alpha_bl * (bl_cyc - bl_state)

                q_pk_meas = (fpk / k) + (noise_tr[y, x] if s == substeps - 1 else 0.0)
                err = q_pk_meas - q_sp
                is_para = (not contacted) or (fpk <= 0.1 * f_sp)
                if is_para:
                    para_px = True
                if fpk > fpk_px:
                    fpk_px = fpk
                if fmn < fmn_px:
                    fmn_px = fmn
                adh_last = adh
                mod_last = e_est
                def_last = dfm
                ed_last = ediss
                err_last = err

                loc_gain = 1.0 if contacted else 0.0
                z_eng = h_loc + A_wave + d_onset - z_creep
                z_p_before = z_p
                integ, prev_err, d_filt, z_p, v_p, z_creep = pid_piezo_step(
                    err,
                    loc_gain,
                    z_eng,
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
                if adaptive_speed:
                    abs_slp = abs(z_p - z_p_before) / max(dx_sub, 1e-12)
                    v_curr = adaptive_speed_update(
                        v_curr,
                        abs(err),
                        abs_slp,
                        0.0,
                        is_para,
                        dt,
                        v_min,
                        v_max,
                        err_ref,
                        slope_ref,
                        slew_tau,
                    )

            tr_h[y, x] = z_p - A_wave + q_sp - d_onset
            tr_err[y, x] = err_last
            tr_fpk[y, x] = fpk_px
            tr_fmn[y, x] = fmn_px
            tr_adh[y, x] = adh_last
            tr_mod[y, x] = mod_last
            tr_def[y, x] = def_last
            tr_ed[y, x] = ed_last
            tr_bl[y, x] = bl_state
            tr_spd[y, x] = v_curr
            if para_px:
                para_row[y] += 1

        if trace_retrace:
            for xi in range(nx):
                x = nx - 1 - xi
                fpk_px = -1e30
                fmn_px = 1e30
                adh_last = 0.0
                mod_last = 0.0
                def_last = 0.0
                ed_last = 0.0
                err_last = 0.0
                x_prev_px = float(x + 1) if xi > 0 else float(nx - 1)

                for s in range(substeps):
                    dt = dx_sub / v_curr
                    frac = (s + 0.5) / substeps if midpoint_sampling else (s + 1.0) / substeps
                    x_nom_idx = (
                        x_prev_px + frac * (float(x) - x_prev_px) if xi > 0 else float(nx - 1)
                    )
                    t_sim += dt
                    t_elapsed_row += dt

                    x_idx = x_nom_idx + (drift_vx * t_sim) / dx
                    y_idx = float(y) + (drift_vy * t_sim) / dy
                    h_loc = bilinear_sample(h_eff, x_idx, y_idx) + drift_vz * t_sim
                    E_loc = bilinear_sample(modulus, x_idx, y_idx)
                    w_loc = bilinear_sample(adhesion, x_idx, y_idx)
                    eta_loc = bilinear_sample(viscosity, x_idx, y_idx)

                    fpk, fmn, adh, dfm, e_est, ediss, bl_cyc, _, contacted, _, _, _, _ = (
                        _wavemode_cycle_ode_kernel(
                            z_p + z_creep,
                            h_loc,
                            A_wave,
                            f_wave,
                            omega0,
                            Q,
                            k,
                            R,
                            E_loc,
                            w_loc,
                            eta_loc,
                            a0,
                            model_code,
                            visc_code,
                            sls_ratio,
                            include_vdw,
                            sigma_F_th,
                            ode_steps_per_wave,
                            False,
                            photodiode_lp_hz,
                            include_squeeze_film,
                        )
                    )
                    alpha_bl = (
                        1.0 - math.exp(-2.0 * math.pi * baseline_bw_hz * dt)
                        if baseline_bw_hz > 0.0
                        else 0.0
                    )
                    bl_state = bl_state + alpha_bl * (bl_cyc - bl_state)

                    q_pk_meas = (fpk / k) + (noise_rt[y, x] if s == substeps - 1 else 0.0)
                    err = q_pk_meas - q_sp
                    is_para = (not contacted) or (fpk <= 0.1 * f_sp)
                    if fpk > fpk_px:
                        fpk_px = fpk
                    if fmn < fmn_px:
                        fmn_px = fmn
                    adh_last = adh
                    mod_last = e_est
                    def_last = dfm
                    ed_last = ediss
                    err_last = err

                    loc_gain = 1.0 if contacted else 0.0
                    z_eng = h_loc + A_wave + d_onset - z_creep
                    z_p_before = z_p
                    integ, prev_err, d_filt, z_p, v_p, z_creep = pid_piezo_step(
                        err,
                        loc_gain,
                        z_eng,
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
                    if adaptive_speed:
                        abs_slp = abs(z_p - z_p_before) / max(dx_sub, 1e-12)
                        v_curr = adaptive_speed_update(
                            v_curr,
                            abs(err),
                            abs_slp,
                            0.0,
                            is_para,
                            dt,
                            v_min,
                            v_max,
                            err_ref,
                            slope_ref,
                            slew_tau,
                        )

                rt_h[y, x] = z_p - A_wave + q_sp - d_onset
                rt_err[y, x] = err_last
                rt_fpk[y, x] = fpk_px
                rt_fmn[y, x] = fmn_px
                rt_adh[y, x] = adh_last
                rt_mod[y, x] = mod_last
                rt_def[y, x] = def_last
                rt_ed[y, x] = ed_last
                rt_bl[y, x] = bl_state
                rt_spd[y, x] = v_curr

        time_row[y] = t_elapsed_row

    return (
        tr_h,
        rt_h,
        tr_err,
        rt_err,
        tr_fpk,
        rt_fpk,
        tr_fmn,
        rt_fmn,
        tr_adh,
        rt_adh,
        tr_mod,
        rt_mod,
        tr_def,
        rt_def,
        tr_ed,
        rt_ed,
        tr_bl,
        rt_bl,
        tr_spd,
        rt_spd,
        para_row,
        time_row,
    )


def run_wavemode_scan(
    sample: Sample2D,
    cantilever: CantileverParams,
    tip: TipParams,
    contact_model: ContactModelParams,
    feedback: FeedbackParams,
    scan: ScanParams,
) -> ScanResult:
    """Execute a full 2D Nanosurf DriveAFM WaveMode scan (quasistatic or full dynamic ODE)."""
    t0 = time.perf_counter()
    height, modulus, adhesion, viscosity, _, _ = sample.as_fields()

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
    noise_tr = (
        rng.normal(0.0, sigma_tot, size=sample.shape)
        if sigma_tot > 0.0
        else np.zeros(sample.shape, dtype=np.float64)
    )
    noise_rt = (
        rng.normal(0.0, sigma_tot, size=sample.shape)
        if sigma_tot > 0.0
        else np.zeros(sample.shape, dtype=np.float64)
    )

    v_x = scan.effective_scan_speed(sample.scan_size_x)
    v_min = float(scan.adaptive_v_min) if scan.adaptive_v_min is not None else v_x
    v_max = float(scan.adaptive_v_max) if scan.adaptive_v_max is not None else (8.0 * v_min)
    q_sp = feedback.setpoint_force / cantilever.k
    err_ref = (
        float(scan.adaptive_error_ref)
        if scan.adaptive_error_ref is not None
        else max(0.12 * q_sp, 0.2e-9)
    )
    mcode = model_name_to_code(contact_model.model)
    vcode = visc_name_to_code(contact_model.viscoelastic_model)

    if scan.wavemode_solver == "ode_direct":
        # Resolve ~16 RK4 steps per resonance period f0 across the wave cycle f_wave
        ratio_f = max(cantilever.f0 / max(scan.wavemode_freq, 1.0), 2.0)
        ode_steps_per_wave = int(min(max(round(ratio_f * 16.0), 128), 1024))
        dt_ode = (1.0 / scan.wavemode_freq) / ode_steps_per_wave
        sigma_F_th = (
            math.sqrt(2.0 * K_BOLTZMANN * cantilever.temperature * cantilever.damping / dt_ode)
            if (scan.include_thermal_noise and cantilever.temperature > 0.0)
            else 0.0
        )
        (
            tr_h,
            rt_h,
            tr_err,
            rt_err,
            tr_fpk,
            rt_fpk,
            tr_fmn,
            rt_fmn,
            tr_adh,
            rt_adh,
            tr_mod,
            rt_mod,
            tr_def,
            rt_def,
            tr_ed,
            rt_ed,
            tr_bl,
            rt_bl,
            tr_spd,
            rt_spd,
            para_row,
            time_row,
        ) = _scan_wavemode_ode_2d_kernel(
            h_eff,
            modulus,
            adhesion,
            viscosity,
            sample.dx,
            sample.dy,
            v_x,
            scan.trace_retrace,
            cantilever.omega0,
            cantilever.Q,
            cantilever.k,
            tip.radius,
            tip.intermolecular_a0,
            mcode,
            vcode,
            contact_model.sls_modulus_ratio,
            contact_model.include_vdw,
            sigma_F_th,
            scan.wavemode_amplitude,
            scan.wavemode_freq,
            ode_steps_per_wave,
            feedback.kp,
            feedback.ki,
            feedback.kd,
            2.0 * math.pi * feedback.bandwidth_hz,
            int(feedback.piezo_order),
            feedback.piezo_damping,
            feedback.creep_alpha,
            feedback.creep_tau,
            feedback.setpoint_force,
            feedback.z_min,
            feedback.z_max,
            scan.drift_rate_xy[0],
            scan.drift_rate_xy[1],
            scan.drift_rate_z,
            noise_tr,
            noise_rt,
            max(int(scan.substeps_per_pixel), 1),
            bool(scan.adaptive_speed),
            v_min,
            v_max,
            err_ref,
            scan.adaptive_slope_ref,
            scan.adaptive_slew_tau,
            bool(scan.midpoint_sampling),
            float(scan.wavemode_baseline_bw_hz),
            float(scan.wavemode_photodiode_lp_hz),
            bool(scan.include_squeeze_film),
        )
        parachute_count = int(np.sum(para_row))
        phys_time = float(np.sum(time_row))
    else:
        (
            tr_h,
            rt_h,
            tr_err,
            rt_err,
            tr_fpk,
            rt_fpk,
            tr_fmn,
            rt_fmn,
            tr_adh,
            rt_adh,
            tr_mod,
            rt_mod,
            tr_def,
            rt_def,
            tr_ed,
            rt_ed,
            tr_bl,
            rt_bl,
            tr_spd,
            rt_spd,
            parachute_count,
            phys_time,
        ) = _scan_wavemode_quasistatic_kernel(
            h_eff,
            modulus,
            adhesion,
            viscosity,
            sample.dx,
            sample.dy,
            v_x,
            scan.trace_retrace,
            cantilever.k,
            tip.radius,
            tip.intermolecular_a0,
            mcode,
            vcode,
            contact_model.sls_modulus_ratio,
            contact_model.include_vdw,
            scan.wavemode_amplitude,
            scan.wavemode_freq,
            max(int(scan.wavemode_samples_per_cycle), 16),
            feedback.kp,
            feedback.ki,
            feedback.kd,
            2.0 * math.pi * feedback.bandwidth_hz,
            int(feedback.piezo_order),
            feedback.piezo_damping,
            feedback.creep_alpha,
            feedback.creep_tau,
            feedback.setpoint_force,
            feedback.z_min,
            feedback.z_max,
            scan.drift_rate_xy[0],
            scan.drift_rate_xy[1],
            scan.drift_rate_z,
            noise_tr,
            noise_rt,
            max(int(scan.substeps_per_pixel), 1),
            bool(scan.adaptive_speed),
            v_min,
            v_max,
            err_ref,
            scan.adaptive_slope_ref,
            scan.adaptive_slew_tau,
            bool(scan.adaptive_use_line_memory),
            max(int(scan.adaptive_lookahead_px), 0),
            bool(scan.midpoint_sampling),
            float(scan.wavemode_baseline_bw_hz),
            scan.adaptive_mode == "cbf_predictive",
            float(scan.cbf_gamma),
            float(scan.cbf_alpha_down),
            float(scan.cbf_e_max_ratio),
            float(scan.cbf_ff_gain),
            float(scan.cbf_innovation_ref),
        )

    elapsed = time.perf_counter() - t0
    n_px = sample.nx * sample.ny * (2 if scan.trace_retrace else 1)
    baseline_time = n_px * (sample.dx / v_min)
    speedup = baseline_time / max(phys_time, 1e-12)

    diff_tr = tr_h - height
    tracking_rmse_tr = float(np.sqrt(np.mean((diff_tr - np.mean(diff_tr)) ** 2)))
    tr_rt_rmse = float(np.sqrt(np.mean((tr_h - rt_h) ** 2))) if scan.trace_retrace else 0.0

    return ScanResult(
        mode="wavemode",
        trace_height=tr_h,
        retrace_height=rt_h if scan.trace_retrace else None,
        trace_error=tr_err,
        retrace_error=rt_err if scan.trace_retrace else None,
        trace_dissipation=tr_ed,
        retrace_dissipation=rt_ed if scan.trace_retrace else None,
        trace_peak_force=tr_fpk,
        retrace_peak_force=rt_fpk if scan.trace_retrace else None,
        trace_min_force=tr_fmn,
        retrace_min_force=rt_fmn if scan.trace_retrace else None,
        trace_adhesion=tr_adh,
        retrace_adhesion=rt_adh if scan.trace_retrace else None,
        trace_modulus=tr_mod,
        retrace_modulus=rt_mod if scan.trace_retrace else None,
        trace_deformation=tr_def,
        retrace_deformation=rt_def if scan.trace_retrace else None,
        trace_baseline=tr_bl,
        retrace_baseline=rt_bl if scan.trace_retrace else None,
        trace_scan_speed=tr_spd,
        retrace_scan_speed=rt_spd if scan.trace_retrace else None,
        convolved_height=h_eff,
        metadata={
            "solver": scan.wavemode_solver,
            "wavemode_freq_hz": scan.wavemode_freq,
            "wavemode_amplitude_m": scan.wavemode_amplitude,
            "wavemode_baseline_bw_hz": scan.wavemode_baseline_bw_hz,
            "wavemode_photodiode_lp_hz": scan.wavemode_photodiode_lp_hz,
            "include_squeeze_film": bool(scan.include_squeeze_film),
            "midpoint_sampling": bool(scan.midpoint_sampling),
            "adaptive_mode": scan.adaptive_mode,
            "baseline_std_m": float(np.std(tr_bl)),
            "wall_time_s": elapsed,
            "pixels_per_s": n_px / max(elapsed, 1e-9),
            "physical_scan_time_s": phys_time,
            "adaptive_speed": bool(scan.adaptive_speed),
            "adaptive_speedup_vs_vmin": speedup,
            "mean_scan_speed_m_s": float(np.mean(tr_spd)),
            "scan_speed_m_s": v_x,
            "tracking_rmse_trace": tracking_rmse_tr,
            "trace_retrace_rmse": tr_rt_rmse,
            "parachuting_fraction": parachute_count / float(sample.nx * sample.ny),
            "peak_force_max": float(np.max(tr_fpk)),
            "peak_force_p95": float(np.percentile(tr_fpk, 95)),
            "mean_adhesion_N": float(np.mean(tr_adh)),
            "median_modulus_Pa": float(np.median(tr_mod)),
            "mean_deformation_m": float(np.mean(tr_def)),
        },
    )


def run_wavemode_cycle_waveform(
    h_loc: float,
    E_loc: float,
    w_loc: float,
    eta_loc: float,
    cantilever: CantileverParams,
    tip: TipParams,
    contact_model: ContactModelParams,
    feedback: FeedbackParams,
    scan: ScanParams,
    n_steps: int = 800,
) -> ForceCurveResult:
    """Run one full dynamic Float64 WaveMode force-time & force-distance cycle at setpoint.

    Captures exact snap-in, indentation, pull-off, and post-pull-off cantilever ringing at f0!
    """
    mcode = model_name_to_code(contact_model.model)
    vcode = visc_name_to_code(contact_model.viscoelastic_model)
    f_sp = feedback.setpoint_force
    q_sp = f_sp / cantilever.k
    f_adh0 = (2.0 * math.pi * tip.radius * w_loc) if mcode != MODEL_HERTZ else 0.0
    delta_init = (
        max(f_sp + f_adh0, 0.0) / max((4.0 / 3.0) * E_loc * math.sqrt(tip.radius), 1e-30)
    ) ** (2.0 / 3.0)
    d_onset = (
        tip.intermolecular_a0
        if (mcode != MODEL_HERTZ or (contact_model.include_vdw and w_loc > 0.0))
        else 0.0
    )
    z_c = h_loc + scan.wavemode_amplitude + d_onset - delta_init - q_sp

    fpk, fmn, adh, dfm, e_est, ediss, bl_cyc, f_ts_pk, _, t_arr, zbase_arr, ztip_arr, f_arr = (
        _wavemode_cycle_ode_kernel(
            z_c,
            h_loc,
            scan.wavemode_amplitude,
            scan.wavemode_freq,
            cantilever.omega0,
            cantilever.Q,
            cantilever.k,
            tip.radius,
            E_loc,
            w_loc,
            eta_loc,
            tip.intermolecular_a0,
            mcode,
            vcode,
            contact_model.sls_modulus_ratio,
            contact_model.include_vdw,
            0.0,
            n_steps,
            True,
            float(scan.wavemode_photodiode_lp_hz),
            bool(scan.include_squeeze_film),
        )
    )

    mid = n_steps // 2
    return ForceCurveResult(
        mode="wavemode",
        z_approach=zbase_arr[: mid + 1],
        z_retract=zbase_arr[mid:],
        distance_approach=ztip_arr[: mid + 1] - h_loc,
        distance_retract=ztip_arr[mid:] - h_loc,
        force_approach=f_arr[: mid + 1],
        force_retract=f_arr[mid:],
        deflection_approach=f_arr[: mid + 1] / cantilever.k,
        deflection_retract=f_arr[mid:] / cantilever.k,
        pull_off_force=float(fmn),
        hysteresis_energy=float(ediss),
        metadata={
            "time_s": t_arr.tolist(),
            "force_waveform_N": f_arr.tolist(),
            "z_base_waveform_m": zbase_arr.tolist(),
            "z_tip_waveform_m": ztip_arr.tolist(),
            "peak_force_N": float(fpk),
            "true_tip_sample_peak_force_N": float(f_ts_pk),
            "baseline_deflection_m": float(bl_cyc),
            "adhesion_N": float(adh),
            "deformation_m": float(dfm),
            "estimated_modulus_Pa": float(e_est),
            "true_modulus_Pa": float(E_loc),
            "wavemode_freq_hz": scan.wavemode_freq,
        },
    )
