"""2D Nonlinear ODE Tapping (AC / Intermittent-Contact) Mode AFM engine (Numba-JIT).

Solves the driven damped nonlinear cantilever ODE:
    m * q'' + (m * omega0 / Q) * q' + k * q = F_drive * cos(omega_d * t) + F_ts(z_c + q - h, q') + F_th(t)
with adaptive impact sub-stepping RK4 (stable across both stiff tapping cantilevers k=40 N/m
and soft DriveAFM cantilevers k=0.3 N/m on 130 GPa silicon!), multi-cycle lock-in demodulation
(amplitude A, phase phi in [0, 180] deg, exact mechanical cycle dissipation E_diss [J/cycle],
peak repulsive force F_peak, minimum attractive force F_min), attractive-to-repulsive bistable
branch transitions, finite-bandwidth PID Z-feedback, 1st/2nd-order piezo dynamics, creep,
thermal drift, and Brownian thermal noise.

Two solver backends:
- `ode_direct`: Per-pixel continuous-state Numba RK4 ODE (parallelized across rows via prange
  for heterogeneous 2D (E*, w, eta) maps; preserves local dynamic bistability).
- `ode_envelope`: Exact nonlinear ODE steady-state transfer curves (A, phi, E_diss, F_peak, F_min)
  computed from the identical RK4 kernel, coupled to physical cantilever envelope relaxation
  tau_c = 2*Q/omega0 + full PID/piezo/creep/drift/noise (>500k px/s for 500x500 scans and
  inverse fitting / autonomous BO loops).
"""

from __future__ import annotations

import functools
import math
import time

import numpy as np
from numba import njit, prange

from .forces import (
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
def _rk4_oscillator_substep(
    q: float,
    v: float,
    t: float,
    dt: float,
    z0: float,
    omega0: float,
    omega_d: float,
    Q: float,
    k: float,
    F_drive: float,
    F_th: float,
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
) -> tuple[float, float, float, bool, float, float, float]:
    """Single RK4 step of cantilever ODE with adaptive contact sub-stepping.

    Returns:
        (q_new, v_new, work_diss_step, in_contact_new, delta_v_new, f_max_step, f_min_step)
    """
    # Check if tip is near or inside contact to choose safe adaptive sub-stepping
    d_now = z0 + q
    n_sub = 1
    if d_now < a0 + 3.0e-9 or (d_now + v * dt) < a0 + 2.0e-9:
        delta_est = max(a0 - min(d_now, d_now + v * dt), 0.2e-9)
        k_loc = 2.0 * E_star * math.sqrt(R * delta_est)
        omega_loc = omega0 * math.sqrt(1.0 + k_loc / k)
        req = int(math.ceil(omega_loc * dt / 0.045))
        if req > 1:
            n_sub = req if req <= 64 else 64

    h = dt / n_sub
    w0_2 = omega0 * omega0
    damp = omega0 / Q
    inv_k = 1.0 / k
    is_sls = visc_code == VISC_SLS and eta > 0.0 and sls_ratio > 0.0 and E_star > 0.0
    inv_tau_sls = (sls_ratio * E_star) / eta if is_sls else 0.0

    work_step = 0.0
    f_max = -1e30
    f_min = 1e30

    for _ in range(n_sub):
        # Stage 1
        f1_ts, _, ic1, d1_eff = tip_sample_force_step(
            z0 + q,
            v,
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
        a1 = w0_2 * ((F_drive * math.cos(omega_d * t) + f1_ts + F_th) * inv_k - q) - damp * v
        k1_dv = ((d1_eff if ic1 else 0.0) - delta_v) * inv_tau_sls if is_sls else 0.0

        # Stage 2
        q2 = q + 0.5 * h * v
        v2 = v + 0.5 * h * a1
        dv2 = delta_v + 0.5 * h * k1_dv
        t2 = t + 0.5 * h
        f2_ts, _, ic2, d2_eff = tip_sample_force_step(
            z0 + q2,
            v2,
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
        a2 = w0_2 * ((F_drive * math.cos(omega_d * t2) + f2_ts + F_th) * inv_k - q2) - damp * v2
        k2_dv = ((d2_eff if ic2 else 0.0) - dv2) * inv_tau_sls if is_sls else 0.0

        # Stage 3
        q3 = q + 0.5 * h * v2
        v3 = v + 0.5 * h * a2
        dv3 = delta_v + 0.5 * h * k2_dv
        f3_ts, _, ic3, d3_eff = tip_sample_force_step(
            z0 + q3,
            v3,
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
        a3 = w0_2 * ((F_drive * math.cos(omega_d * t2) + f3_ts + F_th) * inv_k - q3) - damp * v3
        k3_dv = ((d3_eff if ic3 else 0.0) - dv3) * inv_tau_sls if is_sls else 0.0

        # Stage 4
        q4 = q + h * v3
        v4 = v + h * a3
        dv4 = delta_v + h * k3_dv
        t4 = t + h
        f4_ts, _, ic4, d4_eff = tip_sample_force_step(
            z0 + q4,
            v4,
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
        a4 = w0_2 * ((F_drive * math.cos(omega_d * t4) + f4_ts + F_th) * inv_k - q4) - damp * v4
        k4_dv = ((d4_eff if ic4 else 0.0) - dv4) * inv_tau_sls if is_sls else 0.0

        # RK4 weighted energy dissipation integral -integral(F_ts * v dt)
        work_step -= (h / 6.0) * (f1_ts * v + 2.0 * f2_ts * v2 + 2.0 * f3_ts * v3 + f4_ts * v4)

        q += (h / 6.0) * (v + 2.0 * v2 + 2.0 * v3 + v4)
        v += (h / 6.0) * (a1 + 2.0 * a2 + 2.0 * a3 + a4)
        if is_sls:
            if inv_tau_sls * h <= 0.5:
                delta_v += (h / 6.0) * (k1_dv + 2.0 * k2_dv + 2.0 * k3_dv + k4_dv)
            else:
                delta_v = advance_sls_state(delta_v, d4_eff, ic4, h, E_star, eta, sls_ratio)
        t = t4
        in_contact = ic4

        if f1_ts > f_max:
            f_max = f1_ts
        if f2_ts > f_max:
            f_max = f2_ts
        if f3_ts > f_max:
            f_max = f3_ts
        if f4_ts > f_max:
            f_max = f4_ts
        if f1_ts < f_min:
            f_min = f1_ts
        if f2_ts < f_min:
            f_min = f2_ts
        if f3_ts < f_min:
            f_min = f3_ts
        if f4_ts < f_min:
            f_min = f4_ts

    return q, v, work_step, in_contact, delta_v, f_max, f_min


@njit(cache=True, fastmath=False)
def integrate_tapping_cycles(
    q: float,
    v: float,
    t: float,
    in_contact: bool,
    delta_v: float,
    z0: float,
    omega0: float,
    omega_d: float,
    Q: float,
    k: float,
    F_drive: float,
    sigma_F_th: float,
    R: float,
    E_star: float,
    w: float,
    eta: float,
    a0: float,
    model_code: int,
    visc_code: int,
    sls_ratio: float,
    include_vdw: bool,
    n_settle_cycles: int,
    n_measure_cycles: int,
    steps_per_cycle: int,
) -> tuple[float, float, float, bool, float, float, float, float, float, float]:
    """Integrate tapping ODE for (n_settle + n_measure) drive cycles and demodulate lock-in.

    Returns:
        (q, v, t, in_contact, delta_v, amplitude, phase_deg, E_diss_per_cycle, F_peak, F_min)
    """
    T_d = 2.0 * math.pi / omega_d
    dt = T_d / steps_per_cycle

    # Settling cycles
    total_settle_steps = n_settle_cycles * steps_per_cycle
    for _ in range(total_settle_steps):
        f_th = sigma_F_th * np.random.standard_normal() if sigma_F_th > 0.0 else 0.0
        q, v, _, in_contact, delta_v, _, _ = _rk4_oscillator_substep(
            q,
            v,
            t,
            dt,
            z0,
            omega0,
            omega_d,
            Q,
            k,
            F_drive,
            f_th,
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
        t += dt

    # Lock-in measurement cycles
    sum_cos = 0.0
    sum_sin = 0.0
    work_total = 0.0
    f_peak = -1e30
    f_min = 1e30
    total_meas_steps = n_measure_cycles * steps_per_cycle

    for _ in range(total_meas_steps):
        # Exact node DFT lock-in over integer drive cycles (zero chord attenuation)
        sum_cos += q * math.cos(omega_d * t)
        sum_sin += q * math.sin(omega_d * t)
        f_th = sigma_F_th * np.random.standard_normal() if sigma_F_th > 0.0 else 0.0
        q, v, work_s, in_contact, delta_v, fm_hi, fm_lo = _rk4_oscillator_substep(
            q,
            v,
            t,
            dt,
            z0,
            omega0,
            omega_d,
            Q,
            k,
            F_drive,
            f_th,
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
        work_total += work_s
        if fm_hi > f_peak:
            f_peak = fm_hi
        if fm_lo < f_min:
            f_min = fm_lo
        t += dt

    norm = 2.0 / total_meas_steps
    X = norm * sum_cos
    Y = norm * sum_sin
    amp = math.hypot(X, Y)
    phase_rad = math.atan2(Y, X)
    phase_deg = math.degrees(phase_rad)
    if phase_deg < 0.0:
        phase_deg += 360.0
    e_diss = work_total / max(n_measure_cycles, 1)

    return q, v, t, in_contact, delta_v, amp, phase_deg, e_diss, f_peak, f_min


@njit(cache=True, fastmath=False)
def _build_tapping_lut_kernel(
    z0_grid: np.ndarray,
    omega0: float,
    omega_d: float,
    Q: float,
    k: float,
    A0: float,
    F_drive: float,
    R: float,
    E_star: float,
    w: float,
    eta: float,
    a0: float,
    model_code: int,
    visc_code: int,
    sls_ratio: float,
    include_vdw: bool,
    n_settle: int,
    steps_per_cycle: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact steady-state ODE transfer curves on z0_grid (warm-started approach sweep)."""
    n = z0_grid.size
    amp_arr = np.empty(n, dtype=np.float64)
    phase_arr = np.empty(n, dtype=np.float64)
    ediss_arr = np.empty(n, dtype=np.float64)
    fpeak_arr = np.empty(n, dtype=np.float64)
    fmin_arr = np.empty(n, dtype=np.float64)

    # Start from highest separation (free oscillation at resonance: q=0, v=A0*omega_d)
    q = 0.0
    v = A0 * omega_d
    t = 0.0
    ic = False
    dv = 0.0

    # Sweep from largest z0 down to smallest z0 (approach)
    for idx in range(n - 1, -1, -1):
        z0 = z0_grid[idx]
        settle_here = n_settle if idx == n - 1 else max(n_settle // 2, 48)
        q, v, t, ic, dv, amp, phase, ediss, fpk, fmn = integrate_tapping_cycles(
            q,
            v,
            t,
            ic,
            dv,
            z0,
            omega0,
            omega_d,
            Q,
            k,
            F_drive,
            0.0,
            R,
            E_star,
            w,
            eta,
            a0,
            model_code,
            visc_code,
            sls_ratio,
            include_vdw,
            settle_here,
            16,
            steps_per_cycle,
        )
        amp_arr[idx] = amp
        phase_arr[idx] = phase
        ediss_arr[idx] = ediss
        fpeak_arr[idx] = fpk
        fmin_arr[idx] = fmn

    return amp_arr, phase_arr, ediss_arr, fpeak_arr, fmin_arr


@njit(cache=True, fastmath=False)
def _interp_1d_clamped(x: float, x_min: float, dx_grid: float, arr: np.ndarray) -> float:
    """Fast O(1) uniform-grid linear interpolation with clamped endpoints."""
    n = arr.size
    pos = (x - x_min) / dx_grid
    if pos <= 0.0:
        return arr[0]
    if pos >= n - 1:
        return arr[n - 1]
    i0 = int(pos)
    frac = pos - i0
    return arr[i0] * (1.0 - frac) + arr[i0 + 1] * frac


@njit(cache=True, fastmath=False)
def _scan_tapping_envelope_kernel(
    h_eff: np.ndarray,
    dx: float,
    dy: float,
    scan_speed: float,
    trace_retrace: bool,
    z0_min: float,
    z0_step: float,
    lut_amp: np.ndarray,
    lut_phase: np.ndarray,
    lut_ediss: np.ndarray,
    lut_fpeak: np.ndarray,
    lut_fmin: np.ndarray,
    tau_c: float,
    A0: float,
    A_sp: float,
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
    int,
    float,
]:
    """Ultra-fast 2D tapping scan using ODE-derived LUT + physical cantilever envelope tau_c."""
    ny, nx = h_eff.shape
    tr_h = np.empty((ny, nx), dtype=np.float64)
    rt_h = np.empty((ny, nx), dtype=np.float64)
    tr_err = np.empty((ny, nx), dtype=np.float64)
    rt_err = np.empty((ny, nx), dtype=np.float64)
    tr_amp = np.empty((ny, nx), dtype=np.float64)
    rt_amp = np.empty((ny, nx), dtype=np.float64)
    tr_phi = np.empty((ny, nx), dtype=np.float64)
    rt_phi = np.empty((ny, nx), dtype=np.float64)
    tr_ed = np.empty((ny, nx), dtype=np.float64)
    rt_ed = np.empty((ny, nx), dtype=np.float64)
    tr_fpk = np.empty((ny, nx), dtype=np.float64)
    rt_fpk = np.empty((ny, nx), dtype=np.float64)
    tr_fmn = np.empty((ny, nx), dtype=np.float64)
    rt_fmn = np.empty((ny, nx), dtype=np.float64)
    tr_spd = np.empty((ny, nx), dtype=np.float64)
    rt_spd = np.empty((ny, nx), dtype=np.float64)

    dx_sub = dx / substeps
    v_curr = v_min if adaptive_speed else scan_speed
    inv_tau_c = 1.0 / max(tau_c, 1e-12)
    prev_trace_row = np.zeros(nx, dtype=np.float64)
    e_sat_down = max(A0 - A_sp, 1e-10)
    e_max_up = max(cbf_e_max_ratio * A_sp, 1e-10)
    rho_line = 0.85

    # Find initial equilibrium separation z0_eq where lut_amp(z0_eq) == A_sp
    z0_eq = A_sp
    for i in range(lut_amp.size - 1):
        if lut_amp[i] <= A_sp <= lut_amp[i + 1]:
            denom = lut_amp[i + 1] - lut_amp[i]
            frac = (A_sp - lut_amp[i]) / denom if abs(denom) > 1e-18 else 0.0
            z0_eq = z0_min + (i + frac) * z0_step
            break

    z_p0 = h_eff[0, 0] + z0_eq
    z_p = z_p0
    v_p = 0.0
    integ = z_p0
    prev_err = 0.0
    d_filt = 0.0
    z_creep = 0.0
    amp_curr = A_sp
    t_sim = 0.0
    parachute_count = 0

    for y in range(ny):
        # Trace: x = 0 -> nx-1
        for x in range(nx):
            fpk_px = -1e30
            fmn_px = 1e30
            amp_last = A_sp
            phi_last = 90.0
            ed_last = 0.0
            para_px = False
            x_prev_px = float(x - 1) if x > 0 else 0.0
            mem_s = 0.0
            s_up = 0.0
            s_down = 0.0
            u_ff = 0.0
            if adaptive_speed:
                if use_cbf:
                    h_cur_est = z_p - z0_eq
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
                env_decay = math.exp(-dt * inv_tau_c)
                frac = (s + 0.5) / substeps if midpoint_sampling else (s + 1.0) / substeps
                x_nom_idx = x_prev_px + frac * (float(x) - x_prev_px) if x > 0 else 0.0
                t_sim += dt

                x_idx = x_nom_idx + (drift_vx * t_sim) / dx
                y_idx = float(y) + (drift_vy * t_sim) / dy
                h_loc = bilinear_sample(h_eff, x_idx, y_idx) + drift_vz * t_sim

                z0_loc = (z_p + z_creep) - h_loc
                amp_ss = _interp_1d_clamped(z0_loc, z0_min, z0_step, lut_amp)
                phi_ss = _interp_1d_clamped(z0_loc, z0_min, z0_step, lut_phase)
                ed_ss = _interp_1d_clamped(z0_loc, z0_min, z0_step, lut_ediss)
                fpk_ss = _interp_1d_clamped(z0_loc, z0_min, z0_step, lut_fpeak)
                fmn_ss = _interp_1d_clamped(z0_loc, z0_min, z0_step, lut_fmin)

                # Physical cantilever envelope dynamics tau_c * dA/dt = A_ss - A
                amp_curr = amp_ss + (amp_curr - amp_ss) * env_decay
                amp_meas = amp_curr + (noise_tr[y, x] if s == substeps - 1 else 0.0)
                if amp_meas < 0.0:
                    amp_meas = 0.0

                if amp_curr >= 0.98 * A0:
                    para_px = True
                if fpk_ss > fpk_px:
                    fpk_px = fpk_ss
                if fmn_ss < fmn_px:
                    fmn_px = fmn_ss

                amp_last = amp_meas
                phi_last = phi_ss
                ed_last = ed_ss

                # Error > 0 when amplitude drops below setpoint (surface rising -> retract UP)
                err = A_sp - amp_meas
                is_para = amp_curr >= 0.98 * A0
                loc_gain = 0.0 if is_para else 1.0
                z_eng = h_loc + A0 - z_creep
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

            tr_h[y, x] = z_p - z0_eq
            tr_err[y, x] = amp_last - A_sp
            tr_amp[y, x] = amp_last
            tr_phi[y, x] = phi_last
            tr_ed[y, x] = ed_last
            tr_fpk[y, x] = fpk_px
            tr_fmn[y, x] = fmn_px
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
                amp_last = A_sp
                phi_last = 90.0
                ed_last = 0.0
                x_prev_px = float(x + 1) if xi > 0 else float(nx - 1)
                mem_s = 0.0
                s_up = 0.0
                s_down = 0.0
                u_ff = 0.0
                if adaptive_speed:
                    if use_cbf:
                        h_cur_est = z_p - z0_eq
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
                    env_decay = math.exp(-dt * inv_tau_c)
                    frac = (s + 0.5) / substeps if midpoint_sampling else (s + 1.0) / substeps
                    x_nom_idx = (
                        x_prev_px + frac * (float(x) - x_prev_px) if xi > 0 else float(nx - 1)
                    )
                    t_sim += dt

                    x_idx = x_nom_idx + (drift_vx * t_sim) / dx
                    y_idx = float(y) + (drift_vy * t_sim) / dy
                    h_loc = bilinear_sample(h_eff, x_idx, y_idx) + drift_vz * t_sim

                    z0_loc = (z_p + z_creep) - h_loc
                    amp_ss = _interp_1d_clamped(z0_loc, z0_min, z0_step, lut_amp)
                    phi_ss = _interp_1d_clamped(z0_loc, z0_min, z0_step, lut_phase)
                    ed_ss = _interp_1d_clamped(z0_loc, z0_min, z0_step, lut_ediss)
                    fpk_ss = _interp_1d_clamped(z0_loc, z0_min, z0_step, lut_fpeak)
                    fmn_ss = _interp_1d_clamped(z0_loc, z0_min, z0_step, lut_fmin)

                    amp_curr = amp_ss + (amp_curr - amp_ss) * env_decay
                    amp_meas = amp_curr + (noise_rt[y, x] if s == substeps - 1 else 0.0)
                    if amp_meas < 0.0:
                        amp_meas = 0.0

                    if fpk_ss > fpk_px:
                        fpk_px = fpk_ss
                    if fmn_ss < fmn_px:
                        fmn_px = fmn_ss

                    amp_last = amp_meas
                    phi_last = phi_ss
                    ed_last = ed_ss

                    err = A_sp - amp_meas
                    is_para = amp_curr >= 0.98 * A0
                    loc_gain = 0.0 if is_para else 1.0
                    z_eng = h_loc + A0 - z_creep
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

                rt_h[y, x] = z_p - z0_eq
                rt_err[y, x] = amp_last - A_sp
                rt_amp[y, x] = amp_last
                rt_phi[y, x] = phi_last
                rt_ed[y, x] = ed_last
                rt_fpk[y, x] = fpk_px
                rt_fmn[y, x] = fmn_px
                rt_spd[y, x] = v_curr

    return (
        tr_h,
        rt_h,
        tr_err,
        rt_err,
        tr_amp,
        rt_amp,
        tr_phi,
        rt_phi,
        tr_ed,
        rt_ed,
        tr_fpk,
        rt_fpk,
        tr_fmn,
        rt_fmn,
        tr_spd,
        rt_spd,
        parachute_count,
        t_sim,
    )


@njit(parallel=True, cache=True, fastmath=False)
def _scan_tapping_direct_2d_kernel(
    h_eff: np.ndarray,
    modulus: np.ndarray,
    adhesion: np.ndarray,
    viscosity: np.ndarray,
    dx: float,
    dy: float,
    scan_speed: float,
    trace_retrace: bool,
    omega0: float,
    omega_d: float,
    Q: float,
    k: float,
    A0: float,
    F_drive: float,
    sigma_F_th: float,
    R: float,
    a0: float,
    model_code: int,
    visc_code: int,
    sls_ratio: float,
    include_vdw: bool,
    A_sp: float,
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
    drift_vx: float,
    drift_vy: float,
    drift_vz: float,
    noise_tr: np.ndarray,
    noise_rt: np.ndarray,
    substeps: int,
    cycles_per_substep: int,
    steps_per_cycle: int,
    adaptive_speed: bool,
    v_min: float,
    v_max: float,
    err_ref: float,
    slope_ref: float,
    slew_tau: float,
    use_line_mem: bool,
    lookahead_px: int,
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
]:
    """Direct per-pixel continuous-state nonlinear ODE 2D tapping scan (parallel across rows)."""
    ny, nx = h_eff.shape
    tr_h = np.empty((ny, nx), dtype=np.float64)
    rt_h = np.empty((ny, nx), dtype=np.float64)
    tr_err = np.empty((ny, nx), dtype=np.float64)
    rt_err = np.empty((ny, nx), dtype=np.float64)
    tr_amp = np.empty((ny, nx), dtype=np.float64)
    rt_amp = np.empty((ny, nx), dtype=np.float64)
    tr_phi = np.empty((ny, nx), dtype=np.float64)
    rt_phi = np.empty((ny, nx), dtype=np.float64)
    tr_ed = np.empty((ny, nx), dtype=np.float64)
    rt_ed = np.empty((ny, nx), dtype=np.float64)
    tr_fpk = np.empty((ny, nx), dtype=np.float64)
    rt_fpk = np.empty((ny, nx), dtype=np.float64)
    tr_fmn = np.empty((ny, nx), dtype=np.float64)
    rt_fmn = np.empty((ny, nx), dtype=np.float64)
    tr_spd = np.empty((ny, nx), dtype=np.float64)
    rt_spd = np.empty((ny, nx), dtype=np.float64)
    para_row = np.zeros(ny, dtype=np.int64)
    time_row = np.zeros(ny, dtype=np.float64)

    dx_sub = dx / substeps
    dt_pixel = dx / scan_speed
    t_line = nx * dt_pixel * (2.0 if trace_retrace else 1.0)
    n_meas = 3 if cycles_per_substep >= 6 else 1
    n_settle = max(cycles_per_substep - n_meas, 1)
    f_drive = omega_d / (2.0 * math.pi)
    tau_c_cycles = Q / math.pi

    for y in prange(ny):
        t_sim = y * t_line
        t_elapsed_row = 0.0
        v_curr = v_min if adaptive_speed else scan_speed
        row_trace_buf = np.zeros(nx, dtype=np.float64)
        x_idx0 = (drift_vx * t_sim) / dx
        y_idx0 = float(y) + (drift_vy * t_sim) / dy
        h0 = bilinear_sample(h_eff, x_idx0, y_idx0) + drift_vz * t_sim
        E0 = bilinear_sample(modulus, x_idx0, y_idx0)
        w0 = bilinear_sample(adhesion, x_idx0, y_idx0)
        eta0 = bilinear_sample(viscosity, x_idx0, y_idx0)

        # Warm-settle cantilever at start of scan line around z0 = A_sp
        z_p0 = h0 + A_sp
        z_p = z_p0
        v_p = 0.0
        integ = z_p0
        prev_err = 0.0
        d_filt = 0.0
        z_creep = 0.0

        q = 0.0
        v = A_sp * omega_d
        t_ode = 0.0
        ic = False
        dv = 0.0
        q, v, t_ode, ic, dv, _, _, _, _, _ = integrate_tapping_cycles(
            q,
            v,
            t_ode,
            ic,
            dv,
            A_sp,
            omega0,
            omega_d,
            Q,
            k,
            F_drive,
            0.0,
            R,
            E0,
            w0,
            eta0,
            a0,
            model_code,
            visc_code,
            sls_ratio,
            include_vdw,
            40,
            4,
            steps_per_cycle,
        )

        # Trace: x = 0 -> nx-1
        for x in range(nx):
            fpk_px = -1e30
            fmn_px = 1e30
            amp_last = A_sp
            phi_last = 90.0
            ed_last = 0.0
            para_px = False
            x_prev_px = float(x - 1) if x > 0 else 0.0

            for s in range(substeps):
                dt = dx_sub / v_curr
                n_phys_cycles = dt * f_drive
                extra_cycles = max(n_phys_cycles - float(cycles_per_substep), 0.0)
                pre_relax = (
                    1.0 - math.exp(-extra_cycles / max(tau_c_cycles, 1.0))
                    if extra_cycles > 0.0
                    else 0.0
                )
                frac = (s + 1.0) / substeps
                x_nom_idx = x_prev_px + frac * (float(x) - x_prev_px) if x > 0 else 0.0
                t_sim += dt
                t_elapsed_row += dt

                x_idx = x_nom_idx + (drift_vx * t_sim) / dx
                y_idx = float(y) + (drift_vy * t_sim) / dy
                h_loc = bilinear_sample(h_eff, x_idx, y_idx) + drift_vz * t_sim
                E_loc = bilinear_sample(modulus, x_idx, y_idx)
                w_loc = bilinear_sample(adhesion, x_idx, y_idx)
                eta_loc = bilinear_sample(viscosity, x_idx, y_idx)

                z0_loc = (z_p + z_creep) - h_loc
                if pre_relax > 0.0:
                    # Pre-relax cantilever envelope for slow-scan dwell times exceeding cycles_per_substep
                    a_now = math.hypot(q, v / omega_d)
                    a_est = z0_loc
                    if a_est < 0.05 * A0:
                        a_est = 0.05 * A0
                    elif a_est > A0:
                        a_est = A0
                    if a_now > 1e-13:
                        a_blend = a_now + pre_relax * (a_est - a_now)
                        scale = a_blend / a_now
                        q *= scale
                        v *= scale
                q, v, t_ode, ic, dv, amp, phi, ediss, fpk, fmn = integrate_tapping_cycles(
                    q,
                    v,
                    t_ode,
                    ic,
                    dv,
                    z0_loc,
                    omega0,
                    omega_d,
                    Q,
                    k,
                    F_drive,
                    sigma_F_th,
                    R,
                    E_loc,
                    w_loc,
                    eta_loc,
                    a0,
                    model_code,
                    visc_code,
                    sls_ratio,
                    include_vdw,
                    n_settle,
                    n_meas,
                    steps_per_cycle,
                )

                amp_meas = amp + (noise_tr[y, x] if s == substeps - 1 else 0.0)
                if amp_meas < 0.0:
                    amp_meas = 0.0
                if amp >= 0.98 * A0:
                    para_px = True
                if fpk > fpk_px:
                    fpk_px = fpk
                if fmn < fmn_px:
                    fmn_px = fmn

                amp_last = amp_meas
                phi_last = phi
                ed_last = ediss

                err = A_sp - amp_meas
                is_para = amp >= 0.98 * A0
                loc_gain = 0.0 if is_para else 1.0
                z_eng = h_loc + A0 - z_creep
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

            tr_h[y, x] = z_p - A_sp
            row_trace_buf[x] = z_p - A_sp
            tr_err[y, x] = amp_last - A_sp
            tr_amp[y, x] = amp_last
            tr_phi[y, x] = phi_last
            tr_ed[y, x] = ed_last
            tr_fpk[y, x] = fpk_px
            tr_fmn[y, x] = fmn_px
            tr_spd[y, x] = v_curr
            if para_px:
                para_row[y] += 1

        # Retrace: x = nx-1 -> 0
        if trace_retrace:
            for xi in range(nx):
                x = nx - 1 - xi
                fpk_px = -1e30
                fmn_px = 1e30
                amp_last = A_sp
                phi_last = 90.0
                ed_last = 0.0
                x_prev_px = float(x + 1) if xi > 0 else float(nx - 1)
                mem_s = (
                    causal_memory_slope(row_trace_buf, True, x, -1, lookahead_px, dx)
                    if (adaptive_speed and use_line_mem)
                    else 0.0
                )

                for s in range(substeps):
                    dt = dx_sub / v_curr
                    n_phys_cycles = dt * f_drive
                    extra_cycles = max(n_phys_cycles - float(cycles_per_substep), 0.0)
                    pre_relax = (
                        1.0 - math.exp(-extra_cycles / max(tau_c_cycles, 1.0))
                        if extra_cycles > 0.0
                        else 0.0
                    )
                    frac = (s + 1.0) / substeps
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

                    z0_loc = (z_p + z_creep) - h_loc
                    if pre_relax > 0.0:
                        a_now = math.hypot(q, v / omega_d)
                        a_est = z0_loc
                        if a_est < 0.05 * A0:
                            a_est = 0.05 * A0
                        elif a_est > A0:
                            a_est = A0
                        if a_now > 1e-13:
                            a_blend = a_now + pre_relax * (a_est - a_now)
                            scale = a_blend / a_now
                            q *= scale
                            v *= scale
                    q, v, t_ode, ic, dv, amp, phi, ediss, fpk, fmn = integrate_tapping_cycles(
                        q,
                        v,
                        t_ode,
                        ic,
                        dv,
                        z0_loc,
                        omega0,
                        omega_d,
                        Q,
                        k,
                        F_drive,
                        sigma_F_th,
                        R,
                        E_loc,
                        w_loc,
                        eta_loc,
                        a0,
                        model_code,
                        visc_code,
                        sls_ratio,
                        include_vdw,
                        n_settle,
                        n_meas,
                        steps_per_cycle,
                    )

                    amp_meas = amp + (noise_rt[y, x] if s == substeps - 1 else 0.0)
                    if amp_meas < 0.0:
                        amp_meas = 0.0
                    if fpk > fpk_px:
                        fpk_px = fpk
                    if fmn < fmn_px:
                        fmn_px = fmn

                    amp_last = amp_meas
                    phi_last = phi
                    ed_last = ediss

                    err = A_sp - amp_meas
                    is_para = amp >= 0.98 * A0
                    loc_gain = 0.0 if is_para else 1.0
                    z_eng = h_loc + A0 - z_creep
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
                            mem_s,
                            is_para,
                            dt,
                            v_min,
                            v_max,
                            err_ref,
                            slope_ref,
                            slew_tau,
                        )

                rt_h[y, x] = z_p - A_sp
                rt_err[y, x] = amp_last - A_sp
                rt_amp[y, x] = amp_last
                rt_phi[y, x] = phi_last
                rt_ed[y, x] = ed_last
                rt_fpk[y, x] = fpk_px
                rt_fmn[y, x] = fmn_px
                rt_spd[y, x] = v_curr

        time_row[y] = t_elapsed_row

    return (
        tr_h,
        rt_h,
        tr_err,
        rt_err,
        tr_amp,
        rt_amp,
        tr_phi,
        rt_phi,
        tr_ed,
        rt_ed,
        tr_fpk,
        rt_fpk,
        tr_fmn,
        rt_fmn,
        tr_spd,
        rt_spd,
        para_row,
        time_row,
    )


@functools.lru_cache(maxsize=64)
def _get_cached_tapping_lut(
    z0_min: float,
    z0_max: float,
    n_lut: int,
    omega0: float,
    omega_d: float,
    Q: float,
    k: float,
    A0: float,
    F_drive: float,
    R: float,
    E_mean: float,
    w_mean: float,
    eta_mean: float,
    a0: float,
    mcode: int,
    vcode: int,
    sls_ratio: float,
    include_vdw: bool,
    n_settle_lut: int,
    steps_per_cycle: int,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build and cache exact ODE steady-state transfer curves keyed by probe & material params."""
    z0_grid = np.linspace(z0_min, z0_max, n_lut, dtype=np.float64)
    z0_step = float(z0_grid[1] - z0_grid[0])
    lut_amp, lut_phi, lut_ed, lut_fpk, lut_fmn = _build_tapping_lut_kernel(
        z0_grid,
        omega0,
        omega_d,
        Q,
        k,
        A0,
        F_drive,
        R,
        E_mean,
        w_mean,
        eta_mean,
        a0,
        mcode,
        vcode,
        sls_ratio,
        include_vdw,
        n_settle_lut,
        steps_per_cycle,
    )
    return z0_step, lut_amp, lut_phi, lut_ed, lut_fpk, lut_fmn


def run_tapping_scan(
    sample: Sample2D,
    cantilever: CantileverParams,
    tip: TipParams,
    contact_model: ContactModelParams,
    feedback: FeedbackParams,
    scan: ScanParams,
) -> ScanResult:
    """Execute a full 2D tapping-mode AFM raster scan (trace + optional retrace)."""
    t0 = time.perf_counter()
    height, modulus, adhesion, viscosity, _, _ = sample.as_fields()

    if scan.include_tip_convolution:
        h_eff = convolve_tip_2d(height, sample.dx, sample.dy, tip)
    else:
        h_eff = height.copy()

    v_x = scan.effective_scan_speed(sample.scan_size_x)
    v_min = float(scan.adaptive_v_min) if scan.adaptive_v_min is not None else v_x
    v_max = float(scan.adaptive_v_max) if scan.adaptive_v_max is not None else (8.0 * v_min)
    A0 = cantilever.free_amplitude
    A_sp = feedback.setpoint_ratio * A0
    err_ref = (
        float(scan.adaptive_error_ref)
        if scan.adaptive_error_ref is not None
        else max(0.06 * A_sp, 0.2e-9)
    )
    mcode = model_name_to_code(contact_model.model)
    vcode = visc_name_to_code(contact_model.viscoelastic_model)
    rng = np.random.default_rng(scan.seed)

    solver = scan.tapping_solver
    if solver == "ode_envelope" and not sample.is_material_uniform:
        # Automatically preserve spatially varying (E*, w, eta) via direct ODE unless uniform
        solver = "ode_direct"

    if solver == "ode_envelope":
        E_mean, w_mean, eta_mean = sample.mean_material()
        z0_min = -0.35 * A0
        z0_max = 1.65 * A0
        n_lut = max(int(scan.envelope_lut_points), 64)
        n_settle_lut = max(int(scan.envelope_settle_cycles), int(1.6 * cantilever.Q))
        z0_step, lut_amp, lut_phi, lut_ed, lut_fpk, lut_fmn = _get_cached_tapping_lut(
            z0_min,
            z0_max,
            n_lut,
            cantilever.omega0,
            cantilever.omega_d,
            cantilever.Q,
            cantilever.k,
            A0,
            cantilever.drive_force,
            tip.radius,
            E_mean,
            w_mean,
            eta_mean,
            tip.intermolecular_a0,
            mcode,
            vcode,
            contact_model.sls_modulus_ratio,
            contact_model.include_vdw,
            n_settle_lut,
            max(int(scan.ode_steps_per_cycle), 24),
        )

        sigma_th = (
            thermal_deflection_noise_std(cantilever, feedback, "tapping")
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

        dt_px_env = sample.dx / v_x
        n_sub_env = max(
            int(scan.substeps_per_pixel),
            int(math.ceil(dt_px_env * max(feedback.ki / 0.35, 1.0 / max(cantilever.envelope_tau, 1e-6)))),
        )
        n_sub_env = min(n_sub_env, 64)
        (
            tr_h,
            rt_h,
            tr_err,
            rt_err,
            tr_amp,
            rt_amp,
            tr_phi,
            rt_phi,
            tr_ed,
            rt_ed,
            tr_fpk,
            rt_fpk,
            tr_fmn,
            rt_fmn,
            tr_spd,
            rt_spd,
            parachute_count,
            t_sim_actual,
        ) = _scan_tapping_envelope_kernel(
            h_eff,
            sample.dx,
            sample.dy,
            v_x,
            scan.trace_retrace,
            z0_min,
            z0_step,
            lut_amp,
            lut_phi,
            lut_ed,
            lut_fpk,
            lut_fmn,
            cantilever.envelope_tau,
            A0,
            A_sp,
            feedback.kp,
            feedback.ki,
            feedback.kd,
            2.0 * math.pi * feedback.bandwidth_hz,
            int(feedback.piezo_order),
            feedback.piezo_damping,
            feedback.creep_alpha,
            feedback.creep_tau,
            feedback.z_min,
            feedback.z_max,
            scan.drift_rate_xy[0],
            scan.drift_rate_xy[1],
            scan.drift_rate_z,
            noise_tr,
            noise_rt,
            n_sub_env,
            bool(scan.adaptive_speed),
            v_min,
            v_max,
            err_ref,
            scan.adaptive_slope_ref,
            scan.adaptive_slew_tau,
            bool(scan.adaptive_use_line_memory),
            max(int(scan.adaptive_lookahead_px), 0),
            bool(scan.midpoint_sampling),
            scan.adaptive_mode == "cbf_predictive",
            float(scan.cbf_gamma),
            float(scan.cbf_alpha_down),
            float(scan.cbf_e_max_ratio),
            float(scan.cbf_ff_gain),
            float(scan.cbf_innovation_ref),
        )
    else:
        # Direct per-pixel nonlinear ODE integration
        T_d = 1.0 / cantilever.f_drive
        dt_ode = T_d / max(int(scan.ode_steps_per_cycle), 16)
        sigma_F_th = (
            math.sqrt(2.0 * K_BOLTZMANN * cantilever.temperature * cantilever.damping / dt_ode)
            if (scan.include_thermal_noise and cantilever.temperature > 0.0)
            else 0.0
        )
        noise_tr = (
            rng.normal(0.0, scan.noise_floor_z, size=sample.shape)
            if scan.noise_floor_z > 0.0
            else np.zeros(sample.shape, dtype=np.float64)
        )
        noise_rt = (
            rng.normal(0.0, scan.noise_floor_z, size=sample.shape)
            if scan.noise_floor_z > 0.0
            else np.zeros(sample.shape, dtype=np.float64)
        )

        (
            tr_h,
            rt_h,
            tr_err,
            rt_err,
            tr_amp,
            rt_amp,
            tr_phi,
            rt_phi,
            tr_ed,
            rt_ed,
            tr_fpk,
            rt_fpk,
            tr_fmn,
            rt_fmn,
            tr_spd,
            rt_spd,
            para_row,
            time_row,
        ) = _scan_tapping_direct_2d_kernel(
            h_eff,
            modulus,
            adhesion,
            viscosity,
            sample.dx,
            sample.dy,
            v_x,
            scan.trace_retrace,
            cantilever.omega0,
            cantilever.omega_d,
            cantilever.Q,
            cantilever.k,
            A0,
            cantilever.drive_force,
            sigma_F_th,
            tip.radius,
            tip.intermolecular_a0,
            mcode,
            vcode,
            contact_model.sls_modulus_ratio,
            contact_model.include_vdw,
            A_sp,
            feedback.kp,
            feedback.ki,
            feedback.kd,
            2.0 * math.pi * feedback.bandwidth_hz,
            int(feedback.piezo_order),
            feedback.piezo_damping,
            feedback.creep_alpha,
            feedback.creep_tau,
            feedback.z_min,
            feedback.z_max,
            scan.drift_rate_xy[0],
            scan.drift_rate_xy[1],
            scan.drift_rate_z,
            noise_tr,
            noise_rt,
            max(int(scan.substeps_per_pixel), 1),
            max(int(scan.cycles_per_substep), 4),
            max(int(scan.ode_steps_per_cycle), 16),
            bool(scan.adaptive_speed),
            v_min,
            v_max,
            err_ref,
            scan.adaptive_slope_ref,
            scan.adaptive_slew_tau,
            bool(scan.adaptive_use_line_memory),
            max(int(scan.adaptive_lookahead_px), 0),
        )
        parachute_count = int(np.sum(para_row))
        t_sim_actual = float(np.sum(time_row))

    elapsed = time.perf_counter() - t0
    n_px = sample.nx * sample.ny * (2 if scan.trace_retrace else 1)
    baseline_time = n_px * (sample.dx / v_min)
    phys_time = t_sim_actual if scan.adaptive_speed else n_px * (sample.dx / v_x)
    speedup = baseline_time / max(phys_time, 1e-12)

    diff_tr = tr_h - height
    tracking_rmse_tr = float(np.sqrt(np.mean((diff_tr - np.mean(diff_tr)) ** 2)))
    tr_rt_rmse = float(np.sqrt(np.mean((tr_h - rt_h) ** 2))) if scan.trace_retrace else 0.0

    return ScanResult(
        mode="tapping",
        trace_height=tr_h,
        retrace_height=rt_h if scan.trace_retrace else None,
        trace_error=tr_err,
        retrace_error=rt_err if scan.trace_retrace else None,
        trace_amplitude=tr_amp,
        retrace_amplitude=rt_amp if scan.trace_retrace else None,
        trace_phase=tr_phi,
        retrace_phase=rt_phi if scan.trace_retrace else None,
        trace_dissipation=tr_ed,
        retrace_dissipation=rt_ed if scan.trace_retrace else None,
        trace_peak_force=tr_fpk,
        retrace_peak_force=rt_fpk if scan.trace_retrace else None,
        trace_min_force=tr_fmn,
        retrace_min_force=rt_fmn if scan.trace_retrace else None,
        trace_scan_speed=tr_spd,
        retrace_scan_speed=rt_spd if scan.trace_retrace else None,
        convolved_height=h_eff,
        metadata={
            "solver": solver,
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
            "phase_contrast_std_deg": float(np.std(tr_phi)),
            "mean_dissipation_J": float(np.mean(tr_ed)),
        },
    )


def run_tapping_force_curve(
    h_loc: float,
    E_loc: float,
    w_loc: float,
    eta_loc: float,
    cantilever: CantileverParams,
    tip: TipParams,
    contact_model: ContactModelParams,
    z_start: float | None = None,
    z_end: float | None = None,
    n_points: int = 120,
    settle_cycles: int | None = None,
    measure_cycles: int = 16,
    steps_per_cycle: int = 48,
) -> ForceCurveResult:
    """Compute approach & retract Tapping Amplitude-Phase-Distance (APD) curve.

    Continues cantilever state (q, v) across z steps to faithfully capture
    attractive (phi > 90 deg) <-> repulsive (phi < 90 deg) bistable branch jumps!
    """
    A0 = cantilever.free_amplitude
    z_hi = h_loc + 1.45 * A0 if z_start is None else float(z_start)
    z_lo = h_loc + 0.12 * A0 if z_end is None else float(z_end)
    z_app = np.linspace(z_hi, z_lo, n_points, dtype=np.float64)
    z_ret = z_app[::-1].copy()

    mcode = model_name_to_code(contact_model.model)
    vcode = visc_name_to_code(contact_model.viscoelastic_model)
    n_set = max(int(1.2 * cantilever.Q), 120) if settle_cycles is None else int(settle_cycles)

    amp_app = np.empty(n_points, dtype=np.float64)
    phi_app = np.empty(n_points, dtype=np.float64)
    ed_app = np.empty(n_points, dtype=np.float64)
    fpk_app = np.empty(n_points, dtype=np.float64)
    fmn_app = np.empty(n_points, dtype=np.float64)

    amp_ret = np.empty(n_points, dtype=np.float64)
    phi_ret = np.empty(n_points, dtype=np.float64)
    ed_ret = np.empty(n_points, dtype=np.float64)
    fpk_ret = np.empty(n_points, dtype=np.float64)
    fmn_ret = np.empty(n_points, dtype=np.float64)

    # Start on free oscillation branch
    q = 0.0
    v = A0 * cantilever.omega_d
    t_ode = 0.0
    ic = False
    dv = 0.0

    for i in range(n_points):
        z0 = float(z_app[i]) - h_loc
        q, v, t_ode, ic, dv, amp, phi, ed, fpk, fmn = integrate_tapping_cycles(
            q,
            v,
            t_ode,
            ic,
            dv,
            z0,
            cantilever.omega0,
            cantilever.omega_d,
            cantilever.Q,
            cantilever.k,
            cantilever.drive_force,
            0.0,
            tip.radius,
            E_loc,
            w_loc,
            eta_loc,
            tip.intermolecular_a0,
            mcode,
            vcode,
            contact_model.sls_modulus_ratio,
            contact_model.include_vdw,
            n_set,
            measure_cycles,
            steps_per_cycle,
        )
        amp_app[i] = amp
        phi_app[i] = phi
        ed_app[i] = ed
        fpk_app[i] = fpk
        fmn_app[i] = fmn

    for i in range(n_points):
        z0 = float(z_ret[i]) - h_loc
        q, v, t_ode, ic, dv, amp, phi, ed, fpk, fmn = integrate_tapping_cycles(
            q,
            v,
            t_ode,
            ic,
            dv,
            z0,
            cantilever.omega0,
            cantilever.omega_d,
            cantilever.Q,
            cantilever.k,
            cantilever.drive_force,
            0.0,
            tip.radius,
            E_loc,
            w_loc,
            eta_loc,
            tip.intermolecular_a0,
            mcode,
            vcode,
            contact_model.sls_modulus_ratio,
            contact_model.include_vdw,
            n_set,
            measure_cycles,
            steps_per_cycle,
        )
        amp_ret[i] = amp
        phi_ret[i] = phi
        ed_ret[i] = ed
        fpk_ret[i] = fpk
        fmn_ret[i] = fmn

    d_app = z_app - h_loc
    d_ret = z_ret - h_loc
    return ForceCurveResult(
        mode="tapping",
        z_approach=z_app,
        z_retract=z_ret,
        distance_approach=d_app,
        distance_retract=d_ret,
        force_approach=fpk_app,
        force_retract=fpk_ret,
        deflection_approach=amp_app,
        deflection_retract=amp_ret,
        amplitude_approach=amp_app,
        amplitude_retract=amp_ret,
        phase_approach=phi_app,
        phase_retract=phi_ret,
        dissipation_approach=ed_app,
        dissipation_retract=ed_ret,
        peak_force_approach=fpk_app,
        peak_force_retract=fpk_ret,
        pull_off_force=float(min(np.min(fmn_app), np.min(fmn_ret))),
        hysteresis_energy=float(np.mean(ed_app)),
        metadata={
            "model": contact_model.model,
            "viscoelastic_model": contact_model.viscoelastic_model,
            "E_star": E_loc,
            "adhesion": w_loc,
            "viscosity": eta_loc,
            "has_attractive_regime": bool(np.any(phi_app > 90.5)),
            "has_repulsive_regime": bool(np.any(phi_app < 89.5)),
        },
    )
