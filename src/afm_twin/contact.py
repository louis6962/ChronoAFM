"""2D Contact-Mode AFM physics engine (Numba-JIT).

Solves quasi-static + viscoelastic normal tip-sample equilibrium (Hertz / DMT / JKR
with snap-in and pull-off hysteresis), Amontons-Coulomb + Bowden-Tabor lateral
friction stick-slip, finite-bandwidth PID Z-feedback, 1st/2nd-order piezo dynamics,
creep, 2D thermal drift, and Brownian thermal + detector noise.
"""

from __future__ import annotations

import math
import time

import numpy as np
from numba import njit

from .forces import (
    MODEL_DMT,
    MODEL_HERTZ,
    MODEL_JKR,
    VISC_KELVIN_VOIGT,
    VISC_NONE,
    VISC_SLS,
    advance_sls_state,
    jkr_force_from_radius,
    jkr_limits,
    model_name_to_code,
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
def _jkr_spring_pulloff_u(R: float, E_star: float, w: float, k: float) -> float:
    """Find u = sqrt(a) minimizing L(u) = F_JKR(u) + k * delta_JKR(u).

    L'(u) = (8*E*/R)*u^5 - 3*sqrt(8*pi*w*E*)*u^2 + (4*k/R)*u^3 - k*sqrt(2*pi*w/E*) = 0.
    Strictly increasing on [u_dc, u_fc], so bisection/Newton finds exact spring-coupled pull-off.
    """
    a_dc, _, _ = jkr_limits(R, E_star, w)
    a_fc = ((9.0 * math.pi * R * R * w) / (8.0 * E_star)) ** (1.0 / 3.0)
    lo = math.sqrt(a_dc)
    hi = math.sqrt(a_fc)
    c0 = math.sqrt(2.0 * math.pi * w / E_star)
    c1 = 3.0 * math.sqrt(8.0 * math.pi * w * E_star)

    for _ in range(36):
        mid = 0.5 * (lo + hi)
        m2 = mid * mid
        m3 = m2 * mid
        m5 = m3 * m2
        dL = (8.0 * E_star / R) * m5 - c1 * m2 + (4.0 * k / R) * m3 - k * c0
        if dL < 0.0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


@njit(cache=True, fastmath=False)
def solve_contact_equilibrium(
    z_c: float,
    h_eff: float,
    k: float,
    R: float,
    E_star: float,
    w: float,
    a0: float,
    model_code: int,
    include_vdw: bool,
    in_contact: bool,
) -> tuple[float, float, float, float, bool]:
    """Solve exact static equilibrium k * q = F_ts(z_c + q - h_eff) with branch tracking.

    Returns:
        (q_deflection [m], F_normal [N], distance_d [m], contact_radius_a [m], new_in_contact)
    """
    z0 = z_c - h_eff  # piezo height above effective surface
    d_onset = a0 if (model_code != MODEL_HERTZ or (include_vdw and w > 0.0)) else 0.0
    delta0 = d_onset - z0  # nominal overlap (positive when piezo pushes into surface)
    f_adh_dmt = 2.0 * math.pi * R * w if (w > 0.0 and model_code != MODEL_HERTZ) else 0.0
    C_vdw = 2.0 * math.pi * R * w * a0 * a0 if (include_vdw and w > 0.0) else 0.0

    # Non-contact snap-in threshold
    if C_vdw > 0.0:
        d_snap = (2.0 * C_vdw / k) ** (1.0 / 3.0)
        d_nc_min = a0 if a0 > d_snap else d_snap
        z0_snap = d_nc_min + C_vdw / (k * d_nc_min * d_nc_min)
    else:
        d_nc_min = d_onset
        z0_snap = d_onset

    # Branch switching logic (exact snap-in on approach, pull-off on retract)
    if not in_contact:
        if z0 <= z0_snap:
            in_contact = True

    if in_contact:
        if model_code == MODEL_JKR and w > 0.0:
            u_pull = _jkr_spring_pulloff_u(R, E_star, w, k)
            a_pull = u_pull * u_pull
            c0 = math.sqrt(2.0 * math.pi * w / E_star)
            delta_pull = (a_pull * a_pull) / R - c0 * u_pull
            f_pull = jkr_force_from_radius(a_pull, R, E_star, w)
            L_min = f_pull + k * delta_pull
            rhs = k * delta0
            if rhs < L_min:
                in_contact = False
            else:
                # Solve L(u) = F_JKR(u) + k * delta_JKR(u) = rhs for u >= u_pull
                c1 = 3.0 * math.sqrt(8.0 * math.pi * w * E_star)
                u_hertz = (R * max(delta0, 0.0)) ** 0.25
                u = max(u_pull * 1.05, u_hertz)
                for _ in range(20):
                    u2 = u * u
                    u3 = u2 * u
                    u4 = u2 * u2
                    u6 = u3 * u3
                    L_val = (
                        (4.0 * E_star / (3.0 * R)) * u6
                        - math.sqrt(8.0 * math.pi * w * E_star) * u3
                        + k * (u4 / R - c0 * u)
                    )
                    dL = (8.0 * E_star / R) * (u3 * u2) - c1 * u2 + (4.0 * k / R) * u3 - k * c0
                    if dL <= 0.0:
                        u = u_pull * 1.01
                        continue
                    step = (L_val - rhs) / dL
                    u_new = u - step
                    if u_new < u_pull:
                        u_new = 0.5 * (u + u_pull)
                    if abs(u_new - u) <= 1e-14 * max(u_new, 1e-18):
                        u = u_new
                        break
                    u = u_new
                a_c = u * u
                delta = (a_c * a_c) / R - c0 * u
                f_n = jkr_force_from_radius(a_c, R, E_star, w)
                q = f_n / k
                d = a0 - delta
                return q, f_n, d, a_c, True
        else:
            # Hertz or DMT: L(delta) = (4/3)*E**sqrt(R)*delta^(3/2) + k*delta - f_adh_dmt = k*delta0
            rhs = k * delta0 + f_adh_dmt
            if rhs < 0.0:
                in_contact = False
            else:
                coeff = (4.0 / 3.0) * E_star * math.sqrt(R)
                # Initial guess from pure indentation or pure spring
                d_guess_e = (rhs / max(coeff, 1e-30)) ** (2.0 / 3.0)
                d_guess_k = rhs / k
                delta = d_guess_e if d_guess_e < d_guess_k else d_guess_k
                if delta < 0.0:
                    delta = 0.0
                for _ in range(20):
                    s = math.sqrt(delta) if delta > 0.0 else 0.0
                    f_val = coeff * delta * s + k * delta - rhs
                    df_val = 1.5 * coeff * s + k
                    step = f_val / df_val
                    d_new = delta - step
                    if d_new < 0.0:
                        d_new = 0.0
                    if abs(d_new - delta) <= 1e-15 * max(d_new, 1e-18):
                        delta = d_new
                        break
                    delta = d_new
                f_n = coeff * (delta**1.5) - f_adh_dmt
                q = f_n / k
                d = d_onset - delta
                a_c = math.sqrt(R * delta) if delta > 0.0 else 0.0
                return q, f_n, d, a_c, True

    # Non-contact branch (d > d_nc_min)
    if C_vdw > 0.0 and z0 > z0_snap:
        d = z0
        for _ in range(16):
            inv_d2 = 1.0 / (d * d)
            f_val = k * d + C_vdw * inv_d2 - k * z0
            df_val = k - 2.0 * C_vdw * inv_d2 / d
            if df_val <= 0.0:
                d = 0.5 * (d + d_nc_min)
                continue
            d_new = d - f_val / df_val
            if d_new <= d_nc_min:
                d_new = 0.5 * (d + d_nc_min)
            if abs(d_new - d) <= 1e-14 * max(d_new, 1e-18):
                d = d_new
                break
            d = d_new
        f_n = -C_vdw / (d * d)
        q = f_n / k
        return q, f_n, d, 0.0, False

    # Purely free (no vdW or very far)
    return 0.0, 0.0, max(z0, d_onset), 0.0, False


@njit(cache=True, fastmath=False)
def _scan_contact_2d_kernel(
    h_eff: np.ndarray,
    modulus: np.ndarray,
    adhesion: np.ndarray,
    viscosity: np.ndarray,
    friction_mu: np.ndarray,
    friction_tau: np.ndarray,
    dx: float,
    dy: float,
    scan_speed: float,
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
    int,
    float,
]:
    """Full 2D raster contact-mode kernel with PID, piezo, creep, drift, stick-slip & adaptive v(x)."""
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

    dx_sub = dx / substeps
    v_curr = v_min if adaptive_speed else scan_speed
    prev_trace_row = np.zeros(nx, dtype=np.float64)
    e_sat_down = max(q_sp, 1e-10)
    e_max_up = max(cbf_e_max_ratio * q_sp, 1e-10)
    rho_line = 0.85

    # Initialize piezo engaged at (0, 0) at setpoint deflection q_sp
    E0 = modulus[0, 0]
    w0 = adhesion[0, 0]
    f_sp = k * q_sp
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

    for y in range(ny):
        # Forward (trace) scan: x = 0 -> nx-1
        for x in range(nx):
            f_pk = -1e30
            f_mn = 1e30
            q_last = 0.0
            flat_last = 0.0
            detached_px = False
            x_prev_px = float(x - 1) if x > 0 else 0.0
            mem_s = 0.0
            s_up = 0.0
            s_down = 0.0
            u_ff = 0.0
            if adaptive_speed:
                if use_cbf:
                    h_cur_est = z_p + q_sp - d_onset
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
                mu_loc = bilinear_sample(friction_mu, x_idx, y_idx)
                tau_loc = bilinear_sample(friction_tau, x_idx, y_idx)

                z_actual = z_p + z_creep
                q_eq, f_eq, d_eq, a_c, in_contact = solve_contact_equilibrium(
                    z_actual, h_loc, k, R, E_loc, w_loc, a0, model_code, include_vdw, in_contact
                )

                # Viscoelastic dynamic normal force correction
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

                # Lateral friction / stick-slip (Prandtl-Tomlinson / Coulomb + Bowden-Tabor)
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

                # PID + piezo update (local_gain = 1.0 in contact, 0.0 when parachuting)
                err = q_meas - q_sp
                loc_gain = 1.0 if in_contact else 0.0
                z_eng = h_loc + d_onset - z_creep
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
                            not in_contact,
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
                            not in_contact,
                            dt,
                            v_min,
                            v_max,
                            err_ref,
                            slope_ref,
                            slew_tau,
                        )

            tr_h[y, x] = z_p + q_sp - d_onset
            tr_err[y, x] = q_last - q_sp
            tr_fmax[y, x] = f_pk
            tr_fmin[y, x] = f_mn
            tr_flat[y, x] = flat_last
            tr_spd[y, x] = v_curr
            if detached_px:
                parachute_count += 1

        for x in range(nx):
            prev_trace_row[x] = tr_h[y, x]

        # Backward (retrace) scan: x = nx-1 -> 0
        if trace_retrace:
            for xi in range(nx):
                x = nx - 1 - xi
                f_pk = -1e30
                f_mn = 1e30
                q_last = 0.0
                flat_last = 0.0
                x_prev_px = float(x + 1) if xi > 0 else float(nx - 1)
                mem_s = 0.0
                s_up = 0.0
                s_down = 0.0
                u_ff = 0.0
                if adaptive_speed:
                    if use_cbf:
                        h_cur_est = z_p + q_sp - d_onset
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
                    x_nom_idx = x_prev_px + frac * (float(x) - x_prev_px) if xi > 0 else float(nx - 1)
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
                                not in_contact,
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
                                not in_contact,
                                dt,
                                v_min,
                                v_max,
                                err_ref,
                                slope_ref,
                                slew_tau,
                            )

                rt_h[y, x] = z_p + q_sp - d_onset
                rt_err[y, x] = q_last - q_sp
                rt_fmax[y, x] = f_pk
                rt_fmin[y, x] = f_mn
                rt_flat[y, x] = flat_last
                rt_spd[y, x] = v_curr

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
        parachute_count,
        t_sim,
    )


def run_contact_scan(
    sample: Sample2D,
    cantilever: CantileverParams,
    tip: TipParams,
    contact_model: ContactModelParams,
    feedback: FeedbackParams,
    scan: ScanParams,
) -> ScanResult:
    """Execute a full 2D contact-mode AFM raster scan (trace + optional retrace)."""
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

    v_x = scan.effective_scan_speed(sample.scan_size_x)
    v_min = float(scan.adaptive_v_min) if scan.adaptive_v_min is not None else v_x
    v_max = float(scan.adaptive_v_max) if scan.adaptive_v_max is not None else (8.0 * v_min)
    q_sp = feedback.setpoint_force / cantilever.k
    err_ref = (
        float(scan.adaptive_error_ref)
        if scan.adaptive_error_ref is not None
        else max(0.10 * q_sp, 0.2e-9)
    )
    mcode = model_name_to_code(contact_model.model)
    vcode = visc_name_to_code(contact_model.viscoelastic_model)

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
        parachute_count,
        t_sim_actual,
    ) = _scan_contact_2d_kernel(
        h_eff,
        modulus,
        adhesion,
        viscosity,
        mu,
        tau_s,
        sample.dx,
        sample.dy,
        v_x,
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

    elapsed = time.perf_counter() - t0
    n_px = sample.nx * sample.ny * (2 if scan.trace_retrace else 1)
    baseline_time = n_px * (sample.dx / v_min)
    phys_time = t_sim_actual if scan.adaptive_speed else n_px * (sample.dx / v_x)
    speedup = baseline_time / max(phys_time, 1e-12)

    # Summary metrics
    diff_tr = tr_h - height
    tracking_rmse_tr = float(np.sqrt(np.mean((diff_tr - np.mean(diff_tr)) ** 2)))
    tr_rt_rmse = (
        float(np.sqrt(np.mean((tr_h - rt_h) ** 2))) if scan.trace_retrace else 0.0
    )

    return ScanResult(
        mode="contact",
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
            "peak_force_max": float(np.max(tr_fmax)),
            "peak_force_p95": float(np.percentile(tr_fmax, 95)),
            "thermal_noise_rms_m": sigma_th,
        },
    )


def run_contact_force_curve(
    h_loc: float,
    E_loc: float,
    w_loc: float,
    cantilever: CantileverParams,
    tip: TipParams,
    contact_model: ContactModelParams,
    z_start: float | None = None,
    z_end: float | None = None,
    n_points: int = 200,
) -> ForceCurveResult:
    """Compute quasi-static approach and retract force-distance spectroscopy curve."""
    mcode = model_name_to_code(contact_model.model)
    z_hi = h_loc + 30e-9 if z_start is None else float(z_start)
    z_lo = h_loc - 25e-9 if z_end is None else float(z_end)
    z_app = np.linspace(z_hi, z_lo, n_points, dtype=np.float64)
    z_ret = z_app[::-1].copy()

    d_app = np.empty(n_points, dtype=np.float64)
    f_app = np.empty(n_points, dtype=np.float64)
    q_app = np.empty(n_points, dtype=np.float64)
    d_ret = np.empty(n_points, dtype=np.float64)
    f_ret = np.empty(n_points, dtype=np.float64)
    q_ret = np.empty(n_points, dtype=np.float64)

    in_contact = False
    snap_in_d = 0.0
    for i in range(n_points):
        prev_c = in_contact
        q, f, d, _, in_contact = solve_contact_equilibrium(
            float(z_app[i]),
            h_loc,
            cantilever.k,
            tip.radius,
            E_loc,
            w_loc,
            tip.intermolecular_a0,
            mcode,
            contact_model.include_vdw,
            in_contact,
        )
        if (not prev_c) and in_contact and i > 0:
            snap_in_d = float(d_app[i - 1])
        q_app[i] = q
        f_app[i] = f
        d_app[i] = d

    for i in range(n_points):
        q, f, d, _, in_contact = solve_contact_equilibrium(
            float(z_ret[i]),
            h_loc,
            cantilever.k,
            tip.radius,
            E_loc,
            w_loc,
            tip.intermolecular_a0,
            mcode,
            contact_model.include_vdw,
            in_contact,
        )
        q_ret[i] = q
        f_ret[i] = f
        d_ret[i] = d

    pull_off = float(np.min(f_ret))
    # Hysteresis energy = integral (F_app - F_ret_reversed) dz
    f_ret_aligned = f_ret[::-1]
    hyst_energy = float(abs(np.trapezoid(f_app - f_ret_aligned, z_app)))

    return ForceCurveResult(
        mode="contact",
        z_approach=z_app,
        z_retract=z_ret,
        distance_approach=d_app,
        distance_retract=d_ret,
        force_approach=f_app,
        force_retract=f_ret,
        deflection_approach=q_app,
        deflection_retract=q_ret,
        pull_off_force=pull_off,
        snap_in_distance=snap_in_d,
        hysteresis_energy=hyst_energy,
        metadata={"model": contact_model.model, "E_star": E_loc, "adhesion": w_loc},
    )
