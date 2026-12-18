"""AFM instrument artifacts: tip-radius geometric dilation, PID/piezo dynamics,
creep, 2D thermal drift, and Brownian cantilever thermal noise.
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit, prange

from .params import CantileverParams, FeedbackParams, TipParams


def _build_tip_profile_grid(
    tip: TipParams,
    dx: float,
    dy: float,
    max_height_span: float,
) -> tuple[np.ndarray, int, int]:
    """Construct discrete tip recession profile g(v, u) >= 0 [m] around apex (0, 0).

    g(v, u) is the vertical height of the tip surface ABOVE the primary apex at
    lateral offset (u = du*dx, v = dv*dy). Morphological dilation is then:
        h_eff(y, x) = max_{dv, du} ( h(y + dv, x + du) - g(dv, du) )
    """
    span = max(float(max_height_span), 1e-9)
    tan_theta = math.tan(math.radians(max(min(tip.half_angle_deg, 85.0), 1.0)))
    R = tip.radius

    # Conservative physical kernel radius where g(r) exceeds sample dynamic range
    if tip.shape == "parabolic":
        r_max = math.sqrt(2.0 * R * span)
    elif tip.shape == "spherical":
        r_max = max(R, R + span * tan_theta)
    elif tip.shape == "conical":
        r_max = R + span * tan_theta
    elif tip.shape == "blunted":
        r_max = tip.flat_radius + math.sqrt(2.0 * R * span) + span * tan_theta
    else:  # double
        ox, oy = tip.double_tip_offset_xy
        r_max = math.hypot(ox, oy) + math.sqrt(2.0 * max(R, tip.double_tip_radius) * span)

    # Cap kernel half-width to avoid huge convolution kernels on extreme scans
    rx = int(min(max(math.ceil(r_max / max(dx, 1e-12)), 1), 64))
    ry = int(min(max(math.ceil(r_max / max(dy, 1e-12)), 1), 64))

    du = (np.arange(-rx, rx + 1, dtype=np.float64)) * dx
    dv = (np.arange(-ry, ry + 1, dtype=np.float64)) * dy
    uu, vv = np.meshgrid(du, dv)
    rr = np.hypot(uu, vv)

    if tip.shape == "parabolic":
        g = (rr * rr) / (2.0 * R)
    elif tip.shape == "spherical":
        # Spherical cap tangentially joined to cone of half-angle theta
        cos_t = math.cos(math.radians(tip.half_angle_deg))
        sin_t = math.sin(math.radians(tip.half_angle_deg))
        r_join = R * cos_t
        g = np.where(
            rr <= r_join,
            R - np.sqrt(np.maximum(0.0, R * R - rr * rr)),
            R * (1.0 - sin_t) + (rr - r_join) / max(tan_theta, 1e-6),
        )
    elif tip.shape == "conical":
        # Rounded apex of radius R smoothly transitioning to cone
        r_join = R * math.cos(math.radians(tip.half_angle_deg))
        g_cone = np.maximum(0.0, rr - r_join) / max(tan_theta, 1e-6)
        g_apex = (np.minimum(rr, r_join) ** 2) / (2.0 * R)
        g = g_apex + g_cone
    elif tip.shape == "blunted":
        r_eff = np.maximum(0.0, rr - max(tip.flat_radius, 0.0))
        g = (r_eff * r_eff) / (2.0 * R)
    elif tip.shape == "double":
        g1 = (rr * rr) / (2.0 * R)
        ox, oy = tip.double_tip_offset_xy
        rr2 = np.hypot(uu - ox, vv - oy)
        g2 = max(tip.double_tip_dz, 0.0) + (rr2 * rr2) / (2.0 * max(tip.double_tip_radius, 1e-11))
        g = np.minimum(g1, g2)
    else:
        raise ValueError(f"Unknown tip shape: {tip.shape!r}")

    # Guarantee primary apex has zero recession
    g[ry, rx] = 0.0
    return np.ascontiguousarray(g, dtype=np.float64), ry, rx


@njit(parallel=True, cache=True, fastmath=False)
def _morphological_dilate_2d(
    height: np.ndarray,
    g_kernel: np.ndarray,
    ry: int,
    rx: int,
) -> np.ndarray:
    """Exact Villarrubia morphological dilation h_eff(y, x) = max(h(y+dv, x+du) - g(dv, du))."""
    ny, nx = height.shape
    out = np.empty((ny, nx), dtype=np.float64)
    ky_len = 2 * ry + 1
    kx_len = 2 * rx + 1

    for y in prange(ny):
        for x in range(nx):
            best = height[y, x]
            for j in range(ky_len):
                yy = y + j - ry
                if yy < 0:
                    yy = 0
                elif yy >= ny:
                    yy = ny - 1
                for i in range(kx_len):
                    xx = x + i - rx
                    if xx < 0:
                        xx = 0
                    elif xx >= nx:
                        xx = nx - 1
                    val = height[yy, xx] - g_kernel[j, i]
                    if val > best:
                        best = val
            out[y, x] = best
    return out


def convolve_tip_2d(
    height: np.ndarray,
    dx: float,
    dy: float,
    tip: TipParams,
) -> np.ndarray:
    """Apply finite tip-radius geometric morphological dilation to a 2D height map."""
    h = np.ascontiguousarray(height, dtype=np.float64)
    span = float(np.ptp(h))
    if span <= 0.0:
        return h.copy()
    g_kernel, ry, rx = _build_tip_profile_grid(tip, dx, dy, span)
    return _morphological_dilate_2d(h, g_kernel, ry, rx)


@njit(cache=True, fastmath=False)
def bilinear_sample(field: np.ndarray, x_idx: float, y_idx: float) -> float:
    """Bilinearly interpolate a 2D (ny, nx) array with clamped boundaries."""
    ny, nx = field.shape
    if x_idx <= 0.0:
        x_idx = 0.0
    elif x_idx >= nx - 1:
        x_idx = float(nx - 1)
    if y_idx <= 0.0:
        y_idx = 0.0
    elif y_idx >= ny - 1:
        y_idx = float(ny - 1)

    x0 = int(x_idx)
    y0 = int(y_idx)
    x1 = x0 + 1 if x0 + 1 < nx else x0
    y1 = y0 + 1 if y0 + 1 < ny else y0
    fx = x_idx - x0
    fy = y_idx - y0

    v00 = field[y0, x0]
    v10 = field[y0, x1]
    v01 = field[y1, x0]
    v11 = field[y1, x1]
    return (v00 * (1.0 - fx) + v10 * fx) * (1.0 - fy) + (v01 * (1.0 - fx) + v11 * fx) * fy


@njit(cache=True, fastmath=False)
def pid_piezo_step(
    error: float,
    local_gain: float,
    z_engage: float,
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
    u_ff: float = 0.0,
) -> tuple[float, float, float, float, float, float]:
    """Advance coupled continuous-time PID Z-feedback + 1st/2nd-order piezo + creep by dt.

    Sign convention:
        error > 0 means surface is higher than setpoint (deflection too high in contact,
        or amplitude too low in tapping) -> piezo must retract UP (z_p increases).
        local_gain in [0, 1] is -d(error)/d(z_p) (1.0 when engaged, 0.0 when detached/parachuting);
        z_engage is the piezo height below which a parachuting tip re-engages the sample.

    Returns:
        (new_integ, new_prev_error, new_d_filt, new_z_p, new_v_p, new_z_creep)
    """
    if dt <= 0.0:
        return integ, error, d_filt, z_p, v_p, z_creep

    # Filtered derivative (low-pass at 4 * omega_c)
    if kd > 0.0:
        raw_d = (error - prev_error) / dt
        alpha_d = math.exp(-4.0 * omega_c * dt)
        d_filt_new = alpha_d * d_filt + (1.0 - alpha_d) * raw_d
    else:
        d_filt_new = 0.0

    # Choose substeps resolving both actuator bandwidth omega_c and closed-loop rate ki*(1+kp)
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
        u1 = kp * e1 + ig + kd * d_filt_new + u_ff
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
        u2 = kp * e2 + ig2 + kd * d_filt_new + u_ff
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
        u3 = kp * e3 + ig3 + kd * d_filt_new + u_ff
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
        u4 = kp * e4 + ig4 + kd * d_filt_new + u_ff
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


def thermal_deflection_noise_std(
    cantilever: CantileverParams,
    feedback: FeedbackParams,
    mode: str,
) -> float:
    """Compute physical Brownian thermal noise RMS [m] in measurement bandwidth.

    - Contact mode (DC..B_meas << f0):
        sigma_q = sqrt(S_F * B_meas) / k = sqrt(4 * k_B * T * B_meas / (k * omega0 * Q))
      bounded above by equipartition sqrt(k_B * T / k).
    - Tapping mode (lock-in bandwidth B_lock around f0):
        sigma_A = sqrt(4 * k_B * T * Q * B_lock / (k * omega0))
      bounded above by equipartition sqrt(k_B * T / k).
    """
    if cantilever.temperature <= 0.0:
        return 0.0
    equipart = cantilever.thermal_rms_deflection
    bw = feedback.bandwidth_hz
    if mode == "contact":
        val = math.sqrt(cantilever.thermal_force_psd * bw) / cantilever.k
        return min(val, equipart)
    # Tapping: on-resonance transfer gain is Q/k
    val = math.sqrt(cantilever.thermal_force_psd * bw) * (cantilever.Q / cantilever.k)
    return min(val, equipart)


@njit(cache=True, fastmath=False)
def causal_memory_slope(
    prev_line: np.ndarray,
    has_prev: bool,
    x_px: int,
    direction: int,
    lookahead_px: int,
    dx: float,
) -> float:
    """Compute max |dh_prev/dx| over a strictly CAUSAL already-measured prior-line window.

    Uses ONLY past measured topography (row y-1 trace for trace, or row y trace for retrace),
    never accessing ground-truth sample height.
    """
    if not has_prev or lookahead_px <= 0 or dx <= 0.0:
        return 0.0
    nx = prev_line.size
    max_s = 0.0
    # Check small window ahead in scan direction on the ALREADY-MEASURED previous line
    for offset in range(-1, lookahead_px + 1):
        i = x_px + direction * offset
        if i < 0:
            i = 0
        elif i >= nx:
            i = nx - 1
        i_l = i - 1 if i > 0 else 0
        i_r = i + 1 if i + 1 < nx else nx - 1
        span = float(i_r - i_l) * dx
        if span > 0.0:
            s = abs(prev_line[i_r] - prev_line[i_l]) / span
            if s > max_s:
                max_s = s
    return max_s


@njit(cache=True, fastmath=False)
def adaptive_speed_update(
    v_curr: float,
    abs_error: float,
    abs_slope: float,
    mem_slope: float,
    parachuting: bool,
    dt: float,
    v_min: float,
    v_max: float,
    error_ref: float,
    slope_ref: float,
    slew_tau: float,
) -> float:
    """Physics-aware causal real-time scan velocity controller v(x, t) in [v_min, v_max].

    Cruises near v_max on flat low-error terraces and brakes rapidly toward v_min when
    feedback error, measured piezo slope, prior-line causal slope, or parachuting rises.
    """
    stress_err = abs_error / max(error_ref, 1e-13)
    eff_slope = abs_slope if abs_slope >= mem_slope else mem_slope
    stress_slp = eff_slope / max(slope_ref, 1e-6)
    stress = stress_err + stress_slp
    if parachuting:
        stress += 10.0

    v_target = v_min + (v_max - v_min) / (1.0 + stress * stress)
    if parachuting:
        return v_min

    # Asymmetric XY scanner slew: fast braking (0.2 * tau), smooth acceleration (tau)
    if slew_tau <= 1e-12:
        return v_target
    tau = 0.2 * slew_tau if v_target < v_curr else slew_tau
    decay = math.exp(-dt / tau)
    v_new = v_target + (v_curr - v_target) * decay
    if v_new < v_min:
        v_new = v_min
    elif v_new > v_max:
        v_new = v_max
    return v_new


@njit(cache=True, fastmath=False)
def causal_signed_slopes_and_ff(
    prev_line: np.ndarray,
    has_prev: bool,
    x_px: int,
    direction: int,
    v_curr: float,
    slew_tau: float,
    dx: float,
    h_meas_now: float,
    rho_line: float,
    ff_gain: float,
    innov_ref: float,
) -> tuple[float, float, float, float]:
    """Compute strictly CAUSAL signed slopes (s_up, s_down) over dynamic braking lookahead
    L_brake(v) = clip(ceil(1.5 * v * tau_brake / dx), 2, 24) px on the ALREADY-MEASURED
    prior line, plus innovation-gated causal Z-feedforward u_ff!

    Zero ground-truth access: uses ONLY past measured line `prev_line` and live innovation
    |prev_line[x_px] - h_meas_now|.

    Returns:
        (s_up >= 0, s_down >= 0, u_ff [m], new_rho_line in [0, 1])
    """
    if not has_prev or dx <= 0.0:
        return 0.0, 0.0, 0.0, 0.0
    nx = prev_line.size
    idx_now = x_px
    if idx_now < 0:
        idx_now = 0
    elif idx_now >= nx:
        idx_now = nx - 1

    # Live prediction innovation gates line coherence rho_line in [0, 1]
    innov = abs(prev_line[idx_now] - h_meas_now)
    ratio = innov / max(innov_ref, 1e-12)
    rho_inst = math.exp(-ratio * ratio)
    # Fast drop on novel defect (0.65), smooth recovery on coherent terrace (0.25)
    alpha_r = 0.65 if rho_inst < rho_line else 0.25
    new_rho = rho_line + alpha_r * (rho_inst - rho_line)

    # Dynamic braking horizon L_brake(v) in [2, 24] px
    tau_brake = max(0.2 * slew_tau, 1e-5)
    L_brake = int(math.ceil(1.5 * v_curr * tau_brake / dx))
    if L_brake < 2:
        L_brake = 2
    elif L_brake > 24:
        L_brake = 24

    s_up = 0.0
    s_down = 0.0
    for offset in range(0, L_brake + 1):
        i = idx_now + direction * offset
        i_next = i + direction
        if i < 0:
            i = 0
        elif i >= nx:
            i = nx - 1
        if i_next < 0:
            i_next = 0
        elif i_next >= nx:
            i_next = nx - 1
        if i != i_next:
            # Directional derivative dh/dx along current scan direction
            slope_dir = (prev_line[i_next] - prev_line[i]) / dx
            if slope_dir > s_up:
                s_up = slope_dir
            if -slope_dir > s_down:
                s_down = -slope_dir

    # Innovation-gated causal Z-pre-shaping feedforward (1-pixel ahead step delta)
    i_ahead = idx_now + direction
    if i_ahead < 0:
        i_ahead = 0
    elif i_ahead >= nx:
        i_ahead = nx - 1
    u_ff = ff_gain * new_rho * (prev_line[i_ahead] - prev_line[idx_now])
    return s_up, s_down, u_ff, new_rho


@njit(cache=True, fastmath=False)
def cbf_adaptive_speed_update(
    v_curr: float,
    signed_error: float,
    abs_slope_now: float,
    s_up: float,
    s_down: float,
    parachuting: bool,
    dt: float,
    ki: float,
    e_sat_down: float,
    e_max_up: float,
    cbf_gamma: float,
    cbf_alpha_down: float,
    v_min: float,
    v_max: float,
    error_ref: float,
    slope_ref: float,
    slew_tau: float,
) -> float:
    """Asymmetric Control Barrier Function (CBF) velocity controller enforcing simultaneous
    zero-parachuting (v_cbf_down) and zero-tip-crash (v_cbf_up) safety ceilings!

    - Zero-parachuting barrier (downward slopes s_down):
        v_cbf_down = ki * max(alpha_down * e_sat_down + gamma_cbf * min(e, 0), 0) / max(s_down, eps)
    - Zero-tip-crash barrier (upward slopes s_up):
        v_cbf_up   = ki * max(e_max_up - gamma_cbf * max(e, 0), 0) / max(s_up, eps)
    """
    if parachuting:
        return v_min

    # Reactive stress ceiling (handles unexpected novel features even when s_up == s_down == 0)
    stress_err = abs(signed_error) / max(error_ref, 1e-13)
    stress_slp = abs_slope_now / max(slope_ref, 1e-6)
    stress = stress_err + stress_slp
    v_react = v_min + (v_max - v_min) / (1.0 + stress * stress)

    # Asymmetric CBF barriers
    eps_s = 1e-6
    v_target = v_react
    if s_down > eps_s:
        num_down = ki * max(cbf_alpha_down * e_sat_down + cbf_gamma * min(signed_error, 0.0), 0.0)
        v_cbf_down = num_down / s_down
        if v_cbf_down < v_target:
            v_target = v_cbf_down

    if s_up > eps_s:
        num_up = ki * max(e_max_up - cbf_gamma * max(signed_error, 0.0), 0.0)
        v_cbf_up = num_up / s_up
        if v_cbf_up < v_target:
            v_target = v_cbf_up

    if v_target < v_min:
        v_target = v_min
    elif v_target > v_max:
        v_target = v_max

    if slew_tau <= 1e-12:
        return v_target
    tau = 0.2 * slew_tau if v_target < v_curr else slew_tau
    decay = math.exp(-dt / tau)
    v_new = v_target + (v_curr - v_target) * decay
    if v_new < v_min:
        v_new = v_min
    elif v_new > v_max:
        v_new = v_max
    return v_new


def closed_loop_transfer(
    freq_hz: np.ndarray,
    kp: float,
    ki_inv_s: float,
    bandwidth_hz: float,
    piezo_damping: float = 0.9,
    piezo_order: int = 1,
    creep_alpha: float = 0.0,
    creep_tau_s: float = 0.005,
) -> np.ndarray:
    """Canonical complex closed-loop AFM Z-feedback transfer function ``H_cl(i*2*pi*f)``.

    Models the coupled PI feedback loop, 1st/2nd-order piezo actuator dynamics,
    and 1st-order viscoelastic Z-piezo creep relaxation:

        L(iw) = (kp + ki / (iw)) * P(iw)
        C(iw) = 1 + creep_alpha / (1 + iw * creep_tau_s)
        H_cl(iw) = L(iw) / (1 + L(iw) * C(iw))
    """
    f = np.asarray(freq_hz, dtype=np.float64)
    w = 2.0 * math.pi * f
    u = f / max(float(bandwidth_hz), 1.0)
    if piezo_order == 1:
        p_iw = 1.0 / (1.0 + 1j * u)
    else:
        p_iw = 1.0 / ((1.0 - u * u) + 1j * 2.0 * float(piezo_damping) * u)
    h = np.ones_like(f, dtype=np.complex128)
    nz = np.abs(w) > 1e-12
    l_nz = (float(kp) + float(ki_inv_s) / (1j * w[nz])) * p_iw[nz]
    if creep_alpha > 0.0:
        c_nz = 1.0 + float(creep_alpha) / (1.0 + 1j * w[nz] * max(float(creep_tau_s), 1e-6))
        h[nz] = l_nz / (1.0 + l_nz * c_nz)
    else:
        h[nz] = l_nz / (1.0 + l_nz)
    return h
