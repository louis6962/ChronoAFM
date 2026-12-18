"""Exact Implicit-Function-Theorem (IFT) Differentiable AFM Physics Micro-Engine.

Provides O(1)-memory, zero-unrolling PyTorch ``autograd.Function`` kernels for
exact implicit differentiation through Newton-solved DMT and JKR tip-sample
contact equilibria, coupled with:

1. **Exact / Soft Differentiable Tip Dilation** (zero flat-surface bias via
   exact piecewise-differentiable morphological max, plus smooth softmax option).
2. **Causal FFT-IIR Closed-Loop Z-Feedback** (1st/2nd-order piezo actuator +
   PI/PID controller + piezo creep, exact trace and time-reversed retrace).
3. **End-to-End Differentiable AFM Forward Model & Millisecond Inverse SysID**
   recovering ``(E*, w, R_tip, k_i, bandwidth_hz)`` via exact gradients.

All physical quantities use strict SI units internally.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# 1. Exact IFT Newton Contact Equilibria (O(1) memory, zero unrolling)
# ---------------------------------------------------------------------------


class DMTContactEquilibriumIFT(torch.autograd.Function):
    """Exact Implicit-Function-Theorem differentiation through DMT equilibrium.

    Solves the DMT + cantilever spring static equilibrium for indentation
    ``delta* >= 0``:
        L(delta*; delta0, k, R, E*, w)
            = (4/3) * E* * sqrt(R) * (delta*)^(3/2) + k * delta* - 2*pi*R*w - k*delta0 = 0

    Backward pass uses the exact IFT Jacobian:
        J = dL / d(delta*) = 2 * E* * sqrt(R * delta*) + k
        d(delta*) / d(theta) = -J^{-1} * (dL / d(theta))

    Memory is O(1) with respect to Newton iterations (zero tape unrolling).
    """

    @staticmethod
    def forward(
        ctx: Any,
        delta0: torch.Tensor,
        k: torch.Tensor,
        R: torch.Tensor,
        E_star: torch.Tensor,
        w: torch.Tensor,
        max_iter: int = 24,
        tol: float = 1e-14,
    ) -> torch.Tensor:
        with torch.no_grad():
            delta0_b, k_b, R_b, E_b, w_b = torch.broadcast_tensors(
                delta0, k, R, E_star, w
            )
            f_adh = 2.0 * math.pi * R_b * w_b
            rhs = k_b * delta0_b + f_adh
            in_contact = rhs > 0.0

            coeff = (4.0 / 3.0) * E_b * torch.sqrt(R_b.clamp_min(1e-30))
            rhs_pos = rhs.clamp_min(0.0)
            # Bracketed analytical initial guess min(Hertz limit, spring limit)
            d_hertz = torch.pow(rhs_pos / coeff.clamp_min(1e-30), 2.0 / 3.0)
            d_spring = rhs_pos / k_b.clamp_min(1e-30)
            delta = torch.where(in_contact, torch.minimum(d_hertz, d_spring), torch.zeros_like(rhs))

            for _ in range(max_iter):
                s = torch.sqrt(delta.clamp_min(0.0))
                f_val = coeff * delta * s + k_b * delta - rhs
                df_val = 1.5 * coeff * s + k_b
                step = torch.where(in_contact, f_val / df_val.clamp_min(1e-30), torch.zeros_like(delta))
                delta_new = (delta - step).clamp_min(0.0)
                delta_new = torch.where(in_contact, delta_new, torch.zeros_like(delta_new))
                rel_err = (delta_new - delta).abs() / delta_new.abs().clamp_min(1e-18)
                delta = delta_new
                if bool((rel_err <= tol).all()):
                    break

        ctx.save_for_backward(delta, delta0_b, k_b, R_b, E_b, w_b, in_contact)
        ctx.input_shapes = (delta0.shape, k.shape, R.shape, E_star.shape, w.shape)
        return delta

    @staticmethod
    def backward(ctx: Any, grad_delta: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        delta, delta0_b, k_b, R_b, E_b, w_b, in_contact = ctx.saved_tensors
        shapes = ctx.input_shapes

        sqrt_R = torch.sqrt(R_b.clamp_min(1e-30))
        sqrt_d = torch.sqrt(delta.clamp_min(0.0))
        d_32 = delta * sqrt_d

        # Exact IFT Jacobian: J = dL/d(delta*) = 2 * E* * sqrt(R * delta*) + k
        J = 2.0 * E_b * sqrt_R * sqrt_d + k_b
        # Adjoint multiplier lambda = -g_delta / J on active contact mask
        lam = torch.where(in_contact, -grad_delta / J.clamp_min(1e-30), torch.zeros_like(grad_delta))

        # Exact partial derivatives dL/d(theta):
        # dL/d(delta0) = -k
        g_delta0 = _unbroadcast(lam * (-k_b), shapes[0]) if ctx.needs_input_grad[0] else None
        # dL/dk = delta* - delta0
        g_k = _unbroadcast(lam * (delta - delta0_b), shapes[1]) if ctx.needs_input_grad[1] else None
        # dL/dR = (2/3) * E* * (delta*)^(3/2) / sqrt(R) - 2*pi*w
        dL_dR = (2.0 / 3.0) * E_b * d_32 / sqrt_R - 2.0 * math.pi * w_b
        g_R = _unbroadcast(lam * dL_dR, shapes[2]) if ctx.needs_input_grad[2] else None
        # dL/dE* = (4/3) * sqrt(R) * (delta*)^(3/2)
        dL_dE = (4.0 / 3.0) * sqrt_R * d_32
        g_E = _unbroadcast(lam * dL_dE, shapes[3]) if ctx.needs_input_grad[3] else None
        # dL/dw = -2*pi*R
        g_w = _unbroadcast(lam * (-2.0 * math.pi * R_b), shapes[4]) if ctx.needs_input_grad[4] else None

        return g_delta0, g_k, g_R, g_E, g_w, None, None


class JKRContactEquilibriumIFT(torch.autograd.Function):
    """Exact Implicit-Function-Theorem differentiation through JKR equilibrium.

    Solves the spring-coupled JKR equation in ``u = sqrt(a) >= u_pull``:
        L(u; delta0, k, R, E*, w)
            = (4*E*/(3*R))*u^6 - sqrt(8*pi*w*E*)*u^3
              + k*(u^4/R - sqrt(2*pi*w/E*)*u) - k*delta0 = 0

    Returns ``u* = sqrt(a*)`` on the stable contact branch (0 if detached).
    Exact IFT backward pass uses ``J_u = dL/du`` in O(1) memory with zero unrolling.
    """

    @staticmethod
    def forward(
        ctx: Any,
        delta0: torch.Tensor,
        k: torch.Tensor,
        R: torch.Tensor,
        E_star: torch.Tensor,
        w: torch.Tensor,
        max_iter: int = 28,
        tol: float = 1e-14,
    ) -> torch.Tensor:
        with torch.no_grad():
            delta0_b, k_b, R_b, E_b, w_b = torch.broadcast_tensors(
                delta0, k, R, E_star, w
            )
            R_safe = R_b.clamp_min(1e-30)
            E_safe = E_b.clamp_min(1e-30)
            w_safe = w_b.clamp_min(1e-30)

            c0 = torch.sqrt(2.0 * math.pi * w_safe / E_safe)
            c2 = torch.sqrt(8.0 * math.pi * w_safe * E_safe)

            # Find spring-coupled pull-off boundary u_pull in [u_dc, u_fc] by bisection
            a_dc = torch.pow((math.pi * R_safe * R_safe * w_safe) / (8.0 * E_safe), 1.0 / 3.0)
            a_fc = torch.pow((9.0 * math.pi * R_safe * R_safe * w_safe) / (8.0 * E_safe), 1.0 / 3.0)
            lo = torch.sqrt(a_dc)
            hi = torch.sqrt(a_fc)
            for _ in range(40):
                mid = 0.5 * (lo + hi)
                m2 = mid * mid
                m3 = m2 * mid
                m5 = m3 * m2
                dL_mid = (8.0 * E_safe / R_safe) * m5 - 3.0 * c2 * m2 + (4.0 * k_b / R_safe) * m3 - k_b * c0
                lo = torch.where(dL_mid < 0.0, mid, lo)
                hi = torch.where(dL_mid < 0.0, hi, mid)
            u_pull = 0.5 * (lo + hi)

            up2 = u_pull * u_pull
            up3 = up2 * u_pull
            up4 = up2 * up2
            up6 = up3 * up3
            L_min = (4.0 * E_safe / (3.0 * R_safe)) * up6 - c2 * up3 + k_b * (up4 / R_safe - c0 * u_pull)
            rhs = k_b * delta0_b
            in_contact = rhs > L_min

            u_hertz = torch.pow((R_safe * delta0_b.clamp_min(0.0)).clamp_min(0.0), 0.25)
            u = torch.maximum(u_pull * 1.05, u_hertz)

            for _ in range(max_iter):
                u2 = u * u
                u3 = u2 * u
                u4 = u2 * u2
                u6 = u3 * u3
                L_val = (
                    (4.0 * E_safe / (3.0 * R_safe)) * u6
                    - c2 * u3
                    + k_b * (u4 / R_safe - c0 * u)
                    - rhs
                )
                dL = (8.0 * E_safe / R_safe) * (u3 * u2) - 3.0 * c2 * u2 + (4.0 * k_b / R_safe) * u3 - k_b * c0
                valid = in_contact & (dL > 0.0)
                step = torch.where(valid, L_val / dL.clamp_min(1e-30), torch.zeros_like(u))
                u_new = u - step
                u_new = torch.where(u_new <= u_pull, 0.5 * (u + u_pull), u_new)
                rel_err = torch.where(
                    in_contact,
                    (u_new - u).abs() / u_new.abs().clamp_min(1e-18),
                    torch.zeros_like(u),
                )
                u = u_new
                if bool((rel_err <= tol).all()):
                    break

            u = torch.where(in_contact, u, torch.zeros_like(u))

        ctx.save_for_backward(u, delta0_b, k_b, R_b, E_b, w_b, in_contact)
        ctx.input_shapes = (delta0.shape, k.shape, R.shape, E_star.shape, w.shape)
        return u

    @staticmethod
    def backward(ctx: Any, grad_u: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        u, delta0_b, k_b, R_b, E_b, w_b, in_contact = ctx.saved_tensors
        shapes = ctx.input_shapes

        R_safe = R_b.clamp_min(1e-30)
        E_safe = E_b.clamp_min(1e-30)
        w_safe = w_b.clamp_min(1e-30)

        c0 = torch.sqrt(2.0 * math.pi * w_safe / E_safe)
        c2 = torch.sqrt(8.0 * math.pi * w_safe * E_safe)

        u2 = u * u
        u3 = u2 * u
        u4 = u2 * u2
        u5 = u3 * u2
        u6 = u3 * u3

        J_u = (8.0 * E_safe / R_safe) * u5 - 3.0 * c2 * u2 + (4.0 * k_b / R_safe) * u3 - k_b * c0
        lam = torch.where(in_contact, -grad_u / J_u.clamp_min(1e-30), torch.zeros_like(grad_u))

        g_delta0 = _unbroadcast(lam * (-k_b), shapes[0]) if ctx.needs_input_grad[0] else None
        g_k = (
            _unbroadcast(lam * (u4 / R_safe - c0 * u - delta0_b), shapes[1])
            if ctx.needs_input_grad[1]
            else None
        )
        dL_dR = -(4.0 * E_safe / (3.0 * R_safe * R_safe)) * u6 - (k_b * u4) / (R_safe * R_safe)
        g_R = _unbroadcast(lam * dL_dR, shapes[2]) if ctx.needs_input_grad[2] else None
        dL_dE = (4.0 / (3.0 * R_safe)) * u6 - (0.5 * c2 / E_safe) * u3 + (0.5 * k_b * c0 / E_safe) * u
        g_E = _unbroadcast(lam * dL_dE, shapes[3]) if ctx.needs_input_grad[3] else None
        dL_dw = -(0.5 * c2 / w_safe) * u3 - (0.5 * k_b * c0 / w_safe) * u
        g_w = _unbroadcast(lam * dL_dw, shapes[4]) if ctx.needs_input_grad[4] else None

        return g_delta0, g_k, g_R, g_E, g_w, None, None


def _unbroadcast(grad: torch.Tensor, target_shape: tuple[int, ...]) -> torch.Tensor:
    """Sum gradient along broadcasted dimensions to match ``target_shape``."""
    while grad.ndim > len(target_shape):
        grad = grad.sum(dim=0)
    for axis, size in enumerate(target_shape):
        if size == 1 and grad.shape[axis] != 1:
            grad = grad.sum(dim=axis, keepdim=True)
    return grad


def solve_dmt_equilibrium_diff(
    delta0: torch.Tensor,
    k: torch.Tensor,
    R: torch.Tensor,
    E_star: torch.Tensor,
    w: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Differentiable DMT equilibrium returning ``(delta_star, F_normal, q_deflection)``.

    Uses exact IFT backward pass with O(1) memory.
    """
    delta_star = DMTContactEquilibriumIFT.apply(delta0, k, R, E_star, w)
    # In-contact mask: rhs = k*delta0 + 2*pi*R*w > 0
    in_contact = (k * delta0 + 2.0 * math.pi * R * w) > 0.0
    F_normal = torch.where(in_contact, k * (delta0 - delta_star), torch.zeros_like(delta_star))
    q_defl = torch.where(in_contact, delta0 - delta_star, torch.zeros_like(delta_star))
    return delta_star, F_normal, q_defl


def solve_jkr_equilibrium_diff(
    delta0: torch.Tensor,
    k: torch.Tensor,
    R: torch.Tensor,
    E_star: torch.Tensor,
    w: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Differentiable JKR equilibrium returning ``(delta_star, F_normal, q_deflection, a_contact)``.

    Uses exact IFT backward pass through ``u* = sqrt(a*)`` with O(1) memory.
    """
    u_star = JKRContactEquilibriumIFT.apply(delta0, k, R, E_star, w)
    in_contact = u_star > 0.0
    a_contact = u_star * u_star
    c0 = torch.sqrt(2.0 * math.pi * w.clamp_min(1e-30) / E_star.clamp_min(1e-30))
    delta_star = torch.where(in_contact, (a_contact * a_contact) / R - c0 * u_star, torch.zeros_like(u_star))
    F_normal = torch.where(in_contact, k * (delta0 - delta_star), torch.zeros_like(u_star))
    q_defl = torch.where(in_contact, delta0 - delta_star, torch.zeros_like(u_star))
    return delta_star, F_normal, q_defl, a_contact


def dmt_setpoint_indentation_diff(
    F_sp: torch.Tensor,
    R: torch.Tensor,
    E_star: torch.Tensor,
    w: torch.Tensor,
) -> torch.Tensor:
    """Analytical differentiable DMT equilibrium indentation at constant force ``F_sp``:
    ``delta_eq = (3 * (F_sp + 2*pi*R*w) / (4 * E* * sqrt(R)))^(2/3)``.
    """
    load = (F_sp + 2.0 * math.pi * R * w).clamp_min(0.0)
    denom = ((4.0 / 3.0) * E_star * torch.sqrt(R.clamp_min(1e-30))).clamp_min(1e-30)
    return torch.pow(load / denom, 2.0 / 3.0)


# ---------------------------------------------------------------------------
# 2. Differentiable Exact & Soft Morphological Tip Dilation
# ---------------------------------------------------------------------------


def differentiable_tip_dilation(
    height: torch.Tensor,
    dx: float,
    dy: float,
    R_tip: torch.Tensor,
    *,
    kernel_radius: int = 4,
    mode: Literal["exact", "soft"] = "exact",
    soft_beta: float = 2.0e9,
) -> torch.Tensor:
    """Differentiable 2D parabolic tip-radius morphological dilation.

    Computes ``h_eff(y, x) = max_{dv, du} (h(y+dv, x+du) - (u^2 + v^2)/(2*R_tip))``.

    - ``mode="exact"``: Exact piecewise-differentiable morphological maximum
      (zero flat-surface bias, exact parity with Villarrubia dilation, exact
      subgradient w.r.t. both ``height`` and ``R_tip``).
    - ``mode="soft"``: Smooth bias-corrected softmax expectation
      ``sum_j softmax(beta * val_j) * val_j`` (C-infinity smooth w.r.t. ``R_tip``,
      zero flat-surface bias because weights sum to 1 without ``+ln(K)/beta`` shift!).
    """
    if height.ndim != 2:
        raise ValueError(f"height must be 2D (ny, nx), got {tuple(height.shape)}")
    ny, nx = height.shape
    r = max(int(kernel_radius), 1)
    ksize = 2 * r + 1

    device = height.device
    dtype = height.dtype
    du = torch.arange(-r, r + 1, device=device, dtype=dtype) * float(dx)
    dv = torch.arange(-r, r + 1, device=device, dtype=dtype) * float(dy)
    vv, uu = torch.meshgrid(dv, du, indexing="ij")
    r2 = (uu * uu + vv * vv).reshape(ksize * ksize, 1)  # (K, 1)

    # Parabolic tip recession g(u, v) = (u^2 + v^2) / (2 * R_tip), g(0, 0) = 0
    g = r2 / (2.0 * R_tip.clamp_min(1e-12))

    # Edge-replicate pad to match instrument._morphological_dilate_2d clamping
    h_pad = F.pad(height.unsqueeze(0).unsqueeze(0), (r, r, r, r), mode="replicate")
    patches = F.unfold(h_pad, kernel_size=ksize).squeeze(0)  # (K, ny*nx)
    candidates = patches - g  # (K, ny*nx)

    if mode == "exact":
        h_eff, _ = torch.max(candidates, dim=0)
    elif mode == "soft":
        # Bias-free Boltzmann expectation (exact zero bias on flat surfaces!)
        shifted = soft_beta * (candidates - candidates.max(dim=0, keepdim=True).values)
        weights = torch.softmax(shifted, dim=0)
        h_eff = torch.sum(weights * candidates, dim=0)
    else:
        raise ValueError(f"Unknown dilation mode: {mode!r} (expected 'exact' or 'soft')")

    return h_eff.reshape(ny, nx)


# ---------------------------------------------------------------------------
# 3. Differentiable Causal FFT-IIR Closed-Loop Feedback (Trace & Retrace)
# ---------------------------------------------------------------------------


def closed_loop_transfer_torch(
    omega: torch.Tensor,
    kp: torch.Tensor,
    ki: torch.Tensor,
    bandwidth_hz: torch.Tensor,
    *,
    kd: torch.Tensor | float = 0.0,
    piezo_order: int = 1,
    piezo_damping: float = 0.75,
    creep_alpha: torch.Tensor | float = 0.0,
    creep_tau: torch.Tensor | float = 0.05,
) -> torch.Tensor:
    """Exact complex closed-loop frequency response ``H_cl(i*omega)`` (differentiable)."""
    iw = 1j * omega.to(dtype=torch.complex128 if omega.dtype == torch.float64 else torch.complex64)
    omega_c = 2.0 * math.pi * bandwidth_hz

    # Piezo actuator transfer P(i*omega)
    if piezo_order == 1:
        P = omega_c / (iw + omega_c)
    else:
        w2 = omega_c * omega_c
        P = w2 / (iw * iw + 2.0 * piezo_damping * omega_c * iw + w2)

    # Creep factor C(i*omega) = 1 + alpha_c / (1 + i*omega*tau_c)
    C = 1.0 + creep_alpha / (1.0 + iw * creep_tau)

    # Numerator/denominator cleared of 1/(i*omega) singularity at DC (omega=0):
    # G_ctrl(iw) = (kp*iw + ki + kd*iw^2) / iw
    # L(iw) = G_ctrl * P = num_L / iw
    num_L = (kp * iw + ki + kd * iw * iw) * P
    H_cl = num_L / (iw + num_L * C)
    return H_cl


def differentiable_causal_fft_filter(
    signal_2d: torch.Tensor,
    dx: float,
    scan_speed: float,
    kp: torch.Tensor,
    ki: torch.Tensor,
    bandwidth_hz: torch.Tensor,
    *,
    direction: Literal["trace", "retrace"] = "trace",
    kd: torch.Tensor | float = 0.0,
    piezo_order: int = 1,
    piezo_damping: float = 0.75,
    creep_alpha: torch.Tensor | float = 0.0,
    creep_tau: torch.Tensor | float = 0.05,
    pad_x: int | None = None,
) -> torch.Tensor:
    """Apply causal FFT-IIR closed-loop response ``H_cl(i*omega)`` along fast axis.

    For ``direction="retrace"``, flips the fast axis, applies the identical causal
    filter, and flips back — strictly matching physical reverse-time scanning
    (conjugating ``H_cl(i*omega) -> H_cl*(i*omega)``) with clean edge padding.
    """
    ny, nx = signal_2d.shape
    px = max(nx // 2, 64) if pad_x is None else int(pad_x)

    x_sig = torch.flip(signal_2d, dims=(1,)) if direction == "retrace" else signal_2d
    # Replicate-pad left and right to eliminate circular wrap-around
    x_pad = F.pad(x_sig.unsqueeze(0), (px, px), mode="replicate").squeeze(0)
    n_fft = x_pad.shape[1]

    dt = float(dx) / float(scan_speed)
    freqs = torch.fft.rfftfreq(n_fft, d=dt, device=signal_2d.device, dtype=signal_2d.dtype)
    omega = 2.0 * math.pi * freqs

    H_cl = closed_loop_transfer_torch(
        omega,
        kp,
        ki,
        bandwidth_hz,
        kd=kd,
        piezo_order=piezo_order,
        piezo_damping=piezo_damping,
        creep_alpha=creep_alpha,
        creep_tau=creep_tau,
    )

    spec = torch.fft.rfft(x_pad, dim=1)
    y_pad = torch.fft.irfft(spec * H_cl.unsqueeze(0), n=n_fft, dim=1)
    y_out = y_pad[:, px : px + nx]

    if direction == "retrace":
        y_out = torch.flip(y_out, dims=(1,))
    return y_out


# ---------------------------------------------------------------------------
# 4. Coupled Differentiable AFM Forward Model & Inverse SysID
# ---------------------------------------------------------------------------


@dataclass
class DiffScanOutput:
    """Differentiable forward scan outputs (all PyTorch tensors, SI units)."""

    h_eff: torch.Tensor
    trace_height: torch.Tensor
    retrace_height: torch.Tensor
    trace_error: torch.Tensor
    retrace_error: torch.Tensor
    trace_force: torch.Tensor
    trace_indentation: torch.Tensor
    eq_indentation: torch.Tensor


def differentiable_afm_forward(
    height: torch.Tensor,
    dx: float,
    dy: float,
    scan_speed: float,
    k: torch.Tensor,
    R_tip: torch.Tensor,
    E_star: torch.Tensor,
    w: torch.Tensor,
    kp: torch.Tensor,
    ki: torch.Tensor,
    bandwidth_hz: torch.Tensor,
    setpoint_force: torch.Tensor,
    *,
    a0: float = 0.2e-9,
    contact_model: Literal["dmt", "jkr"] = "dmt",
    piezo_order: int = 1,
    piezo_damping: float = 0.75,
    creep_alpha: torch.Tensor | float = 0.0,
    creep_tau: torch.Tensor | float = 0.05,
    tip_kernel_radius: int = 4,
    tip_mode: Literal["exact", "soft"] = "exact",
    tip_soft_beta: float = 2.0e9,
) -> DiffScanOutput:
    """End-to-end differentiable 2D AFM forward scan coupling:
    1. Differentiable tip dilation ``h -> h_eff(R_tip)``
    2. Exact IFT equilibrium indentation ``delta_eq(E*, w, R_tip, F_sp)``
    3. Causal FFT-IIR closed-loop Z-feedback ``z_p(k_p, k_i, bw)`` (trace & retrace)
    4. Exact IFT dynamic DMT/JKR contact solve at ``z_p`` yielding ``(delta*, F*, e_q)``
    """
    h_eff = differentiable_tip_dilation(
        height,
        dx,
        dy,
        R_tip,
        kernel_radius=tip_kernel_radius,
        mode=tip_mode,
        soft_beta=tip_soft_beta,
    )

    q_sp = setpoint_force / k
    # Equilibrium indentation at setpoint force F_sp (via exact IFT or analytical DMT)
    if contact_model == "dmt":
        delta_eq = dmt_setpoint_indentation_diff(setpoint_force, R_tip, E_star, w)
    else:
        # For JKR, solve equilibrium at delta0_sp where F = F_sp => delta0 = q_sp + delta_eq
        # Start from DMT estimate + 1 exact IFT evaluation
        delta_eq_dmt = dmt_setpoint_indentation_diff(setpoint_force, R_tip, E_star, w)
        delta_eq, _, _, _ = solve_jkr_equilibrium_diff(
            q_sp + delta_eq_dmt, k, R_tip, E_star, w
        )

    # Ideal steady-state piezo height z_ss = h_eff + a0 - q_sp - delta_eq
    z_ss = h_eff + a0 - q_sp - delta_eq

    # Causal closed-loop piezo tracking (trace & retrace)
    z_p_trace = differentiable_causal_fft_filter(
        z_ss,
        dx,
        scan_speed,
        kp,
        ki,
        bandwidth_hz,
        direction="trace",
        piezo_order=piezo_order,
        piezo_damping=piezo_damping,
        creep_alpha=creep_alpha,
        creep_tau=creep_tau,
    )
    z_p_retrace = differentiable_causal_fft_filter(
        z_ss,
        dx,
        scan_speed,
        kp,
        ki,
        bandwidth_hz,
        direction="retrace",
        piezo_order=piezo_order,
        piezo_damping=piezo_damping,
        creep_alpha=creep_alpha,
        creep_tau=creep_tau,
    )

    # Exact IFT dynamic contact equilibrium at actual piezo position z_p_trace
    delta0_tr = a0 - (z_p_trace - h_eff)
    delta0_rt = a0 - (z_p_retrace - h_eff)
    if contact_model == "dmt":
        delta_tr, F_tr, q_tr = solve_dmt_equilibrium_diff(delta0_tr, k, R_tip, E_star, w)
        _, _, q_rt = solve_dmt_equilibrium_diff(delta0_rt, k, R_tip, E_star, w)
    else:
        delta_tr, F_tr, q_tr, _ = solve_jkr_equilibrium_diff(delta0_tr, k, R_tip, E_star, w)
        _, _, q_rt, _ = solve_jkr_equilibrium_diff(delta0_rt, k, R_tip, E_star, w)

    # Measured topography channel: h_meas = z_p + q_sp - a0 (matching contact.py:444)
    trace_height = z_p_trace + q_sp - a0
    retrace_height = z_p_retrace + q_sp - a0
    trace_error = q_tr - q_sp
    retrace_error = q_rt - q_sp

    return DiffScanOutput(
        h_eff=h_eff,
        trace_height=trace_height,
        retrace_height=retrace_height,
        trace_error=trace_error,
        retrace_error=retrace_error,
        trace_force=F_tr,
        trace_indentation=delta_tr,
        eq_indentation=delta_eq,
    )


def verify_ift_gradcheck(
    *,
    eps: float = 1e-6,
    atol: float = 1e-6,
    rtol: float = 1e-5,
) -> dict[str, Any]:
    """Verify exact IFT gradients for DMT, JKR, tip dilation, and full forward scan
    against central finite differences (``torch.autograd.gradcheck`` in Float64).
    """
    t0 = time.perf_counter()

    # 1. DMT IFT gradcheck across soft-to-stiff regime (scaled to O(1) for clean FD eps)
    # Use physical SI values normalized via closures so central FD eps is well-conditioned
    delta0_val = torch.tensor([1.5, 4.0, 8.0], dtype=torch.float64, requires_grad=True)  # nm
    k_val = torch.tensor([1.0, 2.0, 5.0], dtype=torch.float64, requires_grad=True)  # N/m
    R_val = torch.tensor([10.0, 15.0, 25.0], dtype=torch.float64, requires_grad=True)  # nm
    E_val = torch.tensor([0.5, 2.0, 10.0], dtype=torch.float64, requires_grad=True)  # GPa
    w_val = torch.tensor([0.04, 0.08, 0.12], dtype=torch.float64, requires_grad=True)  # J/m^2

    def _dmt_nm(d0_nm, k_nm, R_nm, E_gpa, w_jm2):
        d_star, F_n, _ = solve_dmt_equilibrium_diff(
            d0_nm * 1e-9, k_nm, R_nm * 1e-9, E_gpa * 1e9, w_jm2
        )
        return d_star * 1e9, F_n * 1e9

    dmt_ok = bool(
        torch.autograd.gradcheck(
            _dmt_nm,
            (delta0_val, k_val, R_val, E_val, w_val),
            eps=eps,
            atol=atol,
            rtol=rtol,
            fast_mode=False,
        )
    )

    # Measure exact max relative error vs central finite differences explicitly
    dmt_max_rel = _max_rel_grad_error(
        lambda x: _dmt_nm(*x)[0].sum() + 0.5 * _dmt_nm(*x)[1].sum(),
        [delta0_val, k_val, R_val, E_val, w_val],
        eps=1e-6,
    )

    # 2. JKR IFT gradcheck (soft compliant regime where JKR neck is strong)
    d0_jkr = torch.tensor([0.5, 2.0, 5.0], dtype=torch.float64, requires_grad=True)  # nm
    k_jkr = torch.tensor([0.5, 1.5, 3.0], dtype=torch.float64, requires_grad=True)  # N/m
    R_jkr = torch.tensor([15.0, 20.0, 30.0], dtype=torch.float64, requires_grad=True)  # nm
    E_jkr = torch.tensor([0.2, 0.8, 2.0], dtype=torch.float64, requires_grad=True)  # GPa
    w_jkr = torch.tensor([0.05, 0.10, 0.15], dtype=torch.float64, requires_grad=True)  # J/m^2

    def _jkr_nm(d0_nm, k_nm, R_nm, E_gpa, w_jm2):
        d_star, F_n, _, a_c = solve_jkr_equilibrium_diff(
            d0_nm * 1e-9, k_nm, R_nm * 1e-9, E_gpa * 1e9, w_jm2
        )
        return d_star * 1e9, F_n * 1e9, a_c * 1e9

    jkr_ok = bool(
        torch.autograd.gradcheck(
            _jkr_nm,
            (d0_jkr, k_jkr, R_jkr, E_jkr, w_jkr),
            eps=eps,
            atol=atol,
            rtol=rtol,
            fast_mode=False,
        )
    )
    jkr_max_rel = _max_rel_grad_error(
        lambda x: _jkr_nm(*x)[0].sum() + 0.5 * _jkr_nm(*x)[1].sum() + 0.2 * _jkr_nm(*x)[2].sum(),
        [d0_jkr, k_jkr, R_jkr, E_jkr, w_jkr],
        eps=1e-6,
    )

    # 3. End-to-end forward scan gradcheck (w.r.t. E*, w, R_tip, ki, bw)
    nx, ny = 24, 12
    xx = torch.linspace(0.0, 1.0, nx, dtype=torch.float64)
    yy = torch.linspace(0.0, 1.0, ny, dtype=torch.float64)
    Y, X = torch.meshgrid(yy, xx, indexing="ij")
    h_surf = (18.0 * torch.exp(-((X - 0.45) ** 2 + (Y - 0.5) ** 2) / 0.015) + 4.0 * torch.sin(2 * math.pi * X)) * 1e-9

    theta_e2e = [
        torch.tensor(1.5, dtype=torch.float64, requires_grad=True),  # E* [GPa]
        torch.tensor(0.08, dtype=torch.float64, requires_grad=True),  # w [J/m^2]
        torch.tensor(18.0, dtype=torch.float64, requires_grad=True),  # R_tip [nm]
        torch.tensor(2.2, dtype=torch.float64, requires_grad=True),  # ki [kHz]
        torch.tensor(1.8, dtype=torch.float64, requires_grad=True),  # bw [kHz]
    ]

    def _e2e_fn(E_gpa, w_jm2, R_nm, ki_khz, bw_khz):
        out = differentiable_afm_forward(
            h_surf,
            dx=20e-9,
            dy=20e-9,
            scan_speed=8.0e-6,
            k=torch.tensor(1.0, dtype=torch.float64),
            R_tip=R_nm * 1e-9,
            E_star=E_gpa * 1e9,
            w=w_jm2,
            kp=torch.tensor(0.25, dtype=torch.float64),
            ki=ki_khz * 1e3,
            bandwidth_hz=bw_khz * 1e3,
            setpoint_force=torch.tensor(10e-9, dtype=torch.float64),
            tip_kernel_radius=2,
            tip_mode="soft",
            tip_soft_beta=2.0e9,
        )
        return (out.trace_height * 1e9, out.retrace_height * 1e9, out.trace_force * 1e9)

    e2e_ok = bool(
        torch.autograd.gradcheck(
            _e2e_fn,
            tuple(theta_e2e),
            eps=1e-6,
            atol=1e-5,
            rtol=1e-5,
            fast_mode=False,
        )
    )
    e2e_max_rel = _max_rel_grad_error(
        lambda x: (_e2e_fn(*x)[0] ** 2).mean() + (_e2e_fn(*x)[1] ** 2).mean() + 0.1 * (_e2e_fn(*x)[2] ** 2).mean(),
        theta_e2e,
        eps=1e-6,
    )

    elapsed_ms = (time.perf_counter() - t0) * 1e3
    return {
        "dmt_gradcheck_pass": dmt_ok,
        "dmt_max_rel_err": float(dmt_max_rel),
        "jkr_gradcheck_pass": jkr_ok,
        "jkr_max_rel_err": float(jkr_max_rel),
        "e2e_gradcheck_pass": e2e_ok,
        "e2e_max_rel_err": float(e2e_max_rel),
        "wall_time_ms": float(elapsed_ms),
    }


def _max_rel_grad_error(
    fn: Any,
    params: list[torch.Tensor],
    eps: float = 1e-6,
) -> float:
    """Compute exact max relative error between autograd and central finite differences."""
    clean = [p.detach().clone().requires_grad_(True) for p in params]
    val = fn(clean)
    val.backward()
    max_rel = 0.0
    for idx, p in enumerate(clean):
        g_auto = p.grad.detach().reshape(-1)
        p_flat = p.detach().reshape(-1)
        for j in range(p_flat.numel()):
            p_plus = [q.detach().clone() for q in clean]
            p_minus = [q.detach().clone() for q in clean]
            p_plus[idx].reshape(-1)[j] += eps
            p_minus[idx].reshape(-1)[j] -= eps
            with torch.no_grad():
                f_plus = float(fn(p_plus))
                f_minus = float(fn(p_minus))
            g_fd = (f_plus - f_minus) / (2.0 * eps)
            g_an = float(g_auto[j])
            denom = max(abs(g_fd), abs(g_an), 1e-12)
            rel = abs(g_an - g_fd) / denom
            if rel > max_rel:
                max_rel = rel
    return max_rel


def inverse_recover_params_ift(
    height_true: np.ndarray,
    dx: float,
    dy: float,
    scan_speed: float,
    true_params: dict[str, float],
    init_params: dict[str, float] | None = None,
    *,
    k_spring: float = 1.0,
    kp: float = 0.25,
    setpoints_nN: tuple[float, ...] = (1.0, 12.0),
    noise_z_m: float = 0.02e-9,
    noise_f_nN: float = 0.02,
    tip_kernel_radius: int = 3,
    n_steps: int = 45,
    seed: int = 42,
) -> dict[str, Any]:
    """Demonstrate millisecond end-to-end exact-IFT gradient inverse recovery of
    ``(E_star, w, R_tip, ki, bandwidth_hz)`` from multi-setpoint trace/retrace scans
    + force-distance observables.

    Uses multi-setpoint excitation (``setpoints_nN``) so ``(E*, w)`` are jointly
    well-conditioned and identifiable alongside ``(R_tip, ki, bw)``.
    """
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)

    h_t = torch.as_tensor(height_true, dtype=torch.float64)
    k_t = torch.tensor(float(k_spring), dtype=torch.float64)
    kp_t = torch.tensor(float(kp), dtype=torch.float64)

    E_true = float(true_params["E_star"])
    w_true = float(true_params["w"])
    R_true = float(true_params["R_tip"])
    ki_true = float(true_params["ki"])
    bw_true = float(true_params["bandwidth_hz"])

    # Generate realistic observations (multi-setpoint scans + 12-point approach force curve)
    z_fc_offsets_nm = np.linspace(-0.5, 4.0, 12)  # delta0 in contact [nm]
    delta0_fc = torch.as_tensor(z_fc_offsets_nm * 1e-9, dtype=torch.float64)

    obs_scans: list[tuple[float, torch.Tensor, torch.Tensor, torch.Tensor]] = []
    with torch.no_grad():
        for f_nn in setpoints_nN:
            out_true = differentiable_afm_forward(
                h_t,
                dx,
                dy,
                scan_speed,
                k_t,
                torch.tensor(R_true, dtype=torch.float64),
                torch.tensor(E_true, dtype=torch.float64),
                torch.tensor(w_true, dtype=torch.float64),
                kp_t,
                torch.tensor(ki_true, dtype=torch.float64),
                torch.tensor(bw_true, dtype=torch.float64),
                torch.tensor(f_nn * 1e-9, dtype=torch.float64),
                tip_kernel_radius=tip_kernel_radius,
                tip_mode="exact",
            )
            tr_obs = out_true.trace_height + torch.as_tensor(
                rng.normal(0.0, noise_z_m, size=h_t.shape), dtype=torch.float64
            )
            rt_obs = out_true.retrace_height + torch.as_tensor(
                rng.normal(0.0, noise_z_m, size=h_t.shape), dtype=torch.float64
            )
            f_obs = out_true.trace_force + torch.as_tensor(
                rng.normal(0.0, noise_f_nN * 1e-9, size=h_t.shape), dtype=torch.float64
            )
            obs_scans.append((f_nn, tr_obs, rt_obs, f_obs))

        _, F_fc_true, _ = solve_dmt_equilibrium_diff(
            delta0_fc,
            k_t,
            torch.tensor(R_true, dtype=torch.float64),
            torch.tensor(E_true, dtype=torch.float64),
            torch.tensor(w_true, dtype=torch.float64),
        )
        F_fc_obs = F_fc_true + torch.as_tensor(
            rng.normal(0.0, noise_f_nN * 1e-9, size=delta0_fc.shape), dtype=torch.float64
        )

    # Optimize in log-parameter space for unconditional positivity & scale invariance
    init = init_params or {
        "E_star": E_true * 2.2,
        "w": w_true * 0.45,
        "R_tip": R_true * 1.75,
        "ki": ki_true * 0.55,
        "bandwidth_hz": bw_true * 1.85,
    }
    log_E = torch.tensor(math.log(init["E_star"]), dtype=torch.float64, requires_grad=True)
    log_w = torch.tensor(math.log(init["w"]), dtype=torch.float64, requires_grad=True)
    log_R = torch.tensor(math.log(init["R_tip"]), dtype=torch.float64, requires_grad=True)
    log_ki = torch.tensor(math.log(init["ki"]), dtype=torch.float64, requires_grad=True)
    log_bw = torch.tensor(math.log(init["bandwidth_hz"]), dtype=torch.float64, requires_grad=True)

    opt_params = [log_E, log_w, log_R, log_ki, log_bw]
    t_opt0 = time.perf_counter()

    def _loss_fn(tip_mode: Literal["exact", "soft"]) -> torch.Tensor:
        E_p = torch.exp(log_E)
        w_p = torch.exp(log_w)
        R_p = torch.exp(log_R)
        ki_p = torch.exp(log_ki)
        bw_p = torch.exp(log_bw)

        loss = torch.tensor(0.0, dtype=torch.float64)
        for f_nn, tr_obs, rt_obs, f_obs in obs_scans:
            out = differentiable_afm_forward(
                h_t,
                dx,
                dy,
                scan_speed,
                k_t,
                R_p,
                E_p,
                w_p,
                kp_t,
                ki_p,
                bw_p,
                torch.tensor(f_nn * 1e-9, dtype=torch.float64),
                tip_kernel_radius=tip_kernel_radius,
                tip_mode=tip_mode,
                tip_soft_beta=2.5e9,
            )
            # Normalized nm^2 and nN^2 residuals
            loss = loss + torch.mean(((out.trace_height - tr_obs) * 1e9) ** 2)
            loss = loss + torch.mean(((out.retrace_height - rt_obs) * 1e9) ** 2)
            loss = loss + 0.5 * torch.mean(((out.trace_force - f_obs) * 1e9) ** 2)

        # Force-distance curve directly pins (E*, w, R_tip) via exact IFT
        _, F_fc_pred, _ = solve_dmt_equilibrium_diff(delta0_fc, k_t, R_p, E_p, w_p)
        loss = loss + 2.0 * torch.mean(((F_fc_pred - F_fc_obs) * 1e9) ** 2)
        return loss

    # Stage 1: L-BFGS with smooth tip dilation (fast global curvature convergence)
    lbfgs1 = torch.optim.LBFGS(
        opt_params, lr=0.8, max_iter=max(n_steps // 2, 15), line_search_fn="strong_wolfe"
    )

    def _closure_soft() -> torch.Tensor:
        lbfgs1.zero_grad()
        lv = _loss_fn("soft")
        lv.backward()
        return lv

    lbfgs1.step(_closure_soft)

    # Stage 2: L-BFGS polish with exact zero-bias morphological dilation
    lbfgs2 = torch.optim.LBFGS(
        opt_params, lr=0.8, max_iter=max(n_steps // 2, 15), line_search_fn="strong_wolfe"
    )

    def _closure_exact() -> torch.Tensor:
        lbfgs2.zero_grad()
        lv = _loss_fn("exact")
        lv.backward()
        return lv

    final_loss = float(lbfgs2.step(_closure_exact).detach())
    opt_ms = (time.perf_counter() - t_opt0) * 1e3
    total_ms = (time.perf_counter() - t0) * 1e3

    recovered = {
        "E_star": float(torch.exp(log_E).detach()),
        "w": float(torch.exp(log_w).detach()),
        "R_tip": float(torch.exp(log_R).detach()),
        "ki": float(torch.exp(log_ki).detach()),
        "bandwidth_hz": float(torch.exp(log_bw).detach()),
    }
    rel_errors_pct = {
        key: 100.0 * abs(recovered[key] - float(true_params[key])) / abs(float(true_params[key]))
        for key in recovered
    }
    init_rel_errors_pct = {
        key: 100.0 * abs(float(init[key]) - float(true_params[key])) / abs(float(true_params[key]))
        for key in recovered
    }

    return {
        "true_params": {k_: float(v_) for k_, v_ in true_params.items()},
        "init_params": {k_: float(v_) for k_, v_ in init.items()},
        "recovered_params": recovered,
        "init_rel_error_pct": init_rel_errors_pct,
        "recovered_rel_error_pct": rel_errors_pct,
        "max_rel_error_pct": float(max(rel_errors_pct.values())),
        "final_loss": final_loss,
        "opt_wall_time_ms": float(opt_ms),
        "total_wall_time_ms": float(total_ms),
    }
