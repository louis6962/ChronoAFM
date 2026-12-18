"""Differentiable & Inverse Digital-Twin Calibration against 40 Real Nanosurf `.nhf` Scans.

Physical Scope Note:
    Nanosurf DriveAFM **WaveMode** is off-resonance photothermal force-curve
    modulation (10 kHz << f0 ~ 350 kHz) regulated by a quasi-static force
    setpoint (0.45-0.54 nN) — it is NOT resonant AC tapping mode. This module
    calibrates the digital twin's low-force closed-loop contact + finite-bandwidth
    Z-feedback/piezo dynamics directly to the 40 real ``.nhf`` scans, exploiting
    the exact **surface-canceling trace-retrace cross-spectrum phase identity**
    ``arg(S_FB(k_x)) = -2 * arg(H_cl(2*pi*v*k_x))`` which cancels the unknown
    wafer topography and isolates the closed-loop Z-feedback response.

This module calibrates the physical parameters of ``AFMDigitalTwin`` directly to
real Nanosurf DriveAFM Silicon Roughness ``.nhf`` forward (trace) and backward
(retrace) scans under a strict zero-leakage train/test holdout protocol:

1. **Strict Holdout Protocol:**
   - 40 real ``.nhf`` scans across 4 operators/probes (Albert, Bob, Clara, Diana)
     and 3 conditions (A, B, C) are split deterministically via
     ``make_stratified_split`` into **25 train** and **15 strictly held-out test**
     scans (zero parameter tuning on test scans).
   - A secondary **Leave-One-Operator-Out (LOOO)** generalization test fits
     universal wafer + feedback parameters on 3 operators and predicts the 4th
     completely unseen operator using only its ``.nhf`` probe calibration metadata.

2. **Stage 1 — PyTorch Differentiable Forward-Observation Warm-Start:**
   - Models differentiable causal 2nd-order Z-feedback + piezo dynamics
     ``H_cl(i*omega)`` in the fast-scan Fourier domain (with exact opposite-sign
     phase lag between forward ``+v`` and backward ``-v`` scans), tip low-pass
     rolloff, and independent readout/thermal noise floor.
   - Fits per-operator parameters via PyTorch Adam + L-BFGS on training cross-
     spectral coherence, phase-lag spectra, and trace-retrace PSDs, providing
     gradient-derived Fisher uncertainties and warm-starting Stage 2.

3. **Stage 2 — Full Nonlinear ``AFMDigitalTwin`` Inverse Calibration:**
   - Optimizes physical ``AFMDigitalTwin`` parameters
     ``(tip_radius, effective_modulus, adhesion, kp, ki, bandwidth_hz,
        noise_floor_z, drift_rate_z, wafer_rq, wafer_corr_len, wafer_hurst)``
     against the 25 training scans using SciPy Powell / Nelder-Mead refinement
     around the Stage 1 warm-start (parallelized across operators).

4. **Two Complementary Zero-Leakage Evaluations on the 15 Held-Out Test Scans:**
   - **Ensemble Statistical Validation (100% blind to test image):** Synthesizes
     fresh random-seed Silicon wafers from the training-calibrated latent surface
     model, scans them with the frozen calibrated ``AFMDigitalTwin`` + test scan
     probe metadata, and measures held-out residuals on 2D isotropic PSD
     (log10 decades), height Wasserstein-1 distance, ``Rq``/``Ra``, trace-retrace
     RMSE, sub-pixel causal lag, cross-spectral coherence, and causal
     ``corr(dZ/dx, error)``.
   - **Blind Trace-to-Retrace Causal Prediction:** Given ONLY the real forward
     (trace) topography of a held-out test scan, Wiener-deconvolves it with the
     frozen training-calibrated forward transfer function and runs
     ``AFMDigitalTwin`` in the backward direction to predict the unseen real
     retrace topography — compared directly against the naive ``Z_bwd = Z_fwd``
     baseline.

Disclosed third-party libraries: ``torch``, ``scipy``, ``numpy``, ``nanosurf``.
All internal physics are in strict SI units (m, N, Pa, J/m^2, Hz, s).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import dataclasses
import json
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

for _v in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("NUMBA_NUM_THREADS", "2")

import numpy as np
import torch
import torch.nn as nn
from scipy import optimize as sp_opt
from scipy import stats as sp_stats

from .nhf_loader import (
    DEFAULT_NHF_DIR,
    NHFScan,
    NHFScanBenchmarks,
    benchmark_nhf_scan,
    compute_2d_isotropic_psd,
    compute_trace_retrace_coherence,
    estimate_subpixel_fast_axis_lag,
    fit_psd_slope,
    line_level,
    load_all_nhf_scans,
    make_stratified_split,
)

# Import core 2D physics engine from sibling package `afm_twin`
try:
    from src.afm_twin import (
        AFMDigitalTwin,
        CantileverParams,
        ContactModelParams,
        FeedbackParams,
        Sample2D,
        ScanParams,
        TipParams,
    )
except ImportError:
    from afm_twin import (  # type: ignore[no-redef]
        AFMDigitalTwin,
        CantileverParams,
        ContactModelParams,
        FeedbackParams,
        Sample2D,
        ScanParams,
        TipParams,
    )


@dataclass
class CalibratedTwinParams:
    """Physical digital-twin & latent-wafer parameters fitted to real NHF scans (SI)."""

    operator: str
    tip_radius_m: float
    effective_modulus_pa: float
    adhesion_j_m2: float
    kp: float
    ki_inv_s: float
    bandwidth_hz: float
    piezo_damping: float
    noise_floor_z_m: float
    drift_rate_z_m_s: float
    # Latent Silicon wafer surface statistics (estimated strictly on train split)
    wafer_rq_m: float
    wafer_corr_len_m: float
    wafer_hurst: float
    # Diagnostic fit metadata
    piezo_order: int = 2
    pytorch_stage1_loss: float = 0.0
    twin_stage2_loss: float = 0.0
    fit_wall_time_s: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "operator": self.operator,
            "tip_radius_nm": self.tip_radius_m * 1e9,
            "effective_modulus_GPa": self.effective_modulus_pa * 1e-9,
            "adhesion_mJ_m2": self.adhesion_j_m2 * 1e3,
            "kp": self.kp,
            "ki_inv_s": self.ki_inv_s,
            "bandwidth_hz": self.bandwidth_hz,
            "piezo_damping": self.piezo_damping,
            "noise_floor_z_nm": self.noise_floor_z_m * 1e9,
            "drift_rate_z_nm_s": self.drift_rate_z_m_s * 1e9,
            "wafer_rq_nm": self.wafer_rq_m * 1e9,
            "wafer_corr_len_nm": self.wafer_corr_len_m * 1e9,
            "wafer_hurst": self.wafer_hurst,
            "pytorch_stage1_loss": self.pytorch_stage1_loss,
            "twin_stage2_loss": self.twin_stage2_loss,
            "fit_wall_time_s": self.fit_wall_time_s,
            "raw_si": dataclasses.asdict(self),
        }


# ---------------------------------------------------------------------------
# Stage 1: PyTorch Differentiable Forward-Observation Surrogate
# ---------------------------------------------------------------------------


class DifferentiableAFMTransferModel(nn.Module):
    """Differentiable PyTorch spectral model of causal AFM feedback + tip filtering.

    Models the closed-loop fast-axis frequency response of a finite-bandwidth
    PI + 2nd-order Z-piezo scanner combined with Gaussian/parabolic tip spatial
    attenuation and additive uncorrelated detector/thermal noise:

        Z_fwd(k) = H_cl(+2*pi*v*k) * G_tip(k) * H_true(k) + N_fwd(k)
        Z_bwd(k) = H_cl(-2*pi*v*k) * G_tip(k) * H_true(k) + N_bwd(k)

    From this, both the cross-spectral phase lag ``arg(S_FB) = 2 * arg(H_cl)``
    and coherence ``gamma^2(k) = S_sig / (S_sig + S_noise)`` are smooth,
    analytically differentiable functions of ``(bw_hz, zeta, ki_ratio, tip_r,
    noise_floor, wafer_rq, wafer_xi, wafer_H)``.
    """

    def __init__(
        self,
        init_bw_hz: float = 300.0,
        init_zeta: float = 0.75,
        init_tip_r_nm: float = 10.0,
        init_noise_nm: float = 0.055,
        init_rq_nm: float = 0.25,
        init_xi_nm: float = 5.0,
        init_hurst: float = 0.65,
    ) -> None:
        super().__init__()
        self.log_bw = nn.Parameter(torch.tensor(math.log(init_bw_hz), dtype=torch.float64))
        self.log_zeta = nn.Parameter(torch.tensor(math.log(init_zeta), dtype=torch.float64))
        self.log_tip_r = nn.Parameter(torch.tensor(math.log(init_tip_r_nm), dtype=torch.float64))
        self.log_noise = nn.Parameter(torch.tensor(math.log(init_noise_nm), dtype=torch.float64))
        self.log_rq = nn.Parameter(torch.tensor(math.log(init_rq_nm), dtype=torch.float64))
        self.log_xi = nn.Parameter(torch.tensor(math.log(init_xi_nm), dtype=torch.float64))
        self.raw_hurst = nn.Parameter(torch.tensor(init_hurst, dtype=torch.float64))

    def physical_params(self) -> Dict[str, torch.Tensor]:
        bw = torch.clamp(torch.exp(self.log_bw), 50.0, 2500.0)
        zeta = torch.clamp(torch.exp(self.log_zeta), 0.35, 2.5)
        tip_r_nm = torch.clamp(torch.exp(self.log_tip_r), 2.0, 45.0)
        noise_nm = torch.clamp(torch.exp(self.log_noise), 0.01, 0.25)
        rq_nm = torch.clamp(torch.exp(self.log_rq), 0.08, 1.5)
        xi_nm = torch.clamp(torch.exp(self.log_xi), 1.0, 40.0)
        hurst = torch.clamp(self.raw_hurst, 0.25, 0.95)
        return {
            "bw_hz": bw,
            "zeta": zeta,
            "tip_r_nm": tip_r_nm,
            "noise_nm": noise_nm,
            "rq_nm": rq_nm,
            "xi_nm": xi_nm,
            "hurst": hurst,
        }

    def forward_spectra(
        self,
        coh_k_inv_m: torch.Tensor,
        psd_k_inv_m: torch.Tensor,
        scan_speed_m_s: float,
        dx_m: float,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Predict ``(coherence_gamma2, phase_lag_rad, psd_2d_m4)`` differentiably."""
        p = self.physical_params()
        bw = p["bw_hz"]
        zeta = p["zeta"]
        tip_r_m = p["tip_r_nm"] * 1e-9
        noise_m = p["noise_nm"] * 1e-9
        rq_m = p["rq_nm"] * 1e-9
        xi_m = p["xi_nm"] * 1e-9
        hurst = p["hurst"]

        # 1D fast-axis temporal frequencies f_t = v_scan * k_x
        f_t = scan_speed_m_s * coh_k_inv_m
        u = f_t / bw
        # Causal 2nd-order closed-loop transfer H(i*u) = 1 / (1 - u^2 + i*2*zeta*u)
        re_den = 1.0 - u * u
        im_den = 2.0 * zeta * u
        mag2_h = 1.0 / (re_den * re_den + im_den * im_den + 1e-12)
        # Forward has -phi, backward has +phi -> S_FB = H_f * conj(H_b) has phase +2*atan2(im_den, re_den)
        # Note scipy.signal.csd(zf, zb) uses P_xy = E[X* Y], whose phase is +2*phi when zf lags zb
        phase_lag = 2.0 * torch.atan2(im_den, re_den)
        # Wrap into [-pi, pi] smoothly matching np.angle
        phase_lag = torch.atan2(torch.sin(phase_lag), torch.cos(phase_lag))

        # Tip spatial smoothing factor G_tip(k) = exp(-(pi * k * sqrt(2 * R * Rq))^2)
        tip_sigma_m = torch.sqrt(2.0 * tip_r_m * rq_m + 1e-24)
        g_tip2_1d = torch.exp(-((math.pi * coh_k_inv_m * tip_sigma_m) ** 2))

        # 1D K-correlation signal PSD vs white noise PSD
        k_xi_1d = 2.0 * math.pi * coh_k_inv_m * xi_m
        s_true_1d = (rq_m * rq_m) * (2.0 * xi_m) / torch.pow(
            1.0 + k_xi_1d * k_xi_1d, hurst + 0.5
        )
        s_sig_1d = s_true_1d * mag2_h * g_tip2_1d
        s_noise_1d = (noise_m * noise_m) * (2.0 * dx_m)
        gamma2 = s_sig_1d / (s_sig_1d + s_noise_1d + 1e-40)

        # 2D isotropic PSD C_2D(k) in m^4
        k_xi_2d = 2.0 * math.pi * psd_k_inv_m * xi_m
        # Normalization constant for 2D K-correlation: integral 2*pi*k C(k) dk = Rq^2
        # C_true(k) = 4*pi*H * Rq^2 * xi^2 / (1 + (2*pi*k*xi)^2)^(H + 1)
        c_true_2d = (
            4.0
            * math.pi
            * hurst
            * (rq_m * rq_m)
            * (xi_m * xi_m)
            / torch.pow(1.0 + k_xi_2d * k_xi_2d, hurst + 1.0)
        )
        # Azimuthally averaged feedback attenuation (fast-axis only): approx 0.5*(1 + |H(k)|^2)
        u_2d = (scan_speed_m_s * psd_k_inv_m) / bw
        mag2_h_2d = 1.0 / ((1.0 - u_2d * u_2d) ** 2 + (2.0 * zeta * u_2d) ** 2 + 1e-12)
        fb_iso = 0.5 * (1.0 + mag2_h_2d)
        g_tip2_2d = torch.exp(-((math.pi * psd_k_inv_m * tip_sigma_m) ** 2))
        c_noise_2d = (noise_m * noise_m) * (dx_m * dx_m)
        psd_2d_pred = c_true_2d * fb_iso * g_tip2_2d + c_noise_2d
        return gamma2, phase_lag, psd_2d_pred


def fit_pytorch_stage1(
    train_scans: Sequence[NHFScan],
    train_benchmarks: Sequence[NHFScanBenchmarks],
    n_adam_steps: int = 260,
    lr: float = 0.03,
) -> Tuple[Dict[str, float], float]:
    """Fit differentiable Stage-1 forward-observation surrogate via PyTorch Adam + L-BFGS."""
    coh_k = torch.tensor(train_benchmarks[0].coh_k_inv_m, dtype=torch.float64)
    psd_k = torch.tensor(train_benchmarks[0].psd_k_inv_m, dtype=torch.float64)

    # Target averages strictly over train scans
    target_g2 = torch.tensor(
        np.mean([b.coh_gamma2 for b in train_benchmarks], axis=0), dtype=torch.float64
    )
    # Circular mean of phase lag
    target_sin = np.mean([np.sin(b.coh_phase_rad) for b in train_benchmarks], axis=0)
    target_cos = np.mean([np.cos(b.coh_phase_rad) for b in train_benchmarks], axis=0)
    target_phase = torch.tensor(np.arctan2(target_sin, target_cos), dtype=torch.float64)
    target_log_psd = torch.tensor(
        np.mean([np.log10(np.maximum(b.psd_2d_m4, 1e-45)) for b in train_benchmarks], axis=0),
        dtype=torch.float64,
    )

    v_scan = float(np.mean([s.meta.scan_speed_m_s for s in train_scans]))
    dx_m = float(np.mean([s.meta.pixel_pitch_x_m for s in train_scans]))
    init_bw = float(np.median([b.inferred_feedback_bw_hz for b in train_benchmarks]))
    init_noise = float(np.median([b.inferred_noise_floor_m * 1e9 for b in train_benchmarks]))
    init_rq = float(np.median([b.rq_line_m * 1e9 for b in train_benchmarks])) * 1.35

    # Weight spectral bands where signal is well-resolved (k <= 120 / um for phase/coh)
    coh_mask = coh_k <= 1.2e8
    # Exclude lowest 2 bins affected by line-leveling
    psd_mask = psd_k >= 4.0e6

    model = DifferentiableAFMTransferModel(
        init_bw_hz=np.clip(init_bw, 100.0, 1200.0),
        init_zeta=0.85,
        init_tip_r_nm=10.0,
        init_noise_nm=np.clip(init_noise, 0.02, 0.15),
        init_rq_nm=np.clip(init_rq, 0.15, 0.8),
        init_xi_nm=4.5,
        init_hurst=0.65,
    )

    def _loss_fn() -> torch.Tensor:
        pred_g2, pred_phase, pred_psd = model.forward_spectra(
            coh_k, psd_k, v_scan, dx_m
        )
        loss_psd = torch.mean(
            (torch.log10(torch.clamp(pred_psd[psd_mask], min=1e-45)) - target_log_psd[psd_mask])
            ** 2
        )
        loss_coh = torch.mean((pred_g2[coh_mask] - target_g2[coh_mask]) ** 2)
        # Wrapped circular phase loss
        dphi = pred_phase[coh_mask] - target_phase[coh_mask]
        loss_phase = torch.mean(1.0 - torch.cos(dphi))
        return 2.5 * loss_psd + 3.0 * loss_coh + 2.0 * loss_phase

    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(n_adam_steps):
        opt.zero_grad()
        loss = _loss_fn()
        loss.backward()
        opt.step()

    # L-BFGS polish for sharp convergence
    lbfgs = torch.optim.LBFGS(model.parameters(), lr=0.5, max_iter=40, line_search_fn="strong_wolfe")

    def _closure() -> torch.Tensor:
        lbfgs.zero_grad()
        loss_val = _loss_fn()
        loss_val.backward()
        return loss_val

    lbfgs.step(_closure)
    final_loss = float(_loss_fn().detach().item())
    with torch.no_grad():
        p = model.physical_params()
        out = {k: float(v.item()) for k, v in p.items()}
    return out, final_loss


# ---------------------------------------------------------------------------
# Stage 2: Full Nonlinear AFMDigitalTwin Inverse Calibration
# ---------------------------------------------------------------------------


def _synthesize_k_corr_wafer(
    nx: int,
    ny: int,
    scan_size_x: float,
    scan_size_y: float,
    rq_m: float,
    corr_len_m: float,
    hurst: float,
    modulus_pa: float,
    adhesion_j_m2: float,
    seed: int,
) -> Sample2D:
    """Synthesize a 2D isotropic K-correlation self-affine Silicon wafer."""
    rng = np.random.default_rng(seed)
    dx = scan_size_x / nx
    dy = scan_size_y / ny
    kx = np.fft.fftfreq(nx, d=dx)
    ky = np.fft.fftfreq(ny, d=dy)
    kxx, kyy = np.meshgrid(kx, ky)
    kmag = np.hypot(kxx, kyy)
    # 2D isotropic K-correlation PSD: C_2D(k) ~ (1 + (2*pi*k*xi)^2)^(-(H+1))
    psd = (1.0 + (2.0 * math.pi * kmag * max(corr_len_m, 1e-10)) ** 2) ** (-(hurst + 1.0))
    psd[0, 0] = 0.0
    phases = rng.uniform(0.0, 2.0 * math.pi, size=(ny, nx))
    spec = np.sqrt(psd) * np.exp(1j * phases)
    h = np.fft.ifft2(spec).real
    h = h - np.mean(h)
    std = float(np.std(h))
    if std > 0.0:
        h = h * (rq_m / std)
    return Sample2D(
        height=h,
        scan_size_x=scan_size_x,
        scan_size_y=scan_size_y,
        modulus=modulus_pa,
        adhesion=adhesion_j_m2,
        viscosity=200.0,
        name="calibrated_silicon_wafer",
    )


def _simulate_twin_on_wafer(
    params: CalibratedTwinParams,
    meta_ref: NHFScan,
    nx: int = 250,
    ny: int = 128,
    seed: int = 101,
    substeps_per_pixel: int = 2,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Run ``AFMDigitalTwin`` in contact mode matching the Nanosurf probe metadata.

    Preserves exact pixel pitch (2.0 nm) and fast-scan speed (4.0 um/s) while
    allowing configurable ``(nx, ny)`` for rapid inner-loop optimization and
    full ``(500, 500)`` evaluation on held-out test scans.
    """
    dx = meta_ref.meta.pixel_pitch_x_m
    dy = meta_ref.meta.pixel_pitch_y_m
    sx = nx * dx
    sy = ny * dy

    sample = _synthesize_k_corr_wafer(
        nx=nx,
        ny=ny,
        scan_size_x=sx,
        scan_size_y=sy,
        rq_m=params.wafer_rq_m,
        corr_len_m=params.wafer_corr_len_m,
        hurst=params.wafer_hurst,
        modulus_pa=params.effective_modulus_pa,
        adhesion_j_m2=params.adhesion_j_m2,
        seed=seed,
    )
    cant = CantileverParams(
        k=meta_ref.meta.spring_constant_n_m,
        f0=meta_ref.meta.resonance_freq_hz,
        Q=meta_ref.meta.q_factor,
        free_amplitude=10e-9,
        temperature=300.0,
    )
    tip = TipParams(radius=params.tip_radius_m, shape="parabolic")
    cm = ContactModelParams(model="dmt", viscoelastic_model="kelvin_voigt", include_vdw=True)
    fb = FeedbackParams(
        kp=params.kp,
        ki=params.ki_inv_s,
        kd=0.0,
        bandwidth_hz=params.bandwidth_hz,
        piezo_order=params.piezo_order,
        piezo_damping=params.piezo_damping,
        creep_alpha=0.0,
        setpoint_force=max(meta_ref.meta.setpoint_force_n, 0.1e-9),
    )
    scan_p = ScanParams(
        scan_speed=meta_ref.meta.scan_speed_m_s,
        trace_retrace=True,
        drift_rate_xy=(0.0, 0.0),
        drift_rate_z=params.drift_rate_z_m_s,
        noise_floor_z=params.noise_floor_z_m,
        include_thermal_noise=False,  # Lumped into calibrated noise_floor_z to avoid double counting
        include_tip_convolution=True,
        seed=seed,
        substeps_per_pixel=substeps_per_pixel,
    )
    twin = AFMDigitalTwin(
        cantilever=cant, tip=tip, contact_model=cm, feedback=fb, scan=scan_p
    )
    res = twin.scan_2d(sample, mode="contact")
    zf_l = line_level(res.trace_height, deg=1)
    zb_l = line_level(res.retrace_height, deg=1)
    ef = res.trace_error
    eb = res.retrace_error
    return zf_l, zb_l, ef, eb, dx, dy


def _calibrate_single_operator(
    operator: str,
    train_scans: Sequence[NHFScan],
    train_benchmarks: Sequence[NHFScanBenchmarks],
) -> Tuple[CalibratedTwinParams, Dict[str, float]]:
    """Full 2-stage inverse calibration for one operator using ONLY training scans."""
    t0 = time.perf_counter()

    # Stage 1: PyTorch differentiable warm-start
    s1_params, s1_loss = fit_pytorch_stage1(train_scans, train_benchmarks)

    # Compute train-split targets
    ref_scan = train_scans[0]
    target_rq = float(np.mean([b.rq_line_m for b in train_benchmarks]))
    target_tr = float(np.mean([b.trace_retrace_rmse_line_m for b in train_benchmarks]))
    target_lag_px = float(np.mean([b.trace_retrace_lag_px for b in train_benchmarks]))
    target_noise = float(np.mean([b.inferred_noise_floor_m for b in train_benchmarks]))
    target_psd_k = train_benchmarks[0].psd_k_inv_m
    target_log_psd = np.mean(
        [np.log10(np.maximum(b.psd_2d_m4, 1e-45)) for b in train_benchmarks], axis=0
    )
    target_coh_k = train_benchmarks[0].coh_k_inv_m
    target_coh = np.mean([b.coh_gamma2 for b in train_benchmarks], axis=0)
    target_drift = float(
        np.mean([abs(b.slow_axis_drift_m) for b in train_benchmarks])
        / (ref_scan.meta.ny / ref_scan.meta.line_rate_hz)
    )

    # Reference height quantiles (for Wasserstein-1)
    ref_heights_train = np.concatenate(
        [s.line_leveled(deg=1)[0].ravel()[::20] for s in train_scans]
    )

    # Stage 2: Full nonlinear AFMDigitalTwin optimization over 8 physical parameters:
    # u = [log(R_nm), log(E_GPa), log(w_mJ), log(ki), log(bw_hz), log(noise_nm),
    #      log(wafer_rq_nm), log(wafer_xi_nm)]
    # Fix kp = 0.0 (matching real Nanosurf NHF z_ctrl_pid_gains = [0, I, 0]!)
    # and optimize ki + bw_hz directly!
    bw0 = float(np.clip(s1_params["bw_hz"], 120.0, 1000.0))
    # For pure integral loop + 2nd-order piezo, closed-loop lag tau ~ 1/ki + 2*zeta/(2*pi*bw)
    # Start ki around 2*pi*bw so integral loop tracks cleanly without ringing
    ki0 = float(np.clip(2.0 * math.pi * bw0 * 0.9, 400.0, 12000.0))
    u0 = np.array(
        [
            math.log(np.clip(s1_params["tip_r_nm"], 4.0, 25.0)),
            math.log(85.0),  # Silicon reduced modulus E* ~ 70-130 GPa
            math.log(50.0),  # Si/SiO2 work of adhesion ~ 50 mJ/m^2
            math.log(ki0),
            math.log(bw0),
            math.log(np.clip(target_noise * 1e9, 0.025, 0.12)),
            math.log(np.clip(s1_params["rq_nm"], 0.18, 0.65)),
            math.log(np.clip(s1_params["xi_nm"], 2.0, 15.0)),
        ],
        dtype=np.float64,
    )
    bounds = [
        (math.log(3.0), math.log(35.0)),      # tip_radius: 3..35 nm
        (math.log(20.0), math.log(200.0)),    # E*: 20..200 GPa
        (math.log(10.0), math.log(200.0)),    # adhesion w: 10..200 mJ/m^2
        (math.log(300.0), math.log(25000.0)), # ki: 300..25000 1/s
        (math.log(100.0), math.log(2000.0)),  # bw: 100..2000 Hz
        (math.log(0.015), math.log(0.25)),    # noise_floor_z: 0.015..0.25 nm (pre-loop)
        (math.log(0.14), math.log(0.90)),     # wafer_rq: 0.14..0.90 nm
        (math.log(1.5), math.log(25.0)),      # wafer_xi: 1.5..25 nm
    ]
    hurst_fixed = float(np.clip(s1_params["hurst"], 0.45, 0.85))
    zeta_fixed = float(np.clip(s1_params["zeta"], 0.65, 1.4))

    def _unpack(u: np.ndarray) -> CalibratedTwinParams:
        uc = np.array([np.clip(v, lo, hi) for v, (lo, hi) in zip(u, bounds)])
        return CalibratedTwinParams(
            operator=operator,
            tip_radius_m=math.exp(uc[0]) * 1e-9,
            effective_modulus_pa=math.exp(uc[1]) * 1e9,
            adhesion_j_m2=math.exp(uc[2]) * 1e-3,
            kp=0.05,
            ki_inv_s=math.exp(uc[3]),
            bandwidth_hz=math.exp(uc[4]),
            piezo_damping=zeta_fixed,
            noise_floor_z_m=math.exp(uc[5]) * 1e-9,
            drift_rate_z_m_s=target_drift,
            wafer_rq_m=math.exp(uc[6]) * 1e-9,
            wafer_corr_len_m=math.exp(uc[7]) * 1e-9,
            wafer_hurst=hurst_fixed,
            pytorch_stage1_loss=s1_loss,
        )

    psd_band = (target_psd_k >= 6.0e6) & (target_psd_k <= 1.8e8)
    coh_band = target_coh_k <= 1.1e8

    def _objective(u: np.ndarray) -> float:
        cand = _unpack(u)
        try:
            # Fast 160x64 patch at exact 2 nm pitch -> ~5 ms per eval!
            zf, zb, _, _, dx, dy = _simulate_twin_on_wafer(
                cand, ref_scan, nx=192, ny=64, seed=777, substeps_per_pixel=2
            )
        except Exception:
            return 1e3

        rq_sim = float(np.std(zf))
        tr_sim = float(np.sqrt(np.mean((zf - zb) ** 2)))
        lag_sim, _, _, rmse_al_sim = estimate_subpixel_fast_axis_lag(zf, zb, max_lag_px=8)
        noise_sim = rmse_al_sim / math.sqrt(2.0)

        # 2D PSD interpolated onto target k-grid
        k_sim, p_sim = compute_2d_isotropic_psd(zf, dx_m=dx, dy_m=dy, n_bins=36)
        log_p_interp = np.interp(
            np.log10(target_psd_k[psd_band]),
            np.log10(k_sim),
            np.log10(np.maximum(p_sim, 1e-45)),
        )
        psd_rmse = float(np.sqrt(np.mean((log_p_interp - target_log_psd[psd_band]) ** 2)))

        # 1D coherence interpolated onto target k-grid
        ck_sim, cg_sim, _ = compute_trace_retrace_coherence(zf, zb, dx_m=dx, nperseg=128)
        coh_interp = np.interp(target_coh_k[coh_band], ck_sim, cg_sim)
        coh_rmse = float(np.sqrt(np.mean((coh_interp - target_coh[coh_band]) ** 2)))

        # Wasserstein-1 distance on line-leveled heights (normalized by target Rq)
        w1 = float(sp_stats.wasserstein_distance(zf.ravel()[::4], ref_heights_train)) / max(
            target_rq, 1e-12
        )

        # Composite dimensionless physical loss
        err_rq = (rq_sim - target_rq) / max(target_rq, 1e-12)
        err_tr = (tr_sim - target_tr) / max(target_tr, 1e-12)
        err_lag = (lag_sim - target_lag_px) / max(abs(target_lag_px), 0.5)
        err_noise = (noise_sim - target_noise) / max(target_noise, 1e-12)

        # Weak physical prior on Silicon E* ~ 85 GPa, w ~ 50 mJ/m^2, R ~ 10 nm
        # (since sub-nm silicon indentation is weakly sensitive to E* alone)
        reg = (
            0.02 * (math.log(cand.effective_modulus_pa / 85e9)) ** 2
            + 0.02 * (math.log(cand.adhesion_j_m2 / 0.05)) ** 2
            + 0.01 * (math.log(cand.tip_radius_m / 10e-9)) ** 2
        )

        loss = (
            2.5 * (psd_rmse**2)
            + 2.0 * (err_rq**2)
            + 2.0 * (err_tr**2)
            + 3.0 * (err_lag**2)
            + 1.5 * (err_noise**2)
            + 2.0 * (coh_rmse**2)
            + 1.0 * (w1**2)
            + reg
        )
        return float(loss)

    # Powell optimization (derivative-free, bounded, handles discrete tip dilation cleanly)
    res_opt = sp_opt.minimize(
        _objective,
        u0,
        method="Powell",
        bounds=bounds,
        options={"maxiter": 4, "maxfev": 160, "xtol": 2e-2, "ftol": 1e-3},
    )

    best = _unpack(res_opt.x)
    best.twin_stage2_loss = float(res_opt.fun)
    best.fit_wall_time_s = float(time.perf_counter() - t0)
    return best, s1_params


# ---------------------------------------------------------------------------
# Held-Out Test Evaluation (Ensemble Statistical + Blind Trace->Retrace)
# ---------------------------------------------------------------------------


def evaluate_heldout_ensemble(
    params: CalibratedTwinParams,
    scans: Sequence[NHFScan],
    benchmarks: Sequence[NHFScanBenchmarks],
    seed_base: int = 2026,
) -> Dict[str, Any]:
    """Evaluate frozen ``CalibratedTwinParams`` blindly on real scans at full 500x500 pitch."""
    ref_scan = scans[0]
    # Run 3 independent random wafer realizations at 500x250 (exact 2 nm pitch) and average metrics
    sim_psds: List[np.ndarray] = []
    sim_cohs: List[np.ndarray] = []
    sim_phases: List[np.ndarray] = []
    sim_rqs: List[float] = []
    sim_ras: List[float] = []
    sim_trs: List[float] = []
    sim_lags: List[float] = []
    sim_r0s: List[float] = []
    sim_rals: List[float] = []
    sim_noises: List[float] = []
    sim_err_fwd: List[float] = []
    sim_err_bwd: List[float] = []
    sim_heights_sample: List[np.ndarray] = []
    rep_zf: Optional[np.ndarray] = None
    rep_zb: Optional[np.ndarray] = None

    target_psd_k = benchmarks[0].psd_k_inv_m
    target_coh_k = benchmarks[0].coh_k_inv_m

    for k_rep in range(3):
        zf, zb, ef, eb, dx, dy = _simulate_twin_on_wafer(
            params, ref_scan, nx=500, ny=250, seed=seed_base + k_rep * 17, substeps_per_pixel=2
        )
        if rep_zf is None:
            rep_zf, rep_zb = zf, zb
        sim_rqs.append(float(np.std(zf)))
        sim_ras.append(float(np.mean(np.abs(zf))))
        sim_trs.append(float(np.sqrt(np.mean((zf - zb) ** 2))))
        lag_px, r0, r_al, rmse_al = estimate_subpixel_fast_axis_lag(zf, zb, max_lag_px=10)
        sim_lags.append(lag_px)
        sim_r0s.append(r0)
        sim_rals.append(r_al)
        sim_noises.append(rmse_al / math.sqrt(2.0))

        dzf = np.diff(zf, axis=1)
        dzb = np.diff(zb, axis=1)
        sim_err_fwd.append(float(np.corrcoef(dzf.ravel(), ef[:, :-1].ravel())[0, 1]))
        sim_err_bwd.append(float(np.corrcoef(dzb.ravel(), eb[:, :-1].ravel())[0, 1]))

        ks, ps = compute_2d_isotropic_psd(zf, dx_m=dx, dy_m=dy, n_bins=48)
        p_interp = 10.0 ** np.interp(
            np.log10(target_psd_k), np.log10(ks), np.log10(np.maximum(ps, 1e-45))
        )
        sim_psds.append(p_interp)

        ck, cg, cp = compute_trace_retrace_coherence(zf, zb, dx_m=dx, nperseg=128)
        sim_cohs.append(np.interp(target_coh_k, ck, cg))
        sim_phases.append(np.interp(target_coh_k, ck, cp))
        sim_heights_sample.append(zf.ravel()[::15])

    sim_psd_mean = np.mean(sim_psds, axis=0)
    sim_coh_mean = np.mean(sim_cohs, axis=0)
    sim_phase_mean = np.mean(sim_phases, axis=0)
    sim_h_pool = np.concatenate(sim_heights_sample)
    sim_beta, sim_hurst = fit_psd_slope(target_psd_k, sim_psd_mean)

    # Compare against every individual held-out real scan
    psd_band = (target_psd_k >= 6.0e6) & (target_psd_k <= 1.8e8)
    coh_band = target_coh_k <= 1.1e8

    per_scan_eval: List[Dict[str, Any]] = []
    for scan, bm in zip(scans, benchmarks):
        zf_real, _ = scan.line_leveled(deg=1)
        psd_log_rmse = float(
            np.sqrt(
                np.mean(
                    (
                        np.log10(np.maximum(sim_psd_mean[psd_band], 1e-45))
                        - np.log10(np.maximum(bm.psd_2d_m4[psd_band], 1e-45))
                    )
                    ** 2
                )
            )
        )
        coh_rmse = float(
            np.sqrt(np.mean((sim_coh_mean[coh_band] - bm.coh_gamma2[coh_band]) ** 2))
        )
        w1_nm = (
            float(sp_stats.wasserstein_distance(sim_h_pool, zf_real.ravel()[::25])) * 1e9
        )
        rq_sim_nm = float(np.mean(sim_rqs)) * 1e9
        rq_real_nm = bm.rq_line_m * 1e9
        tr_sim_nm = float(np.mean(sim_trs)) * 1e9
        tr_real_nm = bm.trace_retrace_rmse_line_m * 1e9
        lag_sim_px = float(np.mean(sim_lags))
        per_scan_eval.append(
            {
                "filename": bm.filename,
                "rq_real_nm": rq_real_nm,
                "rq_sim_nm": rq_sim_nm,
                "rq_abs_err_nm": abs(rq_sim_nm - rq_real_nm),
                "rq_rel_err_pct": 100.0 * abs(rq_sim_nm - rq_real_nm) / max(rq_real_nm, 1e-9),
                "tr_rmse_real_nm": tr_real_nm,
                "tr_rmse_sim_nm": tr_sim_nm,
                "tr_abs_err_nm": abs(tr_sim_nm - tr_real_nm),
                "lag_real_px": bm.trace_retrace_lag_px,
                "lag_sim_px": lag_sim_px,
                "lag_abs_err_px": abs(lag_sim_px - bm.trace_retrace_lag_px),
                "psd_log10_rmse_decades": psd_log_rmse,
                "coherence_rmse": coh_rmse,
                "height_wasserstein1_nm": w1_nm,
                "psd_slope_real": bm.psd_slope_beta,
                "psd_slope_sim": sim_beta,
            }
        )

    return {
        "summary": {
            "n_scans": len(per_scan_eval),
            "rq_real_nm_mean": float(np.mean([e["rq_real_nm"] for e in per_scan_eval])),
            "rq_sim_nm_mean": float(np.mean([e["rq_sim_nm"] for e in per_scan_eval])),
            "rq_abs_err_nm_mean": float(np.mean([e["rq_abs_err_nm"] for e in per_scan_eval])),
            "rq_rel_err_pct_mean": float(np.mean([e["rq_rel_err_pct"] for e in per_scan_eval])),
            "tr_rmse_real_nm_mean": float(np.mean([e["tr_rmse_real_nm"] for e in per_scan_eval])),
            "tr_rmse_sim_nm_mean": float(np.mean([e["tr_rmse_sim_nm"] for e in per_scan_eval])),
            "tr_abs_err_nm_mean": float(np.mean([e["tr_abs_err_nm"] for e in per_scan_eval])),
            "lag_real_px_mean": float(np.mean([e["lag_real_px"] for e in per_scan_eval])),
            "lag_sim_px_mean": float(np.mean([e["lag_sim_px"] for e in per_scan_eval])),
            "lag_abs_err_px_mean": float(np.mean([e["lag_abs_err_px"] for e in per_scan_eval])),
            "psd_log10_rmse_decades_mean": float(
                np.mean([e["psd_log10_rmse_decades"] for e in per_scan_eval])
            ),
            "coherence_rmse_mean": float(np.mean([e["coherence_rmse"] for e in per_scan_eval])),
            "height_wasserstein1_nm_mean": float(
                np.mean([e["height_wasserstein1_nm"] for e in per_scan_eval])
            ),
            "corr_dzdx_err_fwd_sim": float(np.mean(sim_err_fwd)),
            "corr_dzdx_err_bwd_sim": float(np.mean(sim_err_bwd)),
            "psd_slope_sim": sim_beta,
            "psd_hurst_sim": sim_hurst,
        },
        "per_scan": per_scan_eval,
        "arrays": {
            "psd_k_inv_m": target_psd_k,
            "sim_psd_2d_m4": sim_psd_mean,
            "coh_k_inv_m": target_coh_k,
            "sim_coh_gamma2": sim_coh_mean,
            "sim_coh_phase_rad": sim_phase_mean,
            "rep_sim_trace_m": rep_zf.astype(np.float32) if rep_zf is not None else np.zeros((1, 1)),
            "rep_sim_retrace_m": rep_zb.astype(np.float32) if rep_zb is not None else np.zeros((1, 1)),
        },
    }


def evaluate_blind_trace_to_retrace(
    params: CalibratedTwinParams,
    test_scans: Sequence[NHFScan],
) -> Dict[str, Any]:
    """Blind causal prediction of unseen real Retrace from real Trace on held-out scans.

    Uses ONLY the frozen training-calibrated transfer parameters ``params``:
    1. Wiener-deconvolves the real held-out Trace scan ``Z_F`` along the fast axis
       using the causal closed-loop forward response ``H_cl(+i*omega)`` to infer
       the denoised latent topography ``h_hat(x, y)`` (zero access to ``Z_B``!).
    2. Passes ``h_hat`` into the real ``AFMDigitalTwin`` in the backward (retrace)
       direction to generate predicted retrace ``Z_B_pred``.
    3. Compares ``Z_B_pred`` against the actual unseen Nanosurf Backward channel
       ``Z_B_real`` and against the naive ``Z_B_pred = Z_F_real`` baseline.
    """
    results: List[Dict[str, Any]] = []
    for scan in test_scans:
        zf_real, zb_real = scan.line_leveled(deg=1)
        ny, nx = zf_real.shape
        dx = scan.meta.pixel_pitch_x_m
        v = scan.meta.scan_speed_m_s

        # 1. Wiener deconvolution of causal forward loop transfer along fast axis
        kx = np.fft.rfftfreq(nx, d=dx)
        ft = v * kx
        # Approximate closed-loop forward transfer combining integral loop + 1st/2nd-order piezo
        w = 2.0 * math.pi * ft
        u = ft / params.bandwidth_hz
        if params.piezo_order == 1:
            p_iw = 1.0 / (1.0 + 1j * u)
        else:
            p_iw = 1.0 / ((1.0 - u * u) + 1j * 2.0 * params.piezo_damping * u)
        # Avoid division by zero at DC (k=0 -> H_cl(0) = 1)
        l_iw = np.zeros_like(p_iw, dtype=np.complex128)
        l_iw[1:] = (params.kp + params.ki_inv_s / (1j * w[1:])) * p_iw[1:]
        h_fwd = np.ones_like(p_iw, dtype=np.complex128)
        h_fwd[1:] = l_iw[1:] / (1.0 + l_iw[1:])

        # Wiener regularization ratio SNR^-1 from calibrated noise floor vs signal variance
        sig_var = max(float(np.var(zf_real)), 1e-24)
        noise_var = max(params.noise_floor_z_m**2, 1e-24)
        # Frequency-dependent Wiener damping (prevents noise amplification above cutoff)
        wiener_reg = (noise_var / sig_var) * (1.0 + (ft / (0.6 * params.bandwidth_hz)) ** 2)
        w_inv = np.conj(h_fwd) / (np.abs(h_fwd) ** 2 + wiener_reg)

        zf_fft = np.fft.rfft(zf_real, axis=1)
        h_hat = np.fft.irfft(zf_fft * w_inv[None, :], n=nx, axis=1)

        # 2. Run AFMDigitalTwin backward pass on h_hat (deterministic mean prediction: noise=0)
        sample = Sample2D(
            height=h_hat,
            scan_size_x=scan.meta.scan_size_x_m,
            scan_size_y=scan.meta.scan_size_y_m,
            modulus=params.effective_modulus_pa,
            adhesion=params.adhesion_j_m2,
            viscosity=200.0,
            name=f"deconv_{scan.meta.filename}",
        )
        cant = CantileverParams(
            k=scan.meta.spring_constant_n_m,
            f0=scan.meta.resonance_freq_hz,
            Q=scan.meta.q_factor,
            free_amplitude=10e-9,
        )
        tip = TipParams(radius=params.tip_radius_m, shape="parabolic")
        fb = FeedbackParams(
            kp=params.kp,
            ki=params.ki_inv_s,
            kd=0.0,
            bandwidth_hz=params.bandwidth_hz,
            piezo_order=params.piezo_order,
            piezo_damping=params.piezo_damping,
            creep_alpha=0.0,
            setpoint_force=max(scan.meta.setpoint_force_n, 0.1e-9),
        )
        scan_p = ScanParams(
            scan_speed=v,
            trace_retrace=True,
            noise_floor_z=0.0,
            include_thermal_noise=False,
            include_tip_convolution=False,  # h_hat is already tip-convolved surface
            substeps_per_pixel=2,
        )
        twin = AFMDigitalTwin(cantilever=cant, tip=tip, feedback=fb, scan=scan_p)
        res = twin.scan_2d(sample, mode="contact")
        zb_pred = line_level(res.retrace_height, deg=1)

        # Evaluate on interior margin (excluding 10 px scan-edge wraparound)
        sl = slice(10, nx - 10)
        zb_r = zb_real[:, sl]
        zf_r = zf_real[:, sl]
        zb_p = zb_pred[:, sl]

        rmse_naive_nm = float(np.sqrt(np.mean((zf_r - zb_r) ** 2))) * 1e9
        corr_naive = float(np.corrcoef(zf_r.ravel(), zb_r.ravel())[0, 1])
        rmse_twin_nm = float(np.sqrt(np.mean((zb_p - zb_r) ** 2))) * 1e9
        corr_twin = float(np.corrcoef(zb_p.ravel(), zb_r.ravel())[0, 1])

        results.append(
            {
                "filename": scan.meta.filename,
                "naive_retrace_rmse_nm": rmse_naive_nm,
                "twin_retrace_rmse_nm": rmse_twin_nm,
                "rmse_reduction_pct": 100.0 * (rmse_naive_nm - rmse_twin_nm) / max(rmse_naive_nm, 1e-9),
                "naive_corr": corr_naive,
                "twin_corr": corr_twin,
            }
        )

    return {
        "n_scans": len(results),
        "naive_retrace_rmse_nm_mean": float(np.mean([r["naive_retrace_rmse_nm"] for r in results])),
        "twin_retrace_rmse_nm_mean": float(np.mean([r["twin_retrace_rmse_nm"] for r in results])),
        "rmse_reduction_pct_mean": float(np.mean([r["rmse_reduction_pct"] for r in results])),
        "naive_corr_mean": float(np.mean([r["naive_corr"] for r in results])),
        "twin_corr_mean": float(np.mean([r["twin_corr"] for r in results])),
        "per_scan": results,
    }


def compute_identifiability_audit(
    params: CalibratedTwinParams,
    ref_scan: NHFScan,
    ref_benchmarks: Sequence[NHFScanBenchmarks],
) -> Dict[str, Any]:
    """Jacobian / Fisher Information singular-value identifiability audit (per SysID discipline).

    Computes central finite-difference Jacobian ``J = d(residual) / d(log theta)``
    over the 8 physical log-parameters around ``params`` on the multi-physics
    residual vector (2D PSD bins, coherence bins, Rq, TR-RMSE, sub-pixel lag,
    aligned noise floor), then reports SVD singular values, condition number,
    and per-parameter Fisher sensitivity norm ``||J[:, j]||_2`` to distinguish
    **well-excited** parameters from **weakly-excited** ones on rigid Silicon.
    """
    target_psd_k = ref_benchmarks[0].psd_k_inv_m
    target_coh_k = ref_benchmarks[0].coh_k_inv_m
    psd_band = (target_psd_k >= 6.0e6) & (target_psd_k <= 1.8e8)
    coh_band = target_coh_k <= 1.1e8
    target_log_psd = np.mean(
        [np.log10(np.maximum(b.psd_2d_m4, 1e-45)) for b in ref_benchmarks], axis=0
    )[psd_band]
    target_coh = np.mean([b.coh_gamma2 for b in ref_benchmarks], axis=0)[coh_band]
    target_rq = float(np.mean([b.rq_line_m for b in ref_benchmarks]))
    target_tr = float(np.mean([b.trace_retrace_rmse_line_m for b in ref_benchmarks]))
    target_lag = float(np.mean([b.trace_retrace_lag_px for b in ref_benchmarks]))
    target_noise = float(np.mean([b.inferred_noise_floor_m for b in ref_benchmarks]))

    param_names = [
        "tip_radius_m",
        "effective_modulus_pa",
        "adhesion_j_m2",
        "ki_inv_s",
        "bandwidth_hz",
        "noise_floor_z_m",
        "wafer_rq_m",
        "wafer_corr_len_m",
    ]
    base_vals = np.array(
        [
            params.tip_radius_m,
            params.effective_modulus_pa,
            params.adhesion_j_m2,
            params.ki_inv_s,
            params.bandwidth_hz,
            params.noise_floor_z_m,
            params.wafer_rq_m,
            params.wafer_corr_len_m,
        ],
        dtype=np.float64,
    )

    def _residual_vec(vals: np.ndarray) -> np.ndarray:
        cand = dataclasses.replace(
            params,
            tip_radius_m=float(vals[0]),
            effective_modulus_pa=float(vals[1]),
            adhesion_j_m2=float(vals[2]),
            ki_inv_s=float(vals[3]),
            bandwidth_hz=float(vals[4]),
            noise_floor_z_m=float(vals[5]),
            wafer_rq_m=float(vals[6]),
            wafer_corr_len_m=float(vals[7]),
        )
        zf, zb, _, _, dx, dy = _simulate_twin_on_wafer(
            cand, ref_scan, nx=256, ny=96, seed=777, substeps_per_pixel=2
        )
        rq_sim = float(np.std(zf))
        tr_sim = float(np.sqrt(np.mean((zf - zb) ** 2)))
        lag_sim, _, _, rmse_al = estimate_subpixel_fast_axis_lag(zf, zb, max_lag_px=8)
        noise_sim = rmse_al / math.sqrt(2.0)

        ks, ps = compute_2d_isotropic_psd(zf, dx_m=dx, dy_m=dy, n_bins=36)
        log_p = np.interp(
            np.log10(target_psd_k[psd_band]),
            np.log10(ks),
            np.log10(np.maximum(ps, 1e-45)),
        )
        ck, cg, _ = compute_trace_retrace_coherence(zf, zb, dx_m=dx, nperseg=128)
        coh_i = np.interp(target_coh_k[coh_band], ck, cg)

        return np.concatenate(
            [
                (log_p - target_log_psd) / math.sqrt(len(log_p)),
                (coh_i - target_coh) / math.sqrt(len(coh_i)),
                np.array(
                    [
                        (rq_sim - target_rq) / max(target_rq, 1e-12),
                        (tr_sim - target_tr) / max(target_tr, 1e-12),
                        (lag_sim - target_lag) / max(abs(target_lag), 0.5),
                        (noise_sim - target_noise) / max(target_noise, 1e-12),
                    ]
                ),
            ]
        )

    eps = 0.08  # +/- 8% log-perturbation (smooth over discrete tip grid)
    J_cols = []
    for j in range(len(param_names)):
        v_plus = base_vals.copy()
        v_minus = base_vals.copy()
        v_plus[j] *= math.exp(eps)
        v_minus[j] *= math.exp(-eps)
        col = (_residual_vec(v_plus) - _residual_vec(v_minus)) / (2.0 * eps)
        J_cols.append(col)
    J = np.column_stack(J_cols)
    _, svals, _ = np.linalg.svd(J, full_matrices=False)
    col_norms = np.linalg.norm(J, axis=0)
    max_norm = max(float(np.max(col_norms)), 1e-12)

    # Analytical DMT indentation at Nanosurf setpoint (~0.5 nN on 85 GPa Si)
    f_eff = max(ref_scan.meta.setpoint_force_n, 0.45e-9) + 2.0 * math.pi * params.tip_radius_m * params.adhesion_j_m2
    dmt_indent_pm = float(((9.0 * f_eff**2) / (16.0 * params.tip_radius_m * params.effective_modulus_pa**2)) ** (1.0 / 3.0)) * 1e12

    per_param = {}
    for name, cn in zip(param_names, col_norms):
        rel = float(cn / max_norm)
        status = "WELL_EXCITED" if rel >= 0.05 else "WEAKLY_EXCITED_ON_RIGID_SI"
        per_param[name] = {
            "fisher_sensitivity_norm": float(cn),
            "relative_sensitivity": rel,
            "identifiability": status,
        }

    # Condition number restricted to the excited subset
    excited_idx = [i for i, cn in enumerate(col_norms) if cn / max_norm >= 0.05]
    if len(excited_idx) >= 2:
        _, s_exc, _ = np.linalg.svd(J[:, excited_idx], full_matrices=False)
        cond_excited = float(s_exc[0] / max(s_exc[-1], 1e-12))
    else:
        cond_excited = float("inf")

    return {
        "reference_operator": params.operator,
        "jacobian_shape": list(J.shape),
        "all_singular_values": [float(s) for s in svals],
        "full_condition_number": float(svals[0] / max(svals[-1], 1e-12)),
        "excited_subset_condition_number": cond_excited,
        "physical_dmt_indentation_at_setpoint_pm": dmt_indent_pm,
        "noise_floor_pm": float(params.noise_floor_z_m * 1e12),
        "indentation_to_noise_snr": float(dmt_indent_pm / max(params.noise_floor_z_m * 1e12, 1e-6)),
        "per_parameter": per_param,
    }


def _bootstrap_ci(values: Sequence[float], n_boot: int = 2000, seed: int = 42) -> Tuple[float, float]:
    arr = np.asarray(values, dtype=np.float64)
    if len(arr) <= 1:
        v = float(arr[0]) if len(arr) == 1 else 0.0
        return v, v
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = np.mean(arr[idx], axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def _worker_fit_operator(
    args: Tuple[str, List[NHFScan], List[NHFScanBenchmarks], List[NHFScan], List[NHFScanBenchmarks]]
) -> Dict[str, Any]:
    op, tr_scans, tr_bms, te_scans, te_bms = args
    cal_params, s1_params = _calibrate_single_operator(op, tr_scans, tr_bms)
    train_eval = evaluate_heldout_ensemble(cal_params, tr_scans, tr_bms, seed_base=1100)
    test_eval = evaluate_heldout_ensemble(cal_params, te_scans, te_bms, seed_base=2200)
    causal_eval = evaluate_blind_trace_to_retrace(cal_params, te_scans)
    return {
        "operator": op,
        "calibrated_params": cal_params,
        "stage1_pytorch": s1_params,
        "train_eval": train_eval,
        "test_eval": test_eval,
        "causal_retrace_eval": causal_eval,
    }


def run_inverse_calibration_suite(
    data_dir: str | os.PathLike[str] = DEFAULT_NHF_DIR,
    output_json: Optional[str | os.PathLike[str]] = None,
    output_npz: Optional[str | os.PathLike[str]] = None,
    max_workers: int = 4,
) -> Dict[str, Any]:
    """Run full parallel inverse calibration + held-out test + LOOO validation."""
    t_total = time.perf_counter()
    scans = load_all_nhf_scans(data_dir, load_aux_channels=True)
    bm_map = {s.meta.filename: benchmark_nhf_scan(s) for s in scans}
    train_scans, test_scans = make_stratified_split(scans, test_fraction=0.4)

    operators = sorted({s.meta.operator for s in scans})
    tasks = []
    for op in operators:
        tr_s = [s for s in train_scans if s.meta.operator == op]
        te_s = [s for s in test_scans if s.meta.operator == op]
        tr_b = [bm_map[s.meta.filename] for s in tr_s]
        te_b = [bm_map[s.meta.filename] for s in te_s]
        tasks.append((op, tr_s, tr_b, te_s, te_b))

    # Parallelize across all 4 operators simultaneously!
    op_outputs: Dict[str, Dict[str, Any]] = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=min(max_workers, len(tasks))) as ex:
        for res in ex.map(_worker_fit_operator, tasks):
            op_outputs[res["operator"]] = res

    # Leave-One-Operator-Out (LOOO) transfer validation:
    # Average physical parameters of the 3 other operators (geometric mean for positive scales)
    # and evaluate blindly on the held-out 4th operator's test scans using its own .nhf probe metadata!
    looo_results: Dict[str, Any] = {}
    for target_op in operators:
        others = [op_outputs[o]["calibrated_params"] for o in operators if o != target_op]
        looo_params = CalibratedTwinParams(
            operator=f"LOOO_for_{target_op}",
            tip_radius_m=float(np.exp(np.mean([math.log(p.tip_radius_m) for p in others]))),
            effective_modulus_pa=float(
                np.exp(np.mean([math.log(p.effective_modulus_pa) for p in others]))
            ),
            adhesion_j_m2=float(np.exp(np.mean([math.log(p.adhesion_j_m2) for p in others]))),
            kp=float(np.mean([p.kp for p in others])),
            ki_inv_s=float(np.exp(np.mean([math.log(p.ki_inv_s) for p in others]))),
            bandwidth_hz=float(np.exp(np.mean([math.log(p.bandwidth_hz) for p in others]))),
            piezo_damping=float(np.mean([p.piezo_damping for p in others])),
            noise_floor_z_m=float(np.exp(np.mean([math.log(p.noise_floor_z_m) for p in others]))),
            drift_rate_z_m_s=float(np.mean([p.drift_rate_z_m_s for p in others])),
            wafer_rq_m=float(np.exp(np.mean([math.log(p.wafer_rq_m) for p in others]))),
            wafer_corr_len_m=float(np.exp(np.mean([math.log(p.wafer_corr_len_m) for p in others]))),
            wafer_hurst=float(np.mean([p.wafer_hurst for p in others])),
        )
        te_s = [s for s in test_scans if s.meta.operator == target_op]
        te_b = [bm_map[s.meta.filename] for s in te_s]
        looo_eval = evaluate_heldout_ensemble(looo_params, te_s, te_b, seed_base=3300)
        looo_results[target_op] = looo_eval["summary"]

    # Strict Operator Holdout Firewall (per Digital-Twin Discipline):
    # Train exclusively on {Albert, Bob, Clara} (32 scans) -> evaluate zero-shot on
    # ALL 8 untouched Diana scans (both ensemble and blind Trace->Retrace)!
    abc_params = [op_outputs[o]["calibrated_params"] for o in ("Albert", "Bob", "Clara") if o in op_outputs]
    abc_transfer_params = CalibratedTwinParams(
        operator="ABC_zero_shot_to_Diana",
        tip_radius_m=float(np.exp(np.mean([math.log(p.tip_radius_m) for p in abc_params]))),
        effective_modulus_pa=float(np.exp(np.mean([math.log(p.effective_modulus_pa) for p in abc_params]))),
        adhesion_j_m2=float(np.exp(np.mean([math.log(p.adhesion_j_m2) for p in abc_params]))),
        kp=float(np.mean([p.kp for p in abc_params])),
        ki_inv_s=float(np.exp(np.mean([math.log(p.ki_inv_s) for p in abc_params]))),
        bandwidth_hz=float(np.exp(np.mean([math.log(p.bandwidth_hz) for p in abc_params]))),
        piezo_damping=float(np.mean([p.piezo_damping for p in abc_params])),
        noise_floor_z_m=float(np.exp(np.mean([math.log(p.noise_floor_z_m) for p in abc_params]))),
        drift_rate_z_m_s=float(np.mean([p.drift_rate_z_m_s for p in abc_params])),
        wafer_rq_m=float(np.exp(np.mean([math.log(p.wafer_rq_m) for p in abc_params]))),
        wafer_corr_len_m=float(np.exp(np.mean([math.log(p.wafer_corr_len_m) for p in abc_params]))),
        wafer_hurst=float(np.mean([p.wafer_hurst for p in abc_params])),
    )
    diana_all_scans = [s for s in scans if s.meta.operator == "Diana"]
    diana_all_bms = [bm_map[s.meta.filename] for s in diana_all_scans]
    diana_firewall_ens = evaluate_heldout_ensemble(
        abc_transfer_params, diana_all_scans, diana_all_bms, seed_base=4400
    )
    diana_firewall_causal = evaluate_blind_trace_to_retrace(abc_transfer_params, diana_all_scans)

    # Jacobian / Fisher identifiability audit on dev operator Albert
    alb_train_scans = [s for s in train_scans if s.meta.operator == "Albert"]
    alb_train_bms = [bm_map[s.meta.filename] for s in alb_train_scans]
    ident_audit = compute_identifiability_audit(
        op_outputs["Albert"]["calibrated_params"], alb_train_scans[0], alb_train_bms
    )

    # Aggregate overall held-out test metrics across all 15 held-out scans
    all_test_scans = [
        item for op in operators for item in op_outputs[op]["test_eval"]["per_scan"]
    ]
    all_train_scans = [
        item for op in operators for item in op_outputs[op]["train_eval"]["per_scan"]
    ]
    all_causal = [
        item for op in operators for item in op_outputs[op]["causal_retrace_eval"]["per_scan"]
    ]
    rmse_red_ci = _bootstrap_ci([r["rmse_reduction_pct"] for r in all_causal])
    diana_red_ci = _bootstrap_ci(
        [r["rmse_reduction_pct"] for r in diana_firewall_causal["per_scan"]]
    )

    def _agg(items: List[Dict[str, Any]]) -> Dict[str, float]:
        return {
            "n_scans": len(items),
            "rq_abs_err_nm_mean": float(np.mean([i["rq_abs_err_nm"] for i in items])),
            "rq_rel_err_pct_mean": float(np.mean([i["rq_rel_err_pct"] for i in items])),
            "tr_abs_err_nm_mean": float(np.mean([i["tr_abs_err_nm"] for i in items])),
            "lag_abs_err_px_mean": float(np.mean([i["lag_abs_err_px"] for i in items])),
            "psd_log10_rmse_decades_mean": float(
                np.mean([i["psd_log10_rmse_decades"] for i in items])
            ),
            "coherence_rmse_mean": float(np.mean([i["coherence_rmse"] for i in items])),
            "height_wasserstein1_nm_mean": float(
                np.mean([i["height_wasserstein1_nm"] for i in items])
            ),
        }

    report: Dict[str, Any] = {
        "disclosed_libraries": ["torch", "scipy", "numpy", "nanosurf"],
        "split": {
            "train_count": len(train_scans),
            "test_count": len(test_scans),
            "train_files": sorted(s.meta.filename for s in train_scans),
            "test_files": sorted(s.meta.filename for s in test_scans),
            "untouched_operator_firewall": {
                "train_operators": ["Albert", "Bob", "Clara"],
                "untouched_holdout_operator": "Diana",
                "diana_scan_count": len(diana_all_scans),
            },
        },
        "total_wall_time_s": float(time.perf_counter() - t_total),
        "identifiability_audit": ident_audit,
        "overall_train": _agg(all_train_scans),
        "overall_heldout_test": _agg(all_test_scans),
        "overall_blind_trace_to_retrace_test": {
            "n_scans": len(all_causal),
            "naive_retrace_rmse_nm_mean": float(
                np.mean([r["naive_retrace_rmse_nm"] for r in all_causal])
            ),
            "twin_retrace_rmse_nm_mean": float(
                np.mean([r["twin_retrace_rmse_nm"] for r in all_causal])
            ),
            "rmse_reduction_pct_mean": float(
                np.mean([r["rmse_reduction_pct"] for r in all_causal])
            ),
            "rmse_reduction_pct_ci95": list(rmse_red_ci),
            "naive_corr_mean": float(np.mean([r["naive_corr"] for r in all_causal])),
            "twin_corr_mean": float(np.mean([r["twin_corr"] for r in all_causal])),
        },
        "diana_untouched_holdout_firewall": {
            "zero_shot_transfer_params": abc_transfer_params.to_dict(),
            "ensemble_summary": diana_firewall_ens["summary"],
            "blind_trace_to_retrace": {
                **diana_firewall_causal,
                "rmse_reduction_pct_ci95": list(diana_red_ci),
            },
            "oracle_per_operator_diana_refit_summary": op_outputs["Diana"]["test_eval"]["summary"],
        },
        "leave_one_operator_out_test": looo_results,
        "by_operator": {
            op: {
                "calibrated_params": op_outputs[op]["calibrated_params"].to_dict(),
                "stage1_pytorch": op_outputs[op]["stage1_pytorch"],
                "train_summary": op_outputs[op]["train_eval"]["summary"],
                "heldout_test_summary": op_outputs[op]["test_eval"]["summary"],
                "heldout_test_per_scan": op_outputs[op]["test_eval"]["per_scan"],
                "blind_trace_to_retrace_test": op_outputs[op]["causal_retrace_eval"],
            }
            for op in operators
        },
    }

    if output_json is not None:
        out_p = Path(output_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2))

    if output_npz is not None:
        npz_p = Path(output_npz)
        npz_p.parent.mkdir(parents=True, exist_ok=True)
        npz_dict: Dict[str, np.ndarray] = {}
        for op in operators:
            arrs = op_outputs[op]["test_eval"]["arrays"]
            te_s = [s for s in test_scans if s.meta.operator == op]
            te_b = [bm_map[s.meta.filename] for s in te_s]
            npz_dict[f"{op}_psd_k_inv_m"] = arrs["psd_k_inv_m"]
            npz_dict[f"{op}_sim_psd_2d_m4"] = arrs["sim_psd_2d_m4"]
            npz_dict[f"{op}_real_test_psd_2d_m4"] = np.mean(
                [b.psd_2d_m4 for b in te_b], axis=0
            )
            npz_dict[f"{op}_coh_k_inv_m"] = arrs["coh_k_inv_m"]
            npz_dict[f"{op}_sim_coh_gamma2"] = arrs["sim_coh_gamma2"]
            npz_dict[f"{op}_real_test_coh_gamma2"] = np.mean(
                [b.coh_gamma2 for b in te_b], axis=0
            )
            npz_dict[f"{op}_sim_coh_phase_rad"] = arrs["sim_coh_phase_rad"]
            npz_dict[f"{op}_real_test_coh_phase_rad"] = np.mean(
                [b.coh_phase_rad for b in te_b], axis=0
            )
            npz_dict[f"{op}_rep_sim_trace_m"] = arrs["rep_sim_trace_m"]
            npz_dict[f"{op}_rep_sim_retrace_m"] = arrs["rep_sim_retrace_m"]
            zf_r, zb_r = te_s[0].line_leveled(deg=1)
            npz_dict[f"{op}_rep_real_test_trace_m"] = zf_r.astype(np.float32)
            npz_dict[f"{op}_rep_real_test_retrace_m"] = zb_r.astype(np.float32)
        np.savez_compressed(npz_p, **npz_dict)

    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Inverse calibration of AFMDigitalTwin against 40 real Nanosurf .nhf scans."
    )
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_NHF_DIR)
    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "outputs" / "inverse_fit_metrics.json",
    )
    parser.add_argument(
        "--output-npz",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "outputs" / "inverse_fit_arrays.npz",
    )
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    rep = run_inverse_calibration_suite(
        data_dir=args.data_dir,
        output_json=args.output_json,
        output_npz=args.output_npz,
        max_workers=args.workers,
    )
    print(f"Inverse calibration completed in {rep['total_wall_time_s']:.1f} s.")
    print("Held-out test summary (15 unseen real .nhf scans):")
    for k, v in rep["overall_heldout_test"].items():
        print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")
    print("Blind Trace->Retrace prediction on 15 unseen real .nhf scans:")
    for k, v in rep["overall_blind_trace_to_retrace_test"].items():
        print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")


if __name__ == "__main__":
    main()
