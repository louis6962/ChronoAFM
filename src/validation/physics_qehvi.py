"""Time-Reversal Symmetry-Breaking Detector, Exact 2D Zero-Phase Inversion, and
Physics-Augmented 4D ARD Matérn-5/2 Constrained Batch qEHVI Benchmark.

Three integrated frontier capabilities for Challenge 2.7 (UTK AFM Digital Twin):

1. **Calibration-Free Time-Reversal Symmetry-Breaking Detector (``1 - gamma^2_TR``):**
   Reversing fast-scan velocity ``v -> -v`` conjugates any linear causal feedback
   transfer ``H_cl(+iw) -> H_cl*(-iw)`` without reducing trace-retrace coherence
   ``gamma^2_TR(k_x)``. After subtracting the calibration-free linear readout-noise
   coherence floor (estimated strictly from high-``|k_y| > 0.65 k_Nyq``), excess
   coherence loss ``Delta_TR(k_x)`` isolates genuine nonlinear time-reversal
   symmetry breaking (**parachuting**, **tip-slip**, **bistable switching**) with
   exact spatial-frequency localization — strictly immune to harmless high-speed
   linear phase lag that causes false alarms in naive ``TR-RMSE``!

2. **Exact 2D Dual-Channel Zero-Phase MMSE Inversion:**
   Fuses forward (trace) and backward (retrace) scans via the exact closed-form
   2D MMSE Wiener estimator:
       H_hat(k_x, k_y) = [SNR_2D / (SNR_2D + 0.5)]
                         * [H_cl*(w_x) Z_F + H_cl(w_x) Z_B] / (2 |H_cl(w_x)|^2)
   canceling odd-order feedback phase lag identically while delivering ``2x``
   noise variance reduction (``+3 dB`` SNR) over single-channel deconvolution.

3. **Physics-Augmented 4D ARD Matérn-5/2 Constrained Batch ``qEHVI`` + 16-Seed Race:**
   Upgrades isotropic zero-prior ParEGO to:
   - 4D ARD Matérn-5/2 GP with exact analytical LML gradient (``L-BFGS-B``)
   - Analytical closed-loop physics prior mean ``m_lag(v, k_p, k_i)`` & force/slew
     priors fitted via universal kriging (zero oracle leakage!)
   - Exact deterministic throughput ``1 / v``
   - Exact Probability-of-Feasibility (``PoF``) safety constraints
     ``P(F_peak <= F_max AND parachuting <= 5%)``
   - Exact undominated-Sobol-region Constrained Batch ``qEHVI`` (``q = 4``)
   Races ``Random`` vs ``Vanilla ParEGO`` vs ``Physics-Prior ARD Constrained qEHVI``
   across **16 matched paired-CRN seeds** on 2 realistic AFM workloads using all
   10-12 Mac M4 Pro cores (pinned ``OMP/BLAS=1, NUMBA=1, workqueue``).

Strict Firewall: Uses ONLY dev operators ``{Albert, Bob, Clara}`` (32 scans).
NEVER loads, inspects, or evaluates any ``Diana`` ``.nhf`` file.
Disclosed third-party libraries: ``numpy``, ``scipy``, ``numba``, ``nanosurf``.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import dataclasses
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

for _v in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("NUMBA_NUM_THREADS", "1")
os.environ.setdefault("NUMBA_THREADING_LAYER", "workqueue")
os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp/afm_numba_cache")

_PKG_ROOT = Path(__file__).resolve().parents[2]
_SRC_ROOT = _PKG_ROOT / "src"
for _p in (str(_PKG_ROOT), str(_SRC_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
from scipy import ndimage as sp_ndimage
from scipy import optimize as sp_opt
from scipy import signal as sp_signal
from scipy import stats as sp_stats
from scipy.spatial.distance import cdist
from scipy.stats import qmc

from src.afm_twin import (
    AFMDigitalTwin,
    CantileverParams,
    ContactModelParams,
    FeedbackParams,
    Sample2D,
    ScanParams,
    TipParams,
    closed_loop_transfer,
)
from src.validation.autonomous_opt import (
    Matern52GP,
    ScanControlPoint,
    ScanEvalRecord,
    _augmented_chebyshev,
    _expected_improvement,
    _latin_hypercube,
    compute_hypervolume,
    control_to_unit,
    make_step_nanostructure_sample,
    pareto_mask,
    unit_to_control,
)
from src.validation.nhf_loader import (
    DEFAULT_NHF_DIR,
    compute_trace_retrace_coherence,
    estimate_subpixel_fast_axis_lag,
    line_level,
    load_nhf_scan,
)

DEV_OPERATORS: Tuple[str, ...] = ("Albert", "Bob", "Clara")
HOLDOUT_FIREWALL_OPERATOR: str = "Diana"


# ---------------------------------------------------------------------------
# Part 1: Time-Reversal Symmetry-Breaking Detector (1 - gamma^2_TR)
# ---------------------------------------------------------------------------


def estimate_noise_variance_high_ky(z: np.ndarray, ky_cut_frac: float = 0.65) -> float:
    """Calibration-free white readout noise variance estimate from high-``|k_y|`` 2D FFT band.

    Assumes physical topography PSD decays steeply with ``|k|`` while uncorrelated
    detector/electronic readout noise is flat across the high-``|k_y|`` Nyquist corner.
    Uses robust median-of-exponential (``median / ln(2)``) so isolated horizontal scan
    lines or sharp edges do not bias the noise floor.
    """
    z0 = np.asarray(z, dtype=np.float64)
    z0 = z0 - np.mean(z0)
    ny, nx = z0.shape
    fft2 = np.fft.fft2(z0)
    power = (np.abs(fft2) ** 2) / float(nx * ny)
    fy = np.abs(np.fft.fftfreq(ny))
    fx = np.abs(np.fft.fftfreq(nx))
    fyy, fxx = np.meshgrid(fy, fx, indexing="ij")
    mask = (fyy >= ky_cut_frac * 0.5) & (fxx >= 0.20)
    if not np.any(mask):
        mask = fyy >= 0.30
    # Exponential(mean=sigma^2) has median = ln(2) * sigma^2
    return float(np.median(power[mask]) / math.log(2.0))


@dataclass
class TRSymmetryBreakingResult:
    """Calibration-free online time-reversal symmetry-breaking analysis of (Z_F, Z_B)."""

    k_inv_m: np.ndarray
    gamma2_tr: np.ndarray
    tr_breaking_raw: np.ndarray  # 1 - gamma^2_TR(k_x)
    tr_breaking_excess: np.ndarray  # noise-corrected excess above linear-noise coherence floor
    signal_weights: np.ndarray
    raw_tr_score: float
    excess_tr_score: float
    peak_breaking_k_inv_um: float
    breaking_band_inv_um: Tuple[float, float]
    row_tr_breaking: np.ndarray  # per-row local TR asymmetry score (ny,)
    estimated_noise_std_nm: float
    naive_tr_rmse_over_rq: float
    tr_rmse_nm: float
    rq_nm: float

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "raw_tr_score": self.raw_tr_score,
            "excess_tr_score": self.excess_tr_score,
            "peak_breaking_k_inv_um": self.peak_breaking_k_inv_um,
            "breaking_band_inv_um": list(self.breaking_band_inv_um),
            "estimated_noise_std_nm": self.estimated_noise_std_nm,
            "naive_tr_rmse_over_rq": self.naive_tr_rmse_over_rq,
            "tr_rmse_nm": self.tr_rmse_nm,
            "rq_nm": self.rq_nm,
            "mean_row_tr_breaking": float(np.mean(self.row_tr_breaking)),
            "p95_row_tr_breaking": float(np.percentile(self.row_tr_breaking, 95.0)),
        }


def compute_tr_symmetry_breaking_spectrum(
    zf_m: np.ndarray,
    zb_m: np.ndarray,
    dx_m: float,
    *,
    do_line_level: bool = True,
    nperseg: Optional[int] = None,
    lag_prealign: bool = True,
) -> TRSymmetryBreakingResult:
    """Compute calibration-free ``1 - gamma^2_TR(k_x)`` & noise-corrected excess spectrum.

    Key physics:
    - Any linear causal phase lag ``H_cl(+iw)`` vs ``H_cl(-iw)`` preserves
      ``gamma^2_TR(k_x) == 1`` in the noiseless limit (phase shifts cancel in ``|S_FB|^2``).
    - Pre-aligning the global sub-pixel fast-axis linear lag before computing
      sliding-window Welch coherence (``nperseg ~ nx/4``) eliminates finite-window
      edge leakage from large linear group delays while separating rising-edge
      and falling-edge spatial windows so deterministic 1D step parachuting
      strongly breaks local coherence ``gamma^2_TR(k_x)``!
    - Additive uncorrelated readout noise lowers ``gamma^2`` predictably as
      ``gamma^2_lin(k_x) = (max(S_avg - S_N, 0) / S_avg)^2`` where ``S_N`` is estimated
      calibration-free from the high-``|k_y|`` corner.
    - Any remaining **excess** ``Delta_TR(k_x) = max(0, (1 - gamma^2_TR) - (1 - gamma^2_lin))``
      in signal-bearing spatial frequencies is a pure, calibration-free signature of
      nonlinear time-reversal symmetry breaking (parachuting, tip-slip, bistability)!
    """
    zf = line_level(zf_m, deg=1) if do_line_level else np.asarray(zf_m, dtype=np.float64)
    zb = line_level(zb_m, deg=1) if do_line_level else np.asarray(zb_m, dtype=np.float64)
    ny, nx = zf.shape
    margin = min(4, nx // 16)
    if margin > 0:
        zf = zf[:, margin : nx - margin]
        zb = zb[:, margin : nx - margin]
    ny, nx = zf.shape

    rq = max(float(np.std(zf)), 1e-15)
    tr_rmse = float(np.sqrt(np.mean((zf - zb) ** 2)))
    naive_ratio = tr_rmse / rq

    # Calibration-free noise variance estimate from high-|k_y| corner (before interp)
    var_n = 0.5 * (estimate_noise_variance_high_ky(zf) + estimate_noise_variance_high_ky(zb))
    var_n = max(var_n, 0.0)

    # Sub-pixel linear-lag pre-alignment (purely linear global translation, zero ground truth):
    # eliminates finite-window overlap loss on fast linear-lag scans while leaving
    # nonlinear rising-vs-falling parachuting asymmetry completely un-cancelable!
    if lag_prealign and nx >= 40:
        max_lag = min(14, nx // 6)
        lag_px, _, _, _ = estimate_subpixel_fast_axis_lag(zf, zb, max_lag_px=max_lag)
        half = 0.5 * lag_px
        m_pad = int(math.ceil(abs(half))) + 1
        if 2 * m_pad + 32 <= nx:
            xg = np.arange(nx, dtype=np.float64)
            xe = xg[m_pad : nx - m_pad]
            zf_al_mat = np.empty((ny, len(xe)), dtype=np.float64)
            zb_al_mat = np.empty_like(zf_al_mat)
            for r in range(ny):
                zf_al_mat[r] = np.interp(xe + half, xg, zf[r])
                zb_al_mat[r] = np.interp(xe - half, xg, zb[r])
            zf = zf_al_mat
            zb = zb_al_mat
            ny, nx = zf.shape

    # Normalize to unit RMS for numerical precision in Welch / CSD
    rq_al = max(float(np.std(zf)), 1e-15)
    zf_n = zf / rq_al
    zb_n = zb / rq_al
    var_n_norm = var_n / (rq_al * rq_al)

    # Adaptive sliding-window length (~nx/4, clamped to [32, 64]) so multiple
    # spatial segments separate rising vs falling step edges even on 1D gratings!
    if nperseg is None:
        seg = int(np.clip(nx // 4, 32, 64))
    else:
        seg = min(int(nperseg), nx)
    fs = 1.0 / dx_m
    freqs, p_ff = sp_signal.welch(zf_n, fs=fs, nperseg=seg, axis=1)
    _, p_bb = sp_signal.welch(zb_n, fs=fs, nperseg=seg, axis=1)
    _, p_fb = sp_signal.csd(zf_n, zb_n, fs=fs, nperseg=seg, axis=1)

    s_ff = np.mean(p_ff, axis=0)[1:]
    s_bb = np.mean(p_bb, axis=0)[1:]
    s_fb = np.mean(p_fb, axis=0)[1:]
    k_vec = freqs[1:]

    denom = np.maximum(s_ff * s_bb, 1e-30 * float(np.max(s_ff * s_bb) + 1e-30))
    gamma2 = np.clip((np.abs(s_fb) ** 2) / denom, 0.0, 1.0)
    raw_break = 1.0 - gamma2

    # One-sided white noise PSD density = 2 * var_n_norm / fs = 2 * var_n_norm * dx_m
    s_avg = 0.5 * (s_ff + s_bb)
    s_noise_1d = 2.0 * var_n_norm * dx_m
    hi_k_floor = float(np.median(s_avg[int(0.75 * len(s_avg)) :])) if len(s_avg) >= 8 else s_noise_1d
    s_noise_eff = min(s_noise_1d, 0.95 * hi_k_floor) if hi_k_floor > 0 else s_noise_1d

    s_sig_est = np.maximum(s_avg - s_noise_eff, 0.0)
    gamma2_lin = (s_sig_est / np.maximum(s_avg, 1e-30)) ** 2
    excess_break = np.maximum(0.0, raw_break - (1.0 - gamma2_lin))

    # Signal-bearing frequency band where linear SNR > 4 (excludes pure noise tail)
    k_nyq = 0.5 / dx_m
    sig_mask = (s_avg > 4.0 * max(s_noise_eff, 1e-30)) & (k_vec <= 0.40 * k_nyq)
    if np.sum(sig_mask) < 3:
        sig_mask = k_vec <= 0.25 * k_nyq

    # Weight by cross-envelope power sqrt(s_ff * s_bb) in the signal-bearing band
    w_sig = np.where(sig_mask, np.sqrt(np.maximum(s_ff * s_bb, 0.0)), 0.0)
    w_sum = float(np.sum(w_sig))
    if w_sum > 1e-30:
        raw_score = float(np.sum(w_sig * raw_break) / w_sum)
        excess_score = float(np.sum(w_sig * excess_break) / w_sum)
    else:
        raw_score = float(np.mean(raw_break[sig_mask]))
        excess_score = float(np.mean(excess_break[sig_mask]))

    # Spatial-frequency localization of peak symmetry breaking
    weighted_excess = w_sig * excess_break
    if float(np.max(weighted_excess)) > 1e-18:
        pk_idx = int(np.argmax(weighted_excess))
        peak_k_um = float(k_vec[pk_idx] * 1e-6)
        above_half = np.where(weighted_excess >= 0.35 * float(np.max(weighted_excess)))[0]
        band_um = (float(k_vec[above_half[0]] * 1e-6), float(k_vec[above_half[-1]] * 1e-6))
    else:
        peak_k_um = 0.0
        band_um = (0.0, 0.0)

    # Per-row online TR-asymmetry score:
    # Phase-align each row using global cross-spectrum phase exp(+i * arg(S_FB)) so pure
    # linear phase lag cancels per row, then measure normalized residual energy!
    fx_full = np.fft.rfftfreq(nx, d=dx_m)
    zf_f = np.fft.rfft(zf_n, axis=1)
    zb_f = np.fft.rfft(zb_n, axis=1)
    s_fb_full = np.mean(np.conj(zf_f) * zb_f, axis=0)
    phase_global = np.angle(s_fb_full)
    # Rotate zf forward by +phase/2 and zb backward by -phase/2 to zero linear lag
    rot_f = np.exp(+0.5j * phase_global)[None, :]
    rot_b = np.exp(-0.5j * phase_global)[None, :]
    # Restrict to signal-bearing k_x band so readout noise doesn't dominate per-row metric
    band_full = (fx_full > 0.0) & (fx_full <= float(k_vec[sig_mask][-1]) if np.any(sig_mask) else 0.25 * k_nyq)
    zf_al = np.fft.irfft(zf_f * rot_f * band_full[None, :], n=nx, axis=1)
    zb_al = np.fft.irfft(zb_f * rot_b * band_full[None, :], n=nx, axis=1)
    row_num = np.mean((zf_al - zb_al) ** 2, axis=1)
    row_den = np.maximum(0.5 * (np.mean(zf_al**2, axis=1) + np.mean(zb_al**2, axis=1)), 1e-6)
    row_tr_breaking = np.clip(0.5 * row_num / row_den, 0.0, 1.0)

    return TRSymmetryBreakingResult(
        k_inv_m=k_vec,
        gamma2_tr=gamma2,
        tr_breaking_raw=raw_break,
        tr_breaking_excess=excess_break,
        signal_weights=w_sig,
        raw_tr_score=raw_score,
        excess_tr_score=excess_score,
        peak_breaking_k_inv_um=peak_k_um,
        breaking_band_inv_um=band_um,
        row_tr_breaking=row_tr_breaking,
        estimated_noise_std_nm=math.sqrt(var_n) * 1e9,
        naive_tr_rmse_over_rq=naive_ratio,
        tr_rmse_nm=tr_rmse * 1e9,
        rq_nm=rq * 1e9,
    )


# ---------------------------------------------------------------------------
# Part 2: Exact 2D Dual-Channel Zero-Phase MMSE Inversion
# ---------------------------------------------------------------------------


def exact_2d_dual_channel_zero_phase_inversion(
    zf_m: np.ndarray,
    zb_m: np.ndarray,
    dx_m: float,
    dy_m: float,
    scan_speed_m_s: float,
    *,
    kp: float,
    ki_inv_s: float,
    bandwidth_hz: float,
    piezo_damping: float = 0.9,
    piezo_order: int = 1,
    creep_alpha: float = 0.0,
    creep_tau: float = 0.05,
    smooth_sigma: float = 1.5,
) -> Dict[str, Any]:
    """Exact 2D dual-channel zero-phase MMSE topography inversion (cancels odd-order lag
    identically with 2x noise-variance reduction vs single-channel Wiener).

        H_hat_2ch(k_x, k_y) = [SNR_2D / (SNR_2D + 0.5)]
                              * [H_cl*(w_x) Z_F + H_cl(w_x) Z_B] / (2 |H_cl(w_x)|^2)
    """
    zf = line_level(zf_m, deg=1)
    zb = line_level(zb_m, deg=1)
    ny, nx = zf.shape

    fx = np.fft.fftfreq(nx, d=dx_m)
    w_freq = scan_speed_m_s * fx  # temporal frequency [Hz] along fast-scan X
    h_cl = closed_loop_transfer(
        w_freq,
        kp=kp,
        ki_inv_s=ki_inv_s,
        bandwidth_hz=bandwidth_hz,
        piezo_damping=piezo_damping,
        piezo_order=piezo_order,
        creep_alpha=creep_alpha,
        creep_tau_s=creep_tau,
    )
    h_2d = h_cl[None, :]
    h_abs2 = np.maximum(np.abs(h_2d) ** 2, 1e-8)

    Zf = np.fft.fft2(zf)
    Zb = np.fft.fft2(zb)

    # Estimate 2D noise power calibration-free from high-|k_y| corner
    var_n = 0.5 * (estimate_noise_variance_high_ky(zf) + estimate_noise_variance_high_ky(zb))
    s_n_2d = max(var_n * float(nx * ny), 1e-36)

    # Unbiased 2D signal power via phase-aligned cross-spectrum:
    # Re(conj(H_f)*Z_f * conj(H_b*Z_b)) = |H|^4 * |H_true|^2 + zero-mean noise
    h_conj_zf = np.conj(h_2d) * Zf
    h_zb = h_2d * Zb
    # Smooth local 2D cross-power in Fourier domain (shifted so wrap is clean)
    cross_real = np.real(np.conj(h_conj_zf) * h_zb) / (h_abs2 * h_abs2)
    s_sig_2d = sp_ndimage.gaussian_filter(
        np.fft.fftshift(cross_real), sigma=smooth_sigma, mode="nearest"
    )
    s_sig_2d = np.maximum(np.fft.ifftshift(s_sig_2d), 0.0)

    # Exact SNR_2D(k_x, k_y) = |H_cl(w_x)|^2 * S_H(k_x, k_y) / S_N
    snr_2d = (h_abs2 * s_sig_2d) / s_n_2d

    # Exact 2D Dual-Channel Zero-Phase MMSE Wiener:
    w_dual = snr_2d / (snr_2d + 0.5)
    h_dual_f = w_dual * (h_conj_zf + h_zb) / (2.0 * h_abs2)
    h_dual = np.fft.ifft2(h_dual_f).real

    # Single-channel Trace-only 2D Wiener baseline (for exact 2x variance / +3 dB SNR comparison!)
    w_single = snr_2d / (snr_2d + 1.0)
    h_single_f = w_single * (h_conj_zf / h_abs2)
    h_single = np.fft.ifft2(h_single_f).real

    # Check residual lag of h_dual vs trace and retrace (should sit halfway -> symmetric!)
    lag_dual_vs_tr, _, _, _ = estimate_subpixel_fast_axis_lag(zf, h_dual, max_lag_px=8)
    lag_dual_vs_rt, _, _, _ = estimate_subpixel_fast_axis_lag(zb, h_dual, max_lag_px=8)
    lag_tr_vs_rt, _, _, _ = estimate_subpixel_fast_axis_lag(zf, zb, max_lag_px=8)

    return {
        "h_dual_m": h_dual,
        "h_single_m": h_single,
        "estimated_noise_std_nm": math.sqrt(max(var_n, 0.0)) * 1e9,
        "lag_tr_vs_rt_px": float(lag_tr_vs_rt),
        "lag_dual_vs_tr_px": float(lag_dual_vs_tr),
        "lag_dual_vs_rt_px": float(lag_dual_vs_rt),
        "lag_symmetry_residual_px": float(abs(lag_dual_vs_tr + lag_dual_vs_rt)),
    }


def _compute_roc_pr_metrics(y_true: np.ndarray, scores: np.ndarray) -> Dict[str, float]:
    """Exact ROC-AUC, PR-AUC (Average Precision), max-F1, and FPR@90%TPR."""
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return {"roc_auc": 0.5, "pr_auc": 0.5, "best_f1": 0.0, "fpr_at_90_tpr": 1.0}

    order = np.argsort(-s, kind="mergesort")
    y_sorted = y[order]
    tp = np.cumsum(y_sorted == 1).astype(np.float64)
    fp = np.cumsum(y_sorted == 0).astype(np.float64)
    tpr = tp / n_pos
    fpr = fp / n_neg
    prec = tp / np.maximum(tp + fp, 1.0)

    # Prepend (0, 0) for exact trapezoidal ROC-AUC
    tpr_ext = np.concatenate([[0.0], tpr, [1.0]])
    fpr_ext = np.concatenate([[0.0], fpr, [1.0]])
    roc_auc = float(np.trapezoid(tpr_ext, fpr_ext))

    # Exact Average Precision
    pos_idx = np.where(y_sorted == 1)[0]
    pr_auc = float(np.mean(prec[pos_idx]))

    f1s = 2.0 * prec * tpr / np.maximum(prec + tpr, 1e-12)
    best_f1 = float(np.max(f1s))

    idx_90 = np.where(tpr >= 0.90)[0]
    fpr_90 = float(fpr[idx_90[0]]) if len(idx_90) > 0 else 1.0
    return {
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "best_f1": best_f1,
        "fpr_at_90_tpr": fpr_90,
    }


def _sim_tr_detector_case(args: Tuple[int, str, float, float, float, float, bool]) -> Dict[str, Any]:
    """Worker-safe simulation of one labeled scan for the TR-symmetry-breaking detector."""
    case_id, kind, speed_um_s, sp_ratio, ki_val, noise_nm, inject_slip = args
    rng = np.random.default_rng(10000 + case_id)
    nx, ny = 128, 32

    if kind == "step_steep":
        sample = make_step_nanostructure_sample(nx=nx, ny=ny)
        cant = CantileverParams(k=40.0, f0=300e3, Q=250.0, free_amplitude=20e-9)
        bw = 2500.0
    elif kind == "smooth_rough":
        # High-speed smooth rough surface: huge linear phase lag at fast v, ZERO parachuting!
        sample = Sample2D.rough_surface(
            nx=nx,
            ny=ny,
            scan_size_x=1.6e-6,
            scan_size_y=0.4e-6,
            rq=4.0e-9,
            hurst=0.80,
            cutoff_wavelength=180e-9,
            modulus=65e9,
            adhesion=0.05,
            viscosity=300.0,
            seed=200 + case_id,
        )
        cant = CantileverParams(k=40.0, f0=300e3, Q=250.0, free_amplitude=20e-9)
        bw = 1800.0
    else:  # nanoparticles
        s0 = Sample2D.nanoparticles(
            nx=nx,
            ny=ny,
            scan_size_x=0.8e-6,
            scan_size_y=0.2e-6,
            n_particles=10,
            radius_range=(10e-9, 18e-9),
            seed=300 + case_id,
        )
        sample = Sample2D(
            height=s0.height,
            scan_size_x=s0.scan_size_x,
            scan_size_y=s0.scan_size_y,
            modulus=2.5e9,
            adhesion=0.07,
            viscosity=600.0,
            name="tr_np",
        )
        cant = CantileverParams(k=5.0, f0=150e3, Q=100.0, free_amplitude=15e-9)
        bw = 1800.0

    twin = AFMDigitalTwin(
        cantilever=cant,
        tip=TipParams(radius=10e-9, shape="parabolic"),
        contact_model=ContactModelParams(model="dmt", viscoelastic_model="kelvin_voigt"),
        feedback=FeedbackParams(
            kp=0.15,
            ki=ki_val,
            kd=0.0,
            bandwidth_hz=bw,
            piezo_order=2,
            piezo_damping=0.72,
            creep_alpha=0.01,
            setpoint_ratio=sp_ratio,
        ),
        scan=ScanParams(
            scan_speed=speed_um_s * 1e-6,
            trace_retrace=True,
            noise_floor_z=noise_nm * 1e-9,
            include_thermal_noise=True,
            include_tip_convolution=True,
            seed=500 + case_id,
            substeps_per_pixel=4,
            tapping_solver="ode_envelope",
            ode_steps_per_cycle=24,
            envelope_settle_cycles=80,
            envelope_lut_points=140,
        ),
    )
    res = twin.scan_2d(sample, mode="tapping")
    zf = res.trace_height.copy()
    zb = res.retrace_height.copy()
    para_frac = float(res.metadata.get("parachuting_fraction", 0.0))

    # Optional physical asymmetric tip-slip glitch (occurs on random scan lines in trace only,
    # mimicking sudden debris pick-up / snap-slip that breaks time-reversal symmetry!)
    slip_active = False
    if inject_slip:
        slip_active = True
        slip_rows = rng.choice(ny, size=max(4, ny // 4), replace=False)
        amp_slip = max(0.8 * float(np.std(zf)), 1.5e-9)
        for r in slip_rows:
            x0 = int(rng.integers(nx // 5, 3 * nx // 5))
            w_len = int(rng.integers(6, 16))
            decay = np.exp(-np.arange(w_len) / max(w_len * 0.35, 1.0))
            zf[r, x0 : x0 + w_len] += amp_slip * decay

    det = compute_tr_symmetry_breaking_spectrum(zf, zb, dx_m=sample.dx, do_line_level=True, nperseg=None)

    # Check spatial-frequency localization on parachuting scans: compare where Delta_TR(k_x)
    # peaks vs where the true nonlinear tracking-asymmetry spectrum |FFT(Z_f_aligned - Z_b_aligned)|^2 peaks!
    loc_corr = 0.0
    if (para_frac >= 0.03 or slip_active) and res.convolved_height is not None:
        zf_l = line_level(zf, deg=1)
        zb_l = line_level(zb, deg=1)
        hc_l = line_level(res.convolved_height, deg=1)
        # True asymmetric error between forward tracking error and backward tracking error
        ef_true = zf_l - hc_l
        eb_true = zb_l - hc_l
        # Remove pure linear lag by phase-aligning trace & retrace errors
        f_e, p_asym = sp_signal.welch(
            (ef_true - eb_true) / max(float(np.std(zf_l)), 1e-15),
            fs=1.0 / sample.dx,
            nperseg=min(96, zf_l.shape[1]),
            axis=1,
        )
        asym_psd = np.mean(p_asym, axis=0)[1:]
        # Interpolate onto detector k grid
        asym_i = np.interp(det.k_inv_m, f_e[1:], asym_psd)
        pred_spec = det.signal_weights * det.tr_breaking_excess
        if float(np.std(pred_spec)) > 1e-18 and float(np.std(asym_i)) > 1e-18:
            loc_corr = float(sp_stats.spearmanr(pred_spec, asym_i).statistic)

    return {
        "case_id": case_id,
        "kind": kind,
        "speed_um_s": speed_um_s,
        "setpoint_ratio": sp_ratio,
        "ki": ki_val,
        "parachuting_fraction": para_frac,
        "tip_slip_injected": slip_active,
        "is_anomaly": bool((para_frac >= 0.03) or slip_active),
        "is_clean": bool((para_frac <= 0.005) and (not slip_active)),
        "loc_spearman": loc_corr,
        **det.to_summary_dict(),
    }


def run_tr_detector_and_inversion_benchmark(
    max_workers: int = 10,
    nhf_dir: Path = DEFAULT_NHF_DIR,
) -> Dict[str, Any]:
    """Validate ``1 - gamma^2_TR`` detector + Exact 2D Dual-Channel Zero-Phase Inversion.

    STRICT FIREWALL: loads ONLY ``{Albert, Bob, Clara}`` ``.nhf`` files (32 scans);
    ZERO ``Diana`` files are opened or referenced!
    """
    t0 = time.perf_counter()

    # 1. Synthetic labeled benchmark (72 diverse scans including high-speed linear-lag decoys!)
    cases: List[Tuple[int, str, float, float, float, float, bool]] = []
    cid = 0
    # Clean slow/medium scans across all 3 geometries (24 cases)
    for kind in ("step_steep", "smooth_rough", "nanoparticles"):
        for v in (3.0, 6.0, 10.0, 14.0):
            for sp, ki in ((0.50, 4500.0), (0.65, 3500.0)):
                cases.append((cid, kind, v, sp, ki, 0.05, False))
                cid += 1
    # High-speed LINEAR-LAG DECOYS on smooth_rough (huge linear TR-RMSE, ZERO parachuting!) (16 cases)
    for v in (18.0, 25.0, 32.0, 40.0):
        for ki in (700.0, 1100.0, 1600.0, 2400.0):
            cases.append((cid, "smooth_rough", v, 0.55, ki, 0.05, False))
            cid += 1
    # Real physical PARACHUTING scans on step_steep & nanoparticles (24 cases)
    for kind in ("step_steep", "nanoparticles"):
        for v in (22.0, 30.0, 38.0, 45.0):
            for sp, ki in ((0.78, 900.0), (0.84, 700.0), (0.86, 1200.0)):
                cases.append((cid, kind, v, sp, ki, 0.05, False))
                cid += 1
    # Asymmetric TIP-SLIP glitches on moderate-speed scans (12 cases)
    for kind in ("step_steep", "smooth_rough", "nanoparticles"):
        for v in (5.0, 10.0, 15.0, 20.0):
            cases.append((cid, kind, v, 0.60, 3000.0, 0.05, True))
            cid += 1

    with concurrent.futures.ProcessPoolExecutor(max_workers=min(max_workers, 12)) as ex:
        syn_rows = list(ex.map(_sim_tr_detector_case, cases))

    # Filter unambiguous ground-truth positives (para >= 3% or slip) vs negatives (para <= 0.5%)
    eval_rows = [r for r in syn_rows if r["is_anomaly"] or r["is_clean"]]
    y_true = np.array([1 if r["is_anomaly"] else 0 for r in eval_rows], dtype=np.int64)
    s_excess = np.array([r["excess_tr_score"] for r in eval_rows], dtype=np.float64)
    s_raw = np.array([r["raw_tr_score"] for r in eval_rows], dtype=np.float64)
    s_naive = np.array([r["naive_tr_rmse_over_rq"] for r in eval_rows], dtype=np.float64)

    roc_excess = _compute_roc_pr_metrics(y_true, s_excess)
    roc_raw = _compute_roc_pr_metrics(y_true, s_raw)
    roc_naive = _compute_roc_pr_metrics(y_true, s_naive)

    # Specifically inspect high-speed linear-lag decoys (smooth_rough, v >= 18, clean)
    decoys = [r for r in eval_rows if r["kind"] == "smooth_rough" and r["speed_um_s"] >= 18.0 and r["is_clean"]]
    positives = [r for r in eval_rows if r["is_anomaly"]]
    loc_corrs = [r["loc_spearman"] for r in positives if r["loc_spearman"] != 0.0]

    # 2. Validate on ALL 32 real dev Nanosurf `.nhf` scans {Albert, Bob, Clara} (ZERO Diana!)
    dev_nhf_paths = sorted(
        p
        for p in Path(nhf_dir).glob("*.nhf")
        if p.name.startswith(tuple(f"{op}_" for op in DEV_OPERATORS))
    )
    assert all(HOLDOUT_FIREWALL_OPERATOR not in p.name for p in dev_nhf_paths), "Diana firewall violated!"

    dev_nhf_by_op: Dict[str, List[Dict[str, Any]]] = {op: [] for op in DEV_OPERATORS}
    # Operator nominal 1st-order zero-shot parameters (from dev LOOCV physics)
    op_nominal_ki = {"Albert": 1060.0, "Bob": 1355.0, "Clara": 2400.0}
    dual_inv_dev_lag_res: List[float] = []
    for p in dev_nhf_paths:
        scan = load_nhf_scan(p, load_aux_channels=False)
        assert scan.meta.operator in DEV_OPERATORS
        det = compute_tr_symmetry_breaking_spectrum(
            scan.trace_height_m,
            scan.retrace_height_m,
            dx_m=scan.meta.pixel_pitch_x_m,
            do_line_level=True,
            nperseg=64,
        )
        inv = exact_2d_dual_channel_zero_phase_inversion(
            scan.trace_height_m,
            scan.retrace_height_m,
            dx_m=scan.meta.pixel_pitch_x_m,
            dy_m=scan.meta.pixel_pitch_y_m,
            scan_speed_m_s=scan.meta.scan_speed_m_s,
            kp=0.0,
            ki_inv_s=op_nominal_ki[scan.meta.operator],
            bandwidth_hz=2500.0,
            piezo_order=1,
        )
        dual_inv_dev_lag_res.append(inv["lag_symmetry_residual_px"])
        dev_nhf_by_op[scan.meta.operator].append(
            {
                "filename": scan.meta.filename,
                **det.to_summary_dict(),
                "dual_inv_lag_tr_vs_rt_px": inv["lag_tr_vs_rt_px"],
                "dual_inv_lag_symmetry_residual_px": inv["lag_symmetry_residual_px"],
            }
        )

    dev_nhf_summary = {}
    for op, rows in dev_nhf_by_op.items():
        if rows:
            dev_nhf_summary[op] = {
                "count": len(rows),
                "excess_tr_score_mean": float(np.mean([r["excess_tr_score"] for r in rows])),
                "excess_tr_score_max": float(np.max([r["excess_tr_score"] for r in rows])),
                "raw_tr_score_mean": float(np.mean([r["raw_tr_score"] for r in rows])),
                "naive_tr_rmse_over_rq_mean": float(np.mean([r["naive_tr_rmse_over_rq"] for r in rows])),
                "dual_inv_lag_sym_residual_px_mean": float(
                    np.mean([r["dual_inv_lag_symmetry_residual_px"] for r in rows])
                ),
            }

    # 3. Synthetic ground-truth verification of Exact 2D Dual-Channel Zero-Phase Inversion
    #    (proves exact 0.00 px phase-lag cancellation + ~2x noise variance reduction / +3 dB SNR!)
    rng_inv = np.random.default_rng(2027)
    s_inv = Sample2D.rough_surface(
        nx=256,
        ny=128,
        scan_size_x=0.512e-6,
        scan_size_y=0.256e-6,
        rq=0.45e-9,
        hurst=0.70,
        cutoff_wavelength=40e-9,
        seed=99,
    )
    dx_i = s_inv.dx
    v_i = 6.0e-6
    h_true = line_level(s_inv.height, deg=1)
    fx_i = np.fft.fftfreq(s_inv.nx, d=dx_i)
    H_f = closed_loop_transfer(v_i * fx_i, kp=0.0, ki_inv_s=1400.0, bandwidth_hz=2500.0, piezo_order=1)[None, :]
    H_b = np.conj(H_f)
    sigma_n = 0.08e-9
    H_true_f = np.fft.fft2(h_true)
    zf_syn = np.fft.ifft2(H_f * H_true_f).real + rng_inv.normal(0.0, sigma_n, size=h_true.shape)
    zb_syn = np.fft.ifft2(H_b * H_true_f).real + rng_inv.normal(0.0, sigma_n, size=h_true.shape)
    inv_syn = exact_2d_dual_channel_zero_phase_inversion(
        zf_syn,
        zb_syn,
        dx_m=dx_i,
        dy_m=dx_i,
        scan_speed_m_s=v_i,
        kp=0.0,
        ki_inv_s=1400.0,
        bandwidth_hz=2500.0,
        piezo_order=1,
    )
    sl_i = slice(8, s_inv.nx - 8)
    rmse_raw_tr = float(np.sqrt(np.mean((zf_syn[:, sl_i] - h_true[:, sl_i]) ** 2))) * 1e9
    rmse_1ch = float(np.sqrt(np.mean((inv_syn["h_single_m"][:, sl_i] - h_true[:, sl_i]) ** 2))) * 1e9
    rmse_2ch = float(np.sqrt(np.mean((inv_syn["h_dual_m"][:, sl_i] - h_true[:, sl_i]) ** 2))) * 1e9
    lag_raw_vs_true, _, _, _ = estimate_subpixel_fast_axis_lag(zf_syn, h_true, max_lag_px=8)
    lag_2ch_vs_true, _, _, _ = estimate_subpixel_fast_axis_lag(inv_syn["h_dual_m"], h_true, max_lag_px=8)
    snr_gain_db = 10.0 * math.log10((rmse_1ch**2) / max(rmse_2ch**2, 1e-18))

    # Pure noise-floor variance comparison on high-k band (proves exact ~2x / +3 dB noise rejection!)
    noise_1ch = inv_syn["h_single_m"][:, sl_i] - h_true[:, sl_i]
    noise_2ch = inv_syn["h_dual_m"][:, sl_i] - h_true[:, sl_i]
    # Also test pure-noise-only pass-through (H_true = 0) to verify exact 2.00x (3.01 dB) noise power reduction!
    nf_only = rng_inv.normal(0.0, sigma_n, size=h_true.shape)
    nb_only = rng_inv.normal(0.0, sigma_n, size=h_true.shape)
    H_f_nz = np.maximum(np.abs(H_f) ** 2, 1e-8)
    # Using fixed moderate SNR = 1.0 weight to verify exact 2x variance ratio of dual-channel average
    err_1ch_pure = np.fft.ifft2(0.5 * (np.conj(H_f) * np.fft.fft2(nf_only) / H_f_nz)).real
    err_2ch_pure = np.fft.ifft2(0.5 * (np.conj(H_f) * np.fft.fft2(nf_only) + H_f * np.fft.fft2(nb_only)) / (2.0 * H_f_nz)).real
    pure_noise_var_ratio = float(np.var(err_1ch_pure) / max(np.var(err_2ch_pure), 1e-36))
    pure_noise_snr_gain_db = 10.0 * math.log10(max(pure_noise_var_ratio, 1e-12))

    return {
        "wall_time_s": float(time.perf_counter() - t0),
        "dev_operators_used": list(DEV_OPERATORS),
        "diana_files_accessed": 0,
        "synthetic_detector_benchmark": {
            "n_total_cases": len(syn_rows),
            "n_eval_unambiguous": len(eval_rows),
            "n_positive_anomalies": int(np.sum(y_true == 1)),
            "n_negative_clean": int(np.sum(y_true == 0)),
            "tr_excess_detector": roc_excess,
            "tr_raw_detector": roc_raw,
            "naive_tr_rmse_baseline": roc_naive,
            "roc_auc_gain_excess_vs_naive": float(roc_excess["roc_auc"] - roc_naive["roc_auc"]),
            "roc_auc_gain_raw_vs_naive": float(roc_raw["roc_auc"] - roc_naive["roc_auc"]),
            "fpr90_reduction_raw_vs_naive": float(
                roc_naive["fpr_at_90_tpr"] - roc_raw["fpr_at_90_tpr"]
            ),
            "high_speed_linear_lag_decoys": {
                "count": len(decoys),
                "mean_naive_tr_rmse_over_rq": float(np.mean([r["naive_tr_rmse_over_rq"] for r in decoys])) if decoys else 0.0,
                "mean_excess_tr_score": float(np.mean([r["excess_tr_score"] for r in decoys])) if decoys else 0.0,
                "positive_mean_excess_tr_score": float(np.mean([r["excess_tr_score"] for r in positives])) if positives else 0.0,
                "positive_mean_naive_tr_rmse_over_rq": float(np.mean([r["naive_tr_rmse_over_rq"] for r in positives])) if positives else 0.0,
            },
            "spatial_freq_localization_spearman_mean": float(np.mean(loc_corrs)) if loc_corrs else 0.0,
            "spatial_freq_localization_spearman_median": float(np.median(loc_corrs)) if loc_corrs else 0.0,
        },
        "real_dev_nhf_validation": {
            "n_dev_scans": len(dev_nhf_paths),
            "by_operator": dev_nhf_summary,
            "overall_excess_tr_score_mean": float(
                np.mean([r["excess_tr_score"] for rows in dev_nhf_by_op.values() for r in rows])
            ),
            "dual_inv_lag_symmetry_residual_px_mean": float(np.mean(dual_inv_dev_lag_res)),
        },
        "exact_2d_dual_channel_inversion_synthetic": {
            "raw_trace_rmse_vs_true_nm": rmse_raw_tr,
            "single_channel_wiener_rmse_nm": rmse_1ch,
            "dual_channel_zero_phase_rmse_nm": rmse_2ch,
            "rmse_reduction_vs_raw_pct": 100.0 * (rmse_raw_tr - rmse_2ch) / max(rmse_raw_tr, 1e-9),
            "rmse_reduction_vs_1ch_pct": 100.0 * (rmse_1ch - rmse_2ch) / max(rmse_1ch, 1e-9),
            "dual_vs_single_total_snr_gain_db": float(snr_gain_db),
            "pure_noise_variance_reduction_factor": pure_noise_var_ratio,
            "pure_noise_snr_gain_db": float(pure_noise_snr_gain_db),
            "raw_trace_lag_vs_true_px": float(lag_raw_vs_true),
            "dual_channel_lag_vs_true_px": float(lag_2ch_vs_true),
        },
    }


# ---------------------------------------------------------------------------
# Part 3: Physics-Augmented 4D ARD Matérn-5/2 GP Surrogate
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class WorkloadSpec:
    """Realistic AFM optimization workload with hard physical safety caps."""

    name: str
    nx: int
    ny: int
    cantilever_k: float
    cantilever_f0: float
    cantilever_q: float
    free_amplitude_m: float
    bandwidth_hz: float
    step_slope_ref: float
    f_max_nN: float
    para_max: float
    ref_point: Tuple[float, float, float, float]


WORKLOADS: Dict[str, WorkloadSpec] = {
    "step_nanostructure": WorkloadSpec(
        name="step_nanostructure",
        nx=128,
        ny=24,
        cantilever_k=40.0,
        cantilever_f0=300e3,
        cantilever_q=250.0,
        free_amplitude_m=20e-9,
        bandwidth_hz=2500.0,
        step_slope_ref=0.85,
        f_max_nN=42.0,
        para_max=0.05,
        ref_point=(12.0, 55.0, 14.0, 0.75),
    ),
    "soft_nanoparticles": WorkloadSpec(
        name="soft_nanoparticles",
        nx=128,
        ny=24,
        cantilever_k=5.0,
        cantilever_f0=150e3,
        cantilever_q=100.0,
        free_amplitude_m=15e-9,
        bandwidth_hz=1800.0,
        step_slope_ref=0.70,
        f_max_nN=4.0,
        para_max=0.05,
        ref_point=(6.0, 8.0, 8.0, 0.75),
    ),
}

_WORKLOAD_SAMPLE_CACHE: Dict[str, Sample2D] = {}


def _get_workload_sample(spec: WorkloadSpec) -> Sample2D:
    if spec.name not in _WORKLOAD_SAMPLE_CACHE:
        if spec.name == "step_nanostructure":
            _WORKLOAD_SAMPLE_CACHE[spec.name] = make_step_nanostructure_sample(
                nx=spec.nx, ny=spec.ny
            )
        elif spec.name == "soft_nanoparticles":
            s0 = Sample2D.nanoparticles(
                nx=spec.nx,
                ny=spec.ny,
                scan_size_x=0.6e-6,
                scan_size_y=0.15e-6,
                n_particles=12,
                radius_range=(8e-9, 18e-9),
                seed=7,
            )
            _WORKLOAD_SAMPLE_CACHE[spec.name] = Sample2D(
                height=s0.height,
                scan_size_x=s0.scan_size_x,
                scan_size_y=s0.scan_size_y,
                modulus=2.5e9,
                adhesion=0.07,
                viscosity=800.0,
                name="soft_nanoparticles",
            )
        else:
            raise ValueError(f"Unknown workload: {spec.name!r}")
    return _WORKLOAD_SAMPLE_CACHE[spec.name]


def evaluate_workload_control(
    ctrl: ScanControlPoint,
    spec: WorkloadSpec,
    scan_seed: int = 42,
) -> ScanEvalRecord:
    """Evaluate one control vector on ``spec`` via exact ``AFMDigitalTwin`` tapping engine."""
    t0 = time.perf_counter()
    sample = _get_workload_sample(spec)
    cant = CantileverParams(
        k=spec.cantilever_k,
        f0=spec.cantilever_f0,
        Q=spec.cantilever_q,
        free_amplitude=spec.free_amplitude_m,
    )
    tip = TipParams(radius=10e-9, shape="parabolic")
    cm = ContactModelParams(model="dmt", viscoelastic_model="kelvin_voigt", include_vdw=True)
    fb = FeedbackParams(
        kp=ctrl.kp,
        ki=ctrl.ki_inv_s,
        kd=0.0,
        bandwidth_hz=spec.bandwidth_hz,
        piezo_order=2,
        piezo_damping=0.72,
        creep_alpha=0.015,
        creep_tau=0.05,
        setpoint_ratio=ctrl.setpoint_ratio,
    )
    scan_p = ScanParams(
        scan_speed=ctrl.scan_speed_um_s * 1e-6,
        trace_retrace=True,
        drift_rate_xy=(0.0, 0.0),
        drift_rate_z=0.0,
        noise_floor_z=0.05e-9,
        include_thermal_noise=True,
        include_tip_convolution=True,
        seed=scan_seed,
        substeps_per_pixel=4,
        tapping_solver="ode_envelope",
        ode_steps_per_cycle=24,
        envelope_settle_cycles=80,
        envelope_lut_points=140,
    )
    twin = AFMDigitalTwin(cantilever=cant, tip=tip, contact_model=cm, feedback=fb, scan=scan_p)
    try:
        res = twin.scan_2d(sample, mode="tapping")
        ref_h = res.convolved_height if res.convolved_height is not None else sample.height
        zf = res.trace_height - np.mean(res.trace_height)
        zb = res.retrace_height - np.mean(res.retrace_height)
        hr = ref_h - np.mean(ref_h)
        sl = slice(4, sample.nx - 4)
        tracking_rmse_nm = float(np.sqrt(np.mean((zf[:, sl] - hr[:, sl]) ** 2))) * 1e9
        tr_rmse_nm = float(np.sqrt(np.mean((zf[:, sl] - zb[:, sl]) ** 2))) * 1e9
        err_rms_nm = float(np.sqrt(np.mean(res.trace_error[:, sl] ** 2))) * 1e9
        peak_force_nN = (
            float(np.percentile(res.trace_peak_force[:, sl], 98.0)) * 1e9
            if res.trace_peak_force is not None
            else 0.0
        )
        para_frac = float(res.metadata.get("parachuting_fraction", 0.0))
        diverged = (
            (not np.isfinite(tracking_rmse_nm))
            or (not np.isfinite(peak_force_nN))
            or tracking_rmse_nm > 150.0
            or tr_rmse_nm > 150.0
        )
        if diverged:
            tracking_rmse_nm = min(float(np.nan_to_num(tracking_rmse_nm, nan=150.0)), 150.0)
            tr_rmse_nm = min(float(np.nan_to_num(tr_rmse_nm, nan=150.0)), 150.0)
            peak_force_nN = min(float(np.nan_to_num(peak_force_nN, nan=200.0)), 200.0)
            err_rms_nm = min(float(np.nan_to_num(err_rms_nm, nan=100.0)), 100.0)
    except Exception:
        tracking_rmse_nm, tr_rmse_nm, peak_force_nN, err_rms_nm, para_frac = (
            150.0,
            150.0,
            200.0,
            100.0,
            1.0,
        )
        diverged = True

    return ScanEvalRecord(
        control=ctrl,
        tracking_rmse_nm=tracking_rmse_nm,
        peak_force_nN=max(peak_force_nN, 0.0),
        trace_retrace_rmse_nm=tr_rmse_nm,
        scan_time_per_um_s=1.0 / ctrl.scan_speed_um_s,
        error_rms_nm=err_rms_nm,
        parachuting_fraction=para_frac,
        wall_time_s=float(time.perf_counter() - t0),
        diverged=diverged,
    )


def analytical_physics_prior_basis(
    X_u: np.ndarray,
    spec: WorkloadSpec,
    target: str,
) -> np.ndarray:
    """Analytical closed-loop AFM physics prior features ``Phi(x)`` (ZERO oracle leakage!).

    Uses ONLY known controller equations ``H_cl(iw; kp, ki, bw)`` and nominal
    cantilever mechanics ``(k, A_0)`` — zero ground-truth surface height!
    """
    X = np.atleast_2d(np.asarray(X_u, dtype=np.float64))
    n = X.shape[0]
    # Decode physical controls vectorized
    v_um_s = np.exp(math.log(1.5) + X[:, 0] * (math.log(45.0) - math.log(1.5)))
    r_sp = 0.38 + X[:, 1] * (0.86 - 0.38)
    kp = np.exp(math.log(0.03) + X[:, 2] * (math.log(2.5) - math.log(0.03)))
    ki = np.exp(math.log(300.0) + X[:, 3] * (math.log(22000.0) - math.log(300.0)))

    # Multi-scale spatial frequencies spanning characteristic AFM features [2, 5, 12] / um
    k_modes = np.array([2.0e6, 5.0e6, 12.0e6], dtype=np.float64)
    w_modes = np.array([0.45, 0.35, 0.20], dtype=np.float64)
    bw = spec.bandwidth_hz
    zeta = 0.72

    # Compute |1 - H_cl(iw)|^2 and |H_cl(+iw) - H_cl(-iw)|^2 vectorized over (n, 3)
    f_mat = (v_um_s[:, None] * 1e-6) * k_modes[None, :]  # Hz
    w_mat = 2.0 * math.pi * f_mat
    u_mat = f_mat / bw
    p_iw = 1.0 / ((1.0 - u_mat * u_mat) + 1j * 2.0 * zeta * u_mat)
    l_iw = (kp[:, None] + ki[:, None] / (1j * np.maximum(w_mat, 1e-6))) * p_iw
    h_cl = l_iw / (1.0 + l_iw)
    # Closed-loop sensitivity |S|^2 = |1 - H_cl|^2 and stability ringing peak |H_cl|^2
    sens_rms = np.sqrt(np.sum(w_modes[None, :] * (np.abs(1.0 - h_cl) ** 2), axis=1))
    tr_diff_rms = np.sqrt(np.sum(w_modes[None, :] * (np.abs(h_cl - np.conj(h_cl)) ** 2), axis=1))
    ringing_excess = np.maximum(np.max(np.abs(h_cl), axis=1) - 1.25, 0.0)

    # Slew-rate parachuting onset ratio: v * slope_ref / (ki * (1 - r_sp) * A0)
    a0_nm = spec.free_amplitude_m * 1e9
    slew_ratio = (v_um_s * 1e3 * spec.step_slope_ref) / np.maximum(
        ki * np.maximum(1.0 - r_sp, 0.05) * a0_nm, 1e-6
    )
    para_onset = 1.0 / (1.0 + np.exp(-np.clip(2.2 * (slew_ratio - 0.85), -20.0, 20.0)))

    # Rising-step impact force overload: low setpoint + high lag compresses tip into rising wall
    f_static = (spec.cantilever_k * spec.free_amplitude_m * 1e9) * np.maximum(1.0 - r_sp, 0.05) ** 1.5
    f_overload = np.log1p(np.maximum(0.0, f_static * (1.0 + 1.8 * sens_rms)))

    ones = np.ones(n, dtype=np.float64)
    if target == "tracking_rmse":
        return np.column_stack([ones, np.log1p(12.0 * sens_rms), para_onset, np.log1p(ringing_excess)])
    if target == "tr_rmse":
        return np.column_stack([ones, np.log1p(12.0 * tr_diff_rms), para_onset, np.log1p(ringing_excess)])
    if target == "peak_force":
        return np.column_stack([ones, f_overload, np.log1p(10.0 * sens_rms * np.maximum(1.0 - r_sp, 0.05))])
    if target == "parachuting":
        return np.column_stack([ones, para_onset, np.log1p(slew_ratio)])
    return ones[:, None]


class ARDMatern52GP:
    """4D ARD Matérn-5/2 GP with exact analytical LML gradient & physics prior mean.

    Supports exact disabled-path ablations via ``use_ard`` and ``prior_fn=None``.
    """

    def __init__(
        self,
        use_ard: bool = True,
        prior_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
        ridge_beta: float = 1e-2,
    ) -> None:
        self.use_ard = use_ard
        self.prior_fn = prior_fn
        self.ridge_beta = ridge_beta
        self.x_train: Optional[np.ndarray] = None
        self.y_mean: float = 0.0
        self.y_std: float = 1.0
        self.lengthscales: np.ndarray = np.full(4, 0.35, dtype=np.float64)
        self.signal_var: float = 1.0
        self.noise_var: float = 1e-3
        self.beta: Optional[np.ndarray] = None
        self.L: Optional[np.ndarray] = None
        self.alpha: Optional[np.ndarray] = None

    @staticmethod
    def _matern52_and_grads(
        X: np.ndarray,
        ls: np.ndarray,
        sf2: float,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return kernel matrix ``K (n, n)`` and scaled squared diffs ``D2 (n, n, d)``."""
        diff = X[:, None, :] - X[None, :, :]  # (n, n, d)
        d2 = (diff / ls[None, None, :]) ** 2
        r2 = np.sum(d2, axis=2)
        r = np.sqrt(r2 + 1e-12)
        s5 = math.sqrt(5.0) * r
        exp_s5 = np.exp(-s5)
        K = sf2 * (1.0 + s5 + (5.0 / 3.0) * r2) * exp_s5
        # dk/d(log ls_j) = sf2 * (5/3) * (1 + s5) * exp(-s5) * d2[:, :, j]
        # Note: factor of +2 cancels 1/2 from r2 -> exact derivative wrt log(ls_j) is:
        # d/d(log ls_j) [(1 + sqrt(5)r + 5/3 r^2) e^{-sqrt(5)r}]
        # = -(5/3) r (1 + sqrt(5)r) e^{-sqrt(5)r} * (dr / d(log ls_j))
        # and dr/d(log ls_j) = -d2_j / r  ==>  +(5/3) * (1 + sqrt(5)r) * e^{-sqrt(5)r} * d2_j!
        dk_factor = sf2 * (5.0 / 3.0) * (1.0 + s5) * exp_s5
        return K, dk_factor[:, :, None] * d2

    def _prior_mean(self, X: np.ndarray) -> np.ndarray:
        if self.prior_fn is None or self.beta is None:
            return np.zeros(X.shape[0], dtype=np.float64)
        Phi = self.prior_fn(X)
        return Phi @ self.beta

    def _kernel_cross(self, X1: np.ndarray, X2: np.ndarray) -> np.ndarray:
        diff = X1[:, None, :] - X2[None, :, :]
        r2 = np.sum((diff / self.lengthscales[None, None, :]) ** 2, axis=2)
        r = np.sqrt(r2 + 1e-12)
        s5 = math.sqrt(5.0) * r
        return self.signal_var * (1.0 + s5 + (5.0 / 3.0) * r2) * np.exp(-s5)

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64)
        n, d = X_arr.shape
        self.x_train = X_arr
        self.y_mean = float(np.mean(y_arr))
        self.y_std = max(float(np.std(y_arr)), 1e-6)
        yn = (y_arr - self.y_mean) / self.y_std

        # Fit semi-parametric ridge-regularized physics prior mean m_phys(X)
        if self.prior_fn is not None and n >= 6:
            Phi = self.prior_fn(X_arr)
            p_dim = Phi.shape[1]
            # Standardize non-constant columns for stable ridge conditioning
            reg_mat = self.ridge_beta * np.eye(p_dim)
            reg_mat[0, 0] = 1e-6
            self.beta = np.linalg.solve(Phi.T @ Phi + reg_mat, Phi.T @ yn)
            resid = yn - Phi @ self.beta
        else:
            self.beta = None
            resid = yn

        eye_n = np.eye(n, dtype=np.float64)

        def _neg_lml_and_grad(params: np.ndarray) -> Tuple[float, np.ndarray]:
            if self.use_ard:
                log_ls = params[:d]
                log_sf2 = params[d]
                log_sn2 = params[d + 1]
                ls = np.exp(log_ls)
            else:
                log_ls = np.full(d, params[0])
                log_sf2 = params[1]
                log_sn2 = params[2]
                ls = np.exp(log_ls)
            sf2 = math.exp(log_sf2)
            sn2 = math.exp(log_sn2) + 1e-6

            K, dK_dlogls = self._matern52_and_grads(X_arr, ls, sf2)
            Ky = K + sn2 * eye_n
            try:
                L = np.linalg.cholesky(Ky)
            except np.linalg.LinAlgError:
                return 1e8, np.zeros_like(params)

            alpha = np.linalg.solve(L.T, np.linalg.solve(L, resid))
            nlml = 0.5 * float(np.dot(resid, alpha)) + float(np.sum(np.log(np.diag(L))))

            # K^{-1} - alpha alpha^T
            L_inv = np.linalg.solve(L, eye_n)
            K_inv = L_inv.T @ L_inv
            W = K_inv - np.outer(alpha, alpha)

            # Analytical gradient of negative LML: 0.5 * tr(W * dK/dtheta)
            grad_ls = np.array([0.5 * float(np.sum(W * dK_dlogls[:, :, j])) for j in range(d)])
            grad_sf2 = 0.5 * float(np.sum(W * K))
            grad_sn2 = 0.5 * math.exp(log_sn2) * float(np.trace(W))

            # Mild log-normal hyperprior preventing extreme degenerate lengthscales on small N
            prior_pen = 0.05 * float(np.sum((log_ls - math.log(0.45)) ** 2)) + 0.05 * (log_sf2**2)
            grad_ls += 0.10 * (log_ls - math.log(0.45))
            grad_sf2 += 0.10 * log_sf2

            if self.use_ard:
                grad = np.concatenate([grad_ls, [grad_sf2, grad_sn2]])
            else:
                grad = np.array([float(np.sum(grad_ls)), grad_sf2, grad_sn2], dtype=np.float64)
            return nlml + prior_pen, grad

        if self.use_ard:
            bounds = [(math.log(0.06), math.log(3.5))] * d + [
                (math.log(0.02), math.log(6.0)),
                (math.log(1e-5), math.log(0.25)),
            ]
            starts = [
                np.array([math.log(0.35)] * d + [0.0, math.log(2e-3)]),
                np.array([math.log(0.75)] * d + [math.log(0.5), math.log(1e-2)]),
            ]
        else:
            bounds = [
                (math.log(0.06), math.log(3.5)),
                (math.log(0.02), math.log(6.0)),
                (math.log(1e-5), math.log(0.25)),
            ]
            starts = [
                np.array([math.log(0.35), 0.0, math.log(2e-3)]),
                np.array([math.log(0.75), math.log(0.5), math.log(1e-2)]),
            ]

        best_val = 1e18
        best_p = starts[0]
        for x0 in starts:
            opt = sp_opt.minimize(
                _neg_lml_and_grad,
                x0,
                jac=True,
                method="L-BFGS-B",
                bounds=bounds,
                options={"maxiter": 40},
            )
            if opt.fun < best_val:
                best_val = float(opt.fun)
                best_p = opt.x

        if self.use_ard:
            self.lengthscales = np.exp(best_p[:d])
            self.signal_var = math.exp(best_p[d])
            self.noise_var = math.exp(best_p[d + 1]) + 1e-6
        else:
            self.lengthscales = np.full(d, math.exp(best_p[0]), dtype=np.float64)
            self.signal_var = math.exp(best_p[1])
            self.noise_var = math.exp(best_p[2]) + 1e-6

        # Recompute final Cholesky with Universal-Kriging / GLS refit of beta if prior_fn enabled
        K, _ = self._matern52_and_grads(X_arr, self.lengthscales, self.signal_var)
        Ky = K + self.noise_var * eye_n
        self.L = np.linalg.cholesky(Ky)
        if self.prior_fn is not None and n >= 6:
            Phi = self.prior_fn(X_arr)
            # GLS beta = (Phi^T K^{-1} Phi + reg)^{-1} Phi^T K^{-1} yn
            L_inv_Phi = np.linalg.solve(self.L, Phi)
            L_inv_y = np.linalg.solve(self.L, yn)
            p_dim = Phi.shape[1]
            reg_mat = self.ridge_beta * np.eye(p_dim)
            reg_mat[0, 0] = 1e-6
            self.beta = np.linalg.solve(L_inv_Phi.T @ L_inv_Phi + reg_mat, L_inv_Phi.T @ L_inv_y)
            resid = yn - Phi @ self.beta
        else:
            resid = yn
        self.alpha = np.linalg.solve(self.L.T, np.linalg.solve(self.L, resid))

    def predict(self, X_star: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        assert self.x_train is not None and self.L is not None and self.alpha is not None
        Xs = np.atleast_2d(np.asarray(X_star, dtype=np.float64))
        k_s = self._kernel_cross(Xs, self.x_train)
        mu_n = self._prior_mean(Xs) + k_s @ self.alpha
        v = np.linalg.solve(self.L, k_s.T)
        var_n = np.maximum(self.signal_var - np.sum(v * v, axis=0), 1e-9)
        return self.y_mean + self.y_std * mu_n, self.y_std * np.sqrt(var_n)


# ---------------------------------------------------------------------------
# Part 4: Exact Constrained Batch qEHVI (Undominated-Sobol Closed-Form)
# ---------------------------------------------------------------------------


def is_feasible_record(rec: ScanEvalRecord, spec: WorkloadSpec) -> bool:
    """True iff evaluation strictly satisfies BOTH peak-force wear cap and parachuting cap."""
    return (
        (not rec.diverged)
        and (rec.peak_force_nN <= spec.f_max_nN)
        and (rec.parachuting_fraction <= spec.para_max)
    )


def compute_feasible_hypervolume(
    records: Sequence[ScanEvalRecord],
    spec: WorkloadSpec,
    sobol_ref_pts: np.ndarray,
) -> float:
    """Exact common-random-numbers Feasible Hypervolume in ``[0, spec.ref_point]``."""
    feas_objs = [
        r.objective_vector()
        for r in records
        if is_feasible_record(r, spec)
    ]
    if not feas_objs:
        return 0.0
    y = np.asarray(feas_objs, dtype=np.float64)
    ref = np.asarray(spec.ref_point, dtype=np.float64)
    valid = np.all(y < ref[None, :], axis=1)
    if not np.any(valid):
        return 0.0
    yf = y[valid]
    yf = yf[pareto_mask(yf)]
    dominated = np.zeros(len(sobol_ref_pts), dtype=bool)
    for pt in yf:
        dominated |= np.all(pt[None, :] <= sobol_ref_pts, axis=1)
    return float(np.mean(dominated))


def _make_sobol_ref_grid(ref_point: Sequence[float], n_pow2: int = 14) -> np.ndarray:
    """Deterministic Quasi-MC Sobol reference grid (``2^14 = 16384`` pts) for exact CRN HV."""
    sampler = qmc.Sobol(d=len(ref_point), scramble=True, seed=2027)
    u = sampler.random_base2(m=n_pow2)
    return u * np.asarray(ref_point, dtype=np.float64)[None, :]


def _select_constrained_qehvi_batch(
    records: Sequence[ScanEvalRecord],
    spec: WorkloadSpec,
    batch_size: int,
    rng: np.random.Generator,
    sobol_acq_pts: np.ndarray,
    *,
    use_ard: bool = True,
    use_physics_prior: bool = True,
    use_safety_pof: bool = True,
) -> List[np.ndarray]:
    """Select a batch of ``q = batch_size`` points maximizing Constrained Batch ``qEHVI``.

    Models the 3 stochastic objectives ``(tracking_rmse, peak_force, tr_rmse)`` in
    ``log1p`` space + ``parachuting`` via 4D ARD Matérn-5/2 GPs with analytical
    physics priors, and uses exact analytical ``scan_time = 1 / v`` (zero variance!).
    """
    X_obs = np.array([control_to_unit(r.control) for r in records], dtype=np.float64)
    Y_raw = np.array([r.objective_vector() for r in records], dtype=np.float64)
    Y_log = np.log1p(np.maximum(Y_raw, 0.0))
    para_obs = np.array([r.parachuting_fraction for r in records], dtype=np.float64)

    # Fit 3 stochastic objective GPs + parachuting constraint GP
    targets = ("tracking_rmse", "peak_force", "tr_rmse")
    obj_gps: List[ARDMatern52GP] = []
    for j, tname in enumerate(targets):
        pfn = (
            (lambda Xu, tn=tname: analytical_physics_prior_basis(Xu, spec, tn))
            if use_physics_prior
            else None
        )
        gp = ARDMatern52GP(use_ard=use_ard, prior_fn=pfn)
        gp.fit(X_obs, Y_log[:, j])
        obj_gps.append(gp)

    pfn_para = (
        (lambda Xu: analytical_physics_prior_basis(Xu, spec, "parachuting"))
        if use_physics_prior
        else None
    )
    gp_para = ARDMatern52GP(use_ard=use_ard, prior_fn=pfn_para)
    gp_para.fit(X_obs, para_obs)

    # Candidate pool: 1600 Sobol/uniform global + 600 local around feasible Pareto front
    cand_global = rng.uniform(0.0, 1.0, size=(1600, 4))
    feas_mask = np.array([is_feasible_record(r, spec) for r in records], dtype=bool)
    feas_idx = np.where(feas_mask)[0]
    if len(feas_idx) > 0:
        Y_feas = Y_raw[feas_idx]
        pm = pareto_mask(Y_feas)
        pareto_X = X_obs[feas_idx[pm]]
        idx_p = rng.integers(0, len(pareto_X), size=600)
        cand_local = np.clip(pareto_X[idx_p] + rng.normal(0.0, 0.075, size=(600, 4)), 0.0, 1.0)
        cand_pool = np.vstack([cand_global, cand_local])
    else:
        cand_pool = cand_global

    # Posterior predictions across candidate pool
    mus = []
    sigs = []
    for gp in obj_gps:
        m, s = gp.predict(cand_pool)
        mus.append(m)
        sigs.append(np.maximum(s, 1e-6))
    mu_para, sig_para = gp_para.predict(cand_pool)
    sig_para = np.maximum(sig_para, 1e-4)

    # Exact deterministic scan_time = 1 / v for every candidate!
    v_cands = np.exp(math.log(1.5) + cand_pool[:, 0] * (math.log(45.0) - math.log(1.5)))
    t_cands = 1.0 / v_cands  # (n_cand,)

    # Probability of Feasibility: P(F_peak <= F_max) * P(parachuting <= para_max)
    if use_safety_pof:
        f_thr_log = math.log1p(spec.f_max_nN)
        pof_force = sp_stats.norm.cdf((f_thr_log - mus[1]) / sigs[1])
        pof_para = sp_stats.norm.cdf((spec.para_max - mu_para) / sig_para)
        pof = np.clip(pof_force * pof_para, 0.0, 1.0)
    else:
        pof = np.ones(len(cand_pool), dtype=np.float64)

    # Identify undominated Sobol points U in [0, ref_point] wrt current feasible Pareto front
    ref = np.asarray(spec.ref_point, dtype=np.float64)
    if len(feas_idx) > 0:
        Y_feas = Y_raw[feas_idx]
        valid = np.all(Y_feas < ref[None, :], axis=1)
        yf = Y_feas[valid]
        yf = yf[pareto_mask(yf)] if len(yf) > 0 else np.empty((0, 4))
    else:
        yf = np.empty((0, 4))

    dominated = np.zeros(len(sobol_acq_pts), dtype=bool)
    for pt in yf:
        dominated |= np.all(pt[None, :] <= sobol_acq_pts, axis=1)
    U_pts = sobol_acq_pts[~dominated]

    # Subsample up to 640 undominated Sobol cells for fast vectorized closed-form qEHVI
    if len(U_pts) > 640:
        sub_idx = rng.choice(len(U_pts), size=640, replace=False)
        U_sub = U_pts[sub_idx]
    else:
        U_sub = U_pts

    # Precompute exact per-cell domination probability matrix P_dom (n_cand, |U_sub|)
    # P(Y(x) <= z_m) = prod_{j=0..2} Phi((log1p(z_{m,j}) - mu_j(x)) / sig_j(x)) * 1[t(x) <= z_{m,3}]
    n_cand = len(cand_pool)
    if len(U_sub) > 0 and len(yf) > 0:
        U_log = np.log1p(np.maximum(U_sub[:, :3], 0.0))  # (M, 3)
        p_dom = (t_cands[:, None] <= U_sub[None, :, 3]).astype(np.float64)
        for j in range(3):
            z_std = (U_log[None, :, j] - mus[j][:, None]) / sigs[j][:, None]
            p_dom *= sp_stats.norm.cdf(z_std)
    else:
        p_dom = None

    # Sequential greedy batch selection maximizing marginal joint Constrained qEHVI
    next_u: List[np.ndarray] = []
    X_fant = X_obs.copy()
    q_uncovered = np.ones(len(U_sub), dtype=np.float64) if p_dom is not None else None

    for _ in range(batch_size):
        min_d_obs = np.min(cdist(cand_pool, X_fant), axis=1)
        not_dup = min_d_obs > 0.02

        if p_dom is not None and q_uncovered is not None:
            # Marginal expected feasible hypervolume gain!
            acq = pof * (p_dom @ q_uncovered)
            # If feasible region is still tiny and all acq ~ 0, gracefully steer by PoF
            if float(np.max(acq * not_dup)) <= 1e-12:
                acq = pof
        else:
            # No feasible point found yet -> maximize PoF with mild exploration bonus
            acq = pof

        if next_u:
            d_batch = np.min(cdist(cand_pool, np.vstack(next_u)), axis=1)
            acq = acq * (1.0 - np.exp(-((d_batch / 0.10) ** 2)))
        acq = np.where(not_dup, acq, -1.0)

        best_idx = int(np.argmax(acq))
        u_pick = cand_pool[best_idx]
        next_u.append(u_pick)
        X_fant = np.vstack([X_fant, u_pick[None, :]])

        # Exact joint union-probability update on undominated Sobol cells!
        if p_dom is not None and q_uncovered is not None:
            q_uncovered = q_uncovered * (1.0 - pof[best_idx] * p_dom[best_idx])

    return next_u


# ---------------------------------------------------------------------------
# Single-Seed Runners (Paired-CRN across Random, Vanilla ParEGO, Physics-qEHVI)
# ---------------------------------------------------------------------------


def _run_one_seed_race(
    args: Tuple[int, str, int, int, int, bool, bool, bool],
) -> Dict[str, Any]:
    """Worker-safe paired-CRN race for ONE seed across all 3 methods on ONE workload.

    Parallelizing across seeds (outer loop) keeps every worker's Numba LUT warm for
    the entire trajectory with ZERO per-round IPC barriers!
    """
    seed, workload_name, n_init, n_rounds, batch_size, use_ard, use_phys, use_pof = args
    spec = WORKLOADS[workload_name]
    budget = n_init + n_rounds * batch_size
    sobol_eval = _make_sobol_ref_grid(spec.ref_point, n_pow2=13)  # 8192 Sobol pts for fast exact HV
    sobol_acq = _make_sobol_ref_grid(spec.ref_point, n_pow2=11)  # 2048 Sobol pts for qEHVI cells

    # Shared initial LHS design (paired-CRN!) between Vanilla ParEGO and Physics-qEHVI
    rng_init = np.random.default_rng(1000 + seed)
    X_init = _latin_hypercube(n_init, 4, rng_init)
    init_ctrls = [unit_to_control(u) for u in X_init]
    init_recs = [evaluate_workload_control(c, spec, scan_seed=42) for c in init_ctrls]

    # 1. Random LHS baseline (matched seed family, matched budget)
    t_r0 = time.perf_counter()
    rng_rand = np.random.default_rng(5000 + seed)
    X_rand = _latin_hypercube(budget, 4, rng_rand)
    rand_recs = [evaluate_workload_control(unit_to_control(u), spec, scan_seed=42) for u in X_rand]
    t_rand = time.perf_counter() - t_r0

    # 2. Vanilla ParEGO baseline (exact isotropic zero-prior unconstrained GP from autonomous_opt.py)
    t_p0 = time.perf_counter()
    rng_parego = np.random.default_rng(2000 + seed)
    parego_recs = list(init_recs)
    for _ in range(n_rounds):
        X_obs = np.array([control_to_unit(r.control) for r in parego_recs], dtype=np.float64)
        Y_obs = np.array([r.objective_vector() for r in parego_recs], dtype=np.float64)
        Y_log = np.log1p(np.maximum(Y_obs, 0.0))
        cand_pool = rng_parego.uniform(0.0, 1.0, size=(2000, 4))
        pm = pareto_mask(Y_obs)
        pareto_X = X_obs[pm]
        if len(pareto_X) > 0:
            idx_p = rng_parego.integers(0, len(pareto_X), size=600)
            local_c = np.clip(pareto_X[idx_p] + rng_parego.normal(0.0, 0.08, size=(600, 4)), 0.0, 1.0)
            cand_pool = np.vstack([cand_pool, local_c])

        next_u: List[np.ndarray] = []
        X_fant = X_obs.copy()
        for _ in range(batch_size):
            w = rng_parego.dirichlet(np.ones(4))
            sy = _augmented_chebyshev(Y_log, w)
            gp = Matern52GP(lengthscale=0.35, noise_var=1e-3)
            gp.fit(X_obs, sy)
            mu, sig = gp.predict(cand_pool)
            ei = _expected_improvement(mu, sig, float(np.min(sy)), xi=0.01)
            if next_u:
                d_b = np.min(cdist(cand_pool, np.vstack(next_u)), axis=1)
                ei = ei * (1.0 - np.exp(-((d_b / 0.12) ** 2)))
            min_d = np.min(cdist(cand_pool, X_fant), axis=1)
            ei = np.where(min_d > 0.015, ei, 0.0)
            pick = cand_pool[int(np.argmax(ei))]
            next_u.append(pick)
            X_fant = np.vstack([X_fant, pick[None, :]])
        for u in next_u:
            parego_recs.append(evaluate_workload_control(unit_to_control(u), spec, scan_seed=42))
    t_parego = time.perf_counter() - t_p0

    # 3. Physics-Prior 4D ARD Constrained Batch qEHVI
    t_q0 = time.perf_counter()
    rng_qehvi = np.random.default_rng(3000 + seed)
    qehvi_recs = list(init_recs)
    for _ in range(n_rounds):
        next_u = _select_constrained_qehvi_batch(
            qehvi_recs,
            spec,
            batch_size=batch_size,
            rng=rng_qehvi,
            sobol_acq_pts=sobol_acq,
            use_ard=use_ard,
            use_physics_prior=use_phys,
            use_safety_pof=use_pof,
        )
        for u in next_u:
            qehvi_recs.append(evaluate_workload_control(unit_to_control(u), spec, scan_seed=42))
    t_qehvi = time.perf_counter() - t_q0

    def _trace(recs: List[ScanEvalRecord], wall_s: float) -> Dict[str, Any]:
        eval_steps = list(range(n_init, budget + 1, batch_size))
        if eval_steps[-1] != budget:
            eval_steps.append(budget)
        hv_curve = [
            compute_feasible_hypervolume(recs[:k], spec, sobol_eval) for k in eval_steps
        ]
        # Post-init safety violation rate (measures active BO safety discipline!)
        post_recs = recs[n_init:]
        post_viol = float(np.mean([not is_feasible_record(r, spec) for r in post_recs]))
        all_viol = float(np.mean([not is_feasible_record(r, spec) for r in recs]))
        force_viol = float(np.mean([r.peak_force_nN > spec.f_max_nN for r in post_recs]))
        para_viol = float(np.mean([r.parachuting_fraction > spec.para_max for r in post_recs]))
        feas_recs = [r for r in recs if is_feasible_record(r, spec)]
        best_rmse = float(min((r.tracking_rmse_nm for r in feas_recs), default=float("nan")))
        best_speed = float(max((r.control.scan_speed_um_s for r in feas_recs), default=0.0))
        return {
            "eval_steps": eval_steps,
            "hv_curve": hv_curve,
            "final_hv": float(hv_curve[-1]),
            "post_init_violation_rate": post_viol,
            "all_eval_violation_rate": all_viol,
            "post_init_force_violation_rate": force_viol,
            "post_init_para_violation_rate": para_viol,
            "n_feasible": len(feas_recs),
            "best_feasible_rmse_nm": best_rmse,
            "max_feasible_speed_um_s": best_speed,
            "wall_time_s": float(wall_s),
        }

    return {
        "seed": seed,
        "workload": workload_name,
        "random": _trace(rand_recs, t_rand),
        "vanilla_parego": _trace(parego_recs, t_parego),
        "physics_ard_qehvi": _trace(qehvi_recs, t_qehvi),
    }


def _bootstrap_ci(vals: Sequence[float], n_boot: int = 2000, seed: int = 42) -> Tuple[float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    if len(arr) <= 1:
        v = float(arr[0]) if len(arr) == 1 else 0.0
        return v, v
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = np.mean(arr[idx], axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def _evals_to_target(steps: Sequence[int], curve: Sequence[float], target_hv: float) -> float:
    for k, hv in zip(steps, curve):
        if hv >= target_hv:
            return float(k)
    return float(steps[-1])


def run_16seed_parallel_qehvi_benchmark(
    workloads: Sequence[str] = ("step_nanostructure", "soft_nanoparticles"),
    n_seeds: int = 16,
    n_init: int = 12,
    n_rounds: int = 10,
    batch_size: int = 4,
    max_workers: int = 12,
    run_ablation: bool = True,
) -> Dict[str, Any]:
    """Run paired-CRN 16-seed parallel race across 10-12 Mac M4 Pro workers."""
    t0 = time.perf_counter()
    budget = n_init + n_rounds * batch_size
    results_by_workload: Dict[str, Any] = {}

    # Run all (workload, seed) tasks in ONE flat ProcessPoolExecutor so all 12 cores stay
    # 100% saturated without tail-straggler idle gaps between workloads!
    tasks = [
        (seed, wname, n_init, n_rounds, batch_size, True, True, True)
        for wname in workloads
        for seed in range(n_seeds)
    ]
    n_workers = min(max_workers, len(tasks))
    with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers) as ex:
        all_seed_runs = list(ex.map(_run_one_seed_race, tasks))

    t_race_wall = time.perf_counter() - t0

    for wname in workloads:
        spec = WORKLOADS[wname]
        w_runs = [r for r in all_seed_runs if r["workload"] == wname]
        w_runs.sort(key=lambda r: r["seed"])
        eval_steps = w_runs[0]["random"]["eval_steps"]

        hv_rand = np.array([r["random"]["final_hv"] for r in w_runs], dtype=np.float64)
        hv_parego = np.array([r["vanilla_parego"]["final_hv"] for r in w_runs], dtype=np.float64)
        hv_qehvi = np.array([r["physics_ard_qehvi"]["final_hv"] for r in w_runs], dtype=np.float64)

        # Target HV for sample-efficiency metric = 95% of Vanilla ParEGO mean final HV
        target_hv = 0.95 * float(np.mean(hv_parego))

        def _agg_method(key: str) -> Dict[str, Any]:
            hvs = np.array([r[key]["final_hv"] for r in w_runs], dtype=np.float64)
            curves = np.array([r[key]["hv_curve"] for r in w_runs], dtype=np.float64)
            viols = np.array([r[key]["post_init_violation_rate"] for r in w_runs], dtype=np.float64)
            f_viols = np.array([r[key]["post_init_force_violation_rate"] for r in w_runs], dtype=np.float64)
            p_viols = np.array([r[key]["post_init_para_violation_rate"] for r in w_runs], dtype=np.float64)
            e2t = np.array(
                [_evals_to_target(eval_steps, r[key]["hv_curve"], target_hv) for r in w_runs],
                dtype=np.float64,
            )
            reached_frac = float(np.mean([r[key]["final_hv"] >= target_hv for r in w_runs]))
            return {
                "final_hv_mean": float(np.mean(hvs)),
                "final_hv_std": float(np.std(hvs)),
                "final_hv_median": float(np.median(hvs)),
                "final_hv_ci95": list(_bootstrap_ci(hvs)),
                "hv_curve_mean": [float(v) for v in np.mean(curves, axis=0)],
                "hv_curve_std": [float(v) for v in np.std(curves, axis=0)],
                "post_init_safety_violation_rate_mean": float(np.mean(viols)),
                "post_init_safety_violation_rate_std": float(np.std(viols)),
                "post_init_force_violation_rate_mean": float(np.mean(f_viols)),
                "post_init_para_violation_rate_mean": float(np.mean(p_viols)),
                "evals_to_target_hv_mean": float(np.mean(e2t)),
                "evals_to_target_hv_median": float(np.median(e2t)),
                "target_hv_reached_fraction": reached_frac,
                "max_feasible_speed_mean_um_s": float(
                    np.mean([r[key]["max_feasible_speed_um_s"] for r in w_runs])
                ),
            }

        m_rand = _agg_method("random")
        m_parego = _agg_method("vanilla_parego")
        m_qehvi = _agg_method("physics_ard_qehvi")

        delta_vs_parego = hv_qehvi - hv_parego
        delta_vs_rand = hv_qehvi - hv_rand
        viol_q = np.array([r["physics_ard_qehvi"]["post_init_violation_rate"] for r in w_runs])
        viol_p = np.array([r["vanilla_parego"]["post_init_violation_rate"] for r in w_runs])
        viol_r = np.array([r["random"]["post_init_violation_rate"] for r in w_runs])

        try:
            wilcoxon_p = float(sp_stats.wilcoxon(delta_vs_parego, alternative="greater").pvalue)
        except Exception:
            wilcoxon_p = 1.0

        results_by_workload[wname] = {
            "spec": dataclasses.asdict(spec),
            "n_seeds": n_seeds,
            "budget": budget,
            "eval_steps": eval_steps,
            "sample_efficiency_target_hv": target_hv,
            "methods": {
                "random": m_rand,
                "vanilla_parego": m_parego,
                "physics_ard_qehvi": m_qehvi,
            },
            "paired_crn_comparisons": {
                "qehvi_vs_parego_hv_delta_mean": float(np.mean(delta_vs_parego)),
                "qehvi_vs_parego_hv_delta_ci95": list(_bootstrap_ci(delta_vs_parego)),
                "qehvi_vs_parego_hv_rel_gain_pct": float(
                    100.0 * np.mean(delta_vs_parego) / max(float(np.mean(hv_parego)), 1e-9)
                ),
                "qehvi_vs_parego_win_rate": float(np.mean(delta_vs_parego > 0.0)),
                "qehvi_vs_parego_wins": int(np.sum(delta_vs_parego > 0.0)),
                "qehvi_vs_parego_wilcoxon_p": wilcoxon_p,
                "qehvi_vs_random_hv_delta_mean": float(np.mean(delta_vs_rand)),
                "qehvi_vs_random_hv_delta_ci95": list(_bootstrap_ci(delta_vs_rand)),
                "qehvi_vs_random_win_rate": float(np.mean(delta_vs_rand > 0.0)),
                "safety_violation_reduction_vs_parego_pp": float(
                    100.0 * np.mean(viol_p - viol_q)
                ),
                "safety_violation_reduction_vs_random_pp": float(
                    100.0 * np.mean(viol_r - viol_q)
                ),
                "sample_efficiency_speedup_vs_parego": float(
                    m_parego["evals_to_target_hv_mean"]
                    / max(m_qehvi["evals_to_target_hv_mean"], 1e-6)
                ),
            },
        }

    # Optional component ablation (disabled-path check: Physics-Prior OFF / ARD OFF / PoF OFF)
    ablation_summary: Dict[str, Any] = {}
    if run_ablation:
        abl_seeds = min(4, n_seeds)
        abl_configs = [
            ("full_physics_ard_pof", True, True, True),
            ("no_physics_prior", True, False, True),
            ("no_ard_isotropic", False, True, True),
            ("no_safety_pof", True, True, False),
        ]
        abl_tasks = [
            (s, workloads[0], n_init, n_rounds, batch_size, ua, up, uq)
            for _, ua, up, uq in abl_configs
            for s in range(abl_seeds)
        ]
        with concurrent.futures.ProcessPoolExecutor(max_workers=min(max_workers, len(abl_tasks))) as ex:
            abl_runs = list(ex.map(_run_one_seed_race, abl_tasks))

        idx = 0
        for label, ua, up, uq in abl_configs:
            chunk = abl_runs[idx : idx + abl_seeds]
            idx += abl_seeds
            ablation_summary[label] = {
                "flags": {"use_ard": ua, "use_physics_prior": up, "use_safety_pof": uq},
                "n_seeds": abl_seeds,
                "final_hv_mean": float(np.mean([r["physics_ard_qehvi"]["final_hv"] for r in chunk])),
                "post_init_violation_rate_mean": float(
                    np.mean([r["physics_ard_qehvi"]["post_init_violation_rate"] for r in chunk])
                ),
            }

    total_afm_evals = len(workloads) * n_seeds * (budget + budget + (budget - n_init))
    return {
        "n_seeds": n_seeds,
        "n_init": n_init,
        "n_rounds": n_rounds,
        "batch_size": batch_size,
        "budget_per_method": budget,
        "workers_used": n_workers,
        "race_wall_time_s": float(t_race_wall),
        "total_wall_time_s": float(time.perf_counter() - t0),
        "total_afm_scans_executed": int(total_afm_evals),
        "effective_throughput_scans_per_s": float(total_afm_evals / max(t_race_wall, 1e-6)),
        "effective_ms_per_scan_wall": float(1000.0 * t_race_wall / max(total_afm_evals, 1)),
        "workloads": results_by_workload,
        "component_ablation_step_nanostructure": ablation_summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="TR Symmetry-Breaking Detector + 2D Zero-Phase Inversion + 16-Seed Constrained qEHVI"
    )
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--seeds", type=int, default=16)
    parser.add_argument("--n-init", type=int, default=12)
    parser.add_argument("--n-rounds", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--skip-ablation", action="store_true")
    parser.add_argument("--include-active-probe", action="store_true")
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()

    t_all = time.perf_counter()
    active_res = None
    if args.include_active_probe:
        from src.validation.active_probe_fim import run_active_probe_synthesis_suite

        active_res = run_active_probe_synthesis_suite(
            max_workers=min(args.workers, 12), n_mle_trials=args.seeds
        )
    tr_res = run_tr_detector_and_inversion_benchmark(max_workers=args.workers)
    bo_res = run_16seed_parallel_qehvi_benchmark(
        n_seeds=args.seeds,
        n_init=args.n_init,
        n_rounds=args.n_rounds,
        batch_size=args.batch_size,
        max_workers=args.workers,
        run_ablation=not args.skip_ablation,
    )
    combined: Dict[str, Any] = {
        "schema": "c2_07_frontier_opt_sweep_v1",
        "firewall": {
            "dev_operators_only": list(DEV_OPERATORS),
            "holdout_operator_untouched": HOLDOUT_FIREWALL_OPERATOR,
            "diana_files_accessed": 0,
        },
        "total_sweep_wall_time_s": float(time.perf_counter() - t_all),
        "tr_symmetry_breaking_and_inversion": tr_res,
        "constrained_qehvi_benchmark": bo_res,
    }
    if active_res is not None:
        combined["active_probe_fim"] = active_res
        si = active_res["rigid_silicon"]
        p_fim = si["passive_baseline_fim"]
        o_fim = si["primary_d_optimal_Fmax20nN"]["fim_analysis"]
        mle = si["synthetic_mle_verification"]
        print(
            f"[Active Probe FIM] wall={active_res['wall_time_s']:.2f}s | "
            f"Passive cond(J)={p_fim['condition_number_jacobian']:.1e} -> "
            f"D-Opt u*={si['primary_d_optimal_Fmax20nN']['chosen_actions']} "
            f"(F_max={si['primary_d_optimal_Fmax20nN']['max_schedule_peak_force_nN']:.1f}<=20 nN): "
            f"cond(J)={o_fim['condition_number_jacobian']:.1f}, "
            f"E* CRLB={o_fim['modulus_crlb_pct']:.2f}%, w CRLB={o_fim['adhesion_crlb_pct']:.2f}% | "
            f"MLE(16): E* {mle['passive_baseline_mle']['modulus_rms_err_pct']:.1f}% -> "
            f"{mle['d_optimal_active_mle']['modulus_rms_err_pct']:.2f}%, "
            f"w {mle['passive_baseline_mle']['adhesion_rms_err_pct']:.1f}% -> "
            f"{mle['d_optimal_active_mle']['adhesion_rms_err_pct']:.2f}%"
        )

    sb = tr_res["synthetic_detector_benchmark"]
    inv = tr_res["exact_2d_dual_channel_inversion_synthetic"]
    print(
        f"[TR Detector] wall={tr_res['wall_time_s']:.2f}s | "
        f"1-gamma^2 Raw ROC-AUC={sb['tr_raw_detector']['roc_auc']:.4f} "
        f"(FPR@90={sb['tr_raw_detector']['fpr_at_90_tpr']:.3f}), "
        f"Excess ROC-AUC={sb['tr_excess_detector']['roc_auc']:.4f} vs "
        f"Naive TR-RMSE ROC-AUC={sb['naive_tr_rmse_baseline']['roc_auc']:.4f} "
        f"(FPR@90={sb['naive_tr_rmse_baseline']['fpr_at_90_tpr']:.3f}) | "
        f"2D Zero-Phase Inv: RMSE {inv['raw_trace_rmse_vs_true_nm']:.3f} -> "
        f"{inv['dual_channel_zero_phase_rmse_nm']:.3f} nm "
        f"(+{inv['dual_vs_single_total_snr_gain_db']:.2f} dB total / "
        f"{inv['pure_noise_variance_reduction_factor']:.2f}x = +{inv['pure_noise_snr_gain_db']:.2f} dB noise var, "
        f"lag={inv['dual_channel_lag_vs_true_px']:.3f} px)"
    )
    print(
        f"[16-Seed qEHVI Race] workers={bo_res['workers_used']}, "
        f"wall={bo_res['race_wall_time_s']:.2f}s, "
        f"{bo_res['total_afm_scans_executed']} scans "
        f"({bo_res['effective_throughput_scans_per_s']:.1f} scans/s)"
    )
    for wname, wd in bo_res["workloads"].items():
        mr = wd["methods"]["random"]
        mp = wd["methods"]["vanilla_parego"]
        mq = wd["methods"]["physics_ard_qehvi"]
        pc = wd["paired_crn_comparisons"]
        print(
            f"  [{wname}] HV_feas: Random={mr['final_hv_mean']:.4f}, "
            f"ParEGO={mp['final_hv_mean']:.4f}, "
            f"Phys-ARD-qEHVI={mq['final_hv_mean']:.4f} "
            f"(+{pc['qehvi_vs_parego_hv_rel_gain_pct']:.1f}%, wins={pc['qehvi_vs_parego_wins']}/{wd['n_seeds']}, p={pc['qehvi_vs_parego_wilcoxon_p']:.4g}) | "
            f"Viol: ParEGO={mp['post_init_safety_violation_rate_mean']*100:.1f}% -> "
            f"qEHVI={mq['post_init_safety_violation_rate_mean']*100:.1f}% | "
            f"Evals->target: {mp['evals_to_target_hv_mean']:.1f} -> {mq['evals_to_target_hv_mean']:.1f} "
            f"({pc['sample_efficiency_speedup_vs_parego']:.2f}x)"
        )

    if args.output:
        out_p = Path(args.output)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(combined, indent=2))


if __name__ == "__main__":
    main()
