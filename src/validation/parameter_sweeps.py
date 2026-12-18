"""Core Physical Parameter & Scan-Setting Sensitivity Sweeps for the 2D AFM Digital Twin.

Directly quantifies how physical specimen properties, tip geometry, and closed-loop
scan settings govern multi-channel AFM observables across all three physics modes
(``contact``, ``tapping``, and ``10 kHz wavemode``):

1. **Sweep A — Nanomechanical Coupling (``E*`` & ``w``):**
   - Elastic modulus ``E* in [0.1, 100] GPa`` and work of adhesion ``w in [10, 120] mJ/m^2``
     across ``contact``, ``tapping`` (phase, dissipation, peak/min force), and
     ``10 kHz wavemode`` (DMT retract modulus recovery, deformation, pull-off adhesion),
     plus a full 7x5 ``(E*, w)`` 2D coupled response grid.
2. **Sweep B — Tip Radius Broadening (``R_tip in [2, 30] nm``):**
   - Calibrated 12 nm-radius hemispherical nanoparticle lateral FWHM broadening
     (measured vs analytical parabolic dilation across all 3 modes) + 1D cross-section
     profiles + nanoscale rough-surface ``Rq`` attenuation.
3. **Sweep C — Scan Speed (``v in [2, 40] um/s``) & Feedback Gain (``k_i in [500, 16000] s^-1``):**
   - Full 9x6 ``(v, k_i)`` parachuting / lag / feedback-ringing phase-transition diagram
     on a 25 nm calibration step grating.
   - Head-to-head ``Constant-Speed`` vs ``Asymmetric CBF + Innovation-Gated Z-Pre-Shaping``
     (``adaptive_mode="cbf_predictive"``) across ``contact``, ``tapping``, and ``wavemode``,
     saving exact 1D trace/retrace and velocity-modulation profiles for plotting.

Outputs:
- ``outputs/parameter_sweeps.json`` (compact quantitative summary & receipts)
- ``outputs/parameter_sweeps.npz`` (full 1D/2D arrays & line profiles for figures)

Disclosed third-party libraries: ``numpy``, ``scipy``, ``numba``.
All physical calculations use strict SI units internally; outputs note exact units.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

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

from src.afm_twin import (
    AFMDigitalTwin,
    CantileverParams,
    ContactModelParams,
    FeedbackParams,
    Sample2D,
    ScanParams,
    TipParams,
)
from src.validation.nhf_loader import estimate_subpixel_fast_axis_lag

EV_TO_J = 1.602176634e-19


# ---------------------------------------------------------------------------
# Sweep A: Nanomechanical Coupling (E* in [0.1..100] GPa, w in [10..120] mJ/m^2)
# ---------------------------------------------------------------------------


def _eval_mech_point(args: Tuple[float, float]) -> Dict[str, Any]:
    """Worker-safe evaluation of one (E_star_GPa, w_mJ_m2) across Contact, Tapping, WaveMode."""
    e_gpa, w_mj = args
    e_pa = e_gpa * 1e9
    w_jm2 = w_mj * 1e-3
    eta = 800.0
    R = 10e-9

    # Compact uniform-material patch (48x8) with gentle 2 nm bump so all 3 modes
    # run in ~10-25 ms while capturing exact steady-state mechanical response!
    nx, ny = 48, 8
    sx, sy = 0.48e-6, 0.08e-6
    x = np.linspace(0.0, sx, nx)
    bump = 2.0e-9 * np.exp(-0.5 * ((x - 0.5 * sx) / (0.12 * sx)) ** 2)
    h = np.broadcast_to(bump[None, :], (ny, nx)).copy()
    samp = Sample2D(
        height=h,
        scan_size_x=sx,
        scan_size_y=sy,
        modulus=e_pa,
        adhesion=w_jm2,
        viscosity=eta,
        friction_coeff=0.25,
        name=f"mech_E{e_gpa}_w{w_mj}",
    )
    sl = slice(8, nx - 8)
    cm = ContactModelParams(model="dmt", viscoelastic_model="kelvin_voigt", include_vdw=True)
    tip = TipParams(radius=R, shape="parabolic")

    # 1. Contact mode (k=0.5 N/m, F_sp=5 nN)
    tw_c = AFMDigitalTwin(
        cantilever=CantileverParams(k=0.5, f0=60e3, Q=60.0, k_lateral=40.0),
        tip=tip,
        contact_model=cm,
        feedback=FeedbackParams(kp=0.35, ki=3500.0, bandwidth_hz=2500.0, setpoint_force=5e-9),
        scan=ScanParams(
            scan_speed=2e-6,
            trace_retrace=True,
            noise_floor_z=0.0,
            include_thermal_noise=False,
            include_tip_convolution=False,
            midpoint_sampling=True,
            substeps_per_pixel=2,
        ),
    )
    res_c = tw_c.scan_2d(samp, mode="contact")
    f_adh_dmt_nN = 2.0 * math.pi * R * w_jm2 * 1e9
    f_eff_c = 5e-9 + 2.0 * math.pi * R * w_jm2
    delta_c_nm = ((9.0 * f_eff_c**2) / (16.0 * R * e_pa**2)) ** (1.0 / 3.0) * 1e9
    fpk_c_nN = float(np.median(res_c.trace_peak_force[:, sl])) * 1e9
    fric_c_nN = (
        float(0.5 * np.mean(res_c.trace_lateral_force[:, sl] - res_c.retrace_lateral_force[:, sl]))
        * 1e9
        if (res_c.trace_lateral_force is not None and res_c.retrace_lateral_force is not None)
        else 0.0
    )

    # 2. Tapping mode (k=40 N/m, f0=300 kHz, Q=250, A0=20 nm, r_sp=0.65)
    tw_t = AFMDigitalTwin(
        cantilever=CantileverParams(k=40.0, f0=300e3, Q=250.0, free_amplitude=20e-9),
        tip=tip,
        contact_model=cm,
        feedback=FeedbackParams(kp=0.35, ki=3500.0, bandwidth_hz=2500.0, setpoint_ratio=0.65),
        scan=ScanParams(
            scan_speed=2e-6,
            trace_retrace=False,
            noise_floor_z=0.0,
            include_thermal_noise=False,
            include_tip_convolution=False,
            midpoint_sampling=True,
            substeps_per_pixel=2,
            tapping_solver="ode_envelope",
            ode_steps_per_cycle=28,
            envelope_settle_cycles=90,
            envelope_lut_points=140,
        ),
    )
    res_t = tw_t.scan_2d(samp, mode="tapping")
    phase_t_deg = float(np.median(res_t.trace_phase[:, sl])) if res_t.trace_phase is not None else 0.0
    ediss_t_ev = (
        float(np.median(res_t.trace_dissipation[:, sl])) / EV_TO_J
        if res_t.trace_dissipation is not None
        else 0.0
    )
    fpk_t_nN = (
        float(np.median(res_t.trace_peak_force[:, sl])) * 1e9
        if res_t.trace_peak_force is not None
        else 0.0
    )
    fmin_t_nN = (
        float(np.median(res_t.trace_min_force[:, sl])) * 1e9
        if res_t.trace_min_force is not None
        else 0.0
    )

    # 3. 10 kHz DriveAFM WaveMode (k=0.335 N/m, F_sp=5 nN -> resolves indentation even on stiff Si!)
    f_sp_wm = 5e-9
    a_wm = max(14e-9, 1.55 * (f_sp_wm + 2.0 * math.pi * R * w_jm2 + 2e-9) / 0.335)
    tw_w = AFMDigitalTwin(
        cantilever=CantileverParams(k=0.335, f0=352e3, Q=60.0, free_amplitude=14e-9),
        tip=tip,
        contact_model=cm,
        feedback=FeedbackParams(
            kp=0.25, ki=2500.0, bandwidth_hz=2000.0, piezo_order=1, setpoint_force=f_sp_wm
        ),
        scan=ScanParams(
            scan_speed=2e-6,
            trace_retrace=False,
            noise_floor_z=0.0,
            include_thermal_noise=False,
            include_tip_convolution=False,
            midpoint_sampling=True,
            substeps_per_pixel=2,
            wavemode_freq=10e3,
            wavemode_amplitude=a_wm,
            wavemode_solver="quasistatic",
            wavemode_samples_per_cycle=48,
        ),
    )
    res_w = tw_w.scan_2d(samp, mode="wavemode")
    mod_pos = res_w.trace_modulus[:, sl]
    mod_pos = mod_pos[mod_pos > 0.0]
    e_est_w_gpa = float(np.median(mod_pos)) * 1e-9 if mod_pos.size > 0 else 0.0
    adh_w_nN = float(np.median(res_w.trace_adhesion[:, sl])) * 1e9 if res_w.trace_adhesion is not None else 0.0
    def_w_nm = float(np.median(res_w.trace_deformation[:, sl])) * 1e9 if res_w.trace_deformation is not None else 0.0
    fpk_w_nN = float(np.median(res_w.trace_peak_force[:, sl])) * 1e9 if res_w.trace_peak_force is not None else 0.0
    ediss_w_ev = (
        float(np.median(res_w.trace_dissipation[:, sl])) / EV_TO_J
        if res_w.trace_dissipation is not None
        else 0.0
    )

    return {
        "e_gpa": e_gpa,
        "w_mj": w_mj,
        "contact_delta_nm": delta_c_nm,
        "contact_peak_force_nN": fpk_c_nN,
        "contact_adhesion_dmt_nN": f_adh_dmt_nN,
        "contact_friction_nN": fric_c_nN,
        "tapping_phase_deg": phase_t_deg,
        "tapping_ediss_eV": ediss_t_ev,
        "tapping_peak_force_nN": fpk_t_nN,
        "tapping_min_force_nN": fmin_t_nN,
        "wavemode_e_est_GPa": e_est_w_gpa,
        "wavemode_e_rel_err_pct": abs(e_est_w_gpa - e_gpa) / max(e_gpa, 1e-9) * 100.0,
        "wavemode_adhesion_nN": adh_w_nN,
        "wavemode_deformation_nm": def_w_nm,
        "wavemode_peak_force_nN": fpk_w_nN,
        "wavemode_ediss_eV": ediss_w_ev,
    }


# ---------------------------------------------------------------------------
# Sweep B: Tip Radius Broadening (R_tip in [2..30] nm)
# ---------------------------------------------------------------------------


def _measure_fwhm_nm(x_nm: np.ndarray, profile_nm: np.ndarray) -> float:
    """Measure exact half-maximum width of a centered 1D nanoparticle profile."""
    p = profile_nm - float(np.min(profile_nm))
    pk = float(np.max(p))
    if pk <= 1e-9:
        return 0.0
    half = 0.5 * pk
    above = np.where(p >= half)[0]
    if len(above) < 2:
        return 0.0
    i0, i1 = int(above[0]), int(above[-1])
    # Linear sub-pixel interpolation at both crossings
    if i0 > 0 and p[i0] != p[i0 - 1]:
        x_lo = x_nm[i0 - 1] + (half - p[i0 - 1]) / (p[i0] - p[i0 - 1]) * (x_nm[i0] - x_nm[i0 - 1])
    else:
        x_lo = x_nm[i0]
    if i1 < len(p) - 1 and p[i1 + 1] != p[i1]:
        x_hi = x_nm[i1] + (half - p[i1]) / (p[i1 + 1] - p[i1]) * (x_nm[i1 + 1] - x_nm[i1])
    else:
        x_hi = x_nm[i1]
    return float(max(x_hi - x_lo, 0.0))


def _eval_tip_radius_point(r_tip_nm: float) -> Dict[str, Any]:
    """Worker-safe evaluation of one R_tip [nm] on nanoparticle broadening + rough surface Rq."""
    r_tip_m = r_tip_nm * 1e-9
    nx, ny = 128, 12
    dx_m = 1.5e-9
    sx, sy = (nx - 1) * dx_m, (ny - 1) * dx_m
    x = np.linspace(0.0, sx, nx)
    y = np.linspace(0.0, sy, ny)
    xx, yy = np.meshgrid(x, y)

    # 1. Calibrated 12 nm-radius hemispherical nanoparticle centered in X (invariant along Y
    #    for crisp 1D cross-section, plus spherical 2D cap at mid-row!)
    r_np = 12.0e-9
    cx, cy = 0.5 * sx, 0.5 * sy
    d2 = (xx - cx) ** 2 + (yy - cy) ** 2
    h_np = np.sqrt(np.maximum(0.0, r_np**2 - d2))
    s_np = Sample2D(
        height=h_np,
        scan_size_x=sx,
        scan_size_y=sy,
        modulus=70e9,
        adhesion=0.05,
        viscosity=300.0,
        name=f"np_R{r_tip_nm}",
    )

    # 2. Nanoscale rough surface (Rq_true = 2.0 nm, corr_len = 12 nm)
    s_rough = Sample2D.rough_surface(
        nx=128,
        ny=32,
        scan_size_x=128 * dx_m,
        scan_size_y=32 * dx_m,
        rq=2.0e-9,
        hurst=0.70,
        cutoff_wavelength=36e-9,
        modulus=85e9,
        adhesion=0.05,
        viscosity=200.0,
        seed=42,
    )

    tip = TipParams(radius=r_tip_m, shape="parabolic")
    cm = ContactModelParams(model="dmt", viscoelastic_model="kelvin_voigt", include_vdw=True)
    x_nm = x * 1e9
    mid_y = ny // 2
    true_prof_nm = h_np[mid_y] * 1e9
    fwhm_true_nm = _measure_fwhm_nm(x_nm, true_prof_nm)

    # Analytical parabolic dilation FWHM of a hemisphere of radius r_np by parabolic tip R_tip:
    # At height z = r_np/2: lateral dilation extends to sqrt(r_np^2 - (r_np/2)^2) + sqrt(2*R_tip*(r_np/2))
    # Exact Legendre envelope of h(x)=sqrt(r_np^2-x^2) dilated by -x^2/(2*R_tip):
    # Evaluated numerically on exact dense grid for gold-standard comparison
    x_dense = np.linspace(-0.5 * sx, 0.5 * sx, 1024)
    h_dense = np.sqrt(np.maximum(0.0, r_np**2 - x_dense**2))
    h_dil_dense = np.max(
        h_dense[None, :] - ((x_dense[:, None] - x_dense[None, :]) ** 2) / (2.0 * r_tip_m), axis=1
    )
    fwhm_analytic_nm = _measure_fwhm_nm((x_dense + 0.5 * sx) * 1e9, h_dil_dense * 1e9)

    mode_out: Dict[str, Any] = {}
    profiles_nm: Dict[str, np.ndarray] = {}
    for mode in ("contact", "tapping", "wavemode"):
        if mode == "contact":
            cant = CantileverParams(k=0.5, f0=60e3, Q=60.0)
            fb = FeedbackParams(kp=0.4, ki=5000.0, bandwidth_hz=3000.0, setpoint_force=2e-9)
            sc = ScanParams(
                scan_speed=2e-6,
                trace_retrace=False,
                noise_floor_z=0.0,
                include_thermal_noise=False,
                include_tip_convolution=True,
                midpoint_sampling=True,
                substeps_per_pixel=2,
            )
        elif mode == "tapping":
            cant = CantileverParams(k=40.0, f0=300e3, Q=250.0, free_amplitude=20e-9)
            fb = FeedbackParams(kp=0.4, ki=5000.0, bandwidth_hz=3000.0, setpoint_ratio=0.65)
            sc = ScanParams(
                scan_speed=2e-6,
                trace_retrace=False,
                noise_floor_z=0.0,
                include_thermal_noise=False,
                include_tip_convolution=True,
                midpoint_sampling=True,
                substeps_per_pixel=2,
                tapping_solver="ode_envelope",
                ode_steps_per_cycle=24,
                envelope_settle_cycles=80,
                envelope_lut_points=140,
            )
        else:
            cant = CantileverParams(k=0.335, f0=352e3, Q=60.0, free_amplitude=14e-9)
            fb = FeedbackParams(
                kp=0.35, ki=4000.0, bandwidth_hz=3000.0, piezo_order=1, setpoint_force=0.5e-9
            )
            sc = ScanParams(
                scan_speed=2e-6,
                trace_retrace=False,
                noise_floor_z=0.0,
                include_thermal_noise=False,
                include_tip_convolution=True,
                midpoint_sampling=True,
                substeps_per_pixel=2,
                wavemode_freq=10e3,
                wavemode_amplitude=18e-9,
                wavemode_solver="quasistatic",
                wavemode_samples_per_cycle=28,
            )
        tw = AFMDigitalTwin(cantilever=cant, tip=tip, contact_model=cm, feedback=fb, scan=sc)
        res_np = tw.scan_2d(s_np, mode=mode)
        prof = res_np.trace_height[mid_y] * 1e9
        prof = prof - float(np.percentile(prof, 5.0))
        fwhm_meas = _measure_fwhm_nm(x_nm, prof)
        diff = (res_np.trace_height - s_np.height)
        rmse_true_nm = float(np.sqrt(np.mean((diff - np.mean(diff)) ** 2))) * 1e9
        profiles_nm[mode] = prof
        mode_out[mode] = {
            "fwhm_meas_nm": fwhm_meas,
            "broadening_ratio": fwhm_meas / max(fwhm_true_nm, 1e-9),
            "peak_height_nm": float(np.max(prof)),
            "rmse_vs_true_nm": rmse_true_nm,
        }

    # Roughness attenuation under tip convolution
    h_conv_rough = AFMDigitalTwin(tip=tip).convolve_sample(s_rough)
    rq_true_nm = float(np.std(s_rough.height)) * 1e9
    rq_conv_nm = float(np.std(h_conv_rough)) * 1e9

    return {
        "r_tip_nm": r_tip_nm,
        "fwhm_true_nm": fwhm_true_nm,
        "fwhm_analytic_nm": fwhm_analytic_nm,
        "rq_true_nm": rq_true_nm,
        "rq_convolved_nm": rq_conv_nm,
        "rq_retention_ratio": rq_conv_nm / max(rq_true_nm, 1e-9),
        "modes": mode_out,
        "x_nm": x_nm,
        "true_prof_nm": true_prof_nm,
        "profiles_nm": profiles_nm,
    }


# ---------------------------------------------------------------------------
# Sweep C: Scan Speed (2..40 um/s) & Feedback Gain k_i (500..16000 s^-1)
#          + Constant-Speed vs Asymmetric CBF Z-Pre-Shaping
# ---------------------------------------------------------------------------


def _make_step_sample() -> Sample2D:
    return Sample2D.step_grating(
        nx=128,
        ny=16,
        scan_size_x=1.6e-6,
        scan_size_y=0.2e-6,
        step_height=25e-9,
        n_periods=2,
        edge_width=10e-9,
        modulus=65e9,
        adhesion=0.05,
        viscosity=300.0,
    )


def _eval_speed_ki_grid_point(args: Tuple[float, float]) -> Dict[str, Any]:
    """Worker-safe evaluation of one (v_um_s, ki_inv_s) point on the 2D phase diagram."""
    v_um_s, ki_val = args
    sample = _make_step_sample()
    tw = AFMDigitalTwin(
        cantilever=CantileverParams(k=40.0, f0=300e3, Q=250.0, free_amplitude=20e-9),
        tip=TipParams(radius=10e-9, shape="parabolic"),
        contact_model=ContactModelParams(model="dmt", viscoelastic_model="kelvin_voigt", include_vdw=True),
        feedback=FeedbackParams(
            kp=0.20,
            ki=ki_val,
            kd=0.0,
            bandwidth_hz=2500.0,
            piezo_order=2,
            piezo_damping=0.72,
            setpoint_ratio=0.75,
        ),
        scan=ScanParams(
            scan_speed=v_um_s * 1e-6,
            trace_retrace=True,
            noise_floor_z=0.05e-9,
            include_thermal_noise=True,
            include_tip_convolution=True,
            midpoint_sampling=True,
            seed=42,
            substeps_per_pixel=4,
            tapping_solver="ode_envelope",
            ode_steps_per_cycle=24,
            envelope_settle_cycles=80,
            envelope_lut_points=140,
        ),
    )
    res = tw.scan_2d(sample, mode="tapping")
    ref = res.convolved_height if res.convolved_height is not None else sample.height
    zf = res.trace_height - np.mean(res.trace_height)
    zb = res.retrace_height - np.mean(res.retrace_height)
    hr = ref - np.mean(ref)
    sl = slice(6, sample.nx - 6)
    rmse_nm = min(float(np.sqrt(np.mean((zf[:, sl] - hr[:, sl]) ** 2))) * 1e9, 100.0)
    tr_nm = min(float(np.sqrt(np.mean((zf[:, sl] - zb[:, sl]) ** 2))) * 1e9, 100.0)
    para_pct = float(res.metadata.get("parachuting_fraction", 0.0)) * 100.0
    fpk98_nN = (
        min(float(np.percentile(res.trace_peak_force[:, sl], 98.0)) * 1e9, 300.0)
        if res.trace_peak_force is not None
        else 0.0
    )
    lag_px, _, _, _ = estimate_subpixel_fast_axis_lag(zf[:, sl], zb[:, sl], max_lag_px=12)
    return {
        "v_um_s": v_um_s,
        "ki_inv_s": ki_val,
        "tracking_rmse_nm": rmse_nm,
        "tr_rmse_nm": tr_nm,
        "parachuting_pct": para_pct,
        "peak_force_p98_nN": fpk98_nN,
        "lag_px": float(lag_px),
    }


def _eval_speed_cbf_comparison(args: Tuple[str, float, bool]) -> Dict[str, Any]:
    """Worker-safe comparison of Constant-Speed vs Asymmetric CBF across all 3 modes."""
    mode, v_max_um_s, use_cbf = args
    sample = _make_step_sample()
    cm = ContactModelParams(model="dmt", viscoelastic_model="kelvin_voigt", include_vdw=True)
    tip = TipParams(radius=10e-9, shape="parabolic")

    if mode == "contact":
        cant = CantileverParams(k=0.5, f0=60e3, Q=60.0)
        fb = FeedbackParams(kp=0.25, ki=2500.0, bandwidth_hz=2500.0, setpoint_force=5e-9)
        v_min = 2.0e-6
    elif mode == "tapping":
        cant = CantileverParams(k=40.0, f0=300e3, Q=250.0, free_amplitude=20e-9)
        fb = FeedbackParams(kp=0.25, ki=2500.0, bandwidth_hz=2500.0, setpoint_ratio=0.75)
        v_min = 2.0e-6
    else:
        cant = CantileverParams(k=0.335, f0=352e3, Q=60.0, free_amplitude=14e-9)
        fb = FeedbackParams(
            kp=0.25, ki=2500.0, bandwidth_hz=2500.0, piezo_order=1, setpoint_force=2e-9
        )
        v_min = 2.0e-6

    sc = ScanParams(
        scan_speed=(v_min if use_cbf else v_max_um_s * 1e-6),
        trace_retrace=True,
        noise_floor_z=0.05e-9,
        include_thermal_noise=True,
        include_tip_convolution=True,
        midpoint_sampling=True,
        seed=42,
        substeps_per_pixel=4,
        tapping_solver="ode_envelope",
        ode_steps_per_cycle=24,
        envelope_settle_cycles=80,
        envelope_lut_points=140,
        wavemode_freq=10e3,
        wavemode_amplitude=20e-9,
        wavemode_solver="quasistatic",
        wavemode_samples_per_cycle=28,
        adaptive_speed=use_cbf,
        adaptive_mode="cbf_predictive",
        adaptive_v_min=v_min,
        adaptive_v_max=max(v_max_um_s * 1e-6, v_min),
        adaptive_use_line_memory=True,
    )
    tw = AFMDigitalTwin(cantilever=cant, tip=tip, contact_model=cm, feedback=fb, scan=sc)
    res = tw.scan_2d(sample, mode=mode)
    ref = res.convolved_height if res.convolved_height is not None else sample.height
    # Use rows 4..ny-1 (settled past first line where prior-line memory is active!)
    rsl = slice(4, sample.ny)
    sl = slice(6, sample.nx - 6)
    zf = res.trace_height[rsl] - np.mean(res.trace_height[rsl])
    zb = res.retrace_height[rsl] - np.mean(res.retrace_height[rsl])
    hr = ref[rsl] - np.mean(ref[rsl])

    rmse_nm = float(np.sqrt(np.mean((zf[:, sl] - hr[:, sl]) ** 2))) * 1e9
    tr_nm = float(np.sqrt(np.mean((zf[:, sl] - zb[:, sl]) ** 2))) * 1e9
    para_pct = float(res.metadata.get("parachuting_fraction", 0.0)) * 100.0
    fpk98_nN = (
        float(np.percentile(res.trace_peak_force[rsl, sl], 98.0)) * 1e9
        if res.trace_peak_force is not None
        else 0.0
    )
    fpk_max_nN = (
        float(np.max(res.trace_peak_force[rsl, sl])) * 1e9
        if res.trace_peak_force is not None
        else 0.0
    )
    phys_time_s = float(res.metadata.get("physical_scan_time_s", 0.0))
    # True physical scan-time speedup (harmonic-mean effective velocity = total_dist / total_time),
    # never arithmetic mean of per-pixel speeds (which overstates throughput on variable-speed scans).
    speedup_meta = float(
        res.metadata.get("adaptive_speedup_vs_vmin", v_max_um_s / 2.0)
        if use_cbf
        else (v_max_um_s / 2.0)
    )
    eff_speed_um_s = 2.0 * speedup_meta

    # Capture mid-row 1D profiles for figure plotting at v_max == 32 um/s
    mid = sample.ny // 2
    profile = None
    if abs(v_max_um_s - 32.0) < 1e-6:
        profile = {
            "x_nm": np.linspace(0.0, sample.scan_size_x * 1e9, sample.nx),
            "h_true_nm": (ref[mid] - np.mean(ref[mid])) * 1e9,
            "h_trace_nm": (res.trace_height[mid] - np.mean(res.trace_height[mid])) * 1e9,
            "h_retrace_nm": (res.retrace_height[mid] - np.mean(res.retrace_height[mid])) * 1e9,
            "v_profile_um_s": (
                res.trace_scan_speed[mid] * 1e6
                if res.trace_scan_speed is not None
                else np.full(sample.nx, v_max_um_s)
            ),
        }

    return {
        "mode": mode,
        "v_max_um_s": v_max_um_s,
        "use_cbf": use_cbf,
        "effective_speed_um_s": eff_speed_um_s,
        "speedup_vs_2ums": speedup_meta,
        "physical_scan_time_s": phys_time_s,
        "tracking_rmse_nm": rmse_nm,
        "tr_rmse_nm": tr_nm,
        "parachuting_pct": para_pct,
        "peak_force_p98_nN": fpk98_nN,
        "peak_force_max_nN": fpk_max_nN,
        "profile": profile,
    }


# ---------------------------------------------------------------------------
# Unified Parallel Sweep Runner
# ---------------------------------------------------------------------------


def run_parameter_sweeps(
    max_workers: int = 8,
    output_json: Path | None = None,
    output_npz: Path | None = None,
) -> Dict[str, Any]:
    """Execute all 3 core physical parameter & scan-setting sweeps in parallel."""
    t0 = time.perf_counter()

    # Grid definitions
    e_grid_gpa = [0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0]
    w_grid_mj = [10.0, 25.0, 50.0, 80.0, 120.0]
    r_grid_nm = [2.0, 4.0, 6.0, 10.0, 15.0, 20.0, 25.0, 30.0]
    v_grid_um_s = [2.0, 4.0, 8.0, 12.0, 16.0, 20.0, 28.0, 32.0, 40.0]
    ki_grid_inv_s = [500.0, 1000.0, 2000.0, 4000.0, 8000.0, 16000.0]

    mech_tasks = [(e, w) for e in e_grid_gpa for w in w_grid_mj]  # 35 tasks
    grid_vk_tasks = [(v, ki) for v in v_grid_um_s for ki in ki_grid_inv_s]  # 54 tasks
    cbf_tasks = [
        (mode, v, use_cbf)
        for mode in ("contact", "tapping", "wavemode")
        for v in v_grid_um_s
        for use_cbf in (False, True)
    ]  # 54 tasks

    with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as ex:
        fut_mech = [ex.submit(_eval_mech_point, t) for t in mech_tasks]
        fut_tip = [ex.submit(_eval_tip_radius_point, r) for r in r_grid_nm]
        fut_vk = [ex.submit(_eval_speed_ki_grid_point, t) for t in grid_vk_tasks]
        fut_cbf = [ex.submit(_eval_speed_cbf_comparison, t) for t in cbf_tasks]

        mech_rows = [f.result() for f in fut_mech]
        tip_rows = [f.result() for f in fut_tip]
        vk_rows = [f.result() for f in fut_vk]
        cbf_rows = [f.result() for f in fut_cbf]

    wall_s = float(time.perf_counter() - t0)

    # Assemble Sweep A arrays (7 x 5)
    ne, nw = len(e_grid_gpa), len(w_grid_mj)
    mech_map = {(r["e_gpa"], r["w_mj"]): r for r in mech_rows}
    def _mat_a(key: str) -> np.ndarray:
        out = np.zeros((ne, nw), dtype=np.float64)
        for i, e in enumerate(e_grid_gpa):
            for j, w in enumerate(w_grid_mj):
                out[i, j] = mech_map[(e, w)][key]
        return out

    idx_w50 = w_grid_mj.index(50.0)
    idx_e3 = e_grid_gpa.index(3.0)
    sweep_a_e1d = [mech_map[(e, 50.0)] for e in e_grid_gpa]
    sweep_a_w1d = [mech_map[(3.0, w)] for w in w_grid_mj]

    # Assemble Sweep B arrays
    tip_fwhm_contact = np.array([r["modes"]["contact"]["fwhm_meas_nm"] for r in tip_rows])
    tip_fwhm_tapping = np.array([r["modes"]["tapping"]["fwhm_meas_nm"] for r in tip_rows])
    tip_fwhm_wavemode = np.array([r["modes"]["wavemode"]["fwhm_meas_nm"] for r in tip_rows])
    tip_fwhm_analytic = np.array([r["fwhm_analytic_nm"] for r in tip_rows])
    tip_rq_retention = np.array([r["rq_retention_ratio"] for r in tip_rows])
    tip_profiles_tapping = np.vstack([r["profiles_nm"]["tapping"] for r in tip_rows])
    tip_profiles_wavemode = np.vstack([r["profiles_nm"]["wavemode"] for r in tip_rows])

    # Assemble Sweep C 2D (v, k_i) phase diagram arrays (9 x 6)
    nv, nk = len(v_grid_um_s), len(ki_grid_inv_s)
    vk_map = {(r["v_um_s"], r["ki_inv_s"]): r for r in vk_rows}
    def _mat_vk(key: str) -> np.ndarray:
        out = np.zeros((nv, nk), dtype=np.float64)
        for i, v in enumerate(v_grid_um_s):
            for j, ki in enumerate(ki_grid_inv_s):
                out[i, j] = vk_map[(v, ki)][key]
        return out

    # Assemble Sweep C constant-speed vs CBF curves across all 3 modes
    cbf_by_mode: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
    cbf_profiles: Dict[str, np.ndarray] = {}
    for mode in ("contact", "tapping", "wavemode"):
        const_list = sorted(
            [r for r in cbf_rows if r["mode"] == mode and not r["use_cbf"]],
            key=lambda r: r["v_max_um_s"],
        )
        adapt_list = sorted(
            [r for r in cbf_rows if r["mode"] == mode and r["use_cbf"]],
            key=lambda r: r["v_max_um_s"],
        )
        # Normalize speedup_vs_2ums and effective_speed_um_s strictly from the exact
        # physical scan-time ratio t_slow(2 um/s) / t_scan across all points of this mode!
        t_ref_2ums = float(const_list[0]["physical_scan_time_s"])
        for lst in (const_list, adapt_list):
            for r in lst:
                t_scan = max(float(r["physical_scan_time_s"]), 1e-12)
                sp_ratio = t_ref_2ums / t_scan
                r["speedup_vs_2ums"] = float(sp_ratio)
                r["effective_speed_um_s"] = float(2.0 * sp_ratio)
        # Extract 32 um/s line profiles before stripping numpy arrays from JSON
        for tag, lst in (("const", const_list), ("cbf", adapt_list)):
            for r in lst:
                if r["profile"] is not None:
                    p = r["profile"]
                    cbf_profiles[f"c_prof_{mode}_x_nm"] = p["x_nm"]
                    cbf_profiles[f"c_prof_{mode}_h_true_nm"] = p["h_true_nm"]
                    cbf_profiles[f"c_prof_{mode}_{tag}_trace_nm"] = p["h_trace_nm"]
                    cbf_profiles[f"c_prof_{mode}_{tag}_retrace_nm"] = p["h_retrace_nm"]
                    cbf_profiles[f"c_prof_{mode}_{tag}_v_um_s"] = p["v_profile_um_s"]
        cbf_by_mode[mode] = {
            "const_speed": [{k: v for k, v in r.items() if k != "profile"} for r in const_list],
            "cbf_predictive": [{k: v for k, v in r.items() if k != "profile"} for r in adapt_list],
        }

    # Build NPZ payload for figure rendering
    npz_payload: Dict[str, np.ndarray] = {
        # Sweep A
        "a_e_grid_gpa": np.array(e_grid_gpa, dtype=np.float64),
        "a_w_grid_mj": np.array(w_grid_mj, dtype=np.float64),
        "a_contact_delta_nm": _mat_a("contact_delta_nm"),
        "a_contact_friction_nN": _mat_a("contact_friction_nN"),
        "a_tapping_phase_deg": _mat_a("tapping_phase_deg"),
        "a_tapping_ediss_eV": _mat_a("tapping_ediss_eV"),
        "a_tapping_peak_force_nN": _mat_a("tapping_peak_force_nN"),
        "a_tapping_min_force_nN": _mat_a("tapping_min_force_nN"),
        "a_wavemode_e_est_GPa": _mat_a("wavemode_e_est_GPa"),
        "a_wavemode_adhesion_nN": _mat_a("wavemode_adhesion_nN"),
        "a_wavemode_deformation_nm": _mat_a("wavemode_deformation_nm"),
        "a_wavemode_peak_force_nN": _mat_a("wavemode_peak_force_nN"),
        # Sweep B
        "b_r_tip_nm": np.array(r_grid_nm, dtype=np.float64),
        "b_x_nm": tip_rows[0]["x_nm"],
        "b_true_prof_nm": tip_rows[0]["true_prof_nm"],
        "b_fwhm_true_nm": np.array([tip_rows[0]["fwhm_true_nm"]], dtype=np.float64),
        "b_fwhm_analytic_nm": tip_fwhm_analytic,
        "b_fwhm_contact_nm": tip_fwhm_contact,
        "b_fwhm_tapping_nm": tip_fwhm_tapping,
        "b_fwhm_wavemode_nm": tip_fwhm_wavemode,
        "b_rq_retention_ratio": tip_rq_retention,
        "b_profiles_tapping_nm": tip_profiles_tapping,
        "b_profiles_wavemode_nm": tip_profiles_wavemode,
        # Sweep C 2D phase diagram
        "c_v_grid_um_s": np.array(v_grid_um_s, dtype=np.float64),
        "c_ki_grid_inv_s": np.array(ki_grid_inv_s, dtype=np.float64),
        "c_vk_rmse_nm": _mat_vk("tracking_rmse_nm"),
        "c_vk_tr_rmse_nm": _mat_vk("tr_rmse_nm"),
        "c_vk_parachuting_pct": _mat_vk("parachuting_pct"),
        "c_vk_peak_force_nN": _mat_vk("peak_force_p98_nN"),
        "c_vk_lag_px": _mat_vk("lag_px"),
        **cbf_profiles,
    }
    for mode in ("contact", "tapping", "wavemode"):
        for tag in ("const_speed", "cbf_predictive"):
            rows = cbf_by_mode[mode][tag]
            npz_payload[f"c_{mode}_{tag}_eff_speed_um_s"] = np.array([r["effective_speed_um_s"] for r in rows])
            npz_payload[f"c_{mode}_{tag}_rmse_nm"] = np.array([r["tracking_rmse_nm"] for r in rows])
            npz_payload[f"c_{mode}_{tag}_tr_rmse_nm"] = np.array([r["tr_rmse_nm"] for r in rows])
            npz_payload[f"c_{mode}_{tag}_para_pct"] = np.array([r["parachuting_pct"] for r in rows])
            npz_payload[f"c_{mode}_{tag}_fpk98_nN"] = np.array([r["peak_force_p98_nN"] for r in rows])

    # Build concise structured JSON summary
    summary: Dict[str, Any] = {
        "schema": "c2_07_parameter_sweeps_v1",
        "wall_time_s": wall_s,
        "workers_used": max_workers,
        "total_simulations": len(mech_tasks) * 3 + len(r_grid_nm) * 3 + len(grid_vk_tasks) + len(cbf_tasks),
        "sweep_a_mechanics": {
            "e_grid_gpa": e_grid_gpa,
            "w_grid_mj": w_grid_mj,
            "modulus_sweep_at_w50mJ": sweep_a_e1d,
            "adhesion_sweep_at_E3GPa": sweep_a_w1d,
            "highlights": {
                "wavemode_modulus_recovery_median_err_pct": float(
                    np.median([r["wavemode_e_rel_err_pct"] for r in sweep_a_e1d])
                ),
                "contact_indent_0.1GPa_to_100GPa_nm": [
                    float(sweep_a_e1d[0]["contact_delta_nm"]),
                    float(sweep_a_e1d[-1]["contact_delta_nm"]),
                ],
                "tapping_phase_0.1GPa_to_100GPa_deg": [
                    float(sweep_a_e1d[0]["tapping_phase_deg"]),
                    float(sweep_a_e1d[-1]["tapping_phase_deg"]),
                ],
                "wavemode_adhesion_10mJ_to_120mJ_nN": [
                    float(sweep_a_w1d[0]["wavemode_adhesion_nN"]),
                    float(sweep_a_w1d[-1]["wavemode_adhesion_nN"]),
                ],
            },
        },
        "sweep_b_tip_radius": {
            "r_tip_grid_nm": r_grid_nm,
            "nanoparticle_true_radius_nm": 12.0,
            "fwhm_true_nm": float(tip_rows[0]["fwhm_true_nm"]),
            "rows": [
                {
                    "r_tip_nm": r["r_tip_nm"],
                    "fwhm_analytic_nm": r["fwhm_analytic_nm"],
                    "rq_retention_ratio": r["rq_retention_ratio"],
                    "modes": r["modes"],
                }
                for r in tip_rows
            ],
            "highlights": {
                "fwhm_2nm_to_30nm_tapping_nm": [
                    float(tip_fwhm_tapping[0]),
                    float(tip_fwhm_tapping[-1]),
                ],
                "broadening_ratio_2nm_to_30nm": [
                    float(tip_fwhm_tapping[0] / tip_rows[0]["fwhm_true_nm"]),
                    float(tip_fwhm_tapping[-1] / tip_rows[0]["fwhm_true_nm"]),
                ],
                "rq_retention_2nm_to_30nm": [
                    float(tip_rq_retention[0]),
                    float(tip_rq_retention[-1]),
                ],
            },
        },
        "sweep_c_speed_gain_cbf": {
            "v_grid_um_s": v_grid_um_s,
            "ki_grid_inv_s": ki_grid_inv_s,
            "phase_diagram_highlights": {
                "max_parachuting_pct": float(np.max(npz_payload["c_vk_parachuting_pct"])),
                "min_rmse_nm": float(np.min(npz_payload["c_vk_rmse_nm"])),
                "max_rmse_nm": float(np.max(npz_payload["c_vk_rmse_nm"])),
                "parachuting_at_v40_ki500_pct": float(vk_map[(40.0, 500.0)]["parachuting_pct"]),
                "parachuting_at_v40_ki4000_pct": float(vk_map[(40.0, 4000.0)]["parachuting_pct"]),
                "rmse_at_v40_ki500_nm": float(vk_map[(40.0, 500.0)]["tracking_rmse_nm"]),
                "rmse_at_v40_ki4000_nm": float(vk_map[(40.0, 4000.0)]["tracking_rmse_nm"]),
            },
            "const_vs_cbf_by_mode": cbf_by_mode,
            "cbf_highlights_at_v40": {
                mode: {
                    "const_rmse_nm": cbf_by_mode[mode]["const_speed"][-1]["tracking_rmse_nm"],
                    "cbf_rmse_nm": cbf_by_mode[mode]["cbf_predictive"][-1]["tracking_rmse_nm"],
                    "const_para_pct": cbf_by_mode[mode]["const_speed"][-1]["parachuting_pct"],
                    "cbf_para_pct": cbf_by_mode[mode]["cbf_predictive"][-1]["parachuting_pct"],
                    "cbf_speedup_vs_2ums": cbf_by_mode[mode]["cbf_predictive"][-1]["speedup_vs_2ums"],
                    "const_fpk98_nN": cbf_by_mode[mode]["const_speed"][-1]["peak_force_p98_nN"],
                    "cbf_fpk98_nN": cbf_by_mode[mode]["cbf_predictive"][-1]["peak_force_p98_nN"],
                }
                for mode in ("contact", "tapping", "wavemode")
            },
        },
    }

    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(summary, indent=2))
    if output_npz is not None:
        output_npz.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(output_npz, **npz_payload)

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Core Physical Parameter & Scan-Setting Sensitivity Sweeps (Challenge 2.7)"
    )
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--out-json",
        type=str,
        default=str(_PKG_ROOT / "outputs" / "parameter_sweeps.json"),
    )
    parser.add_argument(
        "--out-npz",
        type=str,
        default=str(_PKG_ROOT / "outputs" / "parameter_sweeps.npz"),
    )
    args = parser.parse_args()

    res = run_parameter_sweeps(
        max_workers=args.workers,
        output_json=Path(args.out_json),
        output_npz=Path(args.out_npz),
    )
    ha = res["sweep_a_mechanics"]["highlights"]
    hb = res["sweep_b_tip_radius"]["highlights"]
    hc = res["sweep_c_speed_gain_cbf"]["cbf_highlights_at_v40"]
    print(
        f"[parameter_sweeps] wall={res['wall_time_s']:.2f}s | "
        f"{res['total_simulations']} sims @ {res['workers_used']} workers | "
        f"Sweep A: WM E* med err={ha['wavemode_modulus_recovery_median_err_pct']:.2f}%, "
        f"indent={ha['contact_indent_0.1GPa_to_100GPa_nm'][0]:.2f}->{ha['contact_indent_0.1GPa_to_100GPa_nm'][1]:.3f}nm, "
        f"adh={ha['wavemode_adhesion_10mJ_to_120mJ_nN'][0]:.2f}->{ha['wavemode_adhesion_10mJ_to_120mJ_nN'][1]:.2f}nN | "
        f"Sweep B: FWHM(2->30nm)={hb['fwhm_2nm_to_30nm_tapping_nm'][0]:.1f}->{hb['fwhm_2nm_to_30nm_tapping_nm'][1]:.1f}nm "
        f"({hb['broadening_ratio_2nm_to_30nm'][0]:.2f}x->{hb['broadening_ratio_2nm_to_30nm'][1]:.2f}x), "
        f"Rq ret={hb['rq_retention_2nm_to_30nm'][0]:.3f}->{hb['rq_retention_2nm_to_30nm'][1]:.3f} | "
        f"Sweep C @40um/s: tap RMSE {hc['tapping']['const_rmse_nm']:.2f}->{hc['tapping']['cbf_rmse_nm']:.2f}nm "
        f"(para {hc['tapping']['const_para_pct']:.1f}%->{hc['tapping']['cbf_para_pct']:.1f}%, {hc['tapping']['cbf_speedup_vs_2ums']:.2f}x)"
    )


if __name__ == "__main__":
    main()
