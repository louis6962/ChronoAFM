"""Physical Parameter Sensitivity & Diagnostic Sweep Suite for Challenge 2.7.

Systematically sweeps every major physical and instrument parameter in
``AFMDigitalTwin`` to quantitatively verify and demonstrate how specimen
mechanics and microscope settings shape measured AFM signals:

1. **Stiffness sweep (``E*``: 0.1 GPa -> 200 GPa):** Contact elastic indentation
   vs. tapping phase contrast, energy dissipation, and peak repulsive force.
2. **Adhesion sweep (``w``: 5 -> 300 mJ/m^2):** Pull-off force scaling
   (Hertz vs. DMT vs. JKR) and tapping attractive-to-repulsive transition.
3. **Tip radius & shape sweep (``R``: 3 -> 50 nm + blunted/double tip):**
   Geometric dilation broadening on nanoparticles and high-k PSD rolloff.
4. **Setpoint ratio sweep (``A_sp/A0``: 0.30 -> 0.88):** Attractive/repulsive
   branch transition, phase contrast inversion, peak force vs. tracking fidelity.
5. **PID gain sensitivity (``kp`` x ``ki`` 2D map):** Sluggish parachuting ->
   critically damped tracking -> underdamped overshoot/ringing boundary.
6. **Scan speed sweep (``1 -> 40 um/s``):** Monotonic parachuting onset on
   steep downward steps, trace-retrace RMSE growth, and linear lag scaling.
7. **Thermal drift & Z noise sweep:** Image shear/tilt and coherence loss.
8. **Force-distance & tapping APD spectroscopy + heterogeneous 2D polymer blend:**
   Full approach/retract hysteresis curves (Hertz/DMT/JKR + tapping bistability)
   and multi-channel ``ode_direct`` maps (height, phase, dissipation, peak force).

Saves structured ``outputs/sweeps_metrics.json`` and figure-ready arrays in
``outputs/sweeps_arrays.npz`` for downstream plotting and critic verification.
All physical quantities are in strict SI units internally.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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

from .nhf_loader import compute_2d_isotropic_psd, compute_trace_retrace_coherence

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


def _sweep_stiffness() -> Tuple[List[Dict[str, Any]], Dict[str, np.ndarray]]:
    """Sweep reduced Young's modulus E* from 0.1 GPa to 200 GPa (contact + tapping)."""
    moduli_gpa = [0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 200.0]
    tip_r = 15e-9
    f_sp = 40e-9
    w_adh = 0.05
    rows: List[Dict[str, Any]] = []
    raw_z_offsets: List[float] = []
    for e_gpa in moduli_gpa:
        e_pa = e_gpa * 1e9
        # Flat + 15 nm mesa sample to measure indentation & tapping contrast
        sample = Sample2D.step_grating(
            nx=96,
            ny=16,
            scan_size_x=1.0e-6,
            scan_size_y=0.2e-6,
            step_height=15e-9,
            n_periods=1,
            edge_width=15e-9,
            modulus=e_pa,
            adhesion=w_adh,
            viscosity=500.0,
        )
        # Contact mode (stable moderate-stiffness cantilever, 40 nN load)
        twin_c = AFMDigitalTwin(
            cantilever=CantileverParams(k=2.0, f0=75e3, Q=100.0),
            tip=TipParams(radius=tip_r),
            contact_model=ContactModelParams(model="dmt", viscoelastic_model="kelvin_voigt"),
            feedback=FeedbackParams(
                kp=0.15, ki=1200.0, bandwidth_hz=2000.0, piezo_damping=0.8, setpoint_force=f_sp
            ),
            scan=ScanParams(
                scan_speed=2e-6,
                trace_retrace=False,
                noise_floor_z=0.0,
                include_thermal_noise=False,
                include_tip_convolution=False,
                substeps_per_pixel=4,
            ),
        )
        res_c = twin_c.scan_2d(sample, mode="contact")
        sl = slice(16, 80)
        # Raw h - z_piezo includes constant cantilever deflection (-F_sp/k); track relative shift
        raw_offset_nm = float(np.mean(sample.height[:, sl] - res_c.trace_height[:, sl])) * 1e9
        raw_z_offsets.append(raw_offset_nm)
        # Analytical DMT elastic indentation delta = (9*(F + 2*pi*R*w)^2 / (16*R*E*^2))^(1/3)
        f_eff = f_sp + 2.0 * np.pi * tip_r * w_adh
        dmt_indent_nm = float(((9.0 * f_eff * f_eff) / (16.0 * tip_r * e_pa * e_pa)) ** (1.0 / 3.0)) * 1e9

        # Tapping mode (stiff 40 N/m cantilever)
        twin_t = AFMDigitalTwin(
            cantilever=CantileverParams(k=40.0, f0=300e3, Q=250.0, free_amplitude=20e-9),
            tip=TipParams(radius=10e-9),
            contact_model=ContactModelParams(model="dmt", viscoelastic_model="kelvin_voigt"),
            feedback=FeedbackParams(kp=0.3, ki=3500.0, bandwidth_hz=2500.0, setpoint_ratio=0.60),
            scan=ScanParams(
                scan_speed=2e-6,
                trace_retrace=False,
                noise_floor_z=0.0,
                include_thermal_noise=False,
                include_tip_convolution=False,
                substeps_per_pixel=2,
                tapping_solver="ode_envelope",
                envelope_settle_cycles=90,
                envelope_lut_points=140,
            ),
        )
        res_t = twin_t.scan_2d(sample, mode="tapping")
        phase_deg = float(np.mean(res_t.trace_phase[:, sl])) if res_t.trace_phase is not None else 0.0
        diss_ev = (
            float(np.mean(res_t.trace_dissipation[:, sl])) / 1.602176634e-19
            if res_t.trace_dissipation is not None
            else 0.0
        )
        f_peak_nN = (
            float(np.mean(res_t.trace_peak_force[:, sl])) * 1e9
            if res_t.trace_peak_force is not None
            else 0.0
        )
        rows.append(
            {
                "modulus_GPa": e_gpa,
                "contact_mean_indentation_nm": 0.0,  # filled relative to rigid 200 GPa reference below
                "contact_dmt_theory_indentation_nm": dmt_indent_nm,
                "tapping_mean_phase_deg": phase_deg,
                "tapping_mean_dissipation_eV": diss_ev,
                "tapping_mean_peak_force_nN": f_peak_nN,
            }
        )
    # Remove constant cantilever setpoint-deflection baseline using the stiffest 200 GPa reference
    ref_offset = raw_z_offsets[-1] - rows[-1]["contact_dmt_theory_indentation_nm"]
    for row, raw_off in zip(rows, raw_z_offsets):
        row["contact_mean_indentation_nm"] = float(raw_off - ref_offset)

    arrs = {
        "stiff_E_GPa": np.array([r["modulus_GPa"] for r in rows]),
        "stiff_indent_nm": np.array([r["contact_mean_indentation_nm"] for r in rows]),
        "stiff_indent_theory_nm": np.array([r["contact_dmt_theory_indentation_nm"] for r in rows]),
        "stiff_phase_deg": np.array([r["tapping_mean_phase_deg"] for r in rows]),
        "stiff_diss_eV": np.array([r["tapping_mean_dissipation_eV"] for r in rows]),
        "stiff_peak_force_nN": np.array([r["tapping_mean_peak_force_nN"] for r in rows]),
    }
    return rows, arrs


def _sweep_adhesion() -> Tuple[List[Dict[str, Any]], Dict[str, np.ndarray]]:
    """Sweep work of adhesion w from 5 to 300 mJ/m^2 (pull-off + tapping phase/dissipation)."""
    adhesions_mj = [5.0, 20.0, 50.0, 100.0, 180.0, 300.0]
    rows: List[Dict[str, Any]] = []
    for w_mj in adhesions_mj:
        w_si = w_mj * 1e-3
        sample = Sample2D(
            height=np.zeros((16, 64), dtype=np.float64),
            scan_size_x=0.5e-6,
            scan_size_y=0.125e-6,
            modulus=10e9,
            adhesion=w_si,
            viscosity=600.0,
            name=f"flat_w_{w_mj}",
        )
        tip = TipParams(radius=10e-9)
        cant = CantileverParams(k=40.0, f0=300e3, Q=250.0, free_amplitude=20e-9)
        # Contact force curve to measure DMT pull-off directly
        twin_fc = AFMDigitalTwin(
            cantilever=CantileverParams(k=2.0, f0=75e3, Q=100.0),
            tip=tip,
            contact_model=ContactModelParams(model="dmt", viscoelastic_model="none"),
            feedback=FeedbackParams(),
            scan=ScanParams(noise_floor_z=0.0, include_thermal_noise=False),
        )
        fc = twin_fc.force_curve(sample, x=32, y=8, mode="contact", n_points=180)
        dmt_theory_nN = 2.0 * np.pi * tip.radius * w_si * 1e9

        # Tapping scan
        twin_t = AFMDigitalTwin(
            cantilever=cant,
            tip=tip,
            contact_model=ContactModelParams(model="dmt", viscoelastic_model="kelvin_voigt"),
            feedback=FeedbackParams(kp=0.3, ki=3000.0, bandwidth_hz=2500.0, setpoint_ratio=0.65),
            scan=ScanParams(
                scan_speed=2e-6,
                trace_retrace=False,
                noise_floor_z=0.0,
                include_thermal_noise=False,
                include_tip_convolution=False,
                substeps_per_pixel=2,
                tapping_solver="ode_envelope",
                envelope_settle_cycles=90,
                envelope_lut_points=140,
            ),
        )
        res_t = twin_t.scan_2d(sample, mode="tapping")
        sl = slice(10, 54)
        rows.append(
            {
                "adhesion_mJ_m2": w_mj,
                "pull_off_measured_nN": abs(float(fc.pull_off_force)) * 1e9,
                "pull_off_dmt_theory_nN": float(dmt_theory_nN),
                "tapping_phase_deg": float(np.mean(res_t.trace_phase[:, sl]))
                if res_t.trace_phase is not None
                else 0.0,
                "tapping_dissipation_eV": float(np.mean(res_t.trace_dissipation[:, sl]))
                / 1.602176634e-19
                if res_t.trace_dissipation is not None
                else 0.0,
                "tapping_min_force_nN": float(np.mean(res_t.trace_min_force[:, sl])) * 1e9
                if res_t.trace_min_force is not None
                else 0.0,
                "tapping_peak_force_nN": float(np.mean(res_t.trace_peak_force[:, sl])) * 1e9
                if res_t.trace_peak_force is not None
                else 0.0,
            }
        )
    arrs = {
        "adh_w_mJ_m2": np.array([r["adhesion_mJ_m2"] for r in rows]),
        "adh_pull_off_nN": np.array([r["pull_off_measured_nN"] for r in rows]),
        "adh_pull_off_theory_nN": np.array([r["pull_off_dmt_theory_nN"] for r in rows]),
        "adh_phase_deg": np.array([r["tapping_phase_deg"] for r in rows]),
        "adh_diss_eV": np.array([r["tapping_dissipation_eV"] for r in rows]),
    }
    return rows, arrs


def _sweep_tip_radius() -> Tuple[List[Dict[str, Any]], Dict[str, np.ndarray]]:
    """Sweep tip radius (3..50 nm) and blunted/double tip shapes on nanoparticles + rough Si."""
    np_sample = Sample2D.nanoparticles(
        nx=128, ny=128, scan_size_x=0.5e-6, scan_size_y=0.5e-6, n_particles=12, seed=7
    )
    rough_sample = Sample2D.rough_surface(
        nx=128, ny=128, scan_size_x=0.5e-6, scan_size_y=0.5e-6, rq=2.0e-9, cutoff_wavelength=25e-9, seed=11
    )
    configs = [
        ("R=3nm", TipParams(radius=3e-9, shape="parabolic")),
        ("R=6nm", TipParams(radius=6e-9, shape="parabolic")),
        ("R=10nm", TipParams(radius=10e-9, shape="parabolic")),
        ("R=20nm", TipParams(radius=20e-9, shape="parabolic")),
        ("R=35nm", TipParams(radius=35e-9, shape="parabolic")),
        ("R=50nm", TipParams(radius=50e-9, shape="parabolic")),
        ("blunted_25nm", TipParams(radius=10e-9, shape="blunted", flat_radius=25e-9)),
        (
            "double_tip",
            TipParams(
                radius=10e-9,
                shape="double",
                double_tip_offset_xy=(28e-9, 0.0),
                double_tip_dz=3e-9,
                double_tip_radius=12e-9,
            ),
        ),
    ]
    rows: List[Dict[str, Any]] = []
    saved_profiles: Dict[str, np.ndarray] = {
        "tip_np_true_height_m": np_sample.height.astype(np.float32)
    }
    true_area_frac = float(np.mean(np_sample.height > 2e-9))

    for label, tip in configs:
        twin = AFMDigitalTwin(
            cantilever=CantileverParams(k=40.0, f0=300e3, Q=250.0, free_amplitude=20e-9),
            tip=tip,
            feedback=FeedbackParams(kp=0.5, ki=6000.0, bandwidth_hz=4000.0, setpoint_ratio=0.65),
            scan=ScanParams(
                scan_speed=2e-6,
                trace_retrace=False,
                noise_floor_z=0.0,
                include_thermal_noise=False,
                include_tip_convolution=True,
                substeps_per_pixel=2,
                tapping_solver="ode_envelope",
                envelope_settle_cycles=70,
                envelope_lut_points=120,
            ),
        )
        res_np = twin.scan_2d(np_sample, mode="tapping")
        h_conv = res_np.convolved_height if res_np.convolved_height is not None else res_np.trace_height
        dilation_rmse_nm = float(np.sqrt(np.mean((h_conv - np_sample.height) ** 2))) * 1e9
        meas_area_frac = float(np.mean(h_conv > 2e-9))
        broadening_ratio = meas_area_frac / max(true_area_frac, 1e-6)

        # Rough-surface PSD attenuation at high k (k > 60 / um)
        res_r = twin.scan_2d(rough_sample, mode="tapping")
        hr_conv = res_r.convolved_height if res_r.convolved_height is not None else res_r.trace_height
        k_t, p_t = compute_2d_isotropic_psd(rough_sample.height, dx_m=rough_sample.dx, n_bins=32)
        _, p_c = compute_2d_isotropic_psd(hr_conv, dx_m=rough_sample.dx, n_bins=32)
        hi = k_t >= 6.0e7
        high_k_ratio = float(np.mean(p_c[hi]) / max(float(np.mean(p_t[hi])), 1e-45))

        rows.append(
            {
                "label": label,
                "tip_radius_nm": tip.radius * 1e9,
                "shape": tip.shape,
                "nanoparticle_dilation_rmse_nm": dilation_rmse_nm,
                "apparent_area_broadening_ratio": broadening_ratio,
                "rough_rq_true_nm": float(np.std(rough_sample.height)) * 1e9,
                "rough_rq_convolved_nm": float(np.std(hr_conv)) * 1e9,
                "high_k_psd_retention": high_k_ratio,
            }
        )
        if label in ("R=6nm", "R=20nm", "R=50nm", "double_tip"):
            saved_profiles[f"tip_np_{label}_m"] = h_conv.astype(np.float32)

    return rows, saved_profiles


def _sweep_setpoint() -> Tuple[List[Dict[str, Any]], Dict[str, np.ndarray]]:
    """Sweep tapping setpoint ratio A_sp/A0 from 0.30 to 0.88 on polymer blend."""
    setpoints = [0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.88]
    sample = Sample2D.polymer_blend(nx=96, ny=32, seed=42)
    _, mod_map, _, _, _, _ = sample.as_fields()
    soft_mask = mod_map < 1.0e9
    stiff_mask = mod_map > 2.0e9

    rows: List[Dict[str, Any]] = []
    for sp in setpoints:
        twin = AFMDigitalTwin(
            cantilever=CantileverParams(k=40.0, f0=300e3, Q=250.0, free_amplitude=20e-9),
            tip=TipParams(radius=10e-9),
            contact_model=ContactModelParams(model="dmt", viscoelastic_model="kelvin_voigt"),
            feedback=FeedbackParams(kp=0.35, ki=4000.0, bandwidth_hz=2500.0, setpoint_ratio=sp),
            scan=ScanParams(
                scan_speed=2e-6,
                trace_retrace=True,
                noise_floor_z=0.05e-9,
                include_thermal_noise=True,
                include_tip_convolution=True,
                substeps_per_pixel=2,
                tapping_solver="ode_direct",
                ode_steps_per_cycle=24,
                cycles_per_substep=10,
            ),
        )
        res = twin.scan_2d(sample, mode="tapping")
        ref_h = res.convolved_height if res.convolved_height is not None else sample.height
        zf = res.trace_height - np.mean(res.trace_height)
        zb = res.retrace_height - np.mean(res.retrace_height)
        hr = ref_h - np.mean(ref_h)
        sl = slice(4, sample.nx - 4)
        track_rmse_nm = float(np.sqrt(np.mean((zf[:, sl] - hr[:, sl]) ** 2))) * 1e9
        tr_rmse_nm = float(np.sqrt(np.mean((zf[:, sl] - zb[:, sl]) ** 2))) * 1e9
        phase_soft = float(np.mean(res.trace_phase[soft_mask])) if res.trace_phase is not None else 0.0
        phase_stiff = float(np.mean(res.trace_phase[stiff_mask])) if res.trace_phase is not None else 0.0
        f_peak_nN = (
            float(np.percentile(res.trace_peak_force[:, sl], 95.0)) * 1e9
            if res.trace_peak_force is not None
            else 0.0
        )
        rows.append(
            {
                "setpoint_ratio": sp,
                "tracking_rmse_nm": track_rmse_nm,
                "trace_retrace_rmse_nm": tr_rmse_nm,
                "peak_force_p95_nN": f_peak_nN,
                "phase_soft_deg": phase_soft,
                "phase_stiff_deg": phase_stiff,
                "phase_contrast_deg": phase_stiff - phase_soft,
            }
        )
    arrs = {
        "sp_ratios": np.array([r["setpoint_ratio"] for r in rows]),
        "sp_track_rmse_nm": np.array([r["tracking_rmse_nm"] for r in rows]),
        "sp_peak_force_nN": np.array([r["peak_force_p95_nN"] for r in rows]),
        "sp_phase_contrast_deg": np.array([r["phase_contrast_deg"] for r in rows]),
    }
    return rows, arrs


def _sweep_scan_speed() -> Tuple[List[Dict[str, Any]], Dict[str, np.ndarray]]:
    """Sweep fast-scan velocity from 1 to 40 um/s on a 40 nm step grating (parachuting!)."""
    speeds_um_s = [1.0, 2.0, 4.0, 8.0, 15.0, 25.0, 40.0]
    sample = Sample2D.step_grating(
        nx=160,
        ny=16,
        scan_size_x=2.0e-6,
        scan_size_y=0.2e-6,
        step_height=40e-9,
        n_periods=2,
        edge_width=10e-9,
    )
    rows: List[Dict[str, Any]] = []
    trace_profiles: List[np.ndarray] = []
    retrace_profiles: List[np.ndarray] = []
    ref_profile: Optional[np.ndarray] = None

    for v_um in speeds_um_s:
        twin = AFMDigitalTwin(
            cantilever=CantileverParams(k=40.0, f0=300e3, Q=250.0, free_amplitude=20e-9),
            tip=TipParams(radius=10e-9),
            feedback=FeedbackParams(kp=0.25, ki=2200.0, bandwidth_hz=2000.0, setpoint_ratio=0.60),
            scan=ScanParams(
                scan_speed=v_um * 1e-6,
                trace_retrace=True,
                noise_floor_z=0.05e-9,
                include_thermal_noise=True,
                include_tip_convolution=True,
                substeps_per_pixel=4,
                tapping_solver="ode_envelope",
                envelope_settle_cycles=80,
                envelope_lut_points=140,
            ),
        )
        res = twin.scan_2d(sample, mode="tapping")
        ref_h = res.convolved_height if res.convolved_height is not None else sample.height
        if ref_profile is None:
            ref_profile = (ref_h[8] - np.min(ref_h[8])).astype(np.float32)

        zf = res.trace_height - np.mean(res.trace_height)
        zb = res.retrace_height - np.mean(res.retrace_height)
        hr = ref_h - np.mean(ref_h)
        sl = slice(8, sample.nx - 8)
        track_rmse_nm = float(np.sqrt(np.mean((zf[:, sl] - hr[:, sl]) ** 2))) * 1e9
        tr_rmse_nm = float(np.sqrt(np.mean((zf[:, sl] - zb[:, sl]) ** 2))) * 1e9
        para_frac = float(res.metadata.get("parachuting_fraction", 0.0))
        f_peak_nN = (
            float(np.percentile(res.trace_peak_force[:, sl], 98.0)) * 1e9
            if res.trace_peak_force is not None
            else 0.0
        )
        # Rising-edge overshoot vs falling-edge parachuting residual
        diff_line = zf[8] - hr[8]
        rows.append(
            {
                "scan_speed_um_s": v_um,
                "tracking_rmse_nm": track_rmse_nm,
                "trace_retrace_rmse_nm": tr_rmse_nm,
                "parachuting_fraction": para_frac,
                "max_parachuting_error_nm": float(np.max(diff_line[sl])) * 1e9,
                "peak_force_p98_nN": f_peak_nN,
            }
        )
        trace_profiles.append((res.trace_height[8] - np.min(ref_h[8])).astype(np.float32))
        retrace_profiles.append((res.retrace_height[8] - np.min(ref_h[8])).astype(np.float32))

    arrs = {
        "speed_um_s": np.array(speeds_um_s),
        "speed_x_m": np.linspace(0.0, sample.scan_size_x, sample.nx).astype(np.float32),
        "speed_true_profile_m": ref_profile if ref_profile is not None else np.zeros(sample.nx),
        "speed_trace_profiles_m": np.stack(trace_profiles, axis=0),
        "speed_retrace_profiles_m": np.stack(retrace_profiles, axis=0),
        "speed_track_rmse_nm": np.array([r["tracking_rmse_nm"] for r in rows]),
        "speed_tr_rmse_nm": np.array([r["trace_retrace_rmse_nm"] for r in rows]),
        "speed_para_frac": np.array([r["parachuting_fraction"] for r in rows]),
    }
    return rows, arrs


def _sweep_pid_grid() -> Tuple[List[Dict[str, Any]], Dict[str, np.ndarray]]:
    """2D PID gain grid (kp x ki) mapping sluggish -> optimal -> ringing regimes."""
    kp_vals = [0.05, 0.2, 0.5, 1.0, 2.0]
    ki_vals = [500.0, 1500.0, 4000.0, 10000.0, 20000.0]
    sample = Sample2D.step_grating(
        nx=128,
        ny=12,
        scan_size_x=1.5e-6,
        scan_size_y=0.15e-6,
        step_height=30e-9,
        n_periods=2,
        edge_width=10e-9,
    )
    rmse_grid = np.zeros((len(kp_vals), len(ki_vals)), dtype=np.float64)
    tr_grid = np.zeros_like(rmse_grid)
    overshoot_grid = np.zeros_like(rmse_grid)
    rows: List[Dict[str, Any]] = []

    for i, kp in enumerate(kp_vals):
        for j, ki in enumerate(ki_vals):
            twin = AFMDigitalTwin(
                cantilever=CantileverParams(k=40.0, f0=300e3, Q=250.0, free_amplitude=20e-9),
                tip=TipParams(radius=10e-9),
                feedback=FeedbackParams(kp=kp, ki=ki, bandwidth_hz=2200.0, setpoint_ratio=0.60),
                scan=ScanParams(
                    scan_speed=8.0e-6,
                    trace_retrace=True,
                    noise_floor_z=0.05e-9,
                    include_thermal_noise=False,
                    include_tip_convolution=True,
                    substeps_per_pixel=4,
                    tapping_solver="ode_envelope",
                    envelope_settle_cycles=70,
                    envelope_lut_points=120,
                ),
            )
            res = twin.scan_2d(sample, mode="tapping")
            ref_h = res.convolved_height if res.convolved_height is not None else sample.height
            zf = res.trace_height - np.mean(res.trace_height)
            zb = res.retrace_height - np.mean(res.retrace_height)
            hr = ref_h - np.mean(ref_h)
            sl = slice(8, sample.nx - 8)
            rmse_nm = min(float(np.sqrt(np.mean((zf[:, sl] - hr[:, sl]) ** 2))) * 1e9, 100.0)
            tr_nm = min(float(np.sqrt(np.mean((zf[:, sl] - zb[:, sl]) ** 2))) * 1e9, 100.0)
            overshoot_nm = min(
                float(np.max(zf[:, sl]) - np.max(hr[:, sl])) * 1e9,
                100.0,
            )
            rmse_grid[i, j] = rmse_nm
            tr_grid[i, j] = tr_nm
            overshoot_grid[i, j] = overshoot_nm
            rows.append(
                {
                    "kp": kp,
                    "ki_inv_s": ki,
                    "tracking_rmse_nm": rmse_nm,
                    "trace_retrace_rmse_nm": tr_nm,
                    "overshoot_nm": overshoot_nm,
                }
            )
    arrs = {
        "pid_kp_vals": np.array(kp_vals),
        "pid_ki_vals": np.array(ki_vals),
        "pid_rmse_grid_nm": rmse_grid,
        "pid_tr_grid_nm": tr_grid,
        "pid_overshoot_grid_nm": overshoot_grid,
    }
    return rows, arrs


def _sweep_drift_and_noise() -> Tuple[List[Dict[str, Any]], Dict[str, np.ndarray]]:
    """Sweep lateral/vertical thermal drift and Z readout noise floor."""
    sample = Sample2D.nanoparticles(nx=96, ny=96, scan_size_x=0.5e-6, scan_size_y=0.5e-6, seed=7)
    cases = [
        ("clean", (0.0, 0.0), 0.0, 0.02e-9),
        ("moderate_noise", (0.0, 0.0), 0.0, 0.25e-9),
        ("high_noise", (0.0, 0.0), 0.0, 0.80e-9),
        ("lateral_drift_2nm_s", (2.0e-9, 1.0e-9), 0.0, 0.05e-9),
        ("lateral_drift_5nm_s", (5.0e-9, 2.5e-9), 0.0, 0.05e-9),
        ("vertical_drift_1nm_s", (0.0, 0.0), 1.0e-9, 0.05e-9),
    ]
    rows: List[Dict[str, Any]] = []
    for label, d_xy, d_z, noise in cases:
        twin = AFMDigitalTwin(
            cantilever=CantileverParams(k=40.0, f0=300e3, Q=250.0, free_amplitude=20e-9),
            tip=TipParams(radius=10e-9),
            feedback=FeedbackParams(kp=0.20, ki=2200.0, bandwidth_hz=2500.0, setpoint_ratio=0.65),
            scan=ScanParams(
                scan_speed=2e-6,
                trace_retrace=True,
                drift_rate_xy=d_xy,
                drift_rate_z=d_z,
                noise_floor_z=noise,
                include_thermal_noise=True,
                include_tip_convolution=True,
                substeps_per_pixel=4,
                tapping_solver="ode_envelope",
                envelope_settle_cycles=80,
                envelope_lut_points=130,
            ),
        )
        res = twin.scan_2d(sample, mode="tapping")
        ref_h = res.convolved_height if res.convolved_height is not None else sample.height
        zf = res.trace_height - np.mean(res.trace_height)
        zb = res.retrace_height - np.mean(res.retrace_height)
        hr = ref_h - np.mean(ref_h)
        rmse_nm = float(np.sqrt(np.mean((zf - hr) ** 2))) * 1e9
        tr_nm = float(np.sqrt(np.mean((zf - zb) ** 2))) * 1e9
        _, g2, _ = compute_trace_retrace_coherence(zf, zb, dx_m=sample.dx, nperseg=64)
        rows.append(
            {
                "case": label,
                "drift_rate_xy_nm_s": [d_xy[0] * 1e9, d_xy[1] * 1e9],
                "drift_rate_z_nm_s": d_z * 1e9,
                "noise_floor_z_nm": noise * 1e9,
                "tracking_rmse_nm": rmse_nm,
                "trace_retrace_rmse_nm": tr_nm,
                "mean_coherence": float(np.mean(g2)),
            }
        )
    return rows, {}


def _sweep_spectroscopy_and_polymer_map() -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    """Generate publication force-distance curves (Hertz/DMT/JKR + tapping bistability)
    and full 2D heterogeneous polymer-blend multi-channel ``ode_direct`` maps.
    """
    arrs: Dict[str, np.ndarray] = {}
    summary: Dict[str, Any] = {"contact_models": {}, "tapping_apd": {}}

    flat = Sample2D(
        height=np.zeros((8, 8), dtype=np.float64),
        scan_size_x=100e-9,
        scan_size_y=100e-9,
        modulus=5.0e9,
        adhesion=0.08,
        viscosity=500.0,
    )
    for model_name in ("hertz", "dmt", "jkr"):
        twin = AFMDigitalTwin(
            cantilever=CantileverParams(k=2.0, f0=75e3, Q=100.0),
            tip=TipParams(radius=15e-9),
            contact_model=ContactModelParams(model=model_name, viscoelastic_model="none"),
            scan=ScanParams(noise_floor_z=0.0, include_thermal_noise=False),
        )
        fc = twin.force_curve(flat, x=4, y=4, mode="contact", n_points=200)
        summary["contact_models"][model_name] = {
            "pull_off_force_nN": abs(float(fc.pull_off_force)) * 1e9,
            "snap_in_distance_nm": float(fc.snap_in_distance) * 1e9,
            "hysteresis_energy_eV": float(fc.hysteresis_energy) / 1.602176634e-19,
        }
        arrs[f"fc_{model_name}_z_app_m"] = fc.z_approach.astype(np.float32)
        arrs[f"fc_{model_name}_f_app_n"] = fc.force_approach.astype(np.float32)
        arrs[f"fc_{model_name}_z_ret_m"] = fc.z_retract.astype(np.float32)
        arrs[f"fc_{model_name}_f_ret_n"] = fc.force_retract.astype(np.float32)

    # Tapping APD curves showing attractive/repulsive bistability on soft vs stiff substrate
    for label, e_pa, w_si in (("stiff_100GPa", 100e9, 0.08), ("soft_0p2GPa", 0.2e9, 0.12)):
        s_mat = Sample2D(
            height=np.zeros((8, 8), dtype=np.float64),
            scan_size_x=100e-9,
            scan_size_y=100e-9,
            modulus=e_pa,
            adhesion=w_si,
            viscosity=1500.0,
        )
        twin_t = AFMDigitalTwin(
            cantilever=CantileverParams(k=40.0, f0=300e3, Q=250.0, free_amplitude=20e-9),
            tip=TipParams(radius=10e-9),
            contact_model=ContactModelParams(model="dmt", viscoelastic_model="kelvin_voigt"),
            scan=ScanParams(noise_floor_z=0.0, include_thermal_noise=False, ode_steps_per_cycle=32),
        )
        fc_t = twin_t.force_curve(s_mat, x=4, y=4, mode="tapping", n_points=140)
        summary["tapping_apd"][label] = {
            "max_peak_force_nN": float(np.max(fc_t.peak_force_approach)) * 1e9
            if fc_t.peak_force_approach is not None
            else 0.0,
            "phase_min_deg": float(np.min(fc_t.phase_approach))
            if fc_t.phase_approach is not None
            else 0.0,
            "phase_max_deg": float(np.max(fc_t.phase_approach))
            if fc_t.phase_approach is not None
            else 0.0,
        }
        arrs[f"apd_{label}_z_app_m"] = fc_t.z_approach.astype(np.float32)
        arrs[f"apd_{label}_z_ret_m"] = fc_t.z_retract.astype(np.float32)
        if fc_t.amplitude_approach is not None:
            arrs[f"apd_{label}_amp_app_m"] = fc_t.amplitude_approach.astype(np.float32)
            arrs[f"apd_{label}_amp_ret_m"] = fc_t.amplitude_retract.astype(np.float32)
        if fc_t.phase_approach is not None:
            arrs[f"apd_{label}_phase_app_deg"] = fc_t.phase_approach.astype(np.float32)
            arrs[f"apd_{label}_phase_ret_deg"] = fc_t.phase_retract.astype(np.float32)

    # Full 2D heterogeneous polymer blend (PS matrix 3 GPa / LDPE soft domains 0.15 GPa)
    poly = Sample2D.polymer_blend(nx=96, ny=96, seed=42)
    twin_poly = AFMDigitalTwin(
        cantilever=CantileverParams(k=40.0, f0=300e3, Q=250.0, free_amplitude=20e-9),
        tip=TipParams(radius=10e-9),
        contact_model=ContactModelParams(model="dmt", viscoelastic_model="kelvin_voigt"),
        feedback=FeedbackParams(kp=0.35, ki=4000.0, bandwidth_hz=2500.0, setpoint_ratio=0.55),
        scan=ScanParams(
            scan_speed=2e-6,
            trace_retrace=True,
            noise_floor_z=0.05e-9,
            include_thermal_noise=True,
            include_tip_convolution=True,
            substeps_per_pixel=2,
            tapping_solver="ode_direct",
            ode_steps_per_cycle=24,
            cycles_per_substep=10,
        ),
    )
    res_poly = twin_poly.scan_2d(poly, mode="tapping")
    _, mod_map, _, _, _, _ = poly.as_fields()
    soft = mod_map < 1.0e9
    stiff = mod_map > 2.0e9
    summary["polymer_blend_2d"] = {
        "shape": list(poly.shape),
        "wall_time_s": float(res_poly.metadata.get("wall_time_s", 0.0)),
        "pixels_per_s": float(res_poly.metadata.get("pixels_per_s", 0.0)),
        "phase_soft_deg": float(np.mean(res_poly.trace_phase[soft])) if res_poly.trace_phase is not None else 0.0,
        "phase_stiff_deg": float(np.mean(res_poly.trace_phase[stiff])) if res_poly.trace_phase is not None else 0.0,
        "dissipation_soft_eV": float(np.mean(res_poly.trace_dissipation[soft])) / 1.602176634e-19
        if res_poly.trace_dissipation is not None
        else 0.0,
        "dissipation_stiff_eV": float(np.mean(res_poly.trace_dissipation[stiff])) / 1.602176634e-19
        if res_poly.trace_dissipation is not None
        else 0.0,
    }
    arrs["poly_true_height_m"] = poly.height.astype(np.float32)
    arrs["poly_true_modulus_pa"] = mod_map.astype(np.float32)
    arrs["poly_trace_height_m"] = res_poly.trace_height.astype(np.float32)
    if res_poly.trace_phase is not None:
        arrs["poly_trace_phase_deg"] = res_poly.trace_phase.astype(np.float32)
    if res_poly.trace_dissipation is not None:
        arrs["poly_trace_dissipation_j"] = res_poly.trace_dissipation.astype(np.float32)
    if res_poly.trace_peak_force is not None:
        arrs["poly_trace_peak_force_n"] = res_poly.trace_peak_force.astype(np.float32)

    return summary, arrs


def _sweep_coupled_invariants() -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    """Coupled deterministic grid + Monte Carlo physical-invariant audit & solver parity.

    Tests joint variations of ``(mode, scan_speed, tip_radius, E*, adhesion, friction,
    setpoint, ki)`` asserting:
      1. Zero NaNs / Infs across all output channels
      2. Finite bounded tip-sample forces
      3. Non-negative energy dissipation (``E_diss >= -1e-22 J``)
      4. Causal opposite-sign trace/retrace slope-error correlation
      5. Float64 ``ode_direct`` vs fast ``ode_envelope`` numerical parity
    """
    rng = np.random.default_rng(2026)
    n_cases = 24
    nan_failures = 0
    neg_diss_failures = 0
    causal_sign_passes = 0
    causal_sign_total = 0
    max_force_seen_nN = 0.0
    case_records: List[Dict[str, Any]] = []

    for idx in range(n_cases):
        mode = "contact" if idx < 10 else "tapping"
        v_scan = float(10.0 ** rng.uniform(np.log10(1.0e-6), np.log10(20.0e-6)))
        tip_r = float(rng.uniform(4e-9, 30e-9))
        e_star = float(10.0 ** rng.uniform(np.log10(0.3e9), np.log10(150e9)))
        w_adh = float(rng.uniform(0.01, 0.16))
        mu_fric = float(rng.uniform(0.05, 0.6))
        sp_ratio = float(rng.uniform(0.45, 0.80))
        ki_val = float(rng.uniform(1000.0, 3500.0))

        sample = Sample2D.step_grating(
            nx=64,
            ny=8,
            scan_size_x=1.0e-6,
            scan_size_y=0.125e-6,
            step_height=20e-9,
            n_periods=2,
            edge_width=12e-9,
            modulus=e_star,
            adhesion=w_adh,
            viscosity=400.0,
        )
        sample.friction_coeff = mu_fric
        cant = (
            CantileverParams(k=2.0, f0=75e3, Q=100.0)
            if mode == "contact"
            else CantileverParams(k=40.0, f0=300e3, Q=250.0, free_amplitude=20e-9)
        )
        fb = FeedbackParams(
            kp=0.2,
            ki=ki_val,
            bandwidth_hz=2200.0,
            setpoint_force=5e-9,
            setpoint_ratio=sp_ratio,
        )
        twin = AFMDigitalTwin(
            cantilever=cant,
            tip=TipParams(radius=tip_r),
            contact_model=ContactModelParams(model="dmt", viscoelastic_model="kelvin_voigt"),
            feedback=fb,
            scan=ScanParams(
                scan_speed=v_scan,
                trace_retrace=True,
                noise_floor_z=0.02e-9,
                include_thermal_noise=False,
                include_tip_convolution=True,
                substeps_per_pixel=3,
                tapping_solver="ode_envelope",
                envelope_settle_cycles=70,
                envelope_lut_points=120,
            ),
        )
        res = twin.scan_2d(sample, mode=mode)
        channels = [res.trace_height, res.retrace_height, res.trace_error, res.retrace_error]
        if res.trace_peak_force is not None:
            channels.append(res.trace_peak_force)
            max_force_seen_nN = max(max_force_seen_nN, float(np.nanmax(res.trace_peak_force)) * 1e9)
        if res.trace_dissipation is not None:
            channels.append(res.trace_dissipation)
            if float(np.nanmin(res.trace_dissipation)) < -1e-22:
                neg_diss_failures += 1
        if any(c is None or not np.all(np.isfinite(c)) for c in channels):
            nan_failures += 1

        # Causal slope-error sign check on interior
        sl = slice(4, sample.nx - 5)
        dzf = np.diff(res.trace_height, axis=1)[:, sl]
        dzb = np.diff(res.retrace_height, axis=1)[:, sl]
        ef = res.trace_error[:, :-1][:, sl]
        eb = res.retrace_error[:, :-1][:, sl]
        rf = float(np.corrcoef(dzf.ravel(), ef.ravel())[0, 1])
        rb = float(np.corrcoef(dzb.ravel(), eb.ravel())[0, 1])
        causal_sign_total += 1
        if rf * rb < 0.0:
            causal_sign_passes += 1

        case_records.append(
            {
                "case_id": idx,
                "mode": mode,
                "scan_speed_um_s": v_scan * 1e6,
                "tip_radius_nm": tip_r * 1e9,
                "modulus_GPa": e_star * 1e-9,
                "adhesion_mJ_m2": w_adh * 1e3,
                "corr_dzdx_err_fwd": rf,
                "corr_dzdx_err_bwd": rb,
                "opposite_sign_pass": bool(rf * rb < 0.0),
            }
        )

    # Direct Float64 RK4 (ode_direct) vs fast ode_envelope numerical parity check
    parity_sample = Sample2D.step_grating(
        nx=64, ny=8, scan_size_x=1.0e-6, scan_size_y=0.125e-6, step_height=20e-9, n_periods=1
    )
    common_cant = CantileverParams(k=40.0, f0=300e3, Q=250.0, free_amplitude=20e-9)
    common_fb = FeedbackParams(kp=0.25, ki=2500.0, bandwidth_hz=2500.0, setpoint_ratio=0.60)
    common_tip = TipParams(radius=10e-9)
    res_dir = AFMDigitalTwin(
        cantilever=common_cant,
        tip=common_tip,
        feedback=common_fb,
        scan=ScanParams(
            scan_speed=2e-6,
            trace_retrace=True,
            noise_floor_z=0.0,
            include_thermal_noise=False,
            substeps_per_pixel=2,
            tapping_solver="ode_direct",
            ode_steps_per_cycle=32,
            cycles_per_substep=14,
        ),
    ).scan_2d(parity_sample, mode="tapping")
    res_env = AFMDigitalTwin(
        cantilever=common_cant,
        tip=common_tip,
        feedback=common_fb,
        scan=ScanParams(
            scan_speed=2e-6,
            trace_retrace=True,
            noise_floor_z=0.0,
            include_thermal_noise=False,
            substeps_per_pixel=2,
            tapping_solver="ode_envelope",
            ode_steps_per_cycle=32,
            envelope_settle_cycles=120,
            envelope_lut_points=200,
        ),
    ).scan_2d(parity_sample, mode="tapping")

    sl = slice(6, parity_sample.nx - 6)
    z_dir = res_dir.trace_height[:, sl] - np.mean(res_dir.trace_height[:, sl])
    z_env = res_env.trace_height[:, sl] - np.mean(res_env.trace_height[:, sl])
    height_l2_nm = float(np.sqrt(np.mean((z_dir - z_env) ** 2))) * 1e9
    height_l1_nm = float(np.mean(np.abs(z_dir - z_env))) * 1e9
    phase_l1_deg = (
        float(np.mean(np.abs(res_dir.trace_phase[:, sl] - res_env.trace_phase[:, sl])))
        if (res_dir.trace_phase is not None and res_env.trace_phase is not None)
        else 0.0
    )

    summary = {
        "n_coupled_cases": n_cases,
        "nan_or_inf_failures": nan_failures,
        "negative_dissipation_failures": neg_diss_failures,
        "causal_opposite_sign_passes": causal_sign_passes,
        "causal_opposite_sign_total": causal_sign_total,
        "max_peak_force_seen_nN": max_force_seen_nN,
        "ode_direct_vs_envelope_parity": {
            "height_l2_nm": height_l2_nm,
            "height_l1_nm": height_l1_nm,
            "phase_l1_deg": phase_l1_deg,
            "direct_px_s": float(res_dir.metadata.get("pixels_per_s", 0.0)),
            "envelope_px_s": float(res_env.metadata.get("pixels_per_s", 0.0)),
            "speedup_ratio": float(
                res_env.metadata.get("pixels_per_s", 0.0)
                / max(res_dir.metadata.get("pixels_per_s", 1e-9), 1e-9)
            ),
        },
        "cases": case_records,
    }
    return summary, {}


def _run_named_sweep(name: str) -> Tuple[str, Any, Dict[str, np.ndarray]]:
    dispatch = {
        "stiffness": _sweep_stiffness,
        "adhesion": _sweep_adhesion,
        "tip_radius": _sweep_tip_radius,
        "setpoint": _sweep_setpoint,
        "scan_speed": _sweep_scan_speed,
        "pid_grid": _sweep_pid_grid,
        "drift_and_noise": _sweep_drift_and_noise,
        "spectroscopy_and_polymer": _sweep_spectroscopy_and_polymer_map,
        "coupled_invariants": _sweep_coupled_invariants,
    }
    res, arrs = dispatch[name]()
    return name, res, arrs


def run_all_sweeps(
    output_json: Optional[Path] = None,
    output_npz: Optional[Path] = None,
    max_workers: int = 4,
) -> Dict[str, Any]:
    """Execute all 9 physical sensitivity & coupled-invariant sweeps in parallel."""
    t0 = time.perf_counter()
    names = [
        "stiffness",
        "adhesion",
        "tip_radius",
        "setpoint",
        "scan_speed",
        "pid_grid",
        "drift_and_noise",
        "spectroscopy_and_polymer",
        "coupled_invariants",
    ]
    report: Dict[str, Any] = {"disclosed_libraries": ["numpy", "scipy"], "sweeps": {}}
    all_arrays: Dict[str, np.ndarray] = {}

    with concurrent.futures.ProcessPoolExecutor(max_workers=min(max_workers, len(names))) as ex:
        for name, res, arrs in ex.map(_run_named_sweep, names):
            report["sweeps"][name] = res
            all_arrays.update(arrs)

    report["total_wall_time_s"] = float(time.perf_counter() - t0)
    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(report, indent=2))
    if output_npz is not None:
        output_npz.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(output_npz, **all_arrays)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run AFM Digital Twin physical sensitivity sweeps.")
    root_out = Path(__file__).resolve().parents[2] / "outputs"
    parser.add_argument("--output-json", type=Path, default=root_out / "sweeps_metrics.json")
    parser.add_argument("--output-npz", type=Path, default=root_out / "sweeps_arrays.npz")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    rep = run_all_sweeps(
        output_json=args.output_json,
        output_npz=args.output_npz,
        max_workers=args.workers,
    )
    print(f"All 8 physical sensitivity sweeps completed in {rep['total_wall_time_s']:.1f} s.")
    for k, v in rep["sweeps"].items():
        n = len(v) if isinstance(v, list) else len(v.keys())
        print(f"  {k:26s}: {n} entries")


if __name__ == "__main__":
    main()
