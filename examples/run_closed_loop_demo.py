#!/usr/bin/env python3
"""1-Command Unbroken 5-Stage Hero Demo of ``ClosedLoopAFMTwin`` on ONE Real ``.nhf`` Wafer.

Executes ONE unbroken scientific closed loop on a single real Nanosurf DriveAFM
silicon roughness wafer (default ``Albert_A_1.nhf``; use ``--holdout-diana`` for
the held-out Diana operator split, or ``--synthetic`` / automatic fallback when
the optional ``.nhf`` dataset is not downloaded locally):

    Stage 1: identify()      -- 32-line time-reversal SysID + creep + FPGA K_I^(V)
    Stage 2: invert()        -- 2D zero-phase inversion -> wafer h_hat + 1-gamma^2_TR
    Stage 3: design_probe()  -- D-optimal wear-capped (F_max <= 20 nN) FIM active probe
    Stage 4: certify()       -- Pre-flight MC risk rollout (contact-mode CBF stress test
                                on h_hat augmented with synthetic 4 nm terrace + 4 nm defect)
    Stage 5: scan() + IFT    -- Causal Asymmetric CBF Z-pre-shaping + exact IFT diff_twin
                                on that augmented wafer (saves outputs/hero_closed_loop_nhf.npz)

Usage:
    python challenges/c2_07_afm_digital_twin/examples/run_closed_loop_demo.py
    python challenges/c2_07_afm_digital_twin/examples/run_closed_loop_demo.py --synthetic
"""

from __future__ import annotations

import os

for _var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ.setdefault(_var, "1")
os.environ.setdefault("NUMBA_THREADING_LAYER", "workqueue")
os.environ.setdefault("NUMBA_NUM_THREADS", "2")

import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

CHALLENGE_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = CHALLENGE_DIR / "src"
for _p in (str(CHALLENGE_DIR), str(SRC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from afm_twin import (
    AFMDigitalTwin,
    CBFControlParams,
    CantileverParams,
    ClosedLoopAFMTwin,
    FeedbackParams,
    Sample2D,
    ScanParams,
    TipParams,
)
from validation.active_probe_fim import default_rigid_si_actions
from validation.nhf_loader import DEFAULT_NHF_DIR, NHFScan, NHFScanMetadata, load_nhf_scan


def _make_synthetic_driveafm_scan(ny: int = 128, nx: int = 256, seed: int = 42) -> NHFScan:
    """Synthesize a DriveAFM-like silicon roughness scan when local `.nhf` data is absent."""
    dx = 2.0e-9
    dy = 2.0e-9
    sx = nx * dx
    sy = ny * dy
    rng = np.random.default_rng(seed)
    kx = 2.0 * np.pi * np.fft.fftfreq(nx, d=dx)
    ky = 2.0 * np.pi * np.fft.fftfreq(ny, d=dy)
    k2 = kx[None, :] ** 2 + ky[:, None] ** 2
    corr_len = 8.0e-9
    filt = np.exp(-0.25 * (corr_len**2) * k2)
    h = np.fft.ifft2(np.fft.fft2(rng.standard_normal((ny, nx))) * filt).real
    h = (h / max(float(np.std(h)), 1e-12)) * 0.35e-9

    sample = Sample2D(
        height=h,
        scan_size_x=sx,
        scan_size_y=sy,
        modulus=130.0e9,
        adhesion=0.05,
        viscosity=200.0,
        name="synthetic_silicon_wafer",
    )
    tw = AFMDigitalTwin.nanosurf_driveafm()
    fb = FeedbackParams(
        kp=0.0,
        ki=1200.0,
        bandwidth_hz=2500.0,
        piezo_order=1,
        creep_alpha=0.12,
        creep_tau=0.008,
        setpoint_force=0.5e-9,
    )
    sc = ScanParams(
        scan_speed=4.0e-6,
        trace_retrace=True,
        noise_floor_z=0.04e-9,
        include_thermal_noise=True,
        include_tip_convolution=True,
        midpoint_sampling=True,
        substeps_per_pixel=2,
        seed=seed,
    )
    res = tw.scan_2d(sample, mode="contact", feedback=fb, scan_params=sc)
    meta = NHFScanMetadata(
        filename="synthetic_driveafm_wafer.nhf",
        filepath="synthetic://driveafm_wafer",
        operator="Synthetic",
        condition="A",
        scan_index=1,
        item_name="synthetic_wafer",
        measurement_name="synthetic_driveafm",
        measurement_mode="WaveMode",
        probe_model="WM0.3PTD",
        created_utc="2026-01-01T00:00:00Z",
        nx=nx,
        ny=ny,
        scan_size_x_m=sx,
        scan_size_y_m=sy,
        pixel_pitch_x_m=dx,
        pixel_pitch_y_m=dy,
        line_rate_hz=2.0,
        scan_speed_m_s=4.0e-6,
        overscan_pct=0.0,
        rotation_deg=0.0,
        spring_constant_n_m=0.335,
        resonance_freq_hz=352e3,
        q_factor=60.0,
        deflection_sensitivity_m_v=50e-9,
        nominal_tip_radius_m=10e-9,
        pid_gains=(0.0, 1200.0, 0.0),
        setpoint_v=0.03,
        setpoint_force_n=0.5e-9,
        wavemode_freq_hz=10e3,
        wavemode_amplitude_v=0.28,
    )
    return NHFScan(
        meta=meta,
        trace_height_m=res.trace_height,
        retrace_height_m=res.retrace_height if res.retrace_height is not None else res.trace_height.copy(),
    )


def _build_real_wafer_hero_sample(
    h_zero_phase_m: np.ndarray,
    dx_m: float,
    dy_m: float,
    *,
    ny: int = 64,
    nx: int = 128,
    terrace_height_m: float = 4.0e-9,
    defect_height_m: float = 4.0e-9,
) -> tuple[Sample2D, np.ndarray]:
    """Extract a central real inverted `.nhf` silicon patch + localized 4 nm nanoscale
    terrace & unmemorized mid-frame defect (preserving exact real pixel pitch dx/dy)."""
    h_ny, h_nx = h_zero_phase_m.shape
    y0 = max((h_ny - ny) // 2, 0)
    x0 = max((h_nx - nx) // 2, 0)
    patch = np.ascontiguousarray(h_zero_phase_m[y0 : y0 + ny, x0 : x0 + nx], dtype=np.float64)
    patch = patch - float(np.median(patch))

    # Add a clean 4 nm Si atomic-step terrace (cols 32..76) + an unmemorized mid-frame
    # 4 nm nanoscale island defect (rows 34..50, cols 88..108) directly on the real wafer!
    xx = np.arange(nx, dtype=np.float64)
    terrace_1d = terrace_height_m * (
        0.5 * (1.0 + np.tanh((xx - 32.0) / 0.85)) - 0.5 * (1.0 + np.tanh((xx - 76.0) / 0.85))
    )
    h_hero = patch + terrace_1d[None, :]

    yy = np.arange(ny, dtype=np.float64)
    def_x = 0.5 * (1.0 + np.tanh((xx - 90.0) / 0.85)) - 0.5 * (1.0 + np.tanh((xx - 106.0) / 0.85))
    def_y = 0.5 * (1.0 + np.tanh((yy - 34.0) / 1.0)) - 0.5 * (1.0 + np.tanh((yy - 50.0) / 1.0))
    h_hero = h_hero + defect_height_m * np.outer(def_y, def_x)

    sample = Sample2D(
        height=h_hero,
        scan_size_x=float(nx) * dx_m,
        scan_size_y=float(ny) * dy_m,
        modulus=130.0e9,
        adhesion=0.05,
        viscosity=200.0,
        name="real_nhf_wafer_plus_4nm_terrace",
    )
    return sample, patch


def run_demo(
    nhf_path: Path,
    *,
    holdout_diana: bool = False,
    use_synthetic: bool = False,
    max_workers: int = 1,
    save_hero_npz: Path | None = None,
    json_out: Path | None = None,
) -> dict:
    if (not use_synthetic) and ("diana" in nhf_path.name.lower()) and (not holdout_diana):
        raise ValueError(
            "Held-out operator split requested without explicit flag: pass --holdout-diana "
            "to evaluate Diana_C_8.nhf, or use a development scan {Albert, Bob, Clara}."
        )

    t_total = time.perf_counter()
    if use_synthetic or not nhf_path.exists():
        if not use_synthetic:
            print(
                f"Note: {nhf_path.name} not found locally; running graceful --synthetic fallback."
            )
        scan = _make_synthetic_driveafm_scan()
        source_label = "synthetic DriveAFM wafer"
    else:
        scan = load_nhf_scan(nhf_path, load_aux_channels=True)
        source_label = nhf_path.name

    print(f"=== ClosedLoopAFMTwin Unbroken 5-Stage Hero Demo ({source_label}) ===")
    cl = ClosedLoopAFMTwin.nanosurf_driveafm()
    # Sync real cantilever/tip metadata from the .nhf scan header
    cl.twin.cantilever = replace(
        cl.twin.cantilever,
        k=float(scan.meta.spring_constant_n_m),
        f0=float(scan.meta.resonance_freq_hz),
        Q=float(scan.meta.q_factor),
    )
    cl.twin.tip = TipParams(radius=float(scan.meta.nominal_tip_radius_m))

    # ------------------------------------------------------------------
    # Stage 1: Online 32-Line Time-Reversal SysID + Creep + FPGA K_I^(V)
    # ------------------------------------------------------------------
    cal = cl.identify(
        scan.trace_height_m,
        scan.retrace_height_m,
        scan,
        max_lines=32,
        use_creep=True,
    )
    print(
        f"[Stage 1: identify]      {cal.wall_time_ms:5.1f} ms | "
        f"ki={cal.sysid.ki_inv_s:6.1f} 1/s, bw={cal.sysid.bandwidth_hz:6.0f} Hz, "
        f"creep_a={cal.sysid.creep_alpha:.3f}, "
        f"Bode RMSE={np.degrees(cal.sysid.phase_fit_rmse_rad):.2f} deg, "
        f"FPGA K_I^(V)={cal.fpga_ki_v_m_s_v:.4e} m/(s*V)"
    )

    # ------------------------------------------------------------------
    # Stage 2: Exact 2D Zero-Phase Inversion + 1-gamma^2_TR Health Spectrum
    # ------------------------------------------------------------------
    inv = cl.invert(scan.trace_height_m, scan.retrace_height_m, deconv_tip=False)
    print(
        f"[Stage 2: invert]        {inv.wall_time_ms:5.1f} ms | "
        f"raw T-R lag={inv.lag_tr_vs_rt_px:+.3f} px -> "
        f"zero-phase residual={inv.lag_symmetry_residual_px:.5f} px | "
        f"excess 1-g2_TR={inv.tr_symmetry.excess_tr_score:.4f} "
        f"(naive={inv.tr_symmetry.naive_tr_rmse_over_rq:.3f}, anomaly={inv.anomaly_detected})"
    )

    # ------------------------------------------------------------------
    # Stage 3: Fisher-Information D-Optimal Active Probe Synthesis (<=20 nN)
    # ------------------------------------------------------------------
    all_si = default_rigid_si_actions()
    demo_actions = [
        a
        for a in all_si
        if a.name in ("wm_topo_0.5nN_12ums", "wm_topo_hires_1nm_4ums", "wm_fc_20nN", "wm_fc_35nN")
    ]
    probe = cl.design_probe(
        f_max=20.0e-9,
        sample_class="rigid_si",
        actions=demo_actions,
        schedule_size=3,
        max_workers=max_workers,
    )
    print(
        f"[Stage 3: design_probe]  {probe.wall_time_s:5.2f} s  | "
        f"cond(J): {probe.passive_cond_jacobian:.2e} -> {probe.active_cond_jacobian:.1f} "
        f"({probe.cond_reduction_factor:,.0f}x) | "
        f"E* CRLB: {probe.passive_modulus_crlb_pct:.0f}% -> {probe.active_modulus_crlb_pct:.2f}% | "
        f"u*={probe.chosen_actions} (vetoed={len(probe.vetoed_unsafe_actions)})"
    )

    # ------------------------------------------------------------------
    # Stage 4: Pre-Flight Risk Certification ON THAT EXACT Real Wafer h_hat
    # ------------------------------------------------------------------
    hero_sample, raw_patch_m = _build_real_wafer_hero_sample(
        inv.height_zero_phase_m,
        dx_m=scan.meta.pixel_pitch_x_m,
        dy_m=scan.meta.pixel_pitch_y_m,
        ny=64,
        nx=128,
        terrace_height_m=4.0e-9,
        defect_height_m=4.0e-9,
    )
    # Use the exact real DriveAFM probe + Stage-1 identified feedback (ki, bw, creep)
    f_sp_real = max(float(scan.meta.setpoint_force_n), 0.5e-9)
    f_cap_n = 1.4e-9  # Gentle silicon nanomechanical peak-force wear cap (~3x F_sp)
    sigma_h = max(inv.estimated_noise_std_nm * 1e-9, 0.12e-9)

    cl_exec = ClosedLoopAFMTwin(
        twin=AFMDigitalTwin(
            cantilever=CantileverParams(
                k=float(scan.meta.spring_constant_n_m),
                f0=float(scan.meta.resonance_freq_hz),
                Q=float(scan.meta.q_factor),
            ),
            tip=TipParams(radius=float(scan.meta.nominal_tip_radius_m)),
            feedback=FeedbackParams(
                kp=0.20,
                ki=float(cal.sysid.ki_inv_s),
                bandwidth_hz=float(cal.sysid.bandwidth_hz),
                piezo_order=1,
                creep_alpha=float(cal.sysid.creep_alpha),
                creep_tau=float(cal.sysid.creep_tau_s),
                setpoint_force=f_sp_real,
            ),
            scan=ScanParams(
                scan_speed=1.5e-6,
                trace_retrace=True,
                noise_floor_z=float(cal.sysid.noise_floor_z_m),
                include_thermal_noise=True,
                include_tip_convolution=True,
                midpoint_sampling=True,
                substeps_per_pixel=8,
                seed=42,
            ),
        )
    )

    cbf_fast_cfg = CBFControlParams(
        controller_mode="const_fast",
        v_min=1.5e-6,
        v_max=24.0e-6,
        f_max=f_cap_n,
    )
    cbf_safe_cfg = CBFControlParams(
        controller_mode="cbf_preshaping",
        v_min=1.5e-6,
        v_max=24.0e-6,
        f_max=f_cap_n,
        alpha_down=0.45,
        alpha_up=0.45,
        beta_ff=0.85,
        sigma_gate=1.0e-9,
    )
    cbf_slow_cfg = CBFControlParams(
        controller_mode="const_slow",
        v_min=1.5e-6,
        v_max=1.5e-6,
        f_max=f_cap_n,
    )

    cert_fast = cl_exec.certify(hero_sample, sigma_h, cbf_fast_cfg, mode="contact", n_mc=4, seed=42)
    cert_cbf = cl_exec.certify(hero_sample, sigma_h, cbf_safe_cfg, mode="contact", n_mc=4, seed=42)
    print(
        f"[Stage 4: certify]       {cert_fast.wall_time_s + cert_cbf.wall_time_s:5.2f} s  | "
        f"Contact-mode CBF stress test on inverted wafer + synthetic 4 nm terrace/defect: "
        f"24 um/s fast -> {cert_fast.recommended_action} "
        f"(P_para={cert_fast.p_parachuting:.2f}, P_dmg={cert_fast.p_force_violation:.2f}, "
        f"p95F={cert_fast.p95_peak_force_nN:.2f} nN) | "
        f"CBF -> {cert_cbf.recommended_action} "
        f"(P_para={cert_cbf.p_parachuting:.2f}, P_dmg={cert_cbf.p_force_violation:.2f}, "
        f"p95F={cert_cbf.p95_peak_force_nN:.2f} nN)"
    )

    # ------------------------------------------------------------------
    # Stage 5: Causal Asymmetric CBF Z-Pre-Shaping + Exact IFT diff_twin
    # ------------------------------------------------------------------
    t5 = time.perf_counter()
    res_slow = cl_exec.scan(hero_sample, controls=cbf_slow_cfg, mode="contact", adaptive_cbf=True)
    res_fast = cl_exec.scan(hero_sample, controls=cbf_fast_cfg, mode="contact", adaptive_cbf=True)
    res_cbf = cl_exec.scan(hero_sample, controls=cbf_safe_cfg, mode="contact", adaptive_cbf=True)

    diff_out = cl_exec.scan(hero_sample, controls={"scan_speed": 10.0e-6}, differentiable=True)
    loss = (diff_out.trace_height ** 2).mean()
    loss.backward()
    t5_ms = (time.perf_counter() - t5) * 1e3

    slow_rmse = float(res_slow.metadata["tracking_rmse_vs_convolved"] * 1e9)
    fast_rmse = float(res_fast.metadata["tracking_rmse_vs_convolved"] * 1e9)
    cbf_rmse = float(res_cbf.metadata["tracking_rmse_vs_convolved"] * 1e9)
    fast_para = float(res_fast.metadata["parachuting_fraction"] * 100.0)
    cbf_para = float(res_cbf.metadata["parachuting_fraction"] * 100.0)
    cbf_spd = float(res_cbf.metadata["speedup_vs_vmin"])
    fast_fmax = float(res_fast.metadata["peak_force_max"] * 1e9)
    cbf_fmax = float(res_cbf.metadata["peak_force_max"] * 1e9)

    print(
        f"[Stage 5: scan + IFT]    {t5_ms:5.1f} ms | "
        f"Contact-mode CBF on inverted wafer + synthetic 4 nm terrace/defect: "
        f"Slow RMSE={slow_rmse:.3f} nm | "
        f"Fast 24 um/s RMSE={fast_rmse:.3f} nm (para={fast_para:.2f}%, Fmax={fast_fmax:.2f} nN) | "
        f"CBF={cbf_spd:.2f}x speed, RMSE={cbf_rmse:.3f} nm, para={cbf_para:.2f}%, Fmax={cbf_fmax:.2f} nN | "
        f"IFT diff_twin backward OK"
    )

    total_s = time.perf_counter() - t_total
    print(f"=== Completed unbroken 5-stage hero loop cleanly in {total_s:.2f} s ===")

    receipt = {
        "nhf_file": scan.meta.filename,
        "operator": scan.meta.operator,
        "holdout_diana": holdout_diana,
        "synthetic_fallback": bool(use_synthetic or not nhf_path.exists()),
        "stage4_5_stress_test_note": (
            "Contact-mode CBF executed on Stage-2 inverted wafer patch augmented with "
            "a synthetic 4 nm nanoscale terrace and unmemorized mid-frame 4 nm defect."
        ),
        "total_wall_s": round(total_s, 3),
        "stage1_identify": cal.to_summary_dict(),
        "stage2_invert": inv.to_summary_dict(),
        "stage3_design_probe": probe.to_summary_dict(),
        "stage4_certify_const_fast": cert_fast.to_summary_dict(),
        "stage4_certify_cbf_preshaping": cert_cbf.to_summary_dict(),
        "stage5_real_wafer_scan": {
            "wafer_patch_shape": list(hero_sample.shape),
            "dx_nm": scan.meta.pixel_pitch_x_m * 1e9,
            "f_setpoint_nN": f_sp_real * 1e9,
            "f_max_cap_nN": f_cap_n * 1e9,
            "slow_1p5ums_rmse_nm": round(slow_rmse, 4),
            "fast_24ums_rmse_nm": round(fast_rmse, 4),
            "fast_24ums_parachuting_pct": round(fast_para, 3),
            "fast_24ums_peak_force_nN": round(fast_fmax, 4),
            "cbf_speedup_vs_slow": round(cbf_spd, 3),
            "cbf_rmse_nm": round(cbf_rmse, 4),
            "cbf_parachuting_pct": round(cbf_para, 3),
            "cbf_peak_force_nN": round(cbf_fmax, 4),
            "cbf_rmse_reduction_vs_fast_pct": round(100.0 * (1.0 - cbf_rmse / max(fast_rmse, 1e-12)), 2),
            "ift_diff_loss": float(loss.detach().item()),
        },
    }

    if save_hero_npz is not None:
        save_hero_npz.parent.mkdir(parents=True, exist_ok=True)
        fast_para_mask = (
            (res_fast.trace_peak_force <= 1e-12)
            if res_fast.trace_peak_force is not None
            else np.zeros_like(hero_sample.height, dtype=bool)
        )
        cbf_para_mask = (
            (res_cbf.trace_peak_force <= 1e-12)
            if res_cbf.trace_peak_force is not None
            else np.zeros_like(hero_sample.height, dtype=bool)
        )
        np.savez_compressed(
            save_hero_npz,
            raw_trace_m=scan.trace_height_m,
            raw_retrace_m=scan.retrace_height_m,
            h_zero_phase_m=inv.height_zero_phase_m,
            tr_k_inv_m=inv.tr_symmetry.k_inv_m,
            tr_gamma2=inv.tr_symmetry.gamma2_tr,
            tr_raw_break=inv.tr_symmetry.tr_breaking_raw,
            tr_excess_break=inv.tr_symmetry.tr_breaking_excess,
            raw_patch_m=raw_patch_m,
            hero_wafer_height_m=hero_sample.height,
            hero_convolved_m=res_cbf.convolved_height,
            slow_trace_m=res_slow.trace_height,
            fast_trace_m=res_fast.trace_height,
            fast_retrace_m=res_fast.retrace_height,
            fast_trace_error_m=res_fast.trace_error,
            fast_peak_force_n=res_fast.trace_peak_force,
            fast_para_mask=fast_para_mask,
            cbf_trace_m=res_cbf.trace_height,
            cbf_retrace_m=res_cbf.retrace_height,
            cbf_trace_error_m=res_cbf.trace_error,
            cbf_scan_speed_m_s=res_cbf.trace_scan_speed,
            cbf_peak_force_n=res_cbf.trace_peak_force,
            cbf_para_mask=cbf_para_mask,
            dx_m=np.array(scan.meta.pixel_pitch_x_m),
            dy_m=np.array(scan.meta.pixel_pitch_y_m),
            receipt_json=np.array(json.dumps(receipt)),
        )
        print(f"Saved unbroken hero bundle -> {save_hero_npz}")

    if json_out is not None:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(json.dumps(receipt, indent=2) + "\n")
        print(f"Saved hero receipt JSON  -> {json_out}")

    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Unbroken 5-stage ClosedLoopAFMTwin hero demo on one real Nanosurf .nhf wafer."
    )
    parser.add_argument(
        "--nhf",
        type=Path,
        default=DEFAULT_NHF_DIR / "Albert_A_1.nhf",
        help="Path to a dev Nanosurf .nhf file (default: Albert_A_1.nhf).",
    )
    parser.add_argument(
        "--holdout-diana",
        action="store_true",
        help="Evaluate held-out Diana_C_8.nhf operator split.",
    )
    parser.add_argument(
        "--critic-diana",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Run with a self-contained synthetic DriveAFM silicon wafer (no .nhf data needed).",
    )
    parser.add_argument("--max-workers", type=int, default=1)
    parser.add_argument(
        "--save-hero-npz",
        type=Path,
        default=CHALLENGE_DIR / "outputs" / "hero_closed_loop_nhf.npz",
        help="Path to save unbroken hero arrays for fig3_hero_closed_loop_nhf.png.",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=CHALLENGE_DIR / "outputs" / "hero_closed_loop_nhf.json",
        help="Path to save structured JSON summary receipt.",
    )
    args = parser.parse_args()
    use_diana = bool(args.holdout_diana or args.critic_diana)
    nhf_file = (DEFAULT_NHF_DIR / "Diana_C_8.nhf") if use_diana else args.nhf
    run_demo(
        nhf_file,
        holdout_diana=use_diana,
        use_synthetic=bool(args.synthetic),
        max_workers=args.max_workers,
        save_hero_npz=args.save_hero_npz,
        json_out=args.json_out,
    )


if __name__ == "__main__":
    main()
