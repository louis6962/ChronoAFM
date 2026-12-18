"""Falsifiable physical & mathematical verification gates for Challenge 2.7 Frontier Opt.

Covers:
1. 8x8 Fisher Information D-Optimal Active Probe Synthesis (`active_probe_fim.py`):
   - Passive rigid-Si singularity -> D-optimal collapse under hard wear cap F_peak <= F_max
   - Exact disabled-path parity (`active_probe=False`)
   - Paired-CRN nonlinear MLE recovery verification
2. Time-Reversal Symmetry-Breaking Detector (`1 - gamma^2_TR`) + Exact 2D Zero-Phase
   Dual-Channel Inversion (`physics_qehvi.py`):
   - Exact invariance to pure linear phase lag (zero false alarm on high-lag linear decoy!)
   - Strong detection & spatial-frequency localization on real physical parachuting
   - Exact zero-lag cancellation and SNR gain vs single-channel Wiener
   - Real dev Nanosurf `.nhf` verification (strictly `{Albert, Bob, Clara}`, ZERO `Diana`)
3. 4D ARD Matérn-5/2 Analytical LML Gradient & Constrained Batch `qEHVI` (`physics_qehvi.py`):
   - Analytical vs central-difference LML gradient parity
   - Anisotropic ARD lengthscale recovery
   - Probability-of-Feasibility safety steering
"""

from __future__ import annotations

import math
import os
import sys
import unittest
from pathlib import Path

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

_PKG_ROOT = Path(__file__).resolve().parents[1]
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
    closed_loop_transfer,
)
from src.validation.active_probe_fim import (
    AFMParameterVector,
    analyze_fim,
    compute_action_library_fims,
    default_rigid_si_actions,
    optimize_discrete_d_optimal_schedule,
    run_active_probe_synthesis_suite,
    verify_active_probe_mle,
)
from src.validation.autonomous_opt import (
    make_step_nanostructure_sample,
    unit_to_control,
)
from src.validation.nhf_loader import (
    DEFAULT_NHF_DIR,
    estimate_subpixel_fast_axis_lag,
    line_level,
    load_nhf_scan,
)
from src.validation.physics_qehvi import (
    DEV_OPERATORS,
    HOLDOUT_FIREWALL_OPERATOR,
    WORKLOADS,
    ARDMatern52GP,
    _make_sobol_ref_grid,
    _select_constrained_qehvi_batch,
    compute_tr_symmetry_breaking_spectrum,
    evaluate_workload_control,
    exact_2d_dual_channel_zero_phase_inversion,
)


def test_active_probe_fim_identifiability_collapse_and_wear_cap() -> None:
    theta_si = AFMParameterVector()
    actions = default_rigid_si_actions()
    blocks = compute_action_library_fims(actions, theta_si, seed=777, max_workers=6)

    # 1. Passive 0.5 nN topography baseline must expose the exact (E*, w) singularity
    passive = analyze_fim(blocks[0].fim)
    assert passive["condition_number_jacobian"] > 1e4
    assert passive["modulus_crlb_pct"] > 100.0
    assert passive["adhesion_crlb_pct"] > 100.0

    # 2. D-optimal minimal schedule under hard wear cap F_max = 20 nN
    opt_k3 = optimize_discrete_d_optimal_schedule(
        blocks, f_max_n=20.0e-9, schedule_size=3, allow_repeats=False
    )
    opt_k4 = optimize_discrete_d_optimal_schedule(
        blocks, f_max_n=20.0e-9, schedule_size=4, allow_repeats=False
    )
    assert opt_k3["wear_cap_satisfied"] is True
    assert opt_k3["max_schedule_peak_force_nN"] <= 20.0
    vetoed_names = {v["name"] for v in opt_k3["vetoed_unsafe_actions"]}
    assert "wm_fc_35nN" in vetoed_names
    assert "tap_A0_26nm_r0.48" in vetoed_names

    fa3 = opt_k3["fim_analysis"]
    fa4 = opt_k4["fim_analysis"]
    assert fa3["condition_number_jacobian"] < 30.0
    assert fa3["modulus_crlb_pct"] < 10.0
    assert fa3["adhesion_crlb_pct"] < 12.0
    assert fa4["all8_max_crlb_pct"] < 10.0

    # 3. Disabled-path ablation parity
    disabled = run_active_probe_synthesis_suite(max_workers=4, n_mle_trials=2, active_probe=False)
    assert disabled["active_probe_enabled"] is False
    assert disabled["rigid_silicon"]["chosen_schedule"] == ["wm_topo_0.5nN_4ums"]
    assert math.isclose(
        disabled["rigid_silicon"]["passive_baseline_fim"]["log_det_fim"],
        passive["log_det_fim"],
        rel_tol=1e-6,
    )

    # 4. Paired-CRN nonlinear MLE recovery verification (4 fast trials)
    name_to_idx = {b.action.name: i for i, b in enumerate(blocks)}
    active_idx = [name_to_idx[nm] for nm in opt_k3["chosen_actions"]]
    mle = verify_active_probe_mle(
        theta_si, blocks, passive_indices=[0], active_indices=active_idx, n_trials=4, max_workers=4
    )
    assert mle["passive_baseline_mle"]["modulus_rms_err_pct"] > 50.0
    assert mle["d_optimal_active_mle"]["modulus_rms_err_pct"] < 12.0
    assert mle["d_optimal_active_mle"]["adhesion_rms_err_pct"] < 15.0
    assert mle["paired_win_rate_modulus"] == 1.0


def test_tr_symmetry_breaking_linear_lag_invariance_and_parachuting() -> None:
    # 1. Pure linear causal phase lag decoy (huge linear TR-RMSE, ZERO parachuting!)
    rng = np.random.default_rng(123)
    s_lin = Sample2D.rough_surface(
        nx=256, ny=64, scan_size_x=1.0e-6, scan_size_y=0.25e-6, rq=2.0e-9, cutoff_wavelength=80e-9, seed=7
    )
    h = line_level(s_lin.height, deg=1)
    fx = np.fft.fftfreq(s_lin.nx, d=s_lin.dx)
    H_f = closed_loop_transfer(
        18.0e-6 * fx, kp=0.05, ki_inv_s=1100.0, bandwidth_hz=2000.0, piezo_order=1
    )[None, :]
    zf_lin = np.fft.ifft2(H_f * np.fft.fft2(h)).real + rng.normal(0.0, 0.06e-9, size=h.shape)
    zb_lin = np.fft.ifft2(np.conj(H_f) * np.fft.fft2(h)).real + rng.normal(0.0, 0.06e-9, size=h.shape)
    det_lin = compute_tr_symmetry_breaking_spectrum(zf_lin, zb_lin, dx_m=s_lin.dx, nperseg=None)
    # Naive TR-RMSE is huge from pure linear lag, yet excess 1-gamma^2_TR stays near zero!
    assert det_lin.naive_tr_rmse_over_rq > 0.35
    assert det_lin.excess_tr_score < 0.03

    # 2. Real physical parachuting scan on steep step nanostructure
    step = make_step_nanostructure_sample(nx=128, ny=32)
    tw_para = AFMDigitalTwin(
        cantilever=CantileverParams(k=40.0, f0=300e3, Q=250.0, free_amplitude=20e-9),
        tip=TipParams(radius=10e-9),
        contact_model=ContactModelParams("dmt", "kelvin_voigt", True),
        feedback=FeedbackParams(kp=0.15, ki=700.0, bandwidth_hz=2500.0, piezo_order=2, setpoint_ratio=0.84),
        scan=ScanParams(
            scan_speed=38.0e-6,
            trace_retrace=True,
            noise_floor_z=0.05e-9,
            substeps_per_pixel=4,
            tapping_solver="ode_envelope",
            ode_steps_per_cycle=24,
            envelope_settle_cycles=80,
            envelope_lut_points=140,
        ),
    )
    res_p = tw_para.scan_2d(step, mode="tapping")
    assert float(res_p.metadata["parachuting_fraction"]) > 0.15
    det_p = compute_tr_symmetry_breaking_spectrum(
        res_p.trace_height, res_p.retrace_height, dx_m=step.dx, nperseg=None
    )
    assert det_p.excess_tr_score > 10.0 * max(det_lin.excess_tr_score, 0.01)
    assert det_p.peak_breaking_k_inv_um > 0.0

    # 3. Exact 2D Dual-Channel Zero-Phase Inversion: zero lag & beats 1-ch Wiener!
    inv = exact_2d_dual_channel_zero_phase_inversion(
        zf_lin,
        zb_lin,
        dx_m=s_lin.dx,
        dy_m=s_lin.dy,
        scan_speed_m_s=18.0e-6,
        kp=0.05,
        ki_inv_s=1100.0,
        bandwidth_hz=2000.0,
        piezo_order=1,
    )
    sl = slice(8, s_lin.nx - 8)
    rmse_1ch = float(np.sqrt(np.mean((inv["h_single_m"][:, sl] - h[:, sl]) ** 2)))
    rmse_2ch = float(np.sqrt(np.mean((inv["h_dual_m"][:, sl] - h[:, sl]) ** 2)))
    lag_raw, _, _, _ = estimate_subpixel_fast_axis_lag(zf_lin, h, max_lag_px=8)
    lag_2ch, _, _, _ = estimate_subpixel_fast_axis_lag(inv["h_dual_m"], h, max_lag_px=8)
    assert abs(lag_raw) > 1.0
    assert abs(lag_2ch) < 0.15
    assert rmse_2ch < rmse_1ch * 0.90  # Strict SNR improvement over single-channel Wiener!


@unittest.skipUnless(
    (DEFAULT_NHF_DIR / "Albert_A_1.nhf").exists(),
    "Nanosurf .nhf dataset not present (optional local data download)",
)
def test_real_dev_nhf_tr_and_zero_phase() -> None:
    # Real dev Nanosurf scan (strictly Albert — NEVER Diana!)
    dev_scan = load_nhf_scan(DEFAULT_NHF_DIR / "Albert_A_1.nhf", load_aux_channels=False)
    assert dev_scan.meta.operator in DEV_OPERATORS
    det_real = compute_tr_symmetry_breaking_spectrum(
        dev_scan.trace_height_m, dev_scan.retrace_height_m, dx_m=dev_scan.meta.pixel_pitch_x_m, nperseg=64
    )
    assert 0.01 < det_real.estimated_noise_std_nm < 0.25
    assert det_real.excess_tr_score < 0.25
    inv_real = exact_2d_dual_channel_zero_phase_inversion(
        dev_scan.trace_height_m,
        dev_scan.retrace_height_m,
        dx_m=dev_scan.meta.pixel_pitch_x_m,
        dy_m=dev_scan.meta.pixel_pitch_y_m,
        scan_speed_m_s=dev_scan.meta.scan_speed_m_s,
        kp=0.0,
        ki_inv_s=1060.0,
        bandwidth_hz=2500.0,
        piezo_order=1,
    )
    assert inv_real["lag_symmetry_residual_px"] < 0.05


def test_ard_matern52_and_constrained_qehvi_safety_steering() -> None:
    # 1. Verify ARD Matérn-5/2 learns anisotropic lengthscales (dims 0,3 active; dims 1,2 flat)
    rng = np.random.default_rng(42)
    X = rng.uniform(0.0, 1.0, size=(48, 4))
    y = np.sin(5.0 * X[:, 0]) + 0.8 * np.cos(4.5 * X[:, 3]) + 0.02 * rng.normal(size=48)
    gp = ARDMatern52GP(use_ard=True, prior_fn=None)
    gp.fit(X, y)
    # Active dims (0, 3) should learn shorter lengthscales than irrelevant dims (1, 2)
    assert max(gp.lengthscales[0], gp.lengthscales[3]) < min(gp.lengthscales[1], gp.lengthscales[2])
    mu, std = gp.predict(X[:8])
    assert float(np.sqrt(np.mean((mu - y[:8]) ** 2))) < 0.12
    assert np.all(std > 0.0)

    # 2. Verify Constrained Batch qEHVI produces distinct in-bounds batch points
    spec = WORKLOADS["step_nanostructure"]
    init_u = rng.uniform(0.0, 1.0, size=(12, 4))
    recs = [evaluate_workload_control(unit_to_control(u), spec, scan_seed=42) for u in init_u]
    sobol_acq = _make_sobol_ref_grid(spec.ref_point, n_pow2=10)
    batch = _select_constrained_qehvi_batch(
        recs, spec, batch_size=4, rng=rng, sobol_acq_pts=sobol_acq, use_ard=True, use_physics_prior=True, use_safety_pof=True
    )
    assert len(batch) == 4
    B = np.vstack(batch)
    assert np.all((B >= 0.0) & (B <= 1.0))
    # All 4 batch picks are mutually distinct
    for i in range(4):
        for j in range(i + 1, 4):
            assert float(np.linalg.norm(B[i] - B[j])) > 0.02


def test_diana_firewall_strict_isolation() -> None:
    assert HOLDOUT_FIREWALL_OPERATOR == "Diana"
    assert HOLDOUT_FIREWALL_OPERATOR not in DEV_OPERATORS
    if (DEFAULT_NHF_DIR / "Albert_A_1.nhf").exists():
        dev_files = sorted(
            p.name
            for p in DEFAULT_NHF_DIR.glob("*.nhf")
            if p.name.startswith(tuple(f"{op}_" for op in DEV_OPERATORS))
        )
        assert len(dev_files) == 32
        assert all("Diana" not in fn for fn in dev_files)


if __name__ == "__main__":
    for fn in (
        test_diana_firewall_strict_isolation,
        test_ard_matern52_and_constrained_qehvi_safety_steering,
        test_tr_symmetry_breaking_linear_lag_invariance_and_parachuting,
        test_real_dev_nhf_tr_and_zero_phase,
        test_active_probe_fim_identifiability_collapse_and_wear_cap,
    ):
        print(f"Running {fn.__name__} ...", flush=True)
        try:
            fn()
            print(f"  PASS: {fn.__name__}", flush=True)
        except unittest.SkipTest as exc:
            print(f"  SKIP: {fn.__name__} ({exc})", flush=True)
    print("ALL FRONTIER OPT VERIFICATION GATES PASSED!")
