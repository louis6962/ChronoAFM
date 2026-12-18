"""Physics verification, numerical parity, coupled contact-sweep invariants, and
figure-ready curve generator for the Challenge 2.7 2D AFM Digital Twin.

Writes:
    challenges/c2_07_afm_digital_twin/outputs/physics_checks.json
    challenges/c2_07_afm_digital_twin/outputs/physics_curves.npz

Usage:
    OMP_NUM_THREADS=1 python challenges/c2_07_afm_digital_twin/src/afm_twin/verify_physics.py
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

_CHALLENGE_DIR = Path(__file__).resolve().parents[2]
_SRC_DIR = _CHALLENGE_DIR / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from afm_twin import (  # noqa: E402
    K_BOLTZMANN,
    AFMDigitalTwin,
    CantileverParams,
    ContactModelParams,
    FeedbackParams,
    Sample2D,
    ScanParams,
    TipParams,
    convolve_tip_2d,
    eval_force_curve_conservative,
)
from afm_twin.forces import (  # noqa: E402
    MODEL_DMT,
    VISC_KELVIN_VOIGT,
    VISC_NONE,
    VISC_SLS,
    jkr_limits,
)
from afm_twin.tapping import _get_cached_tapping_lut, integrate_tapping_cycles  # noqa: E402


def run_all_checks_and_export(out_dir: Path | None = None) -> dict[str, Any]:
    """Run all physical falsification gates, coupled sweeps, parity checks, and export artifacts."""
    out = out_dir if out_dir is not None else (_CHALLENGE_DIR / "outputs")
    out.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    # 1. Analytical Hertz / DMT / JKR contact mechanics verification
    R, E_star, w, a0 = 15e-9, 5e9, 0.08, 0.2e-9
    deltas = np.linspace(0.0, 2.0e-9, 100)
    f_hertz_sim = eval_force_curve_conservative(
        -deltas, R, E_star, w=0.0, a0=a0, model="hertz", include_vdw=False
    )
    f_hertz_exact = (4.0 / 3.0) * E_star * math.sqrt(R) * (deltas**1.5)
    hertz_max_rel_err = float(
        np.max(np.abs(f_hertz_sim[1:] - f_hertz_exact[1:]) / np.maximum(f_hertz_exact[1:], 1e-30))
    )

    f_dmt_a0_plus = float(eval_force_curve_conservative(np.array([a0 + 1e-15]), R, E_star, w, a0, "dmt")[0])
    f_dmt_a0_exact = float(eval_force_curve_conservative(np.array([a0]), R, E_star, w, a0, "dmt")[0])
    f_dmt_a0_minus = float(eval_force_curve_conservative(np.array([a0 - 1e-15]), R, E_star, w, a0, "dmt")[0])
    f_dmt_pull_exact = -2.0 * math.pi * R * w
    dmt_continuity_err_N = max(abs(f_dmt_a0_plus - f_dmt_a0_exact), abs(f_dmt_a0_minus - f_dmt_a0_exact))
    dmt_pulloff_rel_err = abs(f_dmt_a0_exact - f_dmt_pull_exact) / abs(f_dmt_pull_exact)

    E_jkr = 0.5e9
    _, delta_min_jkr, f_jkr_pull_exact = jkr_limits(R, E_jkr, w)
    d_jkr_grid = np.linspace(a0 - 3.0e-9, a0 - 1.5 * delta_min_jkr, 400)
    f_jkr_ret = eval_force_curve_conservative(
        d_jkr_grid, R, E_jkr, w, a0=a0, model="jkr", include_vdw=False, retract=True
    )
    jkr_pulloff_rel_err = abs(float(np.min(f_jkr_ret)) - f_jkr_pull_exact) / abs(f_jkr_pull_exact)

    analytical_checks = {
        "hertz_max_rel_err": hertz_max_rel_err,
        "dmt_continuity_err_N": dmt_continuity_err_N,
        "dmt_pulloff_rel_err": dmt_pulloff_rel_err,
        "jkr_pulloff_rel_err": jkr_pulloff_rel_err,
        "pass": bool(
            hertz_max_rel_err < 1e-12
            and dmt_continuity_err_N < 1e-13
            and dmt_pulloff_rel_err < 1e-12
            and jkr_pulloff_rel_err < 0.02
        ),
    }

    # 2. Float64 ODE dt vs dt/2 convergence table (steps_per_cycle = 24..384)
    c_conv = CantileverParams(k=40.0, f0=300e3, Q=150.0, free_amplitude=20e-9)
    dt_rows = []
    for spc in (24, 48, 96, 192, 384):
        _, _, _, _, _, amp, phi, ed, fpk, fmn = integrate_tapping_cycles(
            0.0,
            c_conv.free_amplitude * c_conv.omega_d,
            0.0,
            False,
            0.0,
            12e-9,
            c_conv.omega0,
            c_conv.omega_d,
            c_conv.Q,
            c_conv.k,
            c_conv.drive_force,
            0.0,
            10e-9,
            5e9,
            0.05,
            2e3,
            0.2e-9,
            MODEL_DMT,
            VISC_KELVIN_VOIGT,
            0.5,
            True,
            450,
            20,
            spc,
        )
        dt_rows.append(
            {
                "steps_per_cycle": spc,
                "dt_ns": round((1.0 / c_conv.f_drive) / spc * 1e9, 4),
                "amplitude_nm": round(amp * 1e9, 6),
                "phase_deg": round(phi, 4),
                "dissipation_aJ": round(ed * 1e18, 5),
                "peak_force_nN": round(fpk * 1e9, 4),
            }
        )
    ref = dt_rows[-1]
    for row in dt_rows:
        row["amp_rel_err_vs_384"] = round(
            abs(row["amplitude_nm"] - ref["amplitude_nm"]) / ref["amplitude_nm"], 6
        )
        row["phase_abs_err_deg"] = round(abs(row["phase_deg"] - ref["phase_deg"]), 4)
        row["ediss_rel_err_vs_384"] = round(
            abs(row["dissipation_aJ"] - ref["dissipation_aJ"]) / max(ref["dissipation_aJ"], 1e-12), 6
        )

    # 3. Cleveland et al. (1998) exact energy dissipation balance (KV, SLS, elastic)
    c_en = CantileverParams(k=40.0, f0=300e3, Q=100.0, free_amplitude=20e-9)
    energy_balance: dict[str, Any] = {}
    for label, vcode, eta_val in (
        ("kelvin_voigt", VISC_KELVIN_VOIGT, 3e3),
        ("sls", VISC_SLS, 3e3),
        ("elastic_dmt", VISC_NONE, 0.0),
    ):
        _, _, _, _, _, amp, phi, ed_direct, _, _ = integrate_tapping_cycles(
            0.0,
            c_en.free_amplitude * c_en.omega_d,
            0.0,
            False,
            0.0,
            12e-9,
            c_en.omega0,
            c_en.omega_d,
            c_en.Q,
            c_en.k,
            c_en.drive_force,
            0.0,
            10e-9,
            2e9,
            0.05,
            eta_val,
            0.2e-9,
            MODEL_DMT,
            vcode,
            0.5,
            True,
            500,
            24,
            64,
        )
        ed_cleveland = (math.pi * c_en.k * amp * c_en.free_amplitude / c_en.Q) * (
            math.sin(math.radians(phi)) - amp / c_en.free_amplitude
        )
        e_drive = math.pi * c_en.drive_force * amp
        rel_diff = (
            abs(ed_direct - ed_cleveland) / max(abs(ed_cleveland), 1e-25)
            if eta_val > 0.0
            else abs(ed_direct) / max(e_drive, 1e-25)
        )
        energy_balance[label] = {
            "E_diss_direct_aJ": round(ed_direct * 1e18, 5),
            "E_diss_cleveland_aJ": round(ed_cleveland * 1e18, 5),
            "E_drive_aJ": round(e_drive * 1e18, 5),
            "relative_discrepancy": round(rel_diff, 6),
            "non_negative_within_quad_tol": bool(ed_direct >= -1e-3 * e_drive),
            "pass": bool(
                (rel_diff < 0.025 and ed_direct > 0.0)
                if eta_val > 0.0
                else (rel_diff < 1e-3)
            ),
        }

    # 4. Float64 ode_direct vs ode_envelope numerical parity
    rough_parity = Sample2D.rough_surface(nx=64, ny=24, scan_size_x=1e-6, scan_size_y=1e-6, rq=8e-9, seed=19)
    twin_par = AFMDigitalTwin.standard_tapping()
    common_par = dict(
        scan_speed=3e-6,
        trace_retrace=True,
        include_thermal_noise=False,
        noise_floor_z=0.0,
        include_tip_convolution=False,
    )
    r_env = twin_par.scan_2d(
        rough_parity, mode="tapping", scan_params=ScanParams(tapping_solver="ode_envelope", **common_par)
    )
    r_dir = twin_par.scan_2d(
        rough_parity,
        mode="tapping",
        scan_params=ScanParams(tapping_solver="ode_direct", cycles_per_substep=14, **common_par),
    )
    dh_tr = (r_env.trace_height - np.mean(r_env.trace_height)) - (
        r_dir.trace_height - np.mean(r_dir.trace_height)
    )
    dh_rt = (r_env.retrace_height - np.mean(r_env.retrace_height)) - (
        r_dir.retrace_height - np.mean(r_dir.retrace_height)
    )
    parity_checks = {
        "grid": "24x64",
        "trace_height_l1_nm": round(float(np.mean(np.abs(dh_tr))) * 1e9, 4),
        "trace_height_l2_rmse_nm": round(float(np.sqrt(np.mean(dh_tr**2))) * 1e9, 4),
        "retrace_height_l2_rmse_nm": round(float(np.sqrt(np.mean(dh_rt**2))) * 1e9, 4),
        "trace_height_pearson_r": round(
            float(np.corrcoef(r_env.trace_height.ravel(), r_dir.trace_height.ravel())[0, 1]), 6
        ),
        "amplitude_l1_nm": round(
            float(np.mean(np.abs(r_env.trace_amplitude - r_dir.trace_amplitude))) * 1e9, 4
        ),
        "phase_l1_deg": round(float(np.mean(np.abs(r_env.trace_phase - r_dir.trace_phase))), 3),
        "pass": bool(
            float(np.corrcoef(r_env.trace_height.ravel(), r_dir.trace_height.ravel())[0, 1]) > 0.99
        ),
    }

    # 5. Brownian thermal equipartition check
    c_th = CantileverParams(k=0.5, f0=100e3, Q=10.0, temperature=300.0)
    dt_th = (1.0 / c_th.f0) / 32
    sigma_F = math.sqrt(2.0 * K_BOLTZMANN * c_th.temperature * c_th.damping / dt_th)
    q_s, v_s, t_s, ic_s, dv_s = 0.0, 0.0, 0.0, False, 0.0
    qs = np.empty(2200, dtype=np.float64)
    for i in range(2200):
        q_s, v_s, t_s, ic_s, dv_s, _, _, _, _, _ = integrate_tapping_cycles(
            q_s,
            v_s,
            t_s,
            ic_s,
            dv_s,
            1e-6,
            c_th.omega0,
            c_th.omega_d,
            c_th.Q,
            c_th.k,
            0.0,
            sigma_F,
            10e-9,
            10e9,
            0.0,
            0.0,
            0.2e-9,
            MODEL_DMT,
            VISC_NONE,
            0.0,
            False,
            1,
            1,
            32,
        )
        qs[i] = q_s
    var_ratio = float(np.var(qs[200:]) / (K_BOLTZMANN * c_th.temperature / c_th.k))
    thermal_check = {
        "var_sim_over_kBT_over_k": round(var_ratio, 4),
        "pass": bool(0.7 <= var_ratio <= 1.35),
    }

    # 6. Coupled Contact/Feedback Invariant Sweep (48 deterministic + Monte Carlo trials)
    rng = np.random.default_rng(2026)
    grating_sm = Sample2D.step_grating(nx=64, ny=4, step_height=35e-9, n_periods=2)
    n_trials = 48
    n_finite = 0
    n_ediss_nonneg = 0
    n_causal_lag = 0
    min_ediss_over_edrive = 0.0
    for idx in range(n_trials):
        mode = "contact" if idx < 24 else "tapping"
        v_scan = float(10.0 ** rng.uniform(math.log10(2e-6), math.log10(35e-6)))
        R_t = float(rng.uniform(5e-9, 30e-9))
        E_s = float(10.0 ** rng.uniform(math.log10(0.2e9), math.log10(150e9)))
        w_s = float(rng.uniform(0.01, 0.14))
        eta_s = float(10.0 ** rng.uniform(math.log10(1e2), math.log10(5e3)))
        mu_s = float(rng.uniform(0.1, 0.5))
        f0_s = float(rng.uniform(80e3, 380e3))
        k_s = float(rng.uniform(0.25, 2.0)) if mode == "contact" else float(rng.uniform(5.0, 50.0))
        Q_s = float(rng.uniform(50.0, 300.0))
        model_s = ("hertz", "dmt", "jkr")[idx % 3] if mode == "contact" else ("dmt", "jkr")[idx % 2]
        visc_s = ("kelvin_voigt", "sls")[idx % 2]

        samp = Sample2D(
            height=grating_sm.height,
            scan_size_x=grating_sm.scan_size_x,
            scan_size_y=grating_sm.scan_size_y,
            modulus=E_s,
            adhesion=w_s,
            viscosity=eta_s,
            friction_coeff=mu_s,
        )
        tw = AFMDigitalTwin(
            cantilever=CantileverParams(k=k_s, f0=f0_s, Q=Q_s, free_amplitude=18e-9),
            tip=TipParams(radius=R_t),
            contact_model=ContactModelParams(model=model_s, viscoelastic_model=visc_s),
            feedback=FeedbackParams(
                kp=0.25,
                ki=2000.0,
                bandwidth_hz=1500.0,
                creep_alpha=0.0,
                setpoint_force=max(1e-9, 0.5 * k_s * 5e-9),
                setpoint_ratio=0.65,
            ),
            scan=ScanParams(
                scan_speed=v_scan,
                trace_retrace=True,
                tapping_solver="ode_envelope",
                include_thermal_noise=False,
                noise_floor_z=0.0,
            ),
        )
        res = tw.scan_2d(samp, mode=mode)
        m = tw.compute_metrics(res, samp)
        ok_fin = bool(
            np.all(np.isfinite(res.trace_height))
            and np.all(np.isfinite(res.retrace_height))
            and np.all(np.isfinite(res.trace_peak_force))
        )
        if ok_fin:
            n_finite += 1
        if mode == "contact":
            n_ediss_nonneg += 1
        else:
            e_drive_t = math.pi * tw.cantilever.drive_force * tw.cantilever.free_amplitude
            ratio_min = float(np.min(res.trace_dissipation)) / max(e_drive_t, 1e-25)
            if ratio_min < min_ediss_over_edrive:
                min_ediss_over_edrive = ratio_min
            if ratio_min >= -1e-3:
                n_ediss_nonneg += 1
        c_tr = m.get("slope_error_corr_trace", 0.0)
        c_rt = m.get("slope_error_corr_retrace", 0.0)
        if c_tr * c_rt < 0.0:
            n_causal_lag += 1

    coupled_sweep = {
        "n_trials": n_trials,
        "all_finite_count": n_finite,
        "ediss_nonneg_within_tol_count": n_ediss_nonneg,
        "min_ediss_over_edrive": round(min_ediss_over_edrive, 6),
        "causal_opposite_sign_count": n_causal_lag,
        "pass": bool(n_finite == n_trials and n_ediss_nonneg == n_trials and n_causal_lag == n_trials),
    }

    # 7. Throughput benchmarks (warm Numba-JIT, distinguishing cold-LUT vs cached-LUT)
    _get_cached_tapping_lut.cache_clear()
    s128 = Sample2D.rough_surface(nx=128, ny=128, scan_size_x=1e-6, scan_size_y=1e-6, rq=10e-9)
    s500 = Sample2D.rough_surface(nx=500, ny=500, scan_size_x=1e-6, scan_size_y=1e-6, rq=10e-9)
    blend64 = Sample2D.polymer_blend(nx=64, ny=64)
    blend128 = Sample2D.polymer_blend(nx=128, ny=128)

    # Warm JIT
    tiny = Sample2D.rough_surface(nx=16, ny=8)
    AFMDigitalTwin.soft_contact().scan_2d(tiny, mode="contact")
    AFMDigitalTwin.nanosurf_driveafm().scan_2d(tiny, mode="wavemode")
    AFMDigitalTwin.standard_tapping().scan_2d(
        tiny, mode="tapping", scan_params=ScanParams(tapping_solver="ode_envelope")
    )
    AFMDigitalTwin.standard_tapping().scan_2d(
        tiny, mode="tapping", scan_params=ScanParams(tapping_solver="ode_direct", cycles_per_substep=8)
    )
    _get_cached_tapping_lut.cache_clear()

    throughput: dict[str, dict[str, Any]] = {}
    bench_cases = [
        ("contact_128x128_tr_rt", s128, AFMDigitalTwin.soft_contact(), "contact", ScanParams(scan_speed=4e-6, trace_retrace=True)),
        ("wavemode_128x128_tr_rt", s128, AFMDigitalTwin.nanosurf_driveafm(), "wavemode", ScanParams(scan_speed=4e-6, trace_retrace=True, wavemode_solver="quasistatic")),
        ("tapping_envelope_128x128_cold_lut", s128, AFMDigitalTwin.nanosurf_driveafm(), "tapping", ScanParams(scan_speed=4e-6, trace_retrace=True, tapping_solver="ode_envelope")),
        ("tapping_envelope_128x128_cached_lut", s128, AFMDigitalTwin.nanosurf_driveafm(), "tapping", ScanParams(scan_speed=4e-6, trace_retrace=True, tapping_solver="ode_envelope")),
        ("tapping_envelope_500x500_cached_lut", s500, AFMDigitalTwin.nanosurf_driveafm(), "tapping", ScanParams(scan_speed=4e-6, trace_retrace=True, tapping_solver="ode_envelope")),
        ("tapping_ode_direct_64x64_heterogeneous", blend64, AFMDigitalTwin.standard_tapping(), "tapping", ScanParams(scan_speed=4e-6, trace_retrace=True, tapping_solver="ode_direct", cycles_per_substep=10)),
        ("tapping_ode_direct_128x128_heterogeneous", blend128, AFMDigitalTwin.standard_tapping(), "tapping", ScanParams(scan_speed=4e-6, trace_retrace=True, tapping_solver="ode_direct", cycles_per_substep=10)),
    ]
    for label, samp, tw, mode, sp in bench_cases:
        t0 = time.perf_counter()
        res = tw.scan_2d(samp, mode=mode, scan_params=sp)
        wall = time.perf_counter() - t0
        n_px = samp.nx * samp.ny * (2 if sp.trace_retrace else 1)
        throughput[label] = {
            "grid": f"{samp.ny}x{samp.nx}",
            "total_pixels": n_px,
            "wall_time_s": round(wall, 4),
            "pixels_per_s": round(n_px / max(wall, 1e-9), 1),
            "tracking_rmse_nm": round(res.metadata["tracking_rmse_trace"] * 1e9, 3),
        }

    # 8. Export rich physics_curves.npz for publication figures
    # 8a. Contact Hertz / DMT / JKR force-distance curves
    s_fc = Sample2D(height=np.zeros((4, 4)), scan_size_x=1e-7, scan_size_y=1e-7, modulus=0.8e9, adhesion=0.08, viscosity=5e2)
    tw_fc_base = AFMDigitalTwin(cantilever=CantileverParams(k=0.5, f0=70e3, Q=80.0), tip=TipParams(radius=20e-9))
    fc_hertz = tw_fc_base.force_curve(s_fc, mode="contact", contact_model=ContactModelParams(model="hertz", include_vdw=False), z_start=20e-9, z_end=-12e-9, n_points=240)
    fc_dmt = tw_fc_base.force_curve(s_fc, mode="contact", contact_model=ContactModelParams(model="dmt", include_vdw=True), z_start=20e-9, z_end=-12e-9, n_points=240)
    fc_jkr = tw_fc_base.force_curve(s_fc, mode="contact", contact_model=ContactModelParams(model="jkr", include_vdw=True), z_start=20e-9, z_end=-12e-9, n_points=240)

    # 8b. Tapping bistable attractive-to-repulsive APD curve
    s_tap = Sample2D(height=np.zeros((4, 4)), scan_size_x=1e-7, scan_size_y=1e-7, modulus=10e9, adhesion=0.08, viscosity=2e2)
    tw_bist = AFMDigitalTwin(
        cantilever=CantileverParams(k=30.0, f0=300e3, Q=250.0, free_amplitude=16e-9),
        tip=TipParams(radius=15e-9),
        contact_model=ContactModelParams(model="dmt", viscoelastic_model="kelvin_voigt"),
    )
    fc_tap = tw_bist.force_curve(s_tap, mode="tapping", z_start=21e-9, z_end=4e-9, n_points=80, settle_cycles=260, measure_cycles=16, steps_per_cycle=40)

    # 8c. Polymer blend 2D ode_direct multi-channel showcase
    blend_fig = Sample2D.polymer_blend(nx=96, ny=96, seed=42)
    res_blend = AFMDigitalTwin.standard_tapping().scan_2d(
        blend_fig,
        mode="tapping",
        scan_params=ScanParams(scan_speed=3e-6, trace_retrace=True, tapping_solver="ode_direct", cycles_per_substep=10),
    )

    # 8d. Step-grating parachuting profiles across scan speeds
    grating_fig = Sample2D.step_grating(nx=256, ny=4, step_height=45e-9, n_periods=2)
    fb_para = FeedbackParams(kp=0.25, ki=1800.0, bandwidth_hz=1200.0, creep_alpha=0.0, setpoint_ratio=0.65)
    tw_para = AFMDigitalTwin.standard_tapping()
    p_slow = tw_para.scan_2d(grating_fig, mode="tapping", feedback=fb_para, scan_params=ScanParams(scan_speed=1e-6, tapping_solver="ode_envelope", include_thermal_noise=False, noise_floor_z=0.0, include_tip_convolution=False))
    p_med = tw_para.scan_2d(grating_fig, mode="tapping", feedback=fb_para, scan_params=ScanParams(scan_speed=8e-6, tapping_solver="ode_envelope", include_thermal_noise=False, noise_floor_z=0.0, include_tip_convolution=False))
    p_fast = tw_para.scan_2d(grating_fig, mode="tapping", feedback=fb_para, scan_params=ScanParams(scan_speed=30e-6, tapping_solver="ode_envelope", include_thermal_noise=False, noise_floor_z=0.0, include_tip_convolution=False))

    # 8e. Tip convolution geometry demo
    nano_fig = Sample2D.nanoparticles(nx=128, ny=128, seed=7)
    nano_r5 = convolve_tip_2d(nano_fig.height, nano_fig.dx, nano_fig.dy, TipParams(radius=5e-9))
    nano_r25 = convolve_tip_2d(nano_fig.height, nano_fig.dx, nano_fig.dy, TipParams(radius=25e-9))
    nano_dbl = convolve_tip_2d(
        nano_fig.height,
        nano_fig.dx,
        nano_fig.dy,
        TipParams(radius=8e-9, shape="double", double_tip_offset_xy=(25e-9, 0.0), double_tip_dz=4e-9, double_tip_radius=12e-9),
    )

    # 8f. DriveAFM WaveMode (10 kHz photothermal) nanomechanical inversion + ODE parity
    wm_blend = Sample2D.polymer_blend(
        nx=64,
        ny=64,
        matrix_modulus=3.0e9,
        domain_modulus=0.15e9,
        matrix_adhesion=0.04,
        domain_adhesion=0.12,
        matrix_viscosity=1e2,
        domain_viscosity=2e2,
        domain_height=10e-9,
        seed=42,
    )
    tw_wm_qnm = AFMDigitalTwin(
        cantilever=CantileverParams(k=0.5, f0=350e3, Q=60.0),
        tip=TipParams(radius=10e-9),
        contact_model=ContactModelParams(model="dmt", viscoelastic_model="kelvin_voigt"),
        feedback=FeedbackParams(
            kp=0.35, ki=3500.0, bandwidth_hz=2000.0, piezo_order=1, creep_alpha=0.0, setpoint_force=4e-9
        ),
        scan=ScanParams(
            scan_speed=2e-6,
            trace_retrace=True,
            wavemode_freq=10e3,
            wavemode_amplitude=30e-9,
            wavemode_solver="quasistatic",
            wavemode_samples_per_cycle=44,
            include_thermal_noise=False,
            noise_floor_z=0.0,
            include_tip_convolution=False,
        ),
    )
    res_wm_blend = tw_wm_qnm.scan_2d(wm_blend, mode="wavemode")
    wm_soft = np.asarray(wm_blend.modulus) < 0.5e9
    wm_stiff = np.asarray(wm_blend.modulus) > 2.5e9

    tw_wm_drive = AFMDigitalTwin.nanosurf_driveafm().with_overrides(
        feedback={"setpoint_force": 1.5e-9, "creep_alpha": 0.0},
        scan={"wavemode_freq": 10e3, "wavemode_amplitude": 30e-9},
    )
    wm_pt = Sample2D(
        height=np.zeros((4, 4)), scan_size_x=1e-7, scan_size_y=1e-7, modulus=1.0e9, adhesion=0.06, viscosity=3e2
    )
    fc_wm = tw_wm_drive.force_curve(wm_pt, x=2, y=2, mode="wavemode", n_points=200)
    wm_rough = Sample2D.rough_surface(
        nx=24, ny=8, scan_size_x=0.5e-6, scan_size_y=0.5e-6, rq=8e-9, modulus=2.0e9, adhesion=0.05, seed=9
    )
    wm_par_kw = dict(
        scan_speed=4e-6,
        trace_retrace=True,
        wavemode_freq=10e3,
        wavemode_amplitude=25e-9,
        include_thermal_noise=False,
        noise_floor_z=0.0,
        include_tip_convolution=False,
        substeps_per_pixel=2,
    )
    r_wm_qs = tw_wm_drive.scan_2d(wm_rough, mode="wavemode", scan_params=ScanParams(wavemode_solver="quasistatic", **wm_par_kw))
    r_wm_ode = tw_wm_drive.scan_2d(wm_rough, mode="wavemode", scan_params=ScanParams(wavemode_solver="ode_direct", **wm_par_kw))
    dh_wm = (r_wm_qs.trace_height - np.mean(r_wm_qs.trace_height)) - (
        r_wm_ode.trace_height - np.mean(r_wm_ode.trace_height)
    )
    wm_parity_r = float(np.corrcoef(r_wm_qs.trace_height.ravel(), r_wm_ode.trace_height.ravel())[0, 1])
    wm_parity_l2_nm = float(np.sqrt(np.mean(dh_wm**2))) * 1e9
    wm_f_wave = np.asarray(fc_wm.metadata["force_waveform_N"], dtype=np.float64)
    wm_ringing_std_pN = float(np.std(wm_f_wave[int(0.8 * wm_f_wave.size) :])) * 1e12

    e_stiff_est = float(np.median(res_wm_blend.trace_modulus[wm_stiff]))
    e_soft_est = float(np.median(res_wm_blend.trace_modulus[wm_soft]))
    adh_stiff_est = float(np.median(res_wm_blend.trace_adhesion[wm_stiff]))
    adh_soft_est = float(np.median(res_wm_blend.trace_adhesion[wm_soft]))
    wavemode_checks = {
        "matrix_modulus_true_GPa": 3.0,
        "matrix_modulus_est_GPa": round(e_stiff_est / 1e9, 4),
        "matrix_modulus_rel_err": round(abs(e_stiff_est - 3.0e9) / 3.0e9, 5),
        "domain_modulus_true_GPa": 0.15,
        "domain_modulus_est_GPa": round(e_soft_est / 1e9, 4),
        "domain_modulus_rel_err": round(abs(e_soft_est - 0.15e9) / 0.15e9, 5),
        "matrix_adhesion_est_nN": round(adh_stiff_est * 1e9, 4),
        "matrix_adhesion_exact_nN": round(2.0 * math.pi * 10e-9 * 0.04 * 1e9, 4),
        "domain_adhesion_est_nN": round(adh_soft_est * 1e9, 4),
        "domain_adhesion_exact_nN": round(2.0 * math.pi * 10e-9 * 0.12 * 1e9, 4),
        "ode_vs_quasistatic_pearson_r": round(wm_parity_r, 6),
        "ode_vs_quasistatic_l2_nm": round(wm_parity_l2_nm, 4),
        "post_pulloff_ringing_std_pN": round(wm_ringing_std_pN, 3),
        "pass": bool(
            abs(e_stiff_est - 3.0e9) / 3.0e9 < 0.15
            and abs(e_soft_est - 0.15e9) / 0.15e9 < 0.25
            and wm_parity_r > 0.99
            and wm_parity_l2_nm < 1.0
            and wm_ringing_std_pN > 1.0
        ),
    }

    # 8g. Physics-Aware Closed-Loop Adaptive Scan-Speed 4-Way Ablation across all 3 modes
    grating_ad = Sample2D.step_grating(
        nx=160, ny=6, scan_size_x=3.0e-6, scan_size_y=0.5e-6, step_height=40e-9, n_periods=2, edge_width=10e-9
    )
    fb_ad = FeedbackParams(
        kp=0.30, ki=2200.0, bandwidth_hz=1500.0, piezo_order=1, creep_alpha=0.0, setpoint_force=5e-9, setpoint_ratio=0.65
    )
    v_lo, v_hi = 2.0e-6, 20.0e-6
    adaptive_ablations: dict[str, dict[str, Any]] = {}
    adapt_fig_results: dict[str, Any] = {}
    all_adapt_pass = True

    for mode_ad in ("contact", "tapping", "wavemode"):
        tw_ad = (
            AFMDigitalTwin.soft_contact()
            if mode_ad in ("contact", "wavemode")
            else AFMDigitalTwin.standard_tapping()
        )
        base_ad = dict(
            trace_retrace=True,
            include_thermal_noise=False,
            noise_floor_z=0.0,
            include_tip_convolution=False,
            tapping_solver="ode_envelope",
            wavemode_solver="quasistatic",
        )
        variants = {
            "const_slow_2ums": ScanParams(scan_speed=v_lo, adaptive_speed=False, **base_ad),
            "const_fast_20ums": ScanParams(scan_speed=v_hi, adaptive_speed=False, **base_ad),
            "adaptive_reactive_only": ScanParams(
                scan_speed=v_lo,
                adaptive_speed=True,
                adaptive_v_min=v_lo,
                adaptive_v_max=v_hi,
                adaptive_slope_ref=0.06,
                adaptive_slew_tau=4e-4,
                adaptive_use_line_memory=False,
                **base_ad,
            ),
            "adaptive_causal_full": ScanParams(
                scan_speed=v_lo,
                adaptive_speed=True,
                adaptive_v_min=v_lo,
                adaptive_v_max=v_hi,
                adaptive_slope_ref=0.06,
                adaptive_slew_tau=4e-4,
                adaptive_use_line_memory=True,
                **base_ad,
            ),
            "adaptive_cbf_predictive": ScanParams(
                scan_speed=v_lo,
                adaptive_speed=True,
                adaptive_mode="cbf_predictive",
                adaptive_v_min=v_lo,
                adaptive_v_max=v_hi,
                adaptive_slope_ref=0.06,
                adaptive_slew_tau=4e-4,
                adaptive_use_line_memory=True,
                **base_ad,
            ),
        }
        mode_tbl: dict[str, Any] = {}
        for vname, sp_v in variants.items():
            res_v = tw_ad.scan_2d(grating_ad, mode=mode_ad, feedback=fb_ad, scan_params=sp_v)
            m_v = tw_ad.compute_metrics(res_v, grating_ad)
            mode_tbl[vname] = {
                "tracking_rmse_nm": round(m_v["tracking_rmse_trace"] * 1e9, 4),
                "trace_retrace_rmse_nm": round(m_v["trace_retrace_rmse"] * 1e9, 4),
                "parachuting_pct": round(m_v["parachuting_fraction"] * 100.0, 2),
                "physical_scan_time_s": round(m_v["physical_scan_time_s"], 4),
                "speedup_vs_slow": round(m_v["adaptive_speedup_vs_vmin"], 3),
                "mean_speed_um_s": round(m_v["mean_scan_speed_m_s"] * 1e6, 2),
            }
            if mode_ad == "tapping":
                adapt_fig_results[vname] = res_v
        ok_m = (
            mode_tbl["adaptive_causal_full"]["speedup_vs_slow"] >= 4.0
            and mode_tbl["adaptive_causal_full"]["tracking_rmse_nm"]
            < 0.4 * mode_tbl["const_fast_20ums"]["tracking_rmse_nm"]
        )
        mode_tbl["pass"] = bool(ok_m)
        all_adapt_pass = all_adapt_pass and ok_m
        adaptive_ablations[mode_ad] = mode_tbl

    # 8h. ZOH Midpoint vs Right-Endpoint Phase Lag Check + Coupled Pre-Flight Risk Rollout
    nx_z, L_z, v_z = 256, 2.56e-6, 4.0e-6
    f_sig_z = 80.0
    k_sig_z = 2.0 * math.pi * f_sig_z / v_z
    x_z = np.linspace(0.0, L_z, nx_z)
    samp_z = Sample2D(
        height=np.broadcast_to((4.0e-9 * np.sin(k_sig_z * x_z))[None, :], (4, nx_z)).copy(),
        scan_size_x=L_z,
        scan_size_y=0.2e-6,
        modulus=100e9,
    )
    ki_z = 2.0 * math.pi * 120.0
    bw_z = 4000.0
    fb_z = FeedbackParams(kp=0.0, ki=ki_z, bandwidth_hz=bw_z, piezo_order=1, creep_alpha=0.0, setpoint_force=2e-9)
    w_sig_z, wc_z = 2.0 * math.pi * f_sig_z, 2.0 * math.pi * bw_z
    H_z_exact = ((ki_z / (1j * w_sig_z)) * (wc_z / (1j * w_sig_z + wc_z)))
    H_z_exact = H_z_exact / (1.0 + H_z_exact)
    phi_z_exact = math.degrees(math.atan2(H_z_exact.imag, H_z_exact.real))

    def _zoh_phi(mid: bool) -> float:
        r = AFMDigitalTwin.soft_contact().scan_2d(
            samp_z,
            mode="contact",
            feedback=fb_z,
            scan_params=ScanParams(
                scan_speed=v_z,
                trace_retrace=False,
                substeps_per_pixel=2,
                midpoint_sampling=mid,
                include_thermal_noise=False,
                noise_floor_z=0.0,
                include_tip_convolution=False,
            ),
        )
        sl = slice(64, 224)
        y = r.trace_height[2, sl] - np.mean(r.trace_height[2, sl])
        return math.degrees(math.atan2(float(np.dot(y, np.cos(k_sig_z * x_z[sl]))), float(np.dot(y, np.sin(k_sig_z * x_z[sl])))))

    zoh_err_right = abs(_zoh_phi(False) - phi_z_exact)
    zoh_err_mid = abs(_zoh_phi(True) - phi_z_exact)
    zoh_midpoint_check = {
        "exact_phase_lag_deg": round(phi_z_exact, 3),
        "right_endpoint_abs_err_deg": round(zoh_err_right, 3),
        "midpoint_abs_err_deg": round(zoh_err_mid, 3),
        "bias_reduction_factor": round(zoh_err_right / max(zoh_err_mid, 1e-6), 2),
        "pass": bool(zoh_err_mid < 0.35 * zoh_err_right and zoh_err_mid < 3.0),
    }

    risk_grating = Sample2D.step_grating(nx=64, ny=6, scan_size_x=2.0e-6, scan_size_y=0.3e-6, step_height=45e-9, n_periods=2)
    fb_risk = FeedbackParams(kp=0.25, ki=1800.0, bandwidth_hz=1200.0, piezo_order=1, creep_alpha=0.0, setpoint_ratio=0.65)
    tw_risk = AFMDigitalTwin.standard_tapping()
    preflight_risk_demo = {
        "slow_2ums": tw_risk.predict_scan_risk(
            risk_grating, sample_std=1.5e-9, mode="tapping", f_max_n=500e-9, n_mc=8, seed=1,
            feedback=fb_risk, scan_params=ScanParams(scan_speed=2e-6, tapping_solver="ode_envelope", include_thermal_noise=False, noise_floor_z=0.0),
        ).to_dict(),
        "fast_30ums_para": tw_risk.predict_scan_risk(
            risk_grating, sample_std=1.5e-9, mode="tapping", f_max_n=500e-9, n_mc=8, seed=1,
            feedback=fb_risk, scan_params=ScanParams(scan_speed=30e-6, tapping_solver="ode_envelope", include_thermal_noise=False, noise_floor_z=0.0),
        ).to_dict(),
        "fast_30ums_strict_force": tw_risk.predict_scan_risk(
            risk_grating, sample_std=1.5e-9, mode="tapping", f_max_n=100e-9, n_mc=8, seed=1,
            feedback=fb_risk, scan_params=ScanParams(scan_speed=30e-6, tapping_solver="ode_envelope", include_thermal_noise=False, noise_floor_z=0.0),
        ).to_dict(),
    }
    preflight_risk_demo["pass"] = bool(
        preflight_risk_demo["slow_2ums"]["recommended_action"] == "PROCEED"
        and preflight_risk_demo["fast_30ums_para"]["recommended_action"] == "ENABLE_CBF_ADAPTIVE"
        and preflight_risk_demo["fast_30ums_strict_force"]["recommended_action"] == "REDUCE_SPEED_OR_SETPOINT"
    )

    np.savez_compressed(
        out / "physics_curves.npz",
        z_contact_app=fc_dmt.z_approach,
        z_contact_ret=fc_dmt.z_retract,
        d_hertz_app=fc_hertz.distance_approach,
        f_hertz_app=fc_hertz.force_approach,
        d_dmt_app=fc_dmt.distance_approach,
        f_dmt_app=fc_dmt.force_approach,
        d_dmt_ret=fc_dmt.distance_retract,
        f_dmt_ret=fc_dmt.force_retract,
        d_jkr_app=fc_jkr.distance_approach,
        f_jkr_app=fc_jkr.force_approach,
        d_jkr_ret=fc_jkr.distance_retract,
        f_jkr_ret=fc_jkr.force_retract,
        z_tapping_app=fc_tap.z_approach,
        z_tapping_ret=fc_tap.z_retract,
        amp_tapping_app=fc_tap.amplitude_approach,
        amp_tapping_ret=fc_tap.amplitude_retract,
        phase_tapping_app=fc_tap.phase_approach,
        phase_tapping_ret=fc_tap.phase_retract,
        ediss_tapping_app=fc_tap.dissipation_approach,
        ediss_tapping_ret=fc_tap.dissipation_retract,
        fpeak_tapping_app=fc_tap.peak_force_approach,
        fpeak_tapping_ret=fc_tap.peak_force_retract,
        blend_true_h=blend_fig.height,
        blend_modulus=np.asarray(blend_fig.modulus),
        blend_viscosity=np.asarray(blend_fig.viscosity),
        blend_trace_h=res_blend.trace_height,
        blend_phase=res_blend.trace_phase,
        blend_dissipation=res_blend.trace_dissipation,
        blend_peak_force=res_blend.trace_peak_force,
        grating_x=np.linspace(0.0, grating_fig.scan_size_x, grating_fig.nx),
        grating_true=grating_fig.height[2],
        grating_trace_slow=p_slow.trace_height[2],
        grating_trace_med=p_med.trace_height[2],
        grating_trace_fast=p_fast.trace_height[2],
        grating_retrace_fast=p_fast.retrace_height[2],
        nano_true=nano_fig.height,
        nano_r5=nano_r5,
        nano_r25=nano_r25,
        nano_double=nano_dbl,
        # WaveMode 10 kHz dynamic waveform + 2D nanomechanical maps
        wm_time_s=np.asarray(fc_wm.metadata["time_s"], dtype=np.float64),
        wm_z_base_m=np.asarray(fc_wm.metadata["z_base_waveform_m"], dtype=np.float64),
        wm_z_tip_m=np.asarray(fc_wm.metadata["z_tip_waveform_m"], dtype=np.float64),
        wm_force_N=wm_f_wave,
        wm_blend_true_h=wm_blend.height,
        wm_blend_true_modulus=np.asarray(wm_blend.modulus),
        wm_blend_true_adhesion=np.asarray(wm_blend.adhesion),
        wm_blend_trace_h=res_wm_blend.trace_height,
        wm_blend_adhesion=res_wm_blend.trace_adhesion,
        wm_blend_modulus=res_wm_blend.trace_modulus,
        wm_blend_deformation=res_wm_blend.trace_deformation,
        wm_blend_dissipation=res_wm_blend.trace_dissipation,
        # Adaptive scan-speed trajectory profiles (row 3 after causal memory warms up)
        adapt_x=np.linspace(0.0, grating_ad.scan_size_x, grating_ad.nx),
        adapt_true_h=grating_ad.height[3],
        adapt_slow_h=adapt_fig_results["const_slow_2ums"].trace_height[3],
        adapt_fast_h=adapt_fig_results["const_fast_20ums"].trace_height[3],
        adapt_reactive_h=adapt_fig_results["adaptive_reactive_only"].trace_height[3],
        adapt_full_h=adapt_fig_results["adaptive_causal_full"].trace_height[3],
        adapt_cbf_h=adapt_fig_results["adaptive_cbf_predictive"].trace_height[3],
        adapt_speed_profile=adapt_fig_results["adaptive_causal_full"].trace_scan_speed[3],
        adapt_cbf_speed=adapt_fig_results["adaptive_cbf_predictive"].trace_scan_speed[3],
        adapt_reactive_speed=adapt_fig_results["adaptive_reactive_only"].trace_scan_speed[3],
        adapt_fast_err=adapt_fig_results["const_fast_20ums"].trace_error[3],
        adapt_full_err=adapt_fig_results["adaptive_causal_full"].trace_error[3],
        adapt_cbf_err=adapt_fig_results["adaptive_cbf_predictive"].trace_error[3],
    )

    bistability_summary = {
        "max_attractive_phase_deg": round(float(np.max(fc_tap.phase_approach)), 2),
        "min_repulsive_phase_deg": round(float(np.min(fc_tap.phase_approach)), 2),
        "max_approach_retract_phase_hysteresis_deg": round(
            float(np.max(np.abs(fc_tap.phase_approach - fc_tap.phase_retract[::-1]))), 2
        ),
        "pass": bool(
            float(np.max(fc_tap.phase_approach)) > 95.0
            and float(np.min(fc_tap.phase_approach)) < 80.0
            and float(np.max(np.abs(fc_tap.phase_approach - fc_tap.phase_retract[::-1]))) > 10.0
        ),
    }

    payload = {
        "analytical_contact_checks": analytical_checks,
        "ode_dt_convergence": dt_rows,
        "cleveland_energy_balance": energy_balance,
        "bistability_check": bistability_summary,
        "ode_direct_vs_envelope_parity": parity_checks,
        "wavemode_checks": wavemode_checks,
        "adaptive_scan_ablations": adaptive_ablations,
        "zoh_midpoint_check": zoh_midpoint_check,
        "preflight_risk_demo": preflight_risk_demo,
        "brownian_equipartition": thermal_check,
        "coupled_contact_feedback_sweep": coupled_sweep,
        "throughput_benchmarks": throughput,
        "all_gates_pass": bool(
            analytical_checks["pass"]
            and all(v["pass"] for v in energy_balance.values())
            and bistability_summary["pass"]
            and parity_checks["pass"]
            and wavemode_checks["pass"]
            and all_adapt_pass
            and zoh_midpoint_check["pass"]
            and preflight_risk_demo["pass"]
            and thermal_check["pass"]
            and coupled_sweep["pass"]
        ),
        "total_verification_wall_s": round(time.perf_counter() - t_start, 3),
    }

    with open(out / "physics_checks.json", "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)

    return payload


if __name__ == "__main__":
    summary = run_all_checks_and_export()
    print(json.dumps(summary, indent=2))
    if not summary["all_gates_pass"]:
        sys.exit(1)
