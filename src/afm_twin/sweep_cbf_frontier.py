"""12-Core Mac M4 Pro Parallel Sweep Harness for Challenge 2.7 Frontier Physics:
- Asymmetric CBF Velocity Controller vs Innovation-Gated Cross-Line Z-Pre-Shaping
  vs Reactive Adaptive vs Const-Slow vs Const-Fast
- Coupled Sample/Instrument Pre-Flight Risk Rollout (`predict_scan_risk`)
- Exact IFT Differentiable Physics Micro-Engine (`diff_twin`) gradcheck & inverse SysID

Enforces strict per-worker thread pinning (OMP/OPENBLAS/MKL/NUMEXPR/VECLIB=1,
NUMBA_THREADING_LAYER=workqueue, NUMBA_NUM_THREADS=1) so ProcessPoolExecutor(max_workers=10)
saturates all Mac M4 Pro cores cleanly without thread oversubscription.

Usage:
    cd challenges/c2_07_afm_digital_twin
    NUMBA_CACHE_DIR=/tmp/numba_cache_afm_frontier_phys PYTHONPATH=.:src \\
        bash ../../scripts/run_pinned.sh python -m src.afm_twin.sweep_cbf_frontier --workers 10
"""

from __future__ import annotations

import os

# Pin BLAS/OMP/Numba BEFORE importing numpy/numba/torch
for _env_key in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ.setdefault(_env_key, "1")
os.environ.setdefault("NUMBA_THREADING_LAYER", "workqueue")
os.environ.setdefault("NUMBA_NUM_THREADS", "1")
os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp/numba_cache_afm_frontier_phys")

import argparse
import concurrent.futures
import json
import math
import multiprocessing
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import torch

torch.set_num_threads(1)

from .cbf_risk import CBFControlParams, predict_scan_risk, run_cbf_contact_scan
from .diff_twin import inverse_recover_params_ift, verify_ift_gradcheck
from .params import (
    CantileverParams,
    ContactModelParams,
    FeedbackParams,
    Sample2D,
    ScanParams,
    TipParams,
)
from .twin import AFMDigitalTwin


# ---------------------------------------------------------------------------
# 4 Realistic Benchmark Morphologies (Zero Diana .nhf access!)
# ---------------------------------------------------------------------------


def build_frontier_morphologies(
    nx: int = 128,
    ny: int = 64,
    seed: int = 42,
) -> dict[str, Sample2D]:
    """Construct 4 realistic AFM test morphologies probing every failure mode:
    1. ``step_grating``: 40 nm Si calibration grating (steep 1D rising/falling steps).
    2. ``steep_pillar_array``: 35 nm 2D steep nanopillar array (2D curved sidewalls).
    3. ``polymer_blend``: Heterogeneous PS/LDPE blend (0.15-3.0 GPa modulus/adhesion).
    4. ``deconvolved_si_defect``: Realistic Nanosurf-like Si roughness (Rq=1.8 nm) +
       abrupt unexpected mid-frame 25 nm ridge defect & 14 nm pit (innovation-gating test).
    """
    step = Sample2D.step_grating(
        nx=nx,
        ny=ny,
        scan_size_x=2.0e-6,
        scan_size_y=2.0e-6,
        step_height=40e-9,
        n_periods=3,
        edge_width=10e-9,
        modulus=100e9,
        adhesion=0.05,
        viscosity=5e2,
    )

    x = np.linspace(0.0, 2.0e-6, nx)
    y = np.linspace(0.0, 2.0e-6, ny)
    xx, yy = np.meshgrid(x, y)
    h_pil = np.zeros((ny, nx), dtype=np.float64)
    for cx in (0.40e-6, 1.00e-6, 1.60e-6):
        for cy in (0.55e-6, 1.45e-6):
            r = np.hypot(xx - cx, yy - cy)
            h_pil = np.maximum(h_pil, 35e-9 * 0.5 * (1.0 - np.tanh((r - 0.16e-6) / 12e-9)))
    pillars = Sample2D(
        height=h_pil,
        scan_size_x=2.0e-6,
        scan_size_y=2.0e-6,
        modulus=100e9,
        adhesion=0.05,
        viscosity=5e2,
        name="steep_pillar_array",
    )

    polymer = Sample2D.polymer_blend(
        nx=nx,
        ny=ny,
        scan_size_x=1.0e-6,
        scan_size_y=1.0e-6,
        domain_height=18e-9,
        seed=seed,
    )

    si_base = Sample2D.rough_surface(
        nx=nx,
        ny=ny,
        scan_size_x=1.0e-6,
        scan_size_y=1.0e-6,
        rq=1.8e-9,
        hurst=0.8,
        cutoff_wavelength=120e-9,
        modulus=130e9,
        adhesion=0.05,
        viscosity=2e2,
        seed=seed + 7,
    )
    h_si = si_base.height.copy()
    # Abrupt unexpected mid-frame ridge (rows ny//2 .. ny//2 + ny//5) & sharp pit
    y0_r = ny // 2
    y1_r = min(ny, y0_r + max(ny // 5, 6))
    x0_r = int(0.38 * nx)
    x1_r = int(0.56 * nx)
    ridge_x = np.exp(-((np.linspace(-1.0, 1.0, x1_r - x0_r)) ** 4) * 3.5)
    h_si[y0_r:y1_r, x0_r:x1_r] += 25e-9 * ridge_x[None, :]
    y0_p = int(0.22 * ny)
    y1_p = min(ny, y0_p + max(ny // 8, 4))
    x0_p = int(0.68 * nx)
    x1_p = int(0.80 * nx)
    pit_x = np.exp(-((np.linspace(-1.0, 1.0, x1_p - x0_p)) ** 4) * 3.0)
    h_si[y0_p:y1_p, x0_p:x1_p] -= 14e-9 * pit_x[None, :]
    si_defect = Sample2D(
        height=h_si,
        scan_size_x=1.0e-6,
        scan_size_y=1.0e-6,
        modulus=130e9,
        adhesion=0.05,
        viscosity=2e2,
        name="deconvolved_si_defect",
    )

    return {
        "step_grating": step,
        "steep_pillar_array": pillars,
        "polymer_blend": polymer,
        "deconvolved_si_defect": si_defect,
    }


def default_frontier_twin(tip_radius: float = 10e-9, seed: int = 42) -> AFMDigitalTwin:
    """High-contrast contact AFM probe configuration matching realistic parachuting & tip-crash limits."""
    return AFMDigitalTwin(
        cantilever=CantileverParams(k=1.0, f0=75e3, Q=80.0, k_lateral=50.0),
        tip=TipParams(radius=tip_radius, shape="parabolic"),
        contact_model=ContactModelParams(model="dmt", viscoelastic_model="kelvin_voigt"),
        feedback=FeedbackParams(
            kp=0.25,
            ki=2000.0,
            bandwidth_hz=1500.0,
            piezo_order=2,
            piezo_damping=0.75,
            setpoint_force=4.0e-9,
        ),
        scan=ScanParams(
            scan_speed=2.0e-6,
            trace_retrace=True,
            noise_floor_z=0.05e-9,
            include_thermal_noise=True,
            include_tip_convolution=True,
            seed=seed,
            substeps_per_pixel=8,
        ),
    )


# ---------------------------------------------------------------------------
# Worker Pool Functions (Pinned 1-Thread Per Worker)
# ---------------------------------------------------------------------------


_WORKER_MORPHS: dict[str, Sample2D] = {}


def _worker_init(nx: int, ny: int) -> None:
    """Pin all BLAS/OMP/Numba/Torch threads to 1 inside each worker and cache morphologies."""
    for _k in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        os.environ[_k] = "1"
    os.environ["NUMBA_THREADING_LAYER"] = "workqueue"
    os.environ["NUMBA_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    global _WORKER_MORPHS
    _WORKER_MORPHS = build_frontier_morphologies(nx=nx, ny=ny, seed=42)


def _eval_scan_job(job: dict[str, Any]) -> dict[str, Any]:
    """Execute one single deterministic AFM scan job inside a pinned worker."""
    morph_name = str(job["morphology"])
    sample = _WORKER_MORPHS[morph_name]
    tip_r = float(job["tip_radius_m"])
    seed = int(job["seed"])
    twin = default_frontier_twin(tip_radius=tip_r, seed=seed)

    cbf = CBFControlParams(
        controller_mode=job["controller_mode"],
        v_min=float(job["v_min"]),
        v_max=float(job["v_max"]),
        f_max=float(job["f_max"]),
        alpha_down=float(job.get("alpha_down", 0.55)),
        alpha_up=float(job.get("alpha_up", 0.50)),
        gamma_cbf=float(job.get("gamma_cbf", 1.0)),
        tau_brake=float(job.get("tau_brake", 2.0e-4)),
        tau_accel=float(job.get("tau_accel", 1.5e-3)),
        beta_ff=float(job.get("beta_ff", 0.90)),
        beta_lead=float(job.get("beta_lead", 0.85)),
        sigma_gate=float(job.get("sigma_gate", 3.0e-9)),
        min_residual_slope_factor=float(job.get("min_residual_slope_factor", 0.25)),
        scout_first_line=bool(job.get("scout_first_line", True)),
    )

    res = run_cbf_contact_scan(
        sample,
        twin.cantilever,
        twin.tip,
        twin.contact_model,
        twin.feedback,
        twin.scan,
        cbf,
    )
    m = res.metadata
    return {
        "job_type": job["job_type"],
        "tag": job.get("tag", job["controller_mode"]),
        "morphology": morph_name,
        "controller_mode": job["controller_mode"],
        "tip_radius_nm": tip_r * 1e9,
        "v_min_um_s": float(job["v_min"]) * 1e6,
        "v_max_um_s": float(job["v_max"]) * 1e6,
        "alpha_down": float(cbf.alpha_down),
        "alpha_up": float(cbf.alpha_up),
        "beta_ff": float(cbf.beta_ff),
        "sigma_gate_nm": float(cbf.sigma_gate) * 1e9,
        "seed": seed,
        "speedup_vs_vmin": float(m["speedup_vs_vmin"]),
        "mean_speed_um_s": float(m["mean_scan_speed_m_s"]) * 1e6,
        "rmse_conv_nm": float(m["tracking_rmse_vs_convolved"]) * 1e9,
        "rmse_true_nm": float(m["tracking_rmse_trace"]) * 1e9,
        "tr_rt_rmse_nm": float(m["trace_retrace_rmse"]) * 1e9,
        "parachuting_pct": float(m["parachuting_fraction"]) * 100.0,
        "parachuting_pixels": int(m["parachuting_pixels"]),
        "peak_force_max_nN": float(m["peak_force_max"]) * 1e9,
        "peak_force_p95_nN": float(m["peak_force_p95"]) * 1e9,
        "force_violation_pixels": int(m["force_violation_pixels"]),
        "mean_rho": float(m["mean_innovation_gate_rho"]),
        "physical_scan_time_s": float(m["physical_scan_time_s"]),
        "wall_time_s": float(m["wall_time_s"]),
        "pixels_per_s": float(m["pixels_per_s"]),
    }


def _eval_risk_job(job: dict[str, Any]) -> dict[str, Any]:
    """Execute one coupled Sample/Instrument pre-flight risk rollout job inside a worker."""
    morph_name = str(job["morphology"])
    sample = _WORKER_MORPHS[morph_name]
    twin = default_frontier_twin(tip_radius=10e-9, seed=int(job["seed"]))
    rep = predict_scan_risk(
        sample,
        float(job["sample_std_m"]),
        {
            "controller_mode": job["controller_mode"],
            "v_min": float(job["v_min"]),
            "v_max": float(job["v_max"]),
            "f_max": float(job["f_max"]),
        },
        n_mc=int(job["n_mc"]),
        twin=twin,
        seed=int(job["seed"]),
    )
    out = rep.to_dict()
    out["morphology"] = morph_name
    out["v_max_um_s"] = float(job["v_max"]) * 1e6
    return out


# ---------------------------------------------------------------------------
# Bootstrap Paired-CRN Statistics & Pareto Frontier Extraction
# ---------------------------------------------------------------------------


def bootstrap_paired_ci(
    deltas: np.ndarray,
    n_boot: int = 2000,
    seed: int = 12345,
) -> dict[str, float]:
    """Compute mean and 95% percentile bootstrap CI for paired-CRN deltas."""
    arr = np.asarray(deltas, dtype=np.float64)
    if arr.size == 0:
        return {"mean": 0.0, "ci_lo": 0.0, "ci_hi": 0.0, "n": 0}
    if arr.size == 1:
        v = float(arr[0])
        return {"mean": v, "ci_lo": v, "ci_hi": v, "n": 1}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    means = np.mean(arr[idx], axis=1)
    return {
        "mean": float(np.mean(arr)),
        "ci_lo": float(np.percentile(means, 2.5)),
        "ci_hi": float(np.percentile(means, 97.5)),
        "n": int(arr.size),
    }


def extract_pareto_frontier(points: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return safe (0% parachuting, 0 force violations) non-dominated Pareto points
    maximizing ``speedup_vs_vmin`` and minimizing ``rmse_conv_nm``.
    """
    safe = [
        p
        for p in points
        if p["parachuting_pct"] == 0.0 and p["force_violation_pixels"] == 0
    ]
    safe.sort(key=lambda p: (-p["speedup_vs_vmin"], p["rmse_conv_nm"]))
    frontier: list[dict[str, Any]] = []
    best_rmse = float("inf")
    for p in safe:
        if p["rmse_conv_nm"] < best_rmse - 1e-6:
            frontier.append(p)
            best_rmse = p["rmse_conv_nm"]
    frontier.sort(key=lambda p: p["speedup_vs_vmin"])
    return frontier


# ---------------------------------------------------------------------------
# Main Parallel Sweep Runner
# ---------------------------------------------------------------------------


def run_frontier_sweep(
    *,
    workers: int = 10,
    nx: int = 128,
    ny: int = 64,
    seeds: tuple[int, ...] = (11, 22, 33, 44),
    f_max: float = 12.0e-9,
    n_mc_risk: int = 16,
    out_path: Path | None = None,
) -> dict[str, Any]:
    """Run the full 12-core Mac M4 Pro frontier physics sweep and save JSON receipts."""
    t_total0 = time.perf_counter()

    # 0. Warm Numba JIT cache once in parent process before spawning workers
    t_warm0 = time.perf_counter()
    warm_morphs = build_frontier_morphologies(nx=32, ny=16, seed=42)
    warm_twin = default_frontier_twin(tip_radius=10e-9, seed=42)
    for m_code in ("const_slow", "reactive_adaptive", "asymmetric_cbf", "cbf_preshaping"):
        run_cbf_contact_scan(
            warm_morphs["step_grating"],
            warm_twin.cantilever,
            warm_twin.tip,
            warm_twin.contact_model,
            warm_twin.feedback,
            replace(warm_twin.scan, substeps_per_pixel=2),
            CBFControlParams(controller_mode=m_code, v_min=2e-6, v_max=20e-6, f_max=f_max),
        )
    jit_warm_s = time.perf_counter() - t_warm0

    morph_names = ("step_grating", "steep_pillar_array", "polymer_blend", "deconvolved_si_defect")
    tip_radii_m = (5e-9, 10e-9, 25e-9)
    controllers = ("const_slow", "const_fast", "reactive_adaptive", "asymmetric_cbf", "cbf_preshaping")

    # Build job queues
    scan_jobs: list[dict[str, Any]] = []

    # Part A: 5-Way Paired-CRN Head-to-Head Race (4 morphs x 3 tips x 2 v_max x 4 seeds x 5 ctrls = 480 scans)
    for morph in morph_names:
        for r_tip in tip_radii_m:
            for v_max in (20e-6, 40e-6):
                for s_id in seeds:
                    for ctrl in controllers:
                        scan_jobs.append(
                            {
                                "job_type": "race_5way",
                                "tag": ctrl,
                                "morphology": morph,
                                "controller_mode": ctrl,
                                "tip_radius_m": r_tip,
                                "v_min": 2.0e-6,
                                "v_max": v_max,
                                "f_max": f_max,
                                "seed": s_id,
                            }
                        )

    # Part B: Constant-Speed Pareto Sweep (4 morphs x 7 speeds [2..40 um/s] x 2 seeds = 56 scans)
    for morph in morph_names:
        for v_c in (2e-6, 4e-6, 8e-6, 12e-6, 20e-6, 30e-6, 40e-6):
            for s_id in seeds[:2]:
                scan_jobs.append(
                    {
                        "job_type": "const_speed_curve",
                        "tag": f"const_{int(v_c * 1e6)}ums",
                        "morphology": morph,
                        "controller_mode": "const_fast",
                        "tip_radius_m": 10e-9,
                        "v_min": 2.0e-6,
                        "v_max": v_c,
                        "f_max": f_max,
                        "seed": s_id,
                    }
                )

    # Part C: CBF + Pre-Shaping Hyperparameter Frontier (4 morphs x 12 hyperparam configs x 2 seeds = 96 scans)
    hp_grid = [
        # (tag, mode, alpha_down, alpha_up, beta_ff, sigma_gate_m)
        ("cbf_strict", "asymmetric_cbf", 0.45, 0.40, 0.0, 3.0e-9),
        ("cbf_default", "asymmetric_cbf", 0.55, 0.50, 0.0, 3.0e-9),
        ("cbf_aggr", "asymmetric_cbf", 0.65, 0.60, 0.0, 3.0e-9),
        ("preshape_b75_s2", "cbf_preshaping", 0.55, 0.50, 0.75, 2.0e-9),
        ("preshape_b85_s3", "cbf_preshaping", 0.55, 0.50, 0.85, 3.0e-9),
        ("preshape_b90_s3", "cbf_preshaping", 0.55, 0.50, 0.90, 3.0e-9),
        ("preshape_b95_s4", "cbf_preshaping", 0.55, 0.50, 0.95, 4.0e-9),
        ("preshape_strict_b90", "cbf_preshaping", 0.45, 0.40, 0.90, 3.0e-9),
        ("preshape_aggr_b90", "cbf_preshaping", 0.65, 0.60, 0.90, 3.0e-9),
    ]
    for morph in morph_names:
        for tag, mode, ad, au, bff, sg in hp_grid:
            for s_id in seeds[:2]:
                scan_jobs.append(
                    {
                        "job_type": "hp_frontier",
                        "tag": tag,
                        "morphology": morph,
                        "controller_mode": mode,
                        "tip_radius_m": 10e-9,
                        "v_min": 2.0e-6,
                        "v_max": 30e-6,
                        "f_max": f_max,
                        "alpha_down": ad,
                        "alpha_up": au,
                        "beta_ff": bff,
                        "sigma_gate": sg,
                        "seed": s_id,
                    }
                )

    # Part D: Coupled Sample/Instrument Pre-Flight Risk Rollouts (4 morphs x 4 configs = 16 risk jobs, 256 MC scans)
    risk_jobs: list[dict[str, Any]] = []
    for morph in morph_names:
        for ctrl, vmax in (
            ("const_slow", 2e-6),
            ("const_fast", 30e-6),
            ("asymmetric_cbf", 30e-6),
            ("cbf_preshaping", 30e-6),
        ):
            risk_jobs.append(
                {
                    "morphology": morph,
                    "controller_mode": ctrl,
                    "v_min": 2.0e-6,
                    "v_max": vmax,
                    "f_max": f_max,
                    "sample_std_m": 1.2e-9,
                    "n_mc": n_mc_risk,
                    "seed": 101,
                }
            )

    # Execute Parts A+B+C+D in parallel across all workers
    t_pool0 = time.perf_counter()
    ctx = multiprocessing.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=workers,
        mp_context=ctx,
        initializer=_worker_init,
        initargs=(nx, ny),
    ) as ex:
        scan_results = list(ex.map(_eval_scan_job, scan_jobs, chunksize=4))
        risk_results = list(ex.map(_eval_risk_job, risk_jobs, chunksize=1))
    pool_wall_s = time.perf_counter() - t_pool0

    # Part E: Exact IFT Differentiable Physics Micro-Engine Benchmarks
    t_ift0 = time.perf_counter()
    gradcheck_res = verify_ift_gradcheck()
    np_samp = Sample2D.nanoparticles(
        nx=32, ny=32, scan_size_x=400e-9, scan_size_y=400e-9, n_particles=6, seed=7
    )
    inv_runs = []
    for s_id in seeds:
        inv_runs.append(
            inverse_recover_params_ift(
                np_samp.height,
                np_samp.dx,
                np_samp.dy,
                scan_speed=8.0e-6,
                true_params={
                    "E_star": 1.2e9,
                    "w": 0.08,
                    "R_tip": 14e-9,
                    "ki": 2400.0,
                    "bandwidth_hz": 1600.0,
                },
                seed=s_id,
            )
        )
    ift_wall_s = time.perf_counter() - t_ift0

    # Aggregate 5-way race summaries & paired-CRN deltas
    race_rows = [r for r in scan_results if r["job_type"] == "race_5way"]
    const_rows = [r for r in scan_results if r["job_type"] == "const_speed_curve"]
    hp_rows = [r for r in scan_results if r["job_type"] == "hp_frontier"]

    # Index race rows by (morphology, tip_radius_nm, v_max_um_s, seed, controller_mode)
    by_key: dict[tuple[Any, ...], dict[str, Any]] = {}
    for r in race_rows:
        by_key[(r["morphology"], r["tip_radius_nm"], r["v_max_um_s"], r["seed"], r["controller_mode"])] = r

    per_morph_summary: dict[str, dict[str, Any]] = {}
    for morph in morph_names:
        per_morph_summary[morph] = {}
        for ctrl in controllers:
            sub = [r for r in race_rows if r["morphology"] == morph and r["controller_mode"] == ctrl]
            per_morph_summary[morph][ctrl] = {
                "n_runs": len(sub),
                "speedup_mean": float(np.mean([r["speedup_vs_vmin"] for r in sub])),
                "rmse_conv_nm_mean": float(np.mean([r["rmse_conv_nm"] for r in sub])),
                "tr_rt_rmse_nm_mean": float(np.mean([r["tr_rt_rmse_nm"] for r in sub])),
                "parachuting_pct_mean": float(np.mean([r["parachuting_pct"] for r in sub])),
                "parachuting_pct_max": float(np.max([r["parachuting_pct"] for r in sub])),
                "peak_force_max_nN_max": float(np.max([r["peak_force_max_nN"] for r in sub])),
                "force_violation_total_px": int(sum(r["force_violation_pixels"] for r in sub)),
                "mean_rho": float(np.mean([r["mean_rho"] for r in sub])),
            }

    # Global paired-CRN comparisons (all 4 morphs x 3 tips x 2 v_max x 4 seeds = 96 matched pairs)
    paired_comparisons: dict[str, Any] = {}
    pair_specs = [
        ("cbf_preshaping_vs_const_fast", "cbf_preshaping", "const_fast"),
        ("cbf_preshaping_vs_reactive_adaptive", "cbf_preshaping", "reactive_adaptive"),
        ("cbf_preshaping_vs_asymmetric_cbf", "cbf_preshaping", "asymmetric_cbf"),
        ("asymmetric_cbf_vs_reactive_adaptive", "asymmetric_cbf", "reactive_adaptive"),
    ]
    base_keys = sorted(
        {(r["morphology"], r["tip_radius_nm"], r["v_max_um_s"], r["seed"]) for r in race_rows}
    )
    for cname, a_ctrl, b_ctrl in pair_specs:
        d_spd = np.array([by_key[(*k, a_ctrl)]["speedup_vs_vmin"] - by_key[(*k, b_ctrl)]["speedup_vs_vmin"] for k in base_keys])
        d_rmse = np.array([by_key[(*k, a_ctrl)]["rmse_conv_nm"] - by_key[(*k, b_ctrl)]["rmse_conv_nm"] for k in base_keys])
        d_trrt = np.array([by_key[(*k, a_ctrl)]["tr_rt_rmse_nm"] - by_key[(*k, b_ctrl)]["tr_rt_rmse_nm"] for k in base_keys])
        d_para = np.array([by_key[(*k, a_ctrl)]["parachuting_pct"] - by_key[(*k, b_ctrl)]["parachuting_pct"] for k in base_keys])
        d_fmax = np.array([by_key[(*k, a_ctrl)]["peak_force_max_nN"] - by_key[(*k, b_ctrl)]["peak_force_max_nN"] for k in base_keys])
        paired_comparisons[cname] = {
            "delta_speedup_x": bootstrap_paired_ci(d_spd),
            "delta_rmse_conv_nm": bootstrap_paired_ci(d_rmse),
            "delta_tr_rt_rmse_nm": bootstrap_paired_ci(d_trrt),
            "delta_parachuting_pct": bootstrap_paired_ci(d_para),
            "delta_peak_force_max_nN": bootstrap_paired_ci(d_fmax),
        }

    # Global controller leaderboard across all 96 matched scenarios
    global_summary: dict[str, Any] = {}
    for ctrl in controllers:
        sub = [r for r in race_rows if r["controller_mode"] == ctrl]
        global_summary[ctrl] = {
            "n_runs": len(sub),
            "speedup_mean": float(np.mean([r["speedup_vs_vmin"] for r in sub])),
            "rmse_conv_nm_mean": float(np.mean([r["rmse_conv_nm"] for r in sub])),
            "tr_rt_rmse_nm_mean": float(np.mean([r["tr_rt_rmse_nm"] for r in sub])),
            "parachuting_pct_mean": float(np.mean([r["parachuting_pct"] for r in sub])),
            "parachuting_pct_max": float(np.max([r["parachuting_pct"] for r in sub])),
            "force_violation_total_px": int(sum(r["force_violation_pixels"] for r in sub)),
            "peak_force_max_nN_max": float(np.max([r["peak_force_max_nN"] for r in sub])),
            "mean_rho": float(np.mean([r["mean_rho"] for r in sub])),
        }

    # Per-morphology safe Pareto frontier (const_speed_curve + hp_frontier averaged over seeds)
    pareto_by_morph: dict[str, list[dict[str, Any]]] = {}
    for morph in morph_names:
        grouped: dict[str, list[dict[str, Any]]] = {}
        for r in const_rows + hp_rows:
            if r["morphology"] == morph:
                grouped.setdefault(r["tag"], []).append(r)
        agg_pts = []
        for tag, items in grouped.items():
            agg_pts.append(
                {
                    "tag": tag,
                    "controller_mode": items[0]["controller_mode"],
                    "speedup_vs_vmin": float(np.mean([x["speedup_vs_vmin"] for x in items])),
                    "rmse_conv_nm": float(np.mean([x["rmse_conv_nm"] for x in items])),
                    "tr_rt_rmse_nm": float(np.mean([x["tr_rt_rmse_nm"] for x in items])),
                    "parachuting_pct": float(np.max([x["parachuting_pct"] for x in items])),
                    "force_violation_pixels": int(sum(x["force_violation_pixels"] for x in items)),
                    "peak_force_max_nN": float(np.max([x["peak_force_max_nN"] for x in items])),
                }
            )
        pareto_by_morph[morph] = extract_pareto_frontier(agg_pts)

    total_wall_s = time.perf_counter() - t_total0
    total_scans = len(scan_results) + len(risk_results) * n_mc_risk
    total_sim_px = total_scans * nx * ny * 2
    sum_scan_wall_s = sum(r["wall_time_s"] for r in scan_results) + sum(r["wall_time_s"] for r in risk_results)
    parallel_eff_speedup = sum_scan_wall_s / max(pool_wall_s, 1e-9)

    payload: dict[str, Any] = {
        "meta": {
            "workers": workers,
            "grid_nx": nx,
            "grid_ny": ny,
            "seeds": list(seeds),
            "f_max_nN": f_max * 1e9,
            "total_scan_jobs": len(scan_results),
            "total_risk_jobs": len(risk_results),
            "total_2d_scans_executed": total_scans,
            "total_pixels_simulated": total_sim_px,
            "jit_warm_s": jit_warm_s,
            "pool_wall_s": pool_wall_s,
            "sum_worker_compute_s": sum_scan_wall_s,
            "parallel_speedup_x": parallel_eff_speedup,
            "aggregate_pixels_per_s": total_sim_px / max(pool_wall_s, 1e-9),
            "ift_wall_s": ift_wall_s,
            "total_wall_s": total_wall_s,
            "thread_pins": {
                "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
                "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
                "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"),
                "NUMBA_THREADING_LAYER": os.environ.get("NUMBA_THREADING_LAYER"),
                "NUMBA_NUM_THREADS": os.environ.get("NUMBA_NUM_THREADS"),
            },
        },
        "global_5way_summary": global_summary,
        "per_morphology_5way_summary": per_morph_summary,
        "paired_crn_comparisons": paired_comparisons,
        "pareto_frontier_by_morphology": pareto_by_morph,
        "preflight_risk_rollouts": risk_results,
        "ift_diff_twin": {
            "gradcheck": gradcheck_res,
            "inverse_recovery_seeds": inv_runs,
            "inverse_recovery_summary": {
                "mean_opt_wall_ms": float(np.mean([r["opt_wall_time_ms"] for r in inv_runs])),
                "mean_max_rel_err_pct": float(np.mean([r["max_rel_error_pct"] for r in inv_runs])),
                "per_param_mean_rel_err_pct": {
                    k: float(np.mean([r["recovered_rel_error_pct"][k] for r in inv_runs]))
                    for k in ("E_star", "w", "R_tip", "ki", "bandwidth_hz")
                },
            },
        },
    }

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    return payload


def _print_summary(payload: dict[str, Any]) -> None:
    meta = payload["meta"]
    print(
        f"\n=== MAC M4 PRO 12-CORE FRONTIER SWEEP COMPLETE ===\n"
        f"Workers={meta['workers']} | Total 2D Scans={meta['total_2d_scans_executed']} "
        f"({meta['total_pixels_simulated'] / 1e6:.2f}M px) | Pool Wall={meta['pool_wall_s']:.2f}s "
        f"| Parallel Speedup={meta['parallel_speedup_x']:.2f}x | Throughput={meta['aggregate_pixels_per_s'] / 1e3:.1f}k px/s"
    )
    print("\n--- GLOBAL 5-WAY CONTROLLER RACE (96 Matched CRN Pairs: 4 Morphs x 3 Tips x 2 v_max x 4 Seeds) ---")
    for ctrl, s in payload["global_5way_summary"].items():
        print(
            f"  {ctrl:18s} | spd={s['speedup_mean']:5.2f}x | rmse={s['rmse_conv_nm_mean']:5.2f} nm "
            f"| tr_rt={s['tr_rt_rmse_nm_mean']:5.2f} nm | para_max={s['parachuting_pct_max']:5.2f}% "
            f"| Fmax={s['peak_force_max_nN_max']:5.2f} nN (viol={s['force_violation_total_px']}) | rho={s['mean_rho']:.2f}"
        )
    print("\n--- PAIRED-CRN DELTAS (95% Bootstrap CI) ---")
    for name, comp in payload["paired_crn_comparisons"].items():
        sp = comp["delta_speedup_x"]
        rm = comp["delta_rmse_conv_nm"]
        tr = comp["delta_tr_rt_rmse_nm"]
        pa = comp["delta_parachuting_pct"]
        print(
            f"  {name:36s}: dSpd={sp['mean']:+.2f}x [{sp['ci_lo']:+.2f},{sp['ci_hi']:+.2f}] "
            f"| dRMSE={rm['mean']:+.3f}nm [{rm['ci_lo']:+.3f},{rm['ci_hi']:+.3f}] "
            f"| dTR={tr['mean']:+.3f}nm [{tr['ci_lo']:+.3f},{tr['ci_hi']:+.3f}] "
            f"| dPara={pa['mean']:+.2f}%"
        )
    gc = payload["ift_diff_twin"]["gradcheck"]
    inv = payload["ift_diff_twin"]["inverse_recovery_summary"]
    print(
        f"\n--- EXACT IFT DIFF_TWIN ---\n"
        f"  Gradcheck: DMT={gc['dmt_gradcheck_pass']} ({gc['dmt_max_rel_err']:.2e}), "
        f"JKR={gc['jkr_gradcheck_pass']} ({gc['jkr_max_rel_err']:.2e}), "
        f"E2E={gc['e2e_gradcheck_pass']} ({gc['e2e_max_rel_err']:.2e})\n"
        f"  Inverse SysID (4 seeds): mean opt={inv['mean_opt_wall_ms']:.1f} ms, "
        f"mean max err={inv['mean_max_rel_err_pct']:.2f}% -> {inv['per_param_mean_rel_err_pct']}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="12-Core Mac M4 Pro AFM Frontier Physics Sweep")
    parser.add_argument("--workers", type=int, default=10, help="Number of parallel worker processes")
    parser.add_argument("--nx", type=int, default=128, help="Fast-axis pixels")
    parser.add_argument("--ny", type=int, default=64, help="Slow-axis pixels")
    parser.add_argument("--n-mc-risk", type=int, default=16, help="MC rollouts per risk query")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "outputs" / "frontier_phys_sweep.json",
        help="Output JSON receipt path",
    )
    args = parser.parse_args()
    payload = run_frontier_sweep(
        workers=args.workers,
        nx=args.nx,
        ny=args.ny,
        n_mc_risk=args.n_mc_risk,
        out_path=args.out,
    )
    _print_summary(payload)


if __name__ == "__main__":
    main()
