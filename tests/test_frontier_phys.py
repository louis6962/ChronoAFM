"""Falsifiable physics, gradient-parity, causality, CBF safety, and risk-calibration
test suite for Challenge 2.7 Frontier Physics modules (`diff_twin`, `cbf_risk`,
`sweep_cbf_frontier`).

Runnable via:
    cd challenges/c2_07_afm_digital_twin
    NUMBA_CACHE_DIR=/tmp/numba_cache_afm_frontier_phys PYTHONPATH=.:src \\
        bash ../../scripts/run_pinned.sh python tests/test_frontier_phys.py
"""

from __future__ import annotations

import os

for _k in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ.setdefault(_k, "1")
os.environ.setdefault("NUMBA_THREADING_LAYER", "workqueue")
os.environ.setdefault("NUMBA_NUM_THREADS", "1")
os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp/numba_cache_afm_frontier_phys")

import math
import sys
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

torch.set_num_threads(1)

_CHALLENGE_DIR = Path(__file__).resolve().parents[1]
_SRC_DIR = _CHALLENGE_DIR / "src"
for _p in (str(_CHALLENGE_DIR), str(_SRC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from src.afm_twin import (  # noqa: E402
    AFMDigitalTwin,
    CantileverParams,
    ContactModelParams,
    FeedbackParams,
    Sample2D,
    ScanParams,
    TipParams,
    convolve_tip_2d,
)
from src.afm_twin.cbf_risk import (  # noqa: E402
    CBFControlParams,
    cbf_velocity_ceiling,
    compute_dynamic_lookahead_px,
    predict_scan_risk,
    run_cbf_contact_scan,
)
from src.afm_twin.contact import run_contact_scan, solve_contact_equilibrium  # noqa: E402
from src.afm_twin.diff_twin import (  # noqa: E402
    differentiable_tip_dilation,
    inverse_recover_params_ift,
    solve_dmt_equilibrium_diff,
    solve_jkr_equilibrium_diff,
    verify_ift_gradcheck,
)
from src.afm_twin.forces import MODEL_DMT, MODEL_JKR  # noqa: E402
from src.afm_twin.sweep_cbf_frontier import (  # noqa: E402
    build_frontier_morphologies,
    default_frontier_twin,
)


class TestExactIFTDiffTwin(unittest.TestCase):
    """Verify O(1)-memory exact IFT gradients, Numba parity, tip dilation, and inverse SysID."""

    def test_ift_gradcheck_dmt_jkr_and_end_to_end(self) -> None:
        res = verify_ift_gradcheck(eps=1e-6, atol=1e-6, rtol=1e-5)
        self.assertTrue(res["dmt_gradcheck_pass"], f"DMT gradcheck failed: {res}")
        self.assertTrue(res["jkr_gradcheck_pass"], f"JKR gradcheck failed: {res}")
        self.assertTrue(res["e2e_gradcheck_pass"], f"E2E gradcheck failed: {res}")
        self.assertLess(res["dmt_max_rel_err"], 1e-5)
        self.assertLess(res["jkr_max_rel_err"], 1e-5)
        self.assertLess(res["e2e_max_rel_err"], 1e-5)

    def test_dmt_and_jkr_exact_parity_with_numba_contact_solver(self) -> None:
        a0 = 0.2e-9
        k_val = 1.2
        R_val = 15e-9
        E_val = 1.5e9
        w_val = 0.08
        delta0s = np.array([0.3e-9, 1.5e-9, 4.0e-9, 9.0e-9], dtype=np.float64)

        # DMT parity
        d_diff, f_diff, q_diff = solve_dmt_equilibrium_diff(
            torch.tensor(delta0s, dtype=torch.float64),
            torch.tensor(k_val, dtype=torch.float64),
            torch.tensor(R_val, dtype=torch.float64),
            torch.tensor(E_val, dtype=torch.float64),
            torch.tensor(w_val, dtype=torch.float64),
        )
        for i, d0 in enumerate(delta0s):
            z_c = a0 - float(d0)
            q_nb, f_nb, d_nb, _, ic = solve_contact_equilibrium(
                z_c, 0.0, k_val, R_val, E_val, w_val, a0, MODEL_DMT, True, True
            )
            self.assertTrue(ic)
            self.assertAlmostEqual(float(d_diff[i]), a0 - d_nb, delta=1e-18)
            self.assertAlmostEqual(float(f_diff[i]), f_nb, delta=1e-18)
            self.assertAlmostEqual(float(q_diff[i]), q_nb, delta=1e-18)

        # JKR parity
        d_jkr, f_jkr, q_jkr, a_jkr = solve_jkr_equilibrium_diff(
            torch.tensor(delta0s, dtype=torch.float64),
            torch.tensor(k_val, dtype=torch.float64),
            torch.tensor(R_val, dtype=torch.float64),
            torch.tensor(E_val, dtype=torch.float64),
            torch.tensor(w_val, dtype=torch.float64),
        )
        for i, d0 in enumerate(delta0s):
            z_c = a0 - float(d0)
            q_nb, f_nb, d_nb, a_nb, ic = solve_contact_equilibrium(
                z_c, 0.0, k_val, R_val, E_val, w_val, a0, MODEL_JKR, True, True
            )
            self.assertTrue(ic)
            self.assertAlmostEqual(float(d_jkr[i]), a0 - d_nb, delta=1e-17)
            self.assertAlmostEqual(float(f_jkr[i]), f_nb, delta=1e-17)
            self.assertAlmostEqual(float(a_jkr[i]), a_nb, delta=1e-17)

    def test_exact_tip_dilation_zero_flat_bias_and_numba_parity(self) -> None:
        # Zero flat-surface bias
        flat = torch.full((16, 16), 12.345e-9, dtype=torch.float64)
        R_t = torch.tensor(15e-9, dtype=torch.float64)
        out_exact = differentiable_tip_dilation(flat, 10e-9, 10e-9, R_t, kernel_radius=4, mode="exact")
        out_soft = differentiable_tip_dilation(flat, 10e-9, 10e-9, R_t, kernel_radius=4, mode="soft")
        self.assertEqual(float((out_exact - flat).abs().max()), 0.0)
        # Bias-free softmax expectation has <0.05 nm negative smoothing (vs +0.78 nm LogSumExp bias)
        self.assertLess(float((out_soft - flat).abs().max()), 0.05e-9)

        # Exact parity with Numba Villarrubia dilation on nanoparticles
        samp = Sample2D.nanoparticles(nx=32, ny=32, scan_size_x=500e-9, scan_size_y=500e-9, seed=7)
        tip = TipParams(radius=15e-9, shape="parabolic")
        h_numba = convolve_tip_2d(samp.height, samp.dx, samp.dy, tip)
        h_torch = differentiable_tip_dilation(
            torch.tensor(samp.height, dtype=torch.float64),
            samp.dx,
            samp.dy,
            torch.tensor(tip.radius, dtype=torch.float64),
            kernel_radius=4,
            mode="exact",
        ).numpy()
        np.testing.assert_allclose(h_torch, h_numba, rtol=0.0, atol=1e-15)

    def test_millisecond_end_to_end_inverse_recovery_five_params(self) -> None:
        samp = Sample2D.nanoparticles(
            nx=32, ny=32, scan_size_x=400e-9, scan_size_y=400e-9, n_particles=6, seed=7
        )
        res = inverse_recover_params_ift(
            samp.height,
            samp.dx,
            samp.dy,
            scan_speed=8.0e-6,
            true_params={
                "E_star": 1.2e9,
                "w": 0.08,
                "R_tip": 14e-9,
                "ki": 2400.0,
                "bandwidth_hz": 1600.0,
            },
            seed=42,
        )
        self.assertLess(res["max_rel_error_pct"], 2.0, f"Inverse recovery error too large: {res}")
        self.assertLess(res["opt_wall_time_ms"], 3000.0)


class TestCBFRiskAndCausality(unittest.TestCase):
    """Verify strict causality, disabled-path parity, zero-parachuting/crash barriers, and risk rollout."""

    def test_strict_causality_zero_future_lookahead(self) -> None:
        twin = default_frontier_twin(tip_radius=10e-9, seed=42)
        sc_nc = replace(twin.scan, include_tip_convolution=False)
        samp = Sample2D.step_grating(
            nx=64, ny=24, scan_size_x=2.0e-6, scan_size_y=2.0e-6, step_height=40e-9
        )
        y0, x0 = 10, 32
        h_pert = samp.height.copy()
        h_pert[y0, x0 + 1 :] += 200e-9
        h_pert[y0 + 1 :, :] += 200e-9
        samp_pert = Sample2D(
            height=h_pert,
            scan_size_x=samp.scan_size_x,
            scan_size_y=samp.scan_size_y,
            modulus=samp.modulus,
            adhesion=samp.adhesion,
            viscosity=samp.viscosity,
        )

        for mode in ("asymmetric_cbf", "cbf_preshaping"):
            cbf = CBFControlParams(controller_mode=mode, v_min=2e-6, v_max=30e-6, f_max=12e-9)
            r1 = run_cbf_contact_scan(
                samp, twin.cantilever, twin.tip, twin.contact_model, twin.feedback, sc_nc, cbf
            )
            r2 = run_cbf_contact_scan(
                samp_pert, twin.cantilever, twin.tip, twin.contact_model, twin.feedback, sc_nc, cbf
            )
            # Every past row y < y0 AND current row x <= x0 must be BITWISE IDENTICAL
            self.assertEqual(float(np.max(np.abs(r1.trace_height[:y0, :] - r2.trace_height[:y0, :]))), 0.0)
            self.assertEqual(float(np.max(np.abs(r1.trace_height[y0, : x0 + 1] - r2.trace_height[y0, : x0 + 1]))), 0.0)
            self.assertEqual(float(np.max(np.abs(r1.trace_scan_speed[y0, : x0 + 1] - r2.trace_scan_speed[y0, : x0 + 1]))), 0.0)
            self.assertEqual(float(np.max(np.abs(r1.trace_peak_force[y0, : x0 + 1] - r2.trace_peak_force[y0, : x0 + 1]))), 0.0)

    def test_disabled_path_parity(self) -> None:
        twin = default_frontier_twin(tip_radius=10e-9, seed=7)
        samp = Sample2D.step_grating(nx=48, ny=16, scan_size_x=2.0e-6, scan_size_y=2.0e-6)

        # 1. cbf_preshaping(beta_ff=0) == asymmetric_cbf identically
        r_cbf = run_cbf_contact_scan(
            samp,
            twin.cantilever,
            twin.tip,
            twin.contact_model,
            twin.feedback,
            twin.scan,
            CBFControlParams(controller_mode="asymmetric_cbf", v_min=2e-6, v_max=25e-6, f_max=12e-9),
        )
        r_off = run_cbf_contact_scan(
            samp,
            twin.cantilever,
            twin.tip,
            twin.contact_model,
            twin.feedback,
            twin.scan,
            CBFControlParams(
                controller_mode="cbf_preshaping", v_min=2e-6, v_max=25e-6, f_max=12e-9, beta_ff=0.0
            ),
        )
        np.testing.assert_array_equal(r_cbf.trace_height, r_off.trace_height)
        np.testing.assert_array_equal(r_cbf.trace_scan_speed, r_off.trace_scan_speed)

        # 2. const_slow(midpoint_sampling=False) == contact.py run_contact_scan
        r_base = run_contact_scan(
            samp, twin.cantilever, twin.tip, twin.contact_model, twin.feedback, twin.scan
        )
        r_slow = run_cbf_contact_scan(
            samp,
            twin.cantilever,
            twin.tip,
            twin.contact_model,
            twin.feedback,
            twin.scan,
            CBFControlParams(controller_mode="const_slow", v_min=2e-6, v_max=2e-6, midpoint_sampling=False),
        )
        np.testing.assert_allclose(r_slow.trace_height, r_base.trace_height, rtol=0.0, atol=1e-15)
        np.testing.assert_allclose(r_slow.retrace_height, r_base.retrace_height, rtol=0.0, atol=1e-15)

    def test_zero_parachuting_and_zero_force_violations_across_all_4_morphologies(self) -> None:
        twin = default_frontier_twin(tip_radius=10e-9, seed=11)
        morphs = build_frontier_morphologies(nx=96, ny=32, seed=42)
        f_max = 12e-9

        for name, samp in morphs.items():
            r_fast = run_cbf_contact_scan(
                samp,
                twin.cantilever,
                twin.tip,
                twin.contact_model,
                twin.feedback,
                twin.scan,
                CBFControlParams(controller_mode="const_fast", v_min=2e-6, v_max=30e-6, f_max=f_max),
            )
            r_cbf = run_cbf_contact_scan(
                samp,
                twin.cantilever,
                twin.tip,
                twin.contact_model,
                twin.feedback,
                twin.scan,
                CBFControlParams(controller_mode="asymmetric_cbf", v_min=2e-6, v_max=30e-6, f_max=f_max),
            )
            r_pre = run_cbf_contact_scan(
                samp,
                twin.cantilever,
                twin.tip,
                twin.contact_model,
                twin.feedback,
                twin.scan,
                CBFControlParams(controller_mode="cbf_preshaping", v_min=2e-6, v_max=30e-6, f_max=f_max),
            )

            self.assertEqual(r_cbf.metadata["parachuting_pixels"], 0, f"{name} asymmetric_cbf parachuted")
            self.assertEqual(r_pre.metadata["parachuting_pixels"], 0, f"{name} cbf_preshaping parachuted")
            self.assertEqual(r_cbf.metadata["force_violation_pixels"], 0, f"{name} asymmetric_cbf force viol")
            self.assertEqual(r_pre.metadata["force_violation_pixels"], 0, f"{name} cbf_preshaping force viol")
            self.assertGreater(
                r_pre.metadata["speedup_vs_vmin"],
                r_cbf.metadata["speedup_vs_vmin"],
                f"{name}: cbf_preshaping should beat asymmetric_cbf speedup",
            )
            self.assertLess(
                r_pre.metadata["trace_retrace_rmse"],
                r_cbf.metadata["trace_retrace_rmse"],
                f"{name}: cbf_preshaping should reduce trace-retrace RMSE vs asymmetric_cbf",
            )
            if name in ("step_grating", "steep_pillar_array"):
                self.assertGreater(r_fast.metadata["parachuting_pixels"], 0)
                self.assertGreater(r_fast.metadata["force_violation_pixels"], 0)

    def test_dynamic_lookahead_and_cbf_ceiling_bounds(self) -> None:
        self.assertEqual(compute_dynamic_lookahead_px(1e-6, 2e-4, 20e-9), 2)
        self.assertEqual(compute_dynamic_lookahead_px(40e-6, 1.5e-3, 10e-9), 9)
        self.assertEqual(compute_dynamic_lookahead_px(200e-6, 5e-3, 5e-9), 24)

        v_tgt, v_down, v_up = cbf_velocity_ceiling(
            err=0.0,
            s_pos=1.0,
            s_neg=2.0,
            ki_eff=2000.0,
            e_sat_down=4e-9,
            e_max_up=8e-9,
            alpha_down=0.5,
            alpha_up=0.5,
            gamma_cbf=1.0,
            v_min=1e-6,
            v_max=40e-6,
        )
        self.assertAlmostEqual(v_down, 2.0e-6, places=12)
        self.assertAlmostEqual(v_up, 8.0e-6, places=12)
        self.assertAlmostEqual(v_tgt, 2.0e-6, places=12)

    def test_predict_scan_risk_calibration(self) -> None:
        twin = default_frontier_twin(tip_radius=10e-9, seed=42)
        twin = twin.with_overrides(scan={"substeps_per_pixel": 12})
        samp = Sample2D.step_grating(
            nx=64, ny=24, scan_size_x=2.0e-6, scan_size_y=2.0e-6, step_height=40e-9
        )
        rep_fast = predict_scan_risk(
            samp, 1.2e-9, {"controller_mode": "const_fast", "v_max": 30e-6, "f_max": 12e-9}, n_mc=8, twin=twin
        )
        rep_cbf = predict_scan_risk(
            samp, 1.2e-9, {"controller_mode": "cbf_preshaping", "v_min": 2e-6, "v_max": 30e-6, "f_max": 12e-9}, n_mc=8, twin=twin
        )
        self.assertEqual(rep_fast.p_parachuting, 1.0)
        self.assertEqual(rep_fast.p_force_violation, 1.0)
        self.assertEqual(rep_fast.recommended_action, "ENABLE_CBF_PRESHAPING")
        self.assertEqual(rep_cbf.p_parachuting, 0.0)
        self.assertEqual(rep_cbf.p_force_violation, 0.0)
        self.assertEqual(rep_cbf.recommended_action, "SAFE_EXECUTE")
        self.assertLess(rep_cbf.tracking_rmse_mean, 0.2 * rep_fast.tracking_rmse_mean)
        self.assertGreater(rep_cbf.cbf_safe_speed_ceiling_m_s, 1e-6)


if __name__ == "__main__":
    unittest.main(verbosity=2)
