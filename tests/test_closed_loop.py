"""End-to-end tests for the unified 5-stage ``ClosedLoopAFMTwin`` facade."""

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

import sys
import unittest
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
)
from validation.active_probe_fim import default_rigid_si_actions
from validation.nhf_loader import DEFAULT_NHF_DIR, load_nhf_scan


class TestClosedLoopAFMTwin(unittest.TestCase):
    """Verify all 5 stages of ClosedLoopAFMTwin end-to-end without altering underlying math."""

    @unittest.skipUnless(
        (DEFAULT_NHF_DIR / "Bob_A_1.nhf").exists(),
        "Nanosurf .nhf dataset not present in data/nanosurf_roughness_silicon/",
    )
    def test_stage1_identify_and_stage2_invert_on_dev_nhf(self) -> None:
        dev_file = DEFAULT_NHF_DIR / "Bob_A_1.nhf"
        self.assertTrue(dev_file.exists(), f"Missing dev scan {dev_file}")
        scan = load_nhf_scan(dev_file, load_aux_channels=True)

        cl = ClosedLoopAFMTwin.nanosurf_driveafm()
        cal = cl.identify(scan.trace_height_m, scan.retrace_height_m, scan, max_lines=32)

        # Stage 1 receipts: positive physical gains + FPGA invariant K_I^(V)
        self.assertFalse(cal.sysid.vetoed_fallback)
        self.assertGreater(cal.sysid.ki_inv_s, 300.0)
        self.assertGreater(cal.sysid.bandwidth_hz, 200.0)
        self.assertTrue(np.isfinite(cal.fpga_ki_v_m_s_v))
        self.assertAlmostEqual(cal.fpga_ki_v_m_s_v, 2.45e-4, delta=0.15e-4)
        self.assertAlmostEqual(cl.twin.feedback.ki, cal.sysid.ki_inv_s, places=6)

        # Stage 2 receipts: exact zero-phase dual-channel lag cancellation + clean TR spectrum
        inv = cl.invert(scan.trace_height_m, scan.retrace_height_m, enable_tip_deconv=False)
        self.assertEqual(inv.height_zero_phase_m.shape, scan.trace_height_m.shape)
        self.assertTrue(np.all(np.isfinite(inv.height_zero_phase_m)))
        self.assertLess(inv.lag_symmetry_residual_px, 0.05)
        self.assertFalse(inv.anomaly_detected)

    def test_stage2_blind_tip_deconv_zero_flat_bias(self) -> None:
        # Flat plane must stay identically flat under exact morphological Matsunaga erosion
        cl = ClosedLoopAFMTwin.soft_contact()
        flat = np.zeros((32, 32), dtype=np.float64)
        inv = cl.invert(
            flat,
            flat,
            dx_m=5.0e-9,
            dy_m=5.0e-9,
            scan_speed_m_s=5.0e-6,
            enable_tip_deconv=True,
            tip_steps=15,
        )
        self.assertIsNotNone(inv.height_tip_deconv_m)
        assert inv.height_tip_deconv_m is not None
        self.assertLess(float(np.max(np.abs(inv.height_tip_deconv_m))), 1e-12)

    def test_stage3_design_probe_wear_cap_and_cond_collapse(self) -> None:
        cl = ClosedLoopAFMTwin.nanosurf_driveafm()
        subset = [
            a
            for a in default_rigid_si_actions()
            if a.name in ("wm_topo_0.5nN_12ums", "wm_topo_hires_1nm_4ums", "wm_fc_20nN", "wm_fc_35nN")
        ]
        probe = cl.design_probe(
            f_max=20.0e-9,
            sample_class="rigid_si",
            actions=subset,
            schedule_size=3,
            max_workers=1,
        )
        self.assertTrue(probe.wear_cap_satisfied)
        self.assertTrue(all(f <= 20.0 + 1e-6 for f in probe.chosen_peak_forces_nN))
        vetoed_names = {v["name"] for v in probe.vetoed_unsafe_actions}
        self.assertIn("wm_fc_35nN", vetoed_names)
        self.assertGreater(probe.cond_reduction_factor, 1000.0)
        self.assertLess(probe.active_modulus_crlb_pct, 15.0)

    def test_stage4_certify_and_stage5_scan_all_modes_and_ift(self) -> None:
        sample = Sample2D.step_grating(
            nx=64,
            ny=16,
            scan_size_x=2.0e-6,
            scan_size_y=0.5e-6,
            step_height=40.0e-9,
            n_periods=3,
            edge_width=10.0e-9,
            modulus=100.0e9,
            adhesion=0.05,
            viscosity=5e2,
        )

        # Stage 4: Pre-flight certification cleanly separates unsafe const_fast vs safe cbf_preshaping
        cl = ClosedLoopAFMTwin(
            twin=AFMDigitalTwin(
                cantilever=CantileverParams(k=0.5, f0=65e3, Q=50.0),
                feedback=FeedbackParams(
                    kp=0.25,
                    ki=1200.0,
                    bandwidth_hz=1200.0,
                    piezo_order=2,
                    piezo_damping=0.75,
                    setpoint_force=4.0e-9,
                ),
                scan=ScanParams(
                    scan_speed=2.0e-6,
                    trace_retrace=True,
                    noise_floor_z=0.05e-9,
                    substeps_per_pixel=8,
                ),
            )
        )
        cert_fast = cl.certify(
            sample,
            sample_std=1.0e-9,
            controls=CBFControlParams(controller_mode="const_fast", v_max=30.0e-6, f_max=12.0e-9),
            mode="contact",
            n_mc=4,
            seed=7,
        )
        cert_cbf = cl.certify(
            sample,
            sample_std=1.0e-9,
            controls=CBFControlParams(controller_mode="cbf_preshaping", v_min=2.0e-6, v_max=30.0e-6, f_max=12.0e-9),
            mode="contact",
            n_mc=4,
            seed=7,
        )
        self.assertEqual(cert_fast.recommended_action, "ENABLE_CBF_PRESHAPING")
        self.assertEqual(cert_cbf.recommended_action, "SAFE_EXECUTE")
        self.assertEqual(cert_cbf.p_parachuting, 0.0)
        self.assertEqual(cert_cbf.p_force_violation, 0.0)

        # Stage 5a: Contact Asymmetric CBF Z-pre-shaping
        res_cbf = cl.scan(
            sample,
            controls=CBFControlParams(controller_mode="cbf_preshaping", v_min=2.0e-6, v_max=30.0e-6, f_max=12.0e-9),
            mode="contact",
            adaptive_cbf=True,
        )
        self.assertEqual(res_cbf.metadata["parachuting_fraction"], 0.0)
        self.assertLessEqual(res_cbf.metadata["peak_force_max"], 12.0e-9)
        self.assertGreater(res_cbf.metadata["speedup_vs_vmin"], 3.0)

        # Stage 5b: Unified tapping & WaveMode execution
        cl_tap = ClosedLoopAFMTwin.standard_tapping()
        res_tap = cl_tap.scan(sample, controls={"scan_speed": 10.0e-6}, mode="tapping", adaptive_cbf=True)
        self.assertEqual(res_tap.trace_height.shape, sample.shape)
        self.assertTrue(np.all(np.isfinite(res_tap.trace_height)))

        cl_wm = ClosedLoopAFMTwin.nanosurf_driveafm()
        res_wm = cl_wm.scan(sample, controls={"scan_speed": 8.0e-6}, mode="wavemode", adaptive_cbf=True)
        self.assertEqual(res_wm.trace_height.shape, sample.shape)
        self.assertIsNotNone(res_wm.trace_baseline)

        # Stage 5c: Exact O(1)-memory IFT differentiable forward/backward pass
        diff_out = cl.scan(sample, controls={"scan_speed": 10.0e-6}, differentiable=True)
        self.assertEqual(tuple(diff_out.trace_height.shape), sample.shape)
        loss = (diff_out.trace_height ** 2).mean() + (diff_out.trace_force ** 2).mean()
        loss.backward()
        self.assertTrue(np.isfinite(float(loss.item())))


if __name__ == "__main__":
    unittest.main(verbosity=2)
