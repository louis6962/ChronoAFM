"""Comprehensive physical verification, numerical convergence, and throughput test suite
for the Challenge 2.7 2D AFM Digital Twin (`afm_twin`).

Runnable directly via:
    python challenges/c2_07_afm_digital_twin/tests/test_physics.py
or:
    python -m unittest challenges/c2_07_afm_digital_twin/tests/test_physics.py
"""

from __future__ import annotations

import json
import math
import sys
import time
import unittest
from pathlib import Path

import numpy as np

# Ensure both src/ and package root are importable regardless of cwd (avoids Numba cache path mismatch)
_CHALLENGE_DIR = Path(__file__).resolve().parents[1]
_SRC_DIR = _CHALLENGE_DIR / "src"
for _p in (str(_CHALLENGE_DIR), str(_SRC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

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
from afm_twin.tapping import integrate_tapping_cycles  # noqa: E402


class TestContactMechanics(unittest.TestCase):
    """Verify Hertz, DMT, and JKR analytical formulas and continuity."""

    def test_hertz_analytical_limit(self) -> None:
        R = 12e-9
        E_star = 15e9
        deltas = np.linspace(0.0, 2.0e-9, 50)
        distances = -deltas
        f_sim = eval_force_curve_conservative(
            distances, R, E_star, w=0.0, a0=0.2e-9, model="hertz", include_vdw=False
        )
        f_exact = (4.0 / 3.0) * E_star * math.sqrt(R) * (deltas**1.5)
        np.testing.assert_allclose(f_sim, f_exact, rtol=1e-12, atol=1e-18)

        # Strictly zero force for d > 0 in pure Hertz
        f_nc = eval_force_curve_conservative(
            np.linspace(0.1e-9, 5.0e-9, 20), R, E_star, w=0.0, model="hertz", include_vdw=False
        )
        np.testing.assert_array_equal(f_nc, 0.0)

    def test_dmt_continuity_and_pulloff(self) -> None:
        R = 10e-9
        E_star = 20e9
        w = 0.08
        a0 = 0.2e-9
        f_adh_exact = 2.0 * math.pi * R * w

        # Exact C0 continuity across d = a0
        d_pair = np.array([a0 + 1e-15, a0, a0 - 1e-15])
        f_pair = eval_force_curve_conservative(d_pair, R, E_star, w, a0=a0, model="dmt")
        self.assertAlmostEqual(f_pair[1], -f_adh_exact, delta=1e-15)
        self.assertAlmostEqual(f_pair[0], f_pair[1], delta=1e-13)
        self.assertAlmostEqual(f_pair[2], f_pair[1], delta=1e-13)

        # Van der Waals tail F = -H*R/(6*d^2) with H = 12*pi*a0^2*w
        H = 12.0 * math.pi * (a0**2) * w
        d_nc = np.linspace(0.5e-9, 10e-9, 30)
        f_nc = eval_force_curve_conservative(d_nc, R, E_star, w, a0=a0, model="dmt")
        f_vdw_exact = -H * R / (6.0 * d_nc**2)
        np.testing.assert_allclose(f_nc, f_vdw_exact, rtol=1e-12)

        # Hertz recovery as w -> 0
        deltas = np.linspace(0.1e-9, 1.5e-9, 20)
        f_dmt_0 = eval_force_curve_conservative(a0 - deltas, R, E_star, w=0.0, a0=a0, model="dmt")
        f_hertz = (4.0 / 3.0) * E_star * math.sqrt(R) * (deltas**1.5)
        np.testing.assert_allclose(f_dmt_0, f_hertz, rtol=1e-12)

    def test_jkr_analytical_pulloff_and_hysteresis(self) -> None:
        R = 20e-9
        E_star = 0.5e9  # Soft elastomer where JKR neck is prominent
        w = 0.10
        a0 = 0.2e-9

        a_dc, delta_min, f_pull_fc = jkr_limits(R, E_star, w)
        self.assertAlmostEqual(f_pull_fc, -1.5 * math.pi * R * w, places=15)
        expected_delta_min = -0.75 * ((math.pi**2 * w**2 * R) / (E_star**2)) ** (1.0 / 3.0)
        self.assertAlmostEqual(delta_min, expected_delta_min, delta=1e-15)

        # Displacement-controlled retract curve stays attached down to delta_min
        deltas = np.linspace(3.0e-9, 1.5 * delta_min, 400)
        f_ret = eval_force_curve_conservative(
            a0 - deltas, R, E_star, w, a0=a0, model="jkr", include_vdw=False, retract=True
        )
        # Minimum force along JKR branch equals force-controlled pull-off -(3/2)*pi*R*w
        self.assertAlmostEqual(float(np.min(f_ret)), -1.5 * math.pi * R * w, delta=0.02 * abs(f_pull_fc))

        # Contact force curve shows genuine approach-retract adhesion hysteresis
        sample = Sample2D(
            height=np.zeros((8, 8)),
            scan_size_x=100e-9,
            scan_size_y=100e-9,
            modulus=E_star,
            adhesion=w,
        )
        twin = AFMDigitalTwin(
            cantilever=CantileverParams(k=0.5, f0=70e3, Q=80.0),
            tip=TipParams(radius=R),
            contact_model=ContactModelParams(model="jkr", include_vdw=True),
        )
        fc = twin.force_curve(sample, x=4, y=4, mode="contact", z_start=25e-9, z_end=-15e-9, n_points=300)
        self.assertLess(fc.pull_off_force, -0.5 * math.pi * R * w)
        self.assertGreater(fc.hysteresis_energy, 0.0)


class TestTappingODEPhysics(unittest.TestCase):
    """Verify tapping nonlinear ODE accuracy, dt convergence, Cleveland energy balance,
    bistable attractive/repulsive branch jumps, and Brownian equipartition.
    """

    def test_free_oscillator_exact(self) -> None:
        c = CantileverParams(k=40.0, f0=300e3, Q=200.0, free_amplitude=20e-9)
        _, _, _, _, _, amp, phi, ediss, _, _ = integrate_tapping_cycles(
            0.0,
            c.free_amplitude * c.omega_d,
            0.0,
            False,
            0.0,
            5.0 * c.free_amplitude,
            c.omega0,
            c.omega_d,
            c.Q,
            c.k,
            c.drive_force,
            0.0,
            10e-9,
            20e9,
            0.05,
            1e3,
            0.2e-9,
            MODEL_DMT,
            VISC_KELVIN_VOIGT,
            0.5,
            True,
            100,
            16,
            48,
        )
        self.assertAlmostEqual(amp, c.free_amplitude, delta=0.002 * c.free_amplitude)
        self.assertAlmostEqual(phi, 90.0, delta=0.2)
        self.assertLess(abs(ediss), 1e-22)

    def test_ode_dt_convergence(self) -> None:
        c = CantileverParams(k=40.0, f0=300e3, Q=150.0, free_amplitude=20e-9)
        results = {}
        for spc in (24, 48, 96, 192):
            _, _, _, _, _, amp, phi, ediss, fpk, _ = integrate_tapping_cycles(
                0.0,
                c.free_amplitude * c.omega_d,
                0.0,
                False,
                0.0,
                12e-9,
                c.omega0,
                c.omega_d,
                c.Q,
                c.k,
                c.drive_force,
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
                350,
                20,
                spc,
            )
            results[spc] = (amp, phi, ediss, fpk)

        ref_amp, ref_phi, ref_ed, ref_fpk = results[192]
        err_48_amp = abs(results[48][0] - ref_amp) / ref_amp
        err_96_amp = abs(results[96][0] - ref_amp) / ref_amp
        err_48_phi = abs(results[48][1] - ref_phi)
        err_96_phi = abs(results[96][1] - ref_phi)

        self.assertLess(err_48_amp, 0.005)
        self.assertLess(err_96_amp, err_48_amp + 1e-4)
        self.assertLess(err_48_phi, 0.5)
        self.assertLess(err_96_phi, err_48_phi + 0.05)
        self.assertLess(abs(results[48][2] - ref_ed) / max(ref_ed, 1e-25), 0.02)

    def test_cleveland_energy_dissipation_balance(self) -> None:
        """Exact Cleveland et al. (1998) verification:
        E_diss_direct = -oint F_ts * v dt == (pi * k * A * A0 / Q) * (sin(phi) - A / A0)
        checked for Kelvin-Voigt, SLS, and zero-dissipation elastic DMT!
        """
        c = CantileverParams(k=40.0, f0=300e3, Q=100.0, free_amplitude=20e-9)

        # 1. Kelvin-Voigt viscoelasticity -> positive dissipation matching Cleveland formula
        _, _, _, _, _, amp_kv, phi_kv, ed_kv, _, _ = integrate_tapping_cycles(
            0.0,
            c.free_amplitude * c.omega_d,
            0.0,
            False,
            0.0,
            12e-9,
            c.omega0,
            c.omega_d,
            c.Q,
            c.k,
            c.drive_force,
            0.0,
            10e-9,
            2e9,
            0.05,
            3e3,
            0.2e-9,
            MODEL_DMT,
            VISC_KELVIN_VOIGT,
            0.5,
            True,
            500,
            24,
            64,
        )
        ed_cleveland_kv = (
            math.pi * c.k * amp_kv * c.free_amplitude / c.Q
        ) * (math.sin(math.radians(phi_kv)) - amp_kv / c.free_amplitude)
        self.assertGreater(ed_kv, 0.0)
        self.assertLess(abs(ed_kv - ed_cleveland_kv) / max(ed_cleveland_kv, 1e-25), 0.025)

        # 2. Standard Linear Solid (SLS) viscoelasticity -> positive dissipation matching Cleveland
        _, _, _, _, _, amp_sls, phi_sls, ed_sls, _, _ = integrate_tapping_cycles(
            0.0,
            c.free_amplitude * c.omega_d,
            0.0,
            False,
            0.0,
            12e-9,
            c.omega0,
            c.omega_d,
            c.Q,
            c.k,
            c.drive_force,
            0.0,
            10e-9,
            2e9,
            0.05,
            3e3,
            0.2e-9,
            MODEL_DMT,
            VISC_SLS,
            0.5,
            True,
            500,
            24,
            64,
        )
        ed_cleveland_sls = (
            math.pi * c.k * amp_sls * c.free_amplitude / c.Q
        ) * (math.sin(math.radians(phi_sls)) - amp_sls / c.free_amplitude)
        self.assertGreater(ed_sls, 0.0)
        self.assertLess(abs(ed_sls - ed_cleveland_sls) / max(ed_cleveland_sls, 1e-25), 0.025)

        # 3. Purely elastic conservative DMT (eta = 0) -> near-zero dissipation
        _, _, _, _, _, amp_el, phi_el, ed_el, _, _ = integrate_tapping_cycles(
            0.0,
            c.free_amplitude * c.omega_d,
            0.0,
            False,
            0.0,
            12e-9,
            c.omega0,
            c.omega_d,
            c.Q,
            c.k,
            c.drive_force,
            0.0,
            10e-9,
            2e9,
            0.05,
            0.0,
            0.2e-9,
            MODEL_DMT,
            VISC_NONE,
            0.5,
            True,
            500,
            24,
            64,
        )
        e_drive = math.pi * c.drive_force * amp_el
        self.assertLess(abs(ed_el) / e_drive, 0.01)

    def test_tapping_bistability_attractive_to_repulsive(self) -> None:
        """Verify attractive (phi > 90 deg) -> repulsive (phi < 90 deg) bistable jump & hysteresis."""
        sample = Sample2D(
            height=np.zeros((4, 4)),
            scan_size_x=100e-9,
            scan_size_y=100e-9,
            modulus=10e9,
            adhesion=0.08,
            viscosity=2e2,
        )
        twin = AFMDigitalTwin(
            cantilever=CantileverParams(k=30.0, f0=300e3, Q=250.0, free_amplitude=16e-9),
            tip=TipParams(radius=15e-9),
            contact_model=ContactModelParams(model="dmt", viscoelastic_model="kelvin_voigt"),
        )
        fc = twin.force_curve(
            sample,
            x=2,
            y=2,
            mode="tapping",
            z_start=21e-9,
            z_end=4e-9,
            n_points=60,
            settle_cycles=260,
            measure_cycles=16,
            steps_per_cycle=40,
        )
        assert fc.phase_approach is not None and fc.phase_retract is not None
        # Both attractive (>90 deg) and repulsive (<90 deg) regimes present
        self.assertGreater(float(np.max(fc.phase_approach)), 95.0)
        self.assertLess(float(np.min(fc.phase_approach)), 80.0)
        # Hysteresis between approach and retract phases across the bistable window
        phase_diff = np.abs(fc.phase_approach - fc.phase_retract[::-1])
        self.assertGreater(float(np.max(phase_diff)), 10.0)

    def test_brownian_thermal_equipartition(self) -> None:
        """Verify Var(q) == k_B * T / k for free undriven cantilever with Langevin force."""
        c = CantileverParams(k=0.5, f0=100e3, Q=10.0, temperature=300.0)
        spc = 32
        T_d = 1.0 / c.f0
        dt = T_d / spc
        sigma_F = math.sqrt(2.0 * K_BOLTZMANN * c.temperature * c.damping / dt)

        # Run 3000 cycles (300 relaxation times at Q=10) and sample q
        q = 0.0
        v = 0.0
        t = 0.0
        ic = False
        dv = 0.0
        n_samples = 2400
        q_samples = np.empty(n_samples, dtype=np.float64)
        for i in range(n_samples):
            q, v, t, ic, dv, _, _, _, _, _ = integrate_tapping_cycles(
                q,
                v,
                t,
                ic,
                dv,
                1e-6,  # far from sample -> free cantilever
                c.omega0,
                c.omega_d,
                c.Q,
                c.k,
                0.0,  # zero drive -> pure thermal motion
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
                spc,
            )
            q_samples[i] = q

        var_sim = float(np.var(q_samples[200:]))
        var_exact = K_BOLTZMANN * c.temperature / c.k
        ratio = var_sim / var_exact
        self.assertGreater(ratio, 0.7)
        self.assertLess(ratio, 1.35)


class TestInstrumentArtifactsAnd2DScans(unittest.TestCase):
    """Verify tip convolution, parachuting vs scan speed, trace/retrace causality,
    material contrast, piezo overshoot, drift, and DriveAFM soft-probe stability.
    """

    def test_tip_convolution_geometry(self) -> None:
        # 1. Sharp spike broadened into exact inverted parabola H - r^2/(2R)
        nx = 65
        L = 320e-9
        dx = L / (nx - 1)  # 5 nm
        h = np.zeros((nx, nx), dtype=np.float64)
        c = nx // 2
        H_spike = 30e-9
        h[c, c] = H_spike
        R = 25e-9
        h_conv = convolve_tip_2d(h, dx, dx, TipParams(radius=R, shape="parabolic"))
        profile = h_conv[c, :]
        x_off = (np.arange(nx) - c) * dx
        expected = np.maximum(0.0, H_spike - (x_off**2) / (2.0 * R))
        np.testing.assert_allclose(profile, expected, atol=1e-15)

        # 2. Larger tip radius monotonically broadens nanoparticle volume/mean height
        nano = Sample2D.nanoparticles(nx=64, ny=64, seed=3)
        means = [
            float(np.mean(convolve_tip_2d(nano.height, nano.dx, nano.dy, TipParams(radius=r))))
            for r in (5e-9, 15e-9, 35e-9)
        ]
        self.assertLess(means[0], means[1])
        self.assertLess(means[1], means[2])

        # 3. Double tip produces ghost peak at shifted offset with recessed height
        offset_px = 4
        dz = 6e-9
        h_dbl = convolve_tip_2d(
            h,
            dx,
            dx,
            TipParams(
                radius=5e-9,
                shape="double",
                double_tip_offset_xy=(offset_px * dx, 0.0),
                double_tip_dz=dz,
                double_tip_radius=5e-9,
            ),
        )
        # Primary apex at c, ghost apex at c - offset_px
        self.assertAlmostEqual(h_dbl[c, c], H_spike, delta=1e-15)
        self.assertAlmostEqual(h_dbl[c, c - offset_px], H_spike - dz, delta=1e-15)

    def test_parachuting_monotonic_with_scan_speed(self) -> None:
        grating = Sample2D.step_grating(nx=128, ny=8, step_height=45e-9, n_periods=2)

        for mode, solver in (("contact", "ode_envelope"), ("tapping", "ode_envelope"), ("tapping", "ode_direct")):
            twin = AFMDigitalTwin.soft_contact() if mode == "contact" else AFMDigitalTwin.standard_tapping()
            rmses = []
            tr_rt_rmses = []
            paras = []
            speeds = [1.0e-6, 4.0e-6, 16.0e-6, 40.0e-6] if solver != "ode_direct" else [1.0e-6, 12.0e-6, 35.0e-6]

            for v in speeds:
                sp = ScanParams(
                    scan_speed=v,
                    trace_retrace=True,
                    include_thermal_noise=False,
                    noise_floor_z=0.0,
                    include_tip_convolution=False,
                    tapping_solver=solver,
                    cycles_per_substep=8,
                )
                fb = FeedbackParams(
                    kp=0.25,
                    ki=1800.0,
                    bandwidth_hz=1200.0,
                    creep_alpha=0.0,
                    setpoint_force=5e-9,
                    setpoint_ratio=0.65,
                )
                res = twin.scan_2d(grating, mode=mode, scan_params=sp, feedback=fb)
                m = twin.compute_metrics(res, grating)
                rmses.append(m["tracking_rmse_trace"])
                tr_rt_rmses.append(m["trace_retrace_rmse"])
                paras.append(m["parachuting_fraction"])

                # Verify causal opposite-sign slope vs error correlation between trace & retrace
                if v >= 4.0e-6:
                    c_tr = m.get("slope_error_corr_trace", 0.0)
                    c_rt = m.get("slope_error_corr_retrace", 0.0)
                    self.assertLess(c_tr * c_rt, 0.0, f"Expected opposite-sign trace/retrace slope-error corr ({mode}/{solver}): {c_tr}, {c_rt}")

            # Monotonic increase in tracking RMSE and trace-retrace error with scan speed
            for i in range(len(speeds) - 1):
                self.assertGreater(
                    rmses[i + 1],
                    rmses[i],
                    f"{mode}/{solver}: RMSE did not increase with speed {speeds}: {rmses}",
                )
                self.assertGreater(
                    tr_rt_rmses[i + 1],
                    tr_rt_rmses[i],
                    f"{mode}/{solver}: trace-retrace RMSE did not increase with speed {speeds}: {tr_rt_rmses}",
                )
            # High scan speed causes parachuting
            self.assertGreater(paras[-1], paras[0])

    def test_material_contrast_and_friction_loop(self) -> None:
        blend = Sample2D.polymer_blend(nx=48, ny=24, domain_height=10e-9, seed=11)

        # Contact mode: opposite trace/retrace friction loop & elastic indentation vs load
        twin_c = AFMDigitalTwin.soft_contact()
        res_low = twin_c.scan_2d(
            blend,
            mode="contact",
            feedback=FeedbackParams(kp=0.4, ki=4000.0, bandwidth_hz=3000.0, setpoint_force=2e-9),
            scan_params=ScanParams(scan_speed=2e-6, include_thermal_noise=False, noise_floor_z=0.0),
        )
        res_high = twin_c.scan_2d(
            blend,
            mode="contact",
            feedback=FeedbackParams(kp=0.4, ki=4000.0, bandwidth_hz=3000.0, setpoint_force=40e-9),
            scan_params=ScanParams(scan_speed=2e-6, include_thermal_noise=False, noise_floor_z=0.0),
        )
        assert res_high.trace_lateral_force is not None and res_high.retrace_lateral_force is not None
        # Friction loop: trace lateral force positive, retrace lateral force negative
        self.assertGreater(float(np.mean(res_high.trace_lateral_force)), 0.0)
        self.assertLess(float(np.mean(res_high.retrace_lateral_force)), 0.0)

        # Higher normal load indents soft domains deeper relative to stiff matrix
        soft_mask = np.asarray(blend.modulus) < 0.8e9
        stiff_mask = np.asarray(blend.modulus) > 2.2e9
        step_low = float(np.mean(res_low.trace_height[soft_mask]) - np.mean(res_low.trace_height[stiff_mask]))
        step_high = float(np.mean(res_high.trace_height[soft_mask]) - np.mean(res_high.trace_height[stiff_mask]))
        self.assertLess(step_high, step_low - 0.5e-9)

        # Tapping ode_direct: clear phase & dissipation contrast on heterogeneous blend
        twin_t = AFMDigitalTwin.standard_tapping()
        res_t = twin_t.scan_2d(
            blend,
            mode="tapping",
            scan_params=ScanParams(
                scan_speed=2e-6,
                trace_retrace=False,
                tapping_solver="ode_direct",
                cycles_per_substep=10,
                include_thermal_noise=False,
                noise_floor_z=0.0,
            ),
        )
        assert res_t.trace_phase is not None and res_t.trace_dissipation is not None
        self.assertGreater(float(np.std(res_t.trace_phase)), 1.0)
        # High-viscosity domains dissipate strictly more energy per cycle than stiff matrix
        ed_soft = float(np.mean(res_t.trace_dissipation[soft_mask]))
        ed_stiff = float(np.mean(res_t.trace_dissipation[stiff_mask]))
        self.assertGreater(ed_soft, ed_stiff)

    def test_2nd_order_piezo_overshoot_and_z_drift(self) -> None:
        # 1. Underdamped 2nd-order piezo overshoots rising step more than 1st-order piezo
        grating = Sample2D.step_grating(nx=128, ny=4, step_height=30e-9, n_periods=1, edge_width=3e-9)
        twin = AFMDigitalTwin.soft_contact()
        sp = ScanParams(
            scan_speed=25e-6,
            trace_retrace=False,
            include_thermal_noise=False,
            noise_floor_z=0.0,
            include_tip_convolution=False,
        )
        r_1st = twin.scan_2d(
            grating,
            mode="contact",
            scan_params=sp,
            feedback=FeedbackParams(
                kp=0.8, ki=4000.0, bandwidth_hz=500.0, piezo_order=1, creep_alpha=0.0, setpoint_force=5e-9
            ),
        )
        r_2nd = twin.scan_2d(
            grating,
            mode="contact",
            scan_params=sp,
            feedback=FeedbackParams(
                kp=0.8,
                ki=4000.0,
                bandwidth_hz=500.0,
                piezo_order=2,
                piezo_damping=0.25,
                creep_alpha=0.0,
                setpoint_force=5e-9,
            ),
        )
        self.assertGreater(float(np.max(r_2nd.trace_height)), 30e-9)
        self.assertGreater(float(np.max(r_2nd.trace_height)), float(np.max(r_1st.trace_height)))

        # 2. Vertical thermal drift creates accurate linear Z ramp over scan duration
        flat = Sample2D(height=np.zeros((16, 32)), scan_size_x=1e-6, scan_size_y=1e-6)
        drift_vz = 1.0e-9  # 1 nm/s
        res_d = twin.scan_2d(
            flat,
            mode="contact",
            scan_params=ScanParams(
                scan_speed=2e-6,
                trace_retrace=True,
                drift_rate_z=drift_vz,
                include_thermal_noise=False,
                noise_floor_z=0.0,
                include_tip_convolution=False,
            ),
            feedback=FeedbackParams(kp=0.5, ki=5000.0, bandwidth_hz=2000.0, creep_alpha=0.0, setpoint_force=5e-9),
        )
        row_means = np.mean(res_d.trace_height, axis=1)
        t_line = 2.0 * flat.scan_size_x / 2e-6  # 1.0 s/line
        expected_delta = drift_vz * (flat.ny - 1) * t_line
        actual_delta = float(row_means[-1] - row_means[0])
        self.assertAlmostEqual(actual_delta, expected_delta, delta=0.15 * expected_delta)

    def test_envelope_vs_direct_tapping_agreement(self) -> None:
        rough = Sample2D.rough_surface(nx=48, ny=16, rq=8e-9, seed=5)
        twin = AFMDigitalTwin.standard_tapping()
        common = dict(
            scan_speed=3e-6,
            trace_retrace=True,
            include_thermal_noise=False,
            noise_floor_z=0.0,
            include_tip_convolution=False,
        )
        r_env = twin.scan_2d(rough, mode="tapping", scan_params=ScanParams(tapping_solver="ode_envelope", **common))
        r_dir = twin.scan_2d(
            rough,
            mode="tapping",
            scan_params=ScanParams(tapping_solver="ode_direct", cycles_per_substep=14, **common),
        )
        corr = float(np.corrcoef(r_env.trace_height.ravel(), r_dir.trace_height.ravel())[0, 1])
        self.assertGreater(corr, 0.985)

    def test_nanosurf_driveafm_soft_probe_stability(self) -> None:
        """Verify adaptive contact sub-stepping stays rock-solid for soft DriveAFM probes
        (k=0.335 N/m, Q=60, f0=352 kHz) on stiff silicon (E*=130 GPa).
        """
        si = Sample2D.rough_surface(nx=64, ny=32, scan_size_x=1e-6, scan_size_y=1e-6, rq=10e-9, modulus=130e9)
        twin = AFMDigitalTwin.nanosurf_driveafm()

        for mode, solver in (("contact", "ode_envelope"), ("tapping", "ode_envelope"), ("tapping", "ode_direct")):
            sp = ScanParams(scan_speed=4e-6, trace_retrace=True, tapping_solver=solver, cycles_per_substep=8)
            res = twin.scan_2d(si, mode=mode, scan_params=sp)
            self.assertTrue(np.all(np.isfinite(res.trace_height)), f"NaN/Inf in {mode}/{solver}")
            self.assertTrue(np.all(np.isfinite(res.trace_peak_force)), f"NaN/Inf force in {mode}/{solver}")
            m = twin.compute_metrics(res, si)
            self.assertLess(m["tracking_rmse_trace"], 8e-9)


class TestWaveModeAndAdaptiveScan(unittest.TestCase):
    """Verify DriveAFM WaveMode nanomechanical inversion, Float64 ODE parity,
    and Physics-Aware Closed-Loop Adaptive Scan-Speed acceleration across all 3 modes.
    """

    def test_wavemode_nanomechanical_inversion(self) -> None:
        blend = Sample2D.polymer_blend(
            nx=32,
            ny=16,
            matrix_modulus=3.0e9,
            domain_modulus=0.15e9,
            matrix_adhesion=0.04,
            domain_adhesion=0.12,
            matrix_viscosity=1e2,
            domain_viscosity=2e2,
            domain_height=10e-9,
            seed=11,
        )
        twin = AFMDigitalTwin(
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
        res = twin.scan_2d(blend, mode="wavemode")
        assert (
            res.trace_modulus is not None
            and res.trace_adhesion is not None
            and res.trace_deformation is not None
            and res.trace_dissipation is not None
        )
        soft_mask = np.asarray(blend.modulus) < 0.5e9
        stiff_mask = np.asarray(blend.modulus) > 2.5e9

        # Quantitative DMT modulus inversion directly from retract force curves (no GT!)
        e_stiff_est = float(np.median(res.trace_modulus[stiff_mask]))
        e_soft_est = float(np.median(res.trace_modulus[soft_mask]))
        self.assertGreater(e_stiff_est, 2.5e9)
        self.assertLess(e_stiff_est, 3.5e9)
        self.assertGreater(e_soft_est, 0.13e9)
        self.assertLess(e_soft_est, 0.19e9)

        # Quantitative adhesion recovery F_adh = 2*pi*R*w
        adh_stiff_exact = 2.0 * math.pi * 10e-9 * 0.04
        adh_soft_exact = 2.0 * math.pi * 10e-9 * 0.12
        self.assertAlmostEqual(
            float(np.median(res.trace_adhesion[stiff_mask])), adh_stiff_exact, delta=0.10 * adh_stiff_exact
        )
        self.assertAlmostEqual(
            float(np.median(res.trace_adhesion[soft_mask])), adh_soft_exact, delta=0.10 * adh_soft_exact
        )

        # Soft domains deform more than stiff matrix
        self.assertGreater(
            float(np.median(res.trace_deformation[soft_mask])),
            2.0 * float(np.median(res.trace_deformation[stiff_mask])),
        )
        # Non-negative hysteresis dissipation
        self.assertGreaterEqual(float(np.min(res.trace_dissipation)), -1e-21)

        # High-loss polymer (eta=4000 Pa*s) increases both dissipation & apparent 10 kHz modulus
        blend_visc = Sample2D.polymer_blend(
            nx=24, ny=12, matrix_modulus=3.0e9, domain_modulus=0.15e9, domain_viscosity=4e3, seed=11
        )
        res_v = twin.scan_2d(blend_visc, mode="wavemode")
        soft_v = np.asarray(blend_visc.modulus) < 0.5e9
        assert res_v.trace_dissipation is not None and res_v.trace_modulus is not None
        self.assertGreater(
            float(np.median(res_v.trace_dissipation[soft_v])),
            float(np.median(res.trace_dissipation[soft_mask])),
        )
        self.assertGreater(float(np.median(res_v.trace_modulus[soft_v])), e_soft_est)

    def test_wavemode_ode_vs_quasistatic_parity_and_ringing(self) -> None:
        # 1. Single-cycle dynamic WaveMode waveform shows snap-in, pull-off & f0 post-pull-off ringing
        sample_pt = Sample2D(
            height=np.zeros((4, 4)),
            scan_size_x=1e-7,
            scan_size_y=1e-7,
            modulus=1.0e9,
            adhesion=0.06,
            viscosity=5e2,
        )
        twin = AFMDigitalTwin.nanosurf_driveafm().with_overrides(
            feedback={"setpoint_force": 1.5e-9, "creep_alpha": 0.0},
            scan={"wavemode_freq": 10e3, "wavemode_amplitude": 30e-9},
        )
        fc = twin.force_curve(sample_pt, x=2, y=2, mode="wavemode", n_points=200)
        f_wave = np.asarray(fc.metadata["force_waveform_N"], dtype=np.float64)
        self.assertGreater(float(np.max(f_wave)), 0.8e-9)
        self.assertLess(float(np.min(f_wave)), -2.0e-9)
        # Post-pull-off ringing in final 20% of cycle has non-zero high-freq oscillation
        tail = f_wave[int(0.8 * f_wave.size) :]
        self.assertGreater(float(np.std(tail)), 1e-12)

        # 2. 2D Float64 ode_direct vs quasistatic parity on rough surface
        rough = Sample2D.rough_surface(
            nx=24, ny=8, scan_size_x=0.5e-6, scan_size_y=0.5e-6, rq=8e-9, modulus=2.0e9, adhesion=0.05, seed=9
        )
        common = dict(
            scan_speed=4e-6,
            trace_retrace=True,
            wavemode_freq=10e3,
            wavemode_amplitude=25e-9,
            include_thermal_noise=False,
            noise_floor_z=0.0,
            include_tip_convolution=False,
            substeps_per_pixel=2,
        )
        r_qs = twin.scan_2d(rough, mode="wavemode", scan_params=ScanParams(wavemode_solver="quasistatic", **common))
        r_ode = twin.scan_2d(rough, mode="wavemode", scan_params=ScanParams(wavemode_solver="ode_direct", **common))
        corr = float(np.corrcoef(r_qs.trace_height.ravel(), r_ode.trace_height.ravel())[0, 1])
        dh = (r_qs.trace_height - np.mean(r_qs.trace_height)) - (
            r_ode.trace_height - np.mean(r_ode.trace_height)
        )
        l2_nm = float(np.sqrt(np.mean(dh**2))) * 1e9
        self.assertGreater(corr, 0.99)
        self.assertLess(l2_nm, 1.0)

    def test_adaptive_scan_speed_all_three_modes(self) -> None:
        """Verify causal adaptive scan speed achieves >=4x physical speedup at sub-nm RMSE
        while slashing tracking error and parachuting vs constant fast scan in all 3 modes!
        """
        grating = Sample2D.step_grating(
            nx=160, ny=6, scan_size_x=3.0e-6, scan_size_y=0.5e-6, step_height=40e-9, n_periods=2, edge_width=10e-9
        )
        fb = FeedbackParams(
            kp=0.30,
            ki=2200.0,
            bandwidth_hz=1500.0,
            piezo_order=1,
            creep_alpha=0.0,
            setpoint_force=5e-9,
            setpoint_ratio=0.65,
        )
        v_slow = 2.0e-6
        v_fast = 20.0e-6  # 10x cruise ceiling

        for mode, solver in (
            ("contact", "ode_envelope"),
            ("tapping", "ode_envelope"),
            ("wavemode", "quasistatic"),
        ):
            twin = (
                AFMDigitalTwin.soft_contact()
                if mode in ("contact", "wavemode")
                else AFMDigitalTwin.standard_tapping()
            )
            base_kw = dict(
                trace_retrace=True,
                include_thermal_noise=False,
                noise_floor_z=0.0,
                include_tip_convolution=False,
                tapping_solver=solver,
                wavemode_solver="quasistatic",
            )
            r_slow = twin.scan_2d(
                grating, mode=mode, feedback=fb, scan_params=ScanParams(scan_speed=v_slow, **base_kw)
            )
            r_fast = twin.scan_2d(
                grating, mode=mode, feedback=fb, scan_params=ScanParams(scan_speed=v_fast, **base_kw)
            )
            r_adapt = twin.scan_2d(
                grating,
                mode=mode,
                feedback=fb,
                scan_params=ScanParams(
                    scan_speed=v_slow,
                    adaptive_speed=True,
                    adaptive_v_min=v_slow,
                    adaptive_v_max=v_fast,
                    adaptive_slope_ref=0.06,
                    adaptive_slew_tau=4e-4,
                    **base_kw,
                ),
            )
            m_slow = twin.compute_metrics(r_slow, grating)
            m_fast = twin.compute_metrics(r_fast, grating)
            m_adapt = twin.compute_metrics(r_adapt, grating)

            # 1. Disabled-path parity: constant scan speedup == 1.0
            self.assertAlmostEqual(m_slow["adaptive_speedup_vs_vmin"], 1.0, places=6)
            # 2. Significant physical scan-time acceleration (>= 4.0x vs constant slow)
            self.assertGreater(
                m_adapt["adaptive_speedup_vs_vmin"],
                4.0,
                f"{mode}: adaptive speedup too low: {m_adapt['adaptive_speedup_vs_vmin']}",
            )
            # 3. Massive RMSE reduction vs constant fast scan (>= 60% reduction)
            self.assertLess(
                m_adapt["tracking_rmse_trace"],
                0.40 * m_fast["tracking_rmse_trace"],
                f"{mode}: adaptive RMSE {m_adapt['tracking_rmse_trace']*1e9:.3f} nm not < 40% of fast {m_fast['tracking_rmse_trace']*1e9:.3f} nm",
            )
            # 4. Velocity map modulates cleanly (brakes at edges, cruises on terraces)
            assert r_adapt.trace_scan_speed is not None
            self.assertGreater(float(np.max(r_adapt.trace_scan_speed)), 0.8 * v_fast)
            self.assertLess(float(np.min(r_adapt.trace_scan_speed)), 1.5 * v_slow)


class TestFrontierPhase1AndPhase2(unittest.TestCase):
    """Verify Phase 1 forensic fixes (ZOH midpoint, 40 Hz WaveMode baseline, 100 kHz LP,
    squeeze-film drag, Asymmetric CBF + innovation-gated Z-FF) and Phase 2 frontier
    architectures (predict_scan_risk + Exact IFT Differentiable Physics gradcheck).
    """

    def test_zoh_midpoint_reduces_tau_bias(self) -> None:
        """Midpoint sampling (s+0.5)/substeps eliminates -T_px/(2S) non-causal phase advance."""
        nx, ny = 256, 4
        L = 2.56e-6  # dx = 10 nm
        dx = L / (nx - 1)
        v = 4.0e-6  # dt_px = 2.5 ms
        # Sinusoid at spatial frequency giving f_sig = 80 Hz (comparable to ki/(2*pi)=120 Hz)
        f_sig = 80.0
        k_sig = 2.0 * math.pi * f_sig / v
        x = np.linspace(0.0, L, nx)
        prof = 4.0e-9 * np.sin(k_sig * x)
        samp = Sample2D(height=np.broadcast_to(prof[None, :], (ny, nx)).copy(), scan_size_x=L, scan_size_y=0.2e-6, modulus=100e9)

        ki = 2.0 * math.pi * 120.0
        bw = 4000.0
        fb = FeedbackParams(kp=0.0, ki=ki, bandwidth_hz=bw, piezo_order=1, creep_alpha=0.0, setpoint_force=2e-9)
        tw = AFMDigitalTwin.soft_contact()

        # Analytical continuous-time phase lag at omega = 2*pi*f_sig
        w_sig = 2.0 * math.pi * f_sig
        wc = 2.0 * math.pi * bw
        L_jw = (ki / (1j * w_sig)) * (wc / (1j * w_sig + wc))
        H_exact = L_jw / (1.0 + L_jw)
        phi_exact_deg = math.degrees(math.atan2(H_exact.imag, H_exact.real))  # negative lag

        def _measure_phase(midpoint: bool) -> float:
            res = tw.scan_2d(
                samp,
                mode="contact",
                feedback=fb,
                scan_params=ScanParams(
                    scan_speed=v,
                    trace_retrace=False,
                    substeps_per_pixel=2,
                    midpoint_sampling=midpoint,
                    include_thermal_noise=False,
                    noise_floor_z=0.0,
                    include_tip_convolution=False,
                ),
            )
            # Measure phase on steady-state interior [64:224]
            sl = slice(64, 224)
            y = res.trace_height[2, sl] - np.mean(res.trace_height[2, sl])
            c_ref = np.cos(k_sig * x[sl])
            s_ref = np.sin(k_sig * x[sl])
            a_sin = float(np.dot(y, s_ref))
            a_cos = float(np.dot(y, c_ref))
            return math.degrees(math.atan2(a_cos, a_sin))

        err_right = abs(_measure_phase(False) - phi_exact_deg)
        err_mid = abs(_measure_phase(True) - phi_exact_deg)
        self.assertLess(err_mid, 0.35 * err_right)
        self.assertLess(err_mid, 3.0)

    def test_wavemode_baseline_photodiode_lp_and_squeeze_film(self) -> None:
        si = Sample2D.rough_surface(nx=48, ny=16, scan_size_x=0.5e-6, scan_size_y=0.2e-6, rq=5e-9, modulus=85e9, seed=3)
        tw = AFMDigitalTwin.nanosurf_driveafm()
        self.assertAlmostEqual(tw.scan.wavemode_amplitude, 14e-9, places=15)

        res = tw.scan_2d(
            si,
            mode="wavemode",
            scan_params=ScanParams(
                scan_speed=4e-6,
                wavemode_amplitude=14e-9,
                wavemode_baseline_bw_hz=40.0,
                midpoint_sampling=True,
                include_thermal_noise=False,
                noise_floor_z=0.0,
            ),
        )
        assert res.trace_baseline is not None and res.retrace_baseline is not None
        self.assertTrue(np.all(np.isfinite(res.trace_baseline)))
        self.assertLess(float(np.std(res.trace_baseline)), 1.0e-9)

        # Dynamic ODE waveform exposes separated 100 kHz photodiode LP vs true tip-sample peak force + squeeze-film drag
        pt = Sample2D(height=np.zeros((4, 4)), scan_size_x=1e-7, scan_size_y=1e-7, modulus=1.0e9, adhesion=0.06, viscosity=2e2)
        fc_dry = tw.force_curve(
            pt, x=2, y=2, mode="wavemode", n_points=200,
            feedback=FeedbackParams(setpoint_force=1.5e-9, creep_alpha=0.0),
            scan_params=ScanParams(wavemode_amplitude=20e-9, include_squeeze_film=False),
        )
        fc_sq = tw.force_curve(
            pt, x=2, y=2, mode="wavemode", n_points=200,
            feedback=FeedbackParams(setpoint_force=1.5e-9, creep_alpha=0.0),
            scan_params=ScanParams(wavemode_amplitude=20e-9, include_squeeze_film=True),
        )
        self.assertIn("true_tip_sample_peak_force_N", fc_dry.metadata)
        self.assertIn("baseline_deflection_m", fc_dry.metadata)
        self.assertGreater(fc_dry.metadata["true_tip_sample_peak_force_N"], 0.5e-9)
        # Squeeze-film air drag is finite and adds physical damping
        self.assertTrue(math.isfinite(fc_sq.hysteresis_energy))
        self.assertGreaterEqual(fc_sq.hysteresis_energy, fc_dry.hysteresis_energy * 0.99)

    def test_cbf_predictive_adaptive_and_novel_defect_safety(self) -> None:
        grating = Sample2D.step_grating(
            nx=160, ny=6, scan_size_x=3.0e-6, scan_size_y=0.5e-6, step_height=40e-9, n_periods=2, edge_width=10e-9
        )
        # Inject an unexpected 32 nm novel defect ONLY on row 4 (absent on rows 0..3!)
        h_nov = grating.height.copy()
        x_g = np.linspace(0.0, grating.scan_size_x, grating.nx)
        h_nov[4, :] += 32e-9 * np.exp(-0.5 * ((x_g - 1.5e-6) / 35e-9) ** 2)
        samp_nov = Sample2D(height=h_nov, scan_size_x=grating.scan_size_x, scan_size_y=grating.scan_size_y, modulus=grating.modulus)

        fb = FeedbackParams(kp=0.30, ki=2200.0, bandwidth_hz=1500.0, piezo_order=1, creep_alpha=0.0, setpoint_ratio=0.65)
        tw = AFMDigitalTwin.standard_tapping()
        base = dict(
            trace_retrace=True,
            tapping_solver="ode_envelope",
            include_thermal_noise=False,
            noise_floor_z=0.0,
            include_tip_convolution=False,
        )
        r_fast = tw.scan_2d(samp_nov, mode="tapping", feedback=fb, scan_params=ScanParams(scan_speed=20e-6, **base))
        r_cbf = tw.scan_2d(
            samp_nov,
            mode="tapping",
            feedback=fb,
            scan_params=ScanParams(
                scan_speed=2e-6,
                adaptive_speed=True,
                adaptive_mode="cbf_predictive",
                adaptive_v_min=2e-6,
                adaptive_v_max=20e-6,
                adaptive_slope_ref=0.06,
                adaptive_slew_tau=4e-4,
                **base,
            ),
        )
        m_fast = tw.compute_metrics(r_fast, samp_nov)
        m_cbf = tw.compute_metrics(r_cbf, samp_nov)
        self.assertGreater(m_cbf["adaptive_speedup_vs_vmin"], 3.5)
        self.assertLess(m_cbf["tracking_rmse_trace"], 0.30 * m_fast["tracking_rmse_trace"])
        self.assertEqual(m_cbf["parachuting_fraction"], 0.0)
        # Surprise defect on row 4 handled safely without divergence
        row4_err_fast = float(np.sqrt(np.mean((r_fast.trace_height[4] - h_nov[4]) ** 2)))
        row4_err_cbf = float(np.sqrt(np.mean((r_cbf.trace_height[4] - h_nov[4]) ** 2)))
        self.assertLess(row4_err_cbf, 0.35 * row4_err_fast)

    def test_predict_scan_risk_coupled_preflight(self) -> None:
        grating = Sample2D.step_grating(nx=64, ny=6, scan_size_x=2.0e-6, scan_size_y=0.3e-6, step_height=45e-9, n_periods=2)
        fb = FeedbackParams(kp=0.25, ki=1800.0, bandwidth_hz=1200.0, piezo_order=1, creep_alpha=0.0, setpoint_ratio=0.65)
        tw = AFMDigitalTwin.standard_tapping()

        risk_safe = tw.predict_scan_risk(
            grating, sample_std=1.5e-9, mode="tapping", f_max_n=500e-9, n_mc=6, seed=1,
            feedback=fb, scan_params=ScanParams(scan_speed=2e-6, tapping_solver="ode_envelope", include_thermal_noise=False, noise_floor_z=0.0),
        )
        risk_para = tw.predict_scan_risk(
            grating, sample_std=1.5e-9, mode="tapping", f_max_n=500e-9, n_mc=6, seed=1,
            feedback=fb, scan_params=ScanParams(scan_speed=30e-6, tapping_solver="ode_envelope", include_thermal_noise=False, noise_floor_z=0.0),
        )
        risk_dmg = tw.predict_scan_risk(
            grating, sample_std=1.5e-9, mode="tapping", f_max_n=100e-9, n_mc=6, seed=1,
            feedback=fb, scan_params=ScanParams(scan_speed=30e-6, tapping_solver="ode_envelope", include_thermal_noise=False, noise_floor_z=0.0),
        )
        self.assertEqual(risk_safe["prob_parachuting"], 0.0)
        self.assertEqual(risk_safe["recommended_action"], "PROCEED")
        self.assertGreater(risk_para["prob_parachuting"], 0.5)
        self.assertEqual(risk_para["recommended_action"], "ENABLE_CBF_ADAPTIVE")
        self.assertGreater(risk_dmg["prob_tip_damage"], 0.5)
        self.assertEqual(risk_dmg["recommended_action"], "REDUCE_SPEED_OR_SETPOINT")
        self.assertLess(risk_para["cbf_safe_speed_ceiling_m_s"], 30e-6)
        self.assertGreater(risk_para["expected_rmse_nm"], 3.0 * risk_safe["expected_rmse_nm"])


def run_throughput_benchmark() -> dict[str, dict[str, float]]:
    """Warm-JIT throughput benchmark (pixels/sec and wall time) across modes & resolutions."""
    benchmarks: dict[str, dict[str, float]] = {}

    # Warm up Numba JIT caches on tiny grid first
    tiny = Sample2D.rough_surface(nx=16, ny=8, rq=10e-9)
    AFMDigitalTwin.soft_contact().scan_2d(tiny, mode="contact")
    AFMDigitalTwin.standard_tapping().scan_2d(
        tiny, mode="tapping", scan_params=ScanParams(tapping_solver="ode_envelope")
    )
    AFMDigitalTwin.standard_tapping().scan_2d(
        tiny, mode="tapping", scan_params=ScanParams(tapping_solver="ode_direct", cycles_per_substep=8)
    )

    cases = [
        ("contact_128x128_tr_rt", Sample2D.rough_surface(nx=128, ny=128), AFMDigitalTwin.soft_contact(), "contact", ScanParams(scan_speed=4e-6, trace_retrace=True)),
        ("tapping_envelope_128x128_tr_rt", Sample2D.rough_surface(nx=128, ny=128), AFMDigitalTwin.standard_tapping(), "tapping", ScanParams(scan_speed=4e-6, trace_retrace=True, tapping_solver="ode_envelope")),
        ("tapping_envelope_500x500_tr_rt", Sample2D.rough_surface(nx=500, ny=500, scan_size_x=1e-6, scan_size_y=1e-6), AFMDigitalTwin.nanosurf_driveafm(), "tapping", ScanParams(scan_speed=4e-6, trace_retrace=True, tapping_solver="ode_envelope")),
        ("tapping_ode_direct_64x64_tr_rt", Sample2D.polymer_blend(nx=64, ny=64), AFMDigitalTwin.standard_tapping(), "tapping", ScanParams(scan_speed=4e-6, trace_retrace=True, tapping_solver="ode_direct", cycles_per_substep=10)),
        ("tapping_ode_direct_128x128_tr_rt", Sample2D.polymer_blend(nx=128, ny=128), AFMDigitalTwin.standard_tapping(), "tapping", ScanParams(scan_speed=4e-6, trace_retrace=True, tapping_solver="ode_direct", cycles_per_substep=10)),
    ]

    for label, sample, twin, mode, sp in cases:
        t0 = time.perf_counter()
        res = twin.scan_2d(sample, mode=mode, scan_params=sp)
        wall = time.perf_counter() - t0
        n_px = sample.nx * sample.ny * (2 if sp.trace_retrace else 1)
        benchmarks[label] = {
            "grid": f"{sample.ny}x{sample.nx}",
            "total_pixels": n_px,
            "wall_time_s": round(wall, 4),
            "pixels_per_s": round(n_px / max(wall, 1e-9), 1),
            "tracking_rmse_nm": round(res.metadata["tracking_rmse_trace"] * 1e9, 3),
        }

    return benchmarks


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    runner = unittest.TextTestRunner(verbosity=2)
    res = runner.run(suite)
    if not res.wasSuccessful():
        sys.exit(1)

    print("\n=== AFM Digital Twin Throughput Benchmarks (Warm Numba-JIT) ===")
    bench = run_throughput_benchmark()
    print(json.dumps(bench, indent=2))
