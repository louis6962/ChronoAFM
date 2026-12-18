"""High-level programmable Python API for the 2D AFM Digital Twin."""

from __future__ import annotations

import time
from dataclasses import replace
from typing import TYPE_CHECKING, Literal

import numpy as np

from .contact import run_contact_force_curve, run_contact_scan

if TYPE_CHECKING:
    from .cbf_risk import ScanRiskReport
from .instrument import convolve_tip_2d
from .params import (
    CantileverParams,
    ContactModelParams,
    FeedbackParams,
    ForceCurveResult,
    Sample2D,
    ScanParams,
    ScanResult,
    TipParams,
)
from .tapping import run_tapping_force_curve, run_tapping_scan
from .wavemode import run_wavemode_cycle_waveform, run_wavemode_scan


class AFMDigitalTwin:
    """Physics-based 2D Contact + Nonlinear ODE Tapping + DriveAFM WaveMode Digital Twin.

    All physical inputs and outputs use strict SI units (meters, newtons, pascals,
    J/m^2, Pa*s, hertz, seconds, kelvin; phase angles in degrees).

    Example:
        >>> twin = AFMDigitalTwin()
        >>> sample = Sample2D.polymer_blend(nx=64, ny=64)
        >>> result = twin.scan_2d(sample, mode="tapping")
        >>> metrics = twin.compute_metrics(result, sample)
    """

    def __init__(
        self,
        cantilever: CantileverParams | None = None,
        tip: TipParams | None = None,
        contact_model: ContactModelParams | None = None,
        feedback: FeedbackParams | None = None,
        scan: ScanParams | None = None,
    ) -> None:
        self.cantilever = cantilever if cantilever is not None else CantileverParams()
        self.tip = tip if tip is not None else TipParams()
        self.contact_model = contact_model if contact_model is not None else ContactModelParams()
        self.feedback = feedback if feedback is not None else FeedbackParams()
        self.scan = scan if scan is not None else ScanParams()

    @classmethod
    def standard_tapping(cls) -> AFMDigitalTwin:
        """Standard air tapping-mode Si probe (k=40 N/m, f0=300 kHz, Q=300, R=10 nm)."""
        return cls(
            cantilever=CantileverParams(k=40.0, f0=300e3, Q=300.0, free_amplitude=20e-9),
            tip=TipParams(radius=10e-9, shape="parabolic"),
            contact_model=ContactModelParams(model="dmt", viscoelastic_model="kelvin_voigt"),
            feedback=FeedbackParams(kp=0.35, ki=3500.0, bandwidth_hz=2000.0, setpoint_ratio=0.6),
            scan=ScanParams(scan_speed=2.0e-6, trace_retrace=True, tapping_solver="ode_direct"),
        )

    @classmethod
    def soft_contact(cls) -> AFMDigitalTwin:
        """Soft contact-mode SiN probe (k=0.33 N/m, f0=60 kHz, Q=60, setpoint=5 nN)."""
        return cls(
            cantilever=CantileverParams(k=0.33, f0=60e3, Q=60.0, k_lateral=40.0),
            tip=TipParams(radius=10e-9, shape="parabolic"),
            contact_model=ContactModelParams(model="dmt", viscoelastic_model="kelvin_voigt"),
            feedback=FeedbackParams(kp=0.35, ki=3000.0, bandwidth_hz=2000.0, setpoint_force=5e-9),
            scan=ScanParams(scan_speed=2.0e-6, trace_retrace=True),
        )

    @classmethod
    def nanosurf_driveafm(cls) -> AFMDigitalTwin:
        """Preset matching Nanosurf DriveAFM WM0.3PTD WaveMode Silicon Roughness scans
        (1x1 um, 500x500 px, 2 Hz = 4 um/s, k=0.335 N/m, f0=352 kHz, Q=60, R=10 nm,
        10 kHz off-resonance photothermal WaveMode, A_wave=14 nm matching real 11.5-16.6 nm
        .nhf calibration, 0.5 nN peak-force setpoint, 1st-order dominant closed-loop pole).
        """
        return cls(
            cantilever=CantileverParams(
                k=0.335, f0=352e3, Q=60.0, k_lateral=50.0, free_amplitude=15e-9
            ),
            tip=TipParams(radius=10e-9, shape="parabolic"),
            contact_model=ContactModelParams(model="dmt", viscoelastic_model="kelvin_voigt"),
            feedback=FeedbackParams(
                kp=0.25,
                ki=2200.0,
                bandwidth_hz=1800.0,
                piezo_order=1,
                piezo_damping=0.75,
                setpoint_force=0.5e-9,
                setpoint_ratio=0.65,
            ),
            scan=ScanParams(
                scan_speed=4.0e-6,
                trace_retrace=True,
                tapping_solver="ode_envelope",
                wavemode_freq=10e3,
                wavemode_amplitude=14e-9,
                wavemode_solver="quasistatic",
                noise_floor_z=0.06e-9,
            ),
        )

    def convolve_sample(self, sample: Sample2D, tip: TipParams | None = None) -> np.ndarray:
        """Return tip-dilated effective topography h_eff(y, x) [m] for a sample."""
        t_cfg = tip if tip is not None else self.tip
        return convolve_tip_2d(sample.height, sample.dx, sample.dy, t_cfg)

    def scan_2d(
        self,
        sample: Sample2D,
        mode: Literal["contact", "tapping", "wavemode"] = "tapping",
        *,
        scan_params: ScanParams | None = None,
        cantilever: CantileverParams | None = None,
        feedback: FeedbackParams | None = None,
        tip: TipParams | None = None,
        contact_model: ContactModelParams | None = None,
    ) -> ScanResult:
        """Run a full 2D AFM raster scan (contact, resonant tapping, or DriveAFM wavemode)."""
        c_cfg = cantilever if cantilever is not None else self.cantilever
        t_cfg = tip if tip is not None else self.tip
        m_cfg = contact_model if contact_model is not None else self.contact_model
        f_cfg = feedback if feedback is not None else self.feedback
        s_cfg = scan_params if scan_params is not None else self.scan

        mode_key = mode.lower().strip()
        if mode_key == "contact":
            return run_contact_scan(sample, c_cfg, t_cfg, m_cfg, f_cfg, s_cfg)
        if mode_key == "tapping":
            return run_tapping_scan(sample, c_cfg, t_cfg, m_cfg, f_cfg, s_cfg)
        if mode_key == "wavemode":
            return run_wavemode_scan(sample, c_cfg, t_cfg, m_cfg, f_cfg, s_cfg)
        raise ValueError(
            f"Unknown AFM scan mode: {mode!r} (expected 'contact', 'tapping', or 'wavemode')"
        )

    def force_curve(
        self,
        sample: Sample2D,
        x: int | float = 0,
        y: int | float = 0,
        *,
        mode: Literal["contact", "tapping", "wavemode"] = "contact",
        z_start: float | None = None,
        z_end: float | None = None,
        n_points: int = 160,
        cantilever: CantileverParams | None = None,
        tip: TipParams | None = None,
        contact_model: ContactModelParams | None = None,
        feedback: FeedbackParams | None = None,
        scan_params: ScanParams | None = None,
        settle_cycles: int | None = None,
        measure_cycles: int = 16,
        steps_per_cycle: int = 48,
    ) -> ForceCurveResult:
        """Run single-point approach & retract spectroscopy at sample location (x, y).

        If x, y are ints they are treated as pixel indices (ix, iy); if floats they are
        treated as physical coordinates [m] within [0, scan_size].
        """
        c_cfg = cantilever if cantilever is not None else self.cantilever
        t_cfg = tip if tip is not None else self.tip
        m_cfg = contact_model if contact_model is not None else self.contact_model
        f_cfg = feedback if feedback is not None else self.feedback
        s_cfg = scan_params if scan_params is not None else self.scan

        if isinstance(x, (int, np.integer)):
            ix = int(np.clip(x, 0, sample.nx - 1))
        else:
            ix = int(np.clip(round(float(x) / max(sample.dx, 1e-15)), 0, sample.nx - 1))

        if isinstance(y, (int, np.integer)):
            iy = int(np.clip(y, 0, sample.ny - 1))
        else:
            iy = int(np.clip(round(float(y) / max(sample.dy, 1e-15)), 0, sample.ny - 1))

        height, modulus, adhesion, viscosity, _, _ = sample.as_fields()
        h_loc = float(height[iy, ix])
        E_loc = float(modulus[iy, ix])
        w_loc = float(adhesion[iy, ix])
        eta_loc = float(viscosity[iy, ix])

        mode_key = mode.lower().strip()
        if mode_key == "contact":
            return run_contact_force_curve(
                h_loc,
                E_loc,
                w_loc,
                c_cfg,
                t_cfg,
                m_cfg,
                z_start=z_start,
                z_end=z_end,
                n_points=n_points,
            )
        if mode_key == "tapping":
            return run_tapping_force_curve(
                h_loc,
                E_loc,
                w_loc,
                eta_loc,
                c_cfg,
                t_cfg,
                m_cfg,
                z_start=z_start,
                z_end=z_end,
                n_points=n_points,
                settle_cycles=settle_cycles,
                measure_cycles=measure_cycles,
                steps_per_cycle=steps_per_cycle,
            )
        if mode_key == "wavemode":
            return run_wavemode_cycle_waveform(
                h_loc,
                E_loc,
                w_loc,
                eta_loc,
                c_cfg,
                t_cfg,
                m_cfg,
                f_cfg,
                s_cfg,
                n_steps=max(int(n_points) * 4, 400),
            )
        raise ValueError(
            f"Unknown force_curve mode: {mode!r} (expected 'contact', 'tapping', or 'wavemode')"
        )

    def predict_scan_risk(
        self,
        sample_mean: Sample2D,
        sample_std: float | np.ndarray,
        mode: Literal["contact", "tapping", "wavemode"] = "tapping",
        *,
        f_max_n: float = 30e-9,
        n_mc: int = 16,
        corr_length_m: float = 35e-9,
        seed: int = 0,
        scan_params: ScanParams | None = None,
        cantilever: CantileverParams | None = None,
        feedback: FeedbackParams | None = None,
        tip: TipParams | None = None,
        contact_model: ContactModelParams | None = None,
    ) -> ScanRiskReport:
        """Coupled Sample-Twin + Instrument-Twin Pre-Flight Risk Rollout.

        Propagates spatially correlated sample posterior height uncertainty
        (mean +/- sample_std) through ``n_mc`` full physical instrument rollouts
        and returns a unified :class:`ScanRiskReport` (with ``.to_dict()``).
        """
        t0 = time.perf_counter()
        c_cfg = cantilever if cantilever is not None else self.cantilever
        t_cfg = tip if tip is not None else self.tip
        m_cfg = contact_model if contact_model is not None else self.contact_model
        f_cfg = feedback if feedback is not None else self.feedback
        s_cfg = scan_params if scan_params is not None else self.scan

        ny, nx = sample_mean.shape
        std_arr = (
            np.full((ny, nx), float(sample_std), dtype=np.float64)
            if np.ndim(sample_std) == 0
            else np.asarray(sample_std, dtype=np.float64)
        )
        if std_arr.shape != (ny, nx):
            raise ValueError(f"sample_std shape {std_arr.shape} != sample_mean shape {(ny, nx)}")

        # Spatial Gaussian correlation kernel in Fourier space for posterior draws
        kx = 2.0 * np.pi * np.fft.fftfreq(nx, d=max(sample_mean.dx, 1e-12))
        ky = 2.0 * np.pi * np.fft.fftfreq(ny, d=max(sample_mean.dy, 1e-12))
        kxx, kyy = np.meshgrid(kx, ky)
        filt = np.exp(-0.25 * (corr_length_m**2) * (kxx * kxx + kyy * kyy))
        rng = np.random.default_rng(seed)

        rmses = np.empty(n_mc, dtype=np.float64)
        paras = np.empty(n_mc, dtype=np.float64)
        fpks = np.empty(n_mc, dtype=np.float64)
        phys_times = np.empty(n_mc, dtype=np.float64)
        max_down_slopes = np.empty(n_mc, dtype=np.float64)
        max_up_slopes = np.empty(n_mc, dtype=np.float64)

        for i in range(n_mc):
            white = rng.standard_normal((ny, nx))
            corr_field = np.fft.ifft2(np.fft.fft2(white) * filt).real
            f_std = float(np.std(corr_field))
            if f_std > 1e-18:
                corr_field = corr_field / f_std
            h_draw = sample_mean.height + std_arr * corr_field
            samp_i = Sample2D(
                height=h_draw,
                scan_size_x=sample_mean.scan_size_x,
                scan_size_y=sample_mean.scan_size_y,
                modulus=sample_mean.modulus,
                adhesion=sample_mean.adhesion,
                viscosity=sample_mean.viscosity,
                friction_coeff=sample_mean.friction_coeff,
                friction_shear_stress=sample_mean.friction_shear_stress,
                name=f"{sample_mean.name}_mc{i}",
            )
            sp_i = replace(s_cfg, seed=int(seed + 101 * i))
            res_i = self.scan_2d(
                samp_i,
                mode=mode,
                scan_params=sp_i,
                cantilever=c_cfg,
                feedback=f_cfg,
                tip=t_cfg,
                contact_model=m_cfg,
            )
            m_i = self.compute_metrics(res_i, samp_i)
            rmses[i] = m_i["tracking_rmse_trace"]
            paras[i] = m_i["parachuting_fraction"]
            fpks[i] = m_i.get("peak_force_max", 0.0)
            phys_times[i] = float(
                res_i.metadata.get(
                    "physical_scan_time_s",
                    ny * sample_mean.scan_size_x / max(s_cfg.scan_speed, 1e-12),
                )
            )
            dh_dx = np.diff(h_draw, axis=1) / max(sample_mean.dx, 1e-12)
            max_up_slopes[i] = float(np.percentile(np.maximum(dh_dx, 0.0), 99.0))
            max_down_slopes[i] = float(np.percentile(np.maximum(-dh_dx, 0.0), 99.0))

        prob_para = float(np.mean(paras > 0.0))
        prob_dmg = float(np.mean(fpks > f_max_n))

        # Analytical asymmetric CBF safe speed ceiling from posterior 95th-percentile slopes
        s_down_95 = max(float(np.percentile(max_down_slopes, 95.0)), 1e-4)
        s_up_95 = max(float(np.percentile(max_up_slopes, 95.0)), 1e-4)
        if mode == "tapping":
            A0 = c_cfg.free_amplitude
            A_sp = f_cfg.setpoint_ratio * A0
            e_sat_down = max(A0 - A_sp, 1e-10)
            e_max_up = max(s_cfg.cbf_e_max_ratio * A_sp, 1e-10)
        else:
            q_sp = f_cfg.setpoint_force / c_cfg.k
            e_sat_down = max(q_sp, 1e-10)
            e_max_up = max(s_cfg.cbf_e_max_ratio * q_sp, 1e-10)

        v_cbf_down = f_cfg.ki * s_cfg.cbf_alpha_down * e_sat_down / s_down_95
        v_cbf_up = f_cfg.ki * e_max_up / s_up_95
        v_cbf_safe = float(min(v_cbf_down, v_cbf_up))

        if prob_dmg > 0.15:
            action = "REDUCE_SPEED_OR_SETPOINT"
        elif prob_para > 0.10 and not s_cfg.adaptive_speed:
            action = "ENABLE_CBF_ADAPTIVE"
        else:
            action = "PROCEED"

        from .cbf_risk import ScanRiskReport

        return ScanRiskReport(
            p_parachuting=prob_para,
            p_force_violation=prob_dmg,
            tracking_rmse_mean=float(np.mean(rmses)),
            tracking_rmse_std=float(np.std(rmses)),
            tracking_rmse_p95=float(np.percentile(rmses, 95.0)),
            parachuting_fraction_mean=float(np.mean(paras)),
            parachuting_fraction_p95=float(np.percentile(paras, 95.0)),
            peak_force_mean=float(np.mean(fpks)),
            peak_force_p95=float(np.percentile(fpks, 95.0)),
            peak_force_max=float(np.max(fpks)),
            cbf_safe_speed_ceiling_m_s=v_cbf_safe,
            cbf_down_ceiling_m_s=float(v_cbf_down),
            cbf_up_ceiling_m_s=float(v_cbf_up),
            slope_down_p95=s_down_95,
            slope_up_p95=s_up_95,
            physical_scan_time_mean_s=float(np.mean(phys_times)),
            n_mc=int(n_mc),
            f_max=float(f_max_n),
            controller_mode=mode,
            recommended_action=action,
            wall_time_s=time.perf_counter() - t0,
        )

    def with_overrides(
        self,
        *,
        cantilever: dict | None = None,
        tip: dict | None = None,
        contact_model: dict | None = None,
        feedback: dict | None = None,
        scan: dict | None = None,
    ) -> AFMDigitalTwin:
        """Return a new AFMDigitalTwin copy with selective field overrides (handy for sweeps/BO)."""
        return AFMDigitalTwin(
            cantilever=replace(self.cantilever, **cantilever) if cantilever else self.cantilever,
            tip=replace(self.tip, **tip) if tip else self.tip,
            contact_model=(
                replace(self.contact_model, **contact_model) if contact_model else self.contact_model
            ),
            feedback=replace(self.feedback, **feedback) if feedback else self.feedback,
            scan=replace(self.scan, **scan) if scan else self.scan,
        )

    @staticmethod
    def compute_metrics(result: ScanResult, sample: Sample2D) -> dict[str, float]:
        """Compute quantitative AFM scan fidelity, force, artifact, and throughput metrics."""
        h_true = sample.height
        h_tr = result.trace_height
        diff_tr = h_tr - h_true
        rmse_tr = float(np.sqrt(np.mean((diff_tr - np.mean(diff_tr)) ** 2)))

        metrics: dict[str, float] = {
            "tracking_rmse_trace": rmse_tr,
            "tracking_mae_trace": float(np.mean(np.abs(diff_tr - np.mean(diff_tr)))),
            "rq_true": float(np.std(h_true)),
            "rq_trace": float(np.std(h_tr)),
            "ra_trace": float(np.mean(np.abs(h_tr - np.mean(h_tr)))),
            "error_rms_trace": float(np.sqrt(np.mean(result.trace_error**2))),
            "parachuting_fraction": float(result.metadata.get("parachuting_fraction", 0.0)),
            "physical_scan_time_s": float(result.metadata.get("physical_scan_time_s", 0.0)),
            "wall_time_s": float(result.metadata.get("wall_time_s", 0.0)),
            "pixels_per_s": float(result.metadata.get("pixels_per_s", 0.0)),
        }

        if result.convolved_height is not None:
            diff_conv = h_tr - result.convolved_height
            metrics["tracking_rmse_vs_convolved"] = float(
                np.sqrt(np.mean((diff_conv - np.mean(diff_conv)) ** 2))
            )

        if result.retrace_height is not None:
            h_rt = result.retrace_height
            diff_rt = h_rt - h_true
            metrics["tracking_rmse_retrace"] = float(
                np.sqrt(np.mean((diff_rt - np.mean(diff_rt)) ** 2))
            )
            diff_tr_rt = h_tr - h_rt
            metrics["trace_retrace_rmse"] = float(np.sqrt(np.mean(diff_tr_rt**2)))
            metrics["trace_retrace_rmse_centered"] = float(
                np.sqrt(np.mean((diff_tr_rt - np.mean(diff_tr_rt)) ** 2))
            )
            # Slope vs error correlation (causal feedback signature on trace/retrace)
            dz_dx = np.gradient(h_tr, sample.dx, axis=1)
            if float(np.std(dz_dx)) > 1e-18 and float(np.std(result.trace_error)) > 1e-18:
                metrics["slope_error_corr_trace"] = float(
                    np.corrcoef(dz_dx.ravel(), result.trace_error.ravel())[0, 1]
                )
            if result.retrace_error is not None:
                dz_dx_rt = np.gradient(h_rt, sample.dx, axis=1)
                if float(np.std(dz_dx_rt)) > 1e-18 and float(np.std(result.retrace_error)) > 1e-18:
                    metrics["slope_error_corr_retrace"] = float(
                        np.corrcoef(dz_dx_rt.ravel(), result.retrace_error.ravel())[0, 1]
                    )

        if result.trace_peak_force is not None:
            metrics["peak_force_max"] = float(np.max(result.trace_peak_force))
            metrics["peak_force_p95"] = float(np.percentile(result.trace_peak_force, 95))
            metrics["peak_force_mean"] = float(np.mean(result.trace_peak_force))

        if result.trace_min_force is not None:
            metrics["min_force_min"] = float(np.min(result.trace_min_force))

        if result.trace_phase is not None:
            metrics["phase_mean_deg"] = float(np.mean(result.trace_phase))
            metrics["phase_contrast_std_deg"] = float(np.std(result.trace_phase))

        if result.trace_dissipation is not None:
            metrics["mean_dissipation_J"] = float(np.mean(result.trace_dissipation))
            metrics["max_dissipation_J"] = float(np.max(result.trace_dissipation))

        if result.trace_lateral_force is not None and result.retrace_lateral_force is not None:
            # Friction loop half-width: 0.5 * mean(F_lat_trace - F_lat_retrace)
            metrics["mean_friction_force"] = float(
                0.5 * np.mean(result.trace_lateral_force - result.retrace_lateral_force)
            )

        if result.trace_adhesion is not None:
            metrics["mean_adhesion_N"] = float(np.mean(result.trace_adhesion))
            metrics["adhesion_contrast_std_N"] = float(np.std(result.trace_adhesion))
        if result.trace_modulus is not None:
            pos_m = result.trace_modulus[result.trace_modulus > 0.0]
            metrics["median_modulus_Pa"] = float(np.median(pos_m)) if pos_m.size > 0 else 0.0
        if result.trace_deformation is not None:
            metrics["mean_deformation_m"] = float(np.mean(result.trace_deformation))
        if result.trace_scan_speed is not None:
            metrics["mean_scan_speed_m_s"] = float(np.mean(result.trace_scan_speed))
            metrics["adaptive_speedup_vs_vmin"] = float(
                result.metadata.get("adaptive_speedup_vs_vmin", 1.0)
            )

        return metrics
