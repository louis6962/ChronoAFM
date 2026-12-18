"""Unified 5-Stage Closed-Loop AFM Digital Twin Facade (``ClosedLoopAFMTwin``).

Unifies the four critic-verified Challenge 2.7 modules around one central physical
principle — **Time-Reversal Symmetry (``v -> -v``) + Implicit Differentiable
Physics (``F_theta``)** — without duplicating or altering any verified solver math:

1. ``identify(trace, retrace, meta)``
   Online time-reversal cross-spectrum phase-locking + closed-loop Z-piezo creep
   ``C(iw)`` + hardware FPGA integrator invariance ``K_I^(V)`` (~8–40 ms, zero GT).
2. ``invert(trace, retrace)``
   Exact 2D dual-channel zero-phase MMSE inversion (+3.01 dB SNR, zero odd-order
   lag) + calibration-free ``1 - gamma^2_TR`` nonlinear anomaly detector +
   optional exact Matsunaga blind morphological tip deconvolution (0.00 nm bias).
3. ``design_probe(f_max)``
   8x8 log-parameter Fisher Information Matrix + D-optimal active probe synthesis
   under hard peak-force wear cap ``F_peak <= F_max`` (resolves rigid-Si ``(E*, w)``
   singularity).
4. ``certify(sample_mean, sample_std, controls)``
   Coupled Sample-Twin + Instrument-Twin pre-flight Monte Carlo risk rollout
   (``predict_scan_risk``) + optional Physics-Prior 4D ARD Constrained Batch
   ``qEHVI`` control synthesis.
5. ``scan(sample, controls)``
   Unified 3-mode (``contact | tapping | wavemode``) scan execution with
   Asymmetric CBF + innovation-gated cross-line Z-pre-shaping, OR exact
   O(1)-memory IFT differentiable forward pass (``differentiable=True``).

All physical inputs and outputs follow strict SI units (``m, N, N/m, Pa, J/m^2,
Pa*s, Hz, s, K, V``) unless explicitly suffixed in summary dictionaries.
"""

from __future__ import annotations

import importlib
import math
import sys
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

import numpy as np

from .cbf_risk import (
    CBFControlParams,
    ScanRiskReport,
    predict_scan_risk as cbf_predict_scan_risk,
    run_cbf_contact_scan,
)
from .params import (
    CantileverParams,
    ContactModelParams,
    FeedbackParams,
    Sample2D,
    ScanParams,
    ScanResult,
    TipParams,
)
from .twin import AFMDigitalTwin


def _import_validation(module_name: str) -> Any:
    """Lazily import sibling ``validation.<module_name>`` cleanly via package resolution."""
    pkg_parent = __package__.rpartition(".")[0] if __package__ else ""
    candidates = [f"{pkg_parent}.validation.{module_name}"] if pkg_parent else []
    candidates.extend([f"validation.{module_name}", f"src.validation.{module_name}"])
    for full_name in candidates:
        try:
            return importlib.import_module(full_name)
        except ModuleNotFoundError:
            continue
    raise ModuleNotFoundError(
        f"Could not import validation.{module_name}. Run with PYTHONPATH=challenges/c2_07_afm_digital_twin/src"
    )


# ---------------------------------------------------------------------------
# Structured Stage Receipts (Strict SI + Compact JSON Summaries)
# ---------------------------------------------------------------------------


@dataclass
class CalibrationState:
    """Stage 1 receipt: online time-reversal SysID + creep + FPGA invariance."""

    sysid: Any  # validation.zero_shot_sysid.ZeroShotSysIDResult
    dx_m: float
    dy_m: float
    scan_speed_m_s: float
    line_rate_hz: float
    fpga_ki_v_m_s_v: float = float("nan")
    fpga_coherence_ez: float = float("nan")
    fpga_phase_ez_deg: float = float("nan")
    wall_time_ms: float = 0.0

    def to_summary_dict(self) -> dict[str, Any]:
        d = dict(self.sysid.to_dict())
        d.update(
            {
                "dx_nm": self.dx_m * 1e9,
                "dy_nm": self.dy_m * 1e9,
                "scan_speed_um_s": self.scan_speed_m_s * 1e6,
                "fpga_ki_v_m_s_v": self.fpga_ki_v_m_s_v,
                "fpga_coherence_ez": self.fpga_coherence_ez,
                "fpga_phase_ez_deg": self.fpga_phase_ez_deg,
                "stage_wall_time_ms": self.wall_time_ms,
            }
        )
        return d


@dataclass
class InversionResult:
    """Stage 2 receipt: zero-phase 2D inversion + 1-gamma^2_TR + optional tip deconv."""

    height_zero_phase_m: np.ndarray
    height_single_channel_m: np.ndarray
    lag_tr_vs_rt_px: float
    lag_dual_vs_tr_px: float
    lag_dual_vs_rt_px: float
    lag_symmetry_residual_px: float
    estimated_noise_std_nm: float
    tr_symmetry: Any  # validation.physics_qehvi.TRSymmetryBreakingResult
    anomaly_detected: bool
    anomaly_threshold: float
    height_tip_deconv_m: np.ndarray | None = None
    tip_drop_m: np.ndarray | None = None
    tip_deconv_wall_ms: float = 0.0
    wall_time_ms: float = 0.0

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "lag_tr_vs_rt_px": self.lag_tr_vs_rt_px,
            "lag_dual_vs_tr_px": self.lag_dual_vs_tr_px,
            "lag_dual_vs_rt_px": self.lag_dual_vs_rt_px,
            "lag_symmetry_residual_px": self.lag_symmetry_residual_px,
            "estimated_noise_std_nm": self.estimated_noise_std_nm,
            "raw_tr_score": float(self.tr_symmetry.raw_tr_score),
            "excess_tr_score": float(self.tr_symmetry.excess_tr_score),
            "naive_tr_rmse_over_rq": float(self.tr_symmetry.naive_tr_rmse_over_rq),
            "anomaly_detected": self.anomaly_detected,
            "anomaly_threshold": self.anomaly_threshold,
            "tip_deconv_enabled": self.height_tip_deconv_m is not None,
            "tip_deconv_wall_ms": self.tip_deconv_wall_ms,
            "stage_wall_time_ms": self.wall_time_ms,
        }


@dataclass
class ProbeDesignResult:
    """Stage 3 receipt: D-optimal wear-capped active probe schedule."""

    f_max_n: float
    sample_class: str
    chosen_actions: list[str]
    chosen_peak_forces_nN: list[float]
    vetoed_unsafe_actions: list[dict[str, Any]]
    wear_cap_satisfied: bool
    passive_cond_jacobian: float
    active_cond_jacobian: float
    cond_reduction_factor: float
    passive_modulus_crlb_pct: float
    active_modulus_crlb_pct: float
    passive_adhesion_crlb_pct: float
    active_adhesion_crlb_pct: float
    schedule_detail: dict[str, Any]
    wall_time_s: float

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "f_max_nN": self.f_max_n * 1e9,
            "sample_class": self.sample_class,
            "chosen_actions": list(self.chosen_actions),
            "chosen_peak_forces_nN": list(self.chosen_peak_forces_nN),
            "n_vetoed_unsafe": len(self.vetoed_unsafe_actions),
            "wear_cap_satisfied": self.wear_cap_satisfied,
            "passive_cond_jacobian": self.passive_cond_jacobian,
            "active_cond_jacobian": self.active_cond_jacobian,
            "cond_reduction_factor": self.cond_reduction_factor,
            "passive_modulus_crlb_pct": self.passive_modulus_crlb_pct,
            "active_modulus_crlb_pct": self.active_modulus_crlb_pct,
            "passive_adhesion_crlb_pct": self.passive_adhesion_crlb_pct,
            "active_adhesion_crlb_pct": self.active_adhesion_crlb_pct,
            "stage_wall_time_s": self.wall_time_s,
        }


@dataclass
class CertificationResult:
    """Stage 4 receipt: coupled pre-flight risk certification + optional qEHVI."""

    mode: str
    p_parachuting: float
    p_force_violation: float
    expected_rmse_nm: float
    p95_peak_force_nN: float
    cbf_safe_speed_ceiling_m_s: float
    recommended_action: str
    risk_report: ScanRiskReport | dict[str, Any]
    qehvi_best_control: dict[str, Any] | None = None
    qehvi_feasible_hv: float | None = None
    wall_time_s: float = 0.0

    def to_summary_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "mode": self.mode,
            "p_parachuting": self.p_parachuting,
            "p_force_violation": self.p_force_violation,
            "expected_rmse_nm": self.expected_rmse_nm,
            "p95_peak_force_nN": self.p95_peak_force_nN,
            "cbf_safe_speed_ceiling_um_s": self.cbf_safe_speed_ceiling_m_s * 1e6,
            "recommended_action": self.recommended_action,
            "stage_wall_time_s": self.wall_time_s,
        }
        if self.qehvi_best_control is not None:
            out["qehvi_best_control"] = dict(self.qehvi_best_control)
            out["qehvi_feasible_hv"] = self.qehvi_feasible_hv
        return out


# ---------------------------------------------------------------------------
# Unified Public Facade: ClosedLoopAFMTwin
# ---------------------------------------------------------------------------


class ClosedLoopAFMTwin:
    """Unified 5-stage Time-Reversal & Implicit-Physics Closed-Loop AFM Digital Twin.

    Composes ``AFMDigitalTwin`` (contact / tapping / DriveAFM WaveMode),
    ``zero_shot_sysid`` (time-reversal phase locking + creep + FPGA invariance +
    Matsunaga blind tip deconvolution), ``physics_qehvi`` (2D dual-channel
    zero-phase inversion + ``1 - gamma^2_TR`` detector + Physics-Prior 4D ARD
    Constrained ``qEHVI``), ``active_probe_fim`` (D-optimal wear-capped active
    probes), ``cbf_risk`` (Asymmetric CBF + innovation-gated Z-pre-shaping +
    coupled risk rollout), and ``diff_twin`` (exact O(1)-memory IFT differentiable
    forward/inverse operator).
    """

    def __init__(
        self,
        twin: AFMDigitalTwin | None = None,
        *,
        cantilever: CantileverParams | None = None,
        tip: TipParams | None = None,
        contact_model: ContactModelParams | None = None,
        feedback: FeedbackParams | None = None,
        scan: ScanParams | None = None,
    ) -> None:
        if twin is not None:
            self.twin = twin
        else:
            self.twin = AFMDigitalTwin(
                cantilever=cantilever,
                tip=tip,
                contact_model=contact_model,
                feedback=feedback,
                scan=scan,
            )
        self.calibration: CalibrationState | None = None
        self.last_inversion: InversionResult | None = None
        self.last_probe_design: ProbeDesignResult | None = None
        self.last_certification: CertificationResult | None = None

    @classmethod
    def nanosurf_driveafm(cls) -> "ClosedLoopAFMTwin":
        """Create a closed-loop twin initialized to real Nanosurf DriveAFM WaveMode defaults."""
        return cls(twin=AFMDigitalTwin.nanosurf_driveafm())

    @classmethod
    def standard_tapping(cls) -> "ClosedLoopAFMTwin":
        """Create a closed-loop twin initialized to standard silicon AC tapping defaults."""
        return cls(twin=AFMDigitalTwin.standard_tapping())

    @classmethod
    def soft_contact(cls) -> "ClosedLoopAFMTwin":
        """Create a closed-loop twin initialized to soft-probe contact defaults."""
        return cls(twin=AFMDigitalTwin.soft_contact())

    # ------------------------------------------------------------------
    # Stage 1: Online Time-Reversal System Identification
    # ------------------------------------------------------------------

    def identify(
        self,
        trace: np.ndarray,
        retrace: np.ndarray,
        meta: Any,
        *,
        max_lines: int | None = 32,
        use_creep: bool = True,
        piezo_order: int = 1,
        kp_fixed: float = 0.0,
        nhf_scan: Any | None = None,
        update_twin: bool = True,
    ) -> CalibrationState:
        """Stage 1: Identify closed-loop feedback, Z-piezo creep, noise, & FPGA constant.

        Parameters
        ----------
        trace, retrace : np.ndarray
            Raw forward and backward topography arrays ``(ny, nx)`` in meters.
        meta : NHFScanMetadata | NHFScan | Mapping[str, float]
            Scan geometry & rate metadata supplying ``pixel_pitch_x_m`` (or ``dx_m``),
            ``scan_speed_m_s``, and optional ``pixel_pitch_y_m`` (or ``dy_m``) /
            ``line_rate_hz``.
        max_lines : int | None
            Number of leading scan lines to use (default ``32`` for ~8–20 ms online
            calibration; ``None`` uses the full frame).
        """
        t0 = time.perf_counter()
        zss = _import_validation("zero_shot_sysid")

        if hasattr(meta, "meta") and hasattr(meta, "trace_height_m"):
            # Caller passed an NHFScan object directly as meta
            nhf_scan = meta if nhf_scan is None else nhf_scan
            meta_obj = meta.meta
        else:
            meta_obj = meta

        if isinstance(meta_obj, Mapping):
            dx_m = float(meta_obj.get("pixel_pitch_x_m", meta_obj.get("dx_m")))
            dy_m = float(meta_obj.get("pixel_pitch_y_m", meta_obj.get("dy_m", dx_m)))
            scan_speed = float(meta_obj["scan_speed_m_s"])
            line_rate = float(meta_obj.get("line_rate_hz", 2.0))
        else:
            dx_m = float(meta_obj.pixel_pitch_x_m)
            dy_m = float(getattr(meta_obj, "pixel_pitch_y_m", dx_m))
            scan_speed = float(meta_obj.scan_speed_m_s)
            line_rate = float(getattr(meta_obj, "line_rate_hz", 2.0))

        sysid = zss.zero_shot_phase_locking_sysid(
            trace,
            retrace,
            dx_m=dx_m,
            scan_speed_m_s=scan_speed,
            line_rate_hz=line_rate,
            max_lines=max_lines,
            kp_fixed=kp_fixed,
            piezo_order=piezo_order,
            use_creep=use_creep,
        )

        fpga_ki_v = float("nan")
        fpga_coh = float("nan")
        fpga_phase = float("nan")
        if nhf_scan is not None and getattr(nhf_scan, "trace_error_v", None) is not None:
            fpga = zss.measure_fpga_integrator_constant(nhf_scan)
            fpga_ki_v = float(fpga["ki_v_m_s_v"])
            fpga_coh = float(fpga["coherence_ez"])
            fpga_phase = float(fpga["phase_ez_deg"])

        state = CalibrationState(
            sysid=sysid,
            dx_m=dx_m,
            dy_m=dy_m,
            scan_speed_m_s=scan_speed,
            line_rate_hz=line_rate,
            fpga_ki_v_m_s_v=fpga_ki_v,
            fpga_coherence_ez=fpga_coh,
            fpga_phase_ez_deg=fpga_phase,
            wall_time_ms=(time.perf_counter() - t0) * 1e3,
        )
        self.calibration = state

        if update_twin:
            self.twin.feedback = replace(
                self.twin.feedback,
                kp=float(sysid.kp),
                ki=float(sysid.ki_inv_s),
                bandwidth_hz=float(sysid.bandwidth_hz),
                piezo_damping=float(sysid.piezo_damping),
                piezo_order=int(sysid.piezo_order),
                creep_alpha=float(sysid.creep_alpha),
                creep_tau=float(sysid.creep_tau_s),
            )
            self.twin.scan = replace(
                self.twin.scan,
                scan_speed=scan_speed,
                noise_floor_z=float(sysid.noise_floor_z_m),
                drift_rate_z=float(sysid.drift_rate_z_m_s),
                midpoint_sampling=True,
            )
        return state

    # ------------------------------------------------------------------
    # Stage 2: Zero-Phase Dual-Channel Inversion + Anomaly + Blind Tip
    # ------------------------------------------------------------------

    def invert(
        self,
        trace: np.ndarray,
        retrace: np.ndarray,
        *,
        dx_m: float | None = None,
        dy_m: float | None = None,
        scan_speed_m_s: float | None = None,
        anomaly_threshold: float = 0.22,
        deconv_tip: bool = False,
        enable_tip_deconv: bool | None = None,
        tip_half_width: int = 5,
        tip_steps: int = 60,
        device: str = "cpu",
    ) -> InversionResult:
        """Stage 2: Zero-phase 2D inversion + ``1 - gamma^2_TR`` anomaly + optional blind tip deconv."""
        t0 = time.perf_counter()
        pq = _import_validation("physics_qehvi")
        run_tip_deconv = deconv_tip if enable_tip_deconv is None else bool(enable_tip_deconv)

        cal = self.calibration
        dx = float(dx_m if dx_m is not None else (cal.dx_m if cal is not None else 2.0e-9))
        dy = float(dy_m if dy_m is not None else (cal.dy_m if cal is not None else dx))
        v_scan = float(
            scan_speed_m_s
            if scan_speed_m_s is not None
            else (cal.scan_speed_m_s if cal is not None else self.twin.scan.scan_speed)
        )
        fb = self.twin.feedback

        inv = pq.exact_2d_dual_channel_zero_phase_inversion(
            trace,
            retrace,
            dx_m=dx,
            dy_m=dy,
            scan_speed_m_s=v_scan,
            kp=float(fb.kp),
            ki_inv_s=float(fb.ki),
            bandwidth_hz=float(fb.bandwidth_hz),
            piezo_damping=float(fb.piezo_damping),
            piezo_order=int(fb.piezo_order),
            creep_alpha=float(fb.creep_alpha),
            creep_tau=float(fb.creep_tau),
        )
        tr_spec = pq.compute_tr_symmetry_breaking_spectrum(trace, retrace, dx_m=dx)
        anomaly = bool(tr_spec.excess_tr_score >= anomaly_threshold)

        h_tip: np.ndarray | None = None
        tip_drop: np.ndarray | None = None
        tip_ms = 0.0
        if run_tip_deconv:
            zss = _import_validation("zero_shot_sysid")
            h_tip, tip_drop, tip_ms = zss.matsunaga_blind_tip_reconstruct_pytorch(
                inv["h_dual_m"],
                dx_m=dx,
                half_width=tip_half_width,
                n_steps=tip_steps,
                device=device,
            )

        res = InversionResult(
            height_zero_phase_m=inv["h_dual_m"],
            height_single_channel_m=inv["h_single_m"],
            lag_tr_vs_rt_px=float(inv["lag_tr_vs_rt_px"]),
            lag_dual_vs_tr_px=float(inv["lag_dual_vs_tr_px"]),
            lag_dual_vs_rt_px=float(inv["lag_dual_vs_rt_px"]),
            lag_symmetry_residual_px=float(inv["lag_symmetry_residual_px"]),
            estimated_noise_std_nm=float(inv["estimated_noise_std_nm"]),
            tr_symmetry=tr_spec,
            anomaly_detected=anomaly,
            anomaly_threshold=float(anomaly_threshold),
            height_tip_deconv_m=h_tip,
            tip_drop_m=tip_drop,
            tip_deconv_wall_ms=float(tip_ms),
            wall_time_ms=(time.perf_counter() - t0) * 1e3,
        )
        self.last_inversion = res
        return res

    # ------------------------------------------------------------------
    # Stage 3: Fisher-Information-Optimal Active Probe Synthesis
    # ------------------------------------------------------------------

    def design_probe(
        self,
        f_max: float = 20.0e-9,
        *,
        sample_class: Literal["rigid_si", "polymer"] = "rigid_si",
        theta: Any | None = None,
        actions: Sequence[Any] | None = None,
        schedule_size: int = 3,
        allow_repeats: bool = True,
        seed: int = 777,
        max_workers: int = 1,
    ) -> ProbeDesignResult:
        """Stage 3: Synthesize D-optimal wear-capped active probe schedule ``u*``.

        Solves ``max_{|u|=K} log det(sum_{a in u} I(theta; a))`` subject to
        ``F_peak(a) <= f_max`` across candidate WaveMode force-curve, topography,
        and tapping ODE probes.
        """
        t0 = time.perf_counter()
        fim_mod = _import_validation("active_probe_fim")

        if theta is None:
            fb = self.twin.feedback
            cal = self.calibration
            if sample_class == "polymer":
                theta_vec = fim_mod.AFMParameterVector(
                    tip_radius_m=float(self.twin.tip.radius),
                    effective_modulus_pa=3.0e9,
                    adhesion_j_m2=0.06,
                    ki_inv_s=float(max(fb.ki, 300.0)),
                    bandwidth_hz=float(max(fb.bandwidth_hz, 300.0)),
                    noise_floor_z_m=float(max(self.twin.scan.noise_floor_z, 30e-12)),
                    wafer_rq_m=float(cal.sysid.wafer_rq_m) if cal is not None else 2.0e-9,
                    wafer_corr_len_m=float(cal.sysid.wafer_corr_len_m) if cal is not None else 12.0e-9,
                )
            else:
                theta_vec = fim_mod.AFMParameterVector(
                    tip_radius_m=float(self.twin.tip.radius),
                    effective_modulus_pa=130.0e9,
                    adhesion_j_m2=0.05,
                    ki_inv_s=float(max(fb.ki, 300.0)),
                    bandwidth_hz=float(max(fb.bandwidth_hz, 300.0)),
                    noise_floor_z_m=float(max(self.twin.scan.noise_floor_z, 30e-12)),
                    wafer_rq_m=float(cal.sysid.wafer_rq_m) if cal is not None else 0.35e-9,
                    wafer_corr_len_m=float(cal.sysid.wafer_corr_len_m) if cal is not None else 4.0e-9,
                )
        else:
            theta_vec = theta

        cand_actions = (
            list(actions)
            if actions is not None
            else (
                fim_mod.default_polymer_actions()
                if sample_class == "polymer"
                else fim_mod.default_rigid_si_actions()
            )
        )
        blocks = fim_mod.compute_action_library_fims(
            cand_actions, theta_vec, seed=seed, max_workers=max_workers
        )
        sched = fim_mod.optimize_discrete_d_optimal_schedule(
            blocks,
            f_max_n=float(f_max),
            schedule_size=schedule_size,
            allow_repeats=allow_repeats,
        )

        # Compare against K-repeat passive baseline (action 0 = nominal 0.5 nN WaveMode topo)
        passive_fim = float(schedule_size) * blocks[0].fim
        passive_an = fim_mod.analyze_fim(passive_fim)
        active_an = sched["fim_analysis"]

        res = ProbeDesignResult(
            f_max_n=float(f_max),
            sample_class=sample_class,
            chosen_actions=list(sched["chosen_actions"]),
            chosen_peak_forces_nN=[float(v) for v in sched["chosen_peak_forces_nN"]],
            vetoed_unsafe_actions=list(sched["vetoed_unsafe_actions"]),
            wear_cap_satisfied=bool(sched["wear_cap_satisfied"]),
            passive_cond_jacobian=float(passive_an["condition_number_jacobian"]),
            active_cond_jacobian=float(active_an["condition_number_jacobian"]),
            cond_reduction_factor=float(
                passive_an["condition_number_jacobian"]
                / max(active_an["condition_number_jacobian"], 1e-12)
            ),
            passive_modulus_crlb_pct=float(passive_an["modulus_crlb_pct"]),
            active_modulus_crlb_pct=float(active_an["modulus_crlb_pct"]),
            passive_adhesion_crlb_pct=float(passive_an["adhesion_crlb_pct"]),
            active_adhesion_crlb_pct=float(active_an["adhesion_crlb_pct"]),
            schedule_detail=sched,
            wall_time_s=time.perf_counter() - t0,
        )
        self.last_probe_design = res
        return res

    # ------------------------------------------------------------------
    # Stage 4: Pre-Flight Risk Certification + Optional Constrained qEHVI
    # ------------------------------------------------------------------

    def certify(
        self,
        sample_mean: Sample2D | np.ndarray,
        sample_std: float | np.ndarray,
        controls: CBFControlParams | Mapping[str, Any] | None = None,
        *,
        mode: Literal["contact", "tapping", "wavemode"] = "contact",
        f_max: float | None = None,
        n_mc: int = 8,
        scan_size_x: float = 1.0e-6,
        scan_size_y: float = 1.0e-6,
        optimize_qehvi: bool = False,
        qehvi_workload: str = "step_nanostructure",
        qehvi_n_init: int = 8,
        qehvi_n_rounds: int = 2,
        qehvi_batch_size: int = 4,
        seed: int = 42,
    ) -> CertificationResult:
        """Stage 4: Coupled Sample+Instrument pre-flight risk rollout & optional qEHVI."""
        t0 = time.perf_counter()
        ctrl = controls if controls is not None else {}

        if mode == "contact":
            report = cbf_predict_scan_risk(
                sample_mean,
                sample_std,
                ctrl,
                n_mc=n_mc,
                twin=self.twin,
                f_max=f_max,
                scan_size_x=scan_size_x,
                scan_size_y=scan_size_y,
                seed=seed,
            )
            p_para = float(report.p_parachuting)
            p_dmg = float(report.p_force_violation)
            rmse_nm = float(report.tracking_rmse_mean * 1e9)
            p95_f_nn = float(report.peak_force_p95 * 1e9)
            v_ceil = float(report.cbf_safe_speed_ceiling_m_s)
            action = str(report.recommended_action)
        else:
            # Tapping / WaveMode coupled Monte Carlo pre-flight rollout via AFMDigitalTwin
            if isinstance(sample_mean, Sample2D):
                samp_obj = sample_mean
            else:
                samp_obj = Sample2D(
                    height=np.asarray(sample_mean, dtype=np.float64),
                    scan_size_x=scan_size_x,
                    scan_size_y=scan_size_y,
                )
            ctrl_dict = dict(ctrl) if isinstance(ctrl, Mapping) else {}
            v_scan = float(ctrl_dict.get("scan_speed", ctrl_dict.get("v_max", self.twin.scan.scan_speed)))
            f_cap = float(f_max if f_max is not None else ctrl_dict.get("f_max", 100.0e-9))
            sc_use = replace(self.twin.scan, scan_speed=v_scan, midpoint_sampling=True)
            report = self.twin.predict_scan_risk(
                samp_obj,
                sample_std,
                mode=mode,
                n_mc=n_mc,
                f_max_n=f_cap,
                scan_params=sc_use,
                seed=seed,
            )
            p_para = float(report.p_parachuting)
            p_dmg = float(report.p_force_violation)
            rmse_nm = float(report.tracking_rmse_mean * 1e9)
            p95_f_nn = float(report.peak_force_p95 * 1e9)
            v_ceil = float(report.cbf_safe_speed_ceiling_m_s)
            action = str(report.recommended_action)

        qehvi_best: dict[str, Any] | None = None
        qehvi_hv: float | None = None
        if optimize_qehvi:
            pq = _import_validation("physics_qehvi")
            spec = pq.WORKLOADS[qehvi_workload]
            rng = np.random.default_rng(seed)
            sobol_eval = pq._make_sobol_ref_grid(spec.ref_point, n_pow2=12)
            sobol_acq = pq._make_sobol_ref_grid(spec.ref_point, n_pow2=10)
            X_init = pq._latin_hypercube(qehvi_n_init, 4, rng)
            recs = [
                pq.evaluate_workload_control(pq.unit_to_control(u), spec, scan_seed=seed)
                for u in X_init
            ]
            for _ in range(qehvi_n_rounds):
                next_u = pq._select_constrained_qehvi_batch(
                    recs,
                    spec,
                    batch_size=qehvi_batch_size,
                    rng=rng,
                    sobol_acq_pts=sobol_acq,
                    use_ard=True,
                    use_physics_prior=True,
                    use_safety_pof=True,
                )
                for u in next_u:
                    recs.append(
                        pq.evaluate_workload_control(pq.unit_to_control(u), spec, scan_seed=seed)
                    )
            qehvi_hv = float(pq.compute_feasible_hypervolume(recs, spec, sobol_eval))
            feas = [r for r in recs if pq.is_feasible_record(r, spec)]
            best_pool = feas if feas else recs
            best_rec = min(best_pool, key=lambda r: r.tracking_rmse_nm)
            qehvi_best = {
                "scan_speed_um_s": float(best_rec.control.scan_speed_um_s),
                "setpoint_ratio": float(best_rec.control.setpoint_ratio),
                "kp": float(best_rec.control.kp),
                "ki": float(best_rec.control.ki),
                "tracking_rmse_nm": float(best_rec.tracking_rmse_nm),
                "peak_force_nN": float(best_rec.peak_force_nN),
                "parachuting_pct": float(best_rec.parachuting_pct),
                "feasible": bool(pq.is_feasible_record(best_rec, spec)),
            }

        res = CertificationResult(
            mode=mode,
            p_parachuting=p_para,
            p_force_violation=p_dmg,
            expected_rmse_nm=rmse_nm,
            p95_peak_force_nN=p95_f_nn,
            cbf_safe_speed_ceiling_m_s=v_ceil,
            recommended_action=action,
            risk_report=report,
            qehvi_best_control=qehvi_best,
            qehvi_feasible_hv=qehvi_hv,
            wall_time_s=time.perf_counter() - t0,
        )
        self.last_certification = res
        return res

    # ------------------------------------------------------------------
    # Stage 5: Unified 3-Mode CBF / Differentiable IFT Scan Execution
    # ------------------------------------------------------------------

    def scan(
        self,
        sample: Sample2D,
        controls: CBFControlParams | Mapping[str, Any] | None = None,
        *,
        mode: Literal["contact", "tapping", "wavemode"] = "wavemode",
        adaptive_cbf: bool = False,
        differentiable: bool = False,
        **kwargs: Any,
    ) -> Any:
        """Stage 5: Execute a 2D scan in ``contact | tapping | wavemode`` or IFT ``diff_twin``.

        - ``differentiable=True``: invokes exact O(1)-memory IFT
          ``diff_twin.differentiable_afm_forward`` (returns ``DiffScanOutput`` with
          exact PyTorch autograd gradients through DMT/JKR equilibrium & tip dilation).
        - ``mode="contact"`` + ``adaptive_cbf=True`` (or ``controls`` is
          ``CBFControlParams``): invokes ``cbf_risk.run_cbf_contact_scan`` with
          Asymmetric CBF + innovation-gated cross-line Z-pre-shaping.
        - Otherwise: invokes ``AFMDigitalTwin.scan_2d`` across ``contact``,
          ``tapping``, or ``wavemode`` (with ``adaptive_mode="cbf_predictive"`` when
          ``adaptive_cbf=True``).
        """
        if differentiable:
            import torch
            from . import diff_twin

            ctrl = dict(controls) if isinstance(controls, Mapping) else {}
            dtype = kwargs.pop("dtype", torch.float64)
            device = kwargs.pop("device", "cpu")
            h_t = torch.as_tensor(sample.height, dtype=dtype, device=device)
            e_scalar = float(np.mean(sample.modulus))
            w_scalar = float(np.mean(sample.adhesion))
            v_scan = float(ctrl.get("scan_speed", self.twin.scan.scan_speed))
            f_sp = float(ctrl.get("setpoint_force", self.twin.feedback.setpoint_force))
            kp = float(ctrl.get("kp", self.twin.feedback.kp))
            ki = float(ctrl.get("ki", self.twin.feedback.ki))
            bw = float(ctrl.get("bandwidth_hz", self.twin.feedback.bandwidth_hz))

            def _p(val: float, req_grad: bool = True) -> torch.Tensor:
                return torch.tensor(val, dtype=dtype, device=device, requires_grad=req_grad)

            return diff_twin.differentiable_afm_forward(
                h_t,
                dx=sample.dx,
                dy=sample.dy,
                scan_speed=v_scan,
                k=_p(float(self.twin.cantilever.k), req_grad=False),
                R_tip=_p(float(self.twin.tip.radius)),
                E_star=_p(e_scalar),
                w=_p(w_scalar),
                kp=kp,
                ki=_p(ki),
                bandwidth_hz=_p(bw),
                setpoint_force=f_sp,
                piezo_order=int(self.twin.feedback.piezo_order),
                piezo_damping=float(self.twin.feedback.piezo_damping),
                creep_alpha=float(self.twin.feedback.creep_alpha),
                creep_tau=float(self.twin.feedback.creep_tau),
                **kwargs,
            )

        if mode == "contact" and (adaptive_cbf or isinstance(controls, CBFControlParams)):
            if isinstance(controls, CBFControlParams):
                cbf = controls
            else:
                c = dict(controls) if isinstance(controls, Mapping) else {}
                cbf = CBFControlParams(
                    controller_mode=c.get("controller_mode", "cbf_preshaping"),
                    v_min=float(c.get("v_min", 2.0e-6)),
                    v_max=float(c.get("v_max", c.get("scan_speed", 30.0e-6))),
                    f_max=float(c.get("f_max", 15.0e-9)),
                    beta_ff=float(c.get("beta_ff", 0.90)),
                )
            return run_cbf_contact_scan(
                sample,
                self.twin.cantilever,
                self.twin.tip,
                self.twin.contact_model,
                self.twin.feedback,
                replace(self.twin.scan, midpoint_sampling=True),
                cbf,
            )

        # Unified 3-mode AFMDigitalTwin execution
        fb = self.twin.feedback
        sc = replace(self.twin.scan, midpoint_sampling=True)
        if isinstance(controls, Mapping):
            fb_keys = {
                k: controls[k]
                for k in ("kp", "ki", "kd", "bandwidth_hz", "setpoint_force", "setpoint_ratio")
                if k in controls
            }
            if fb_keys:
                fb = replace(fb, **fb_keys)
            sc_keys = {
                k: controls[k]
                for k in ("scan_speed", "adaptive_speed", "adaptive_mode", "v_min", "v_max", "midpoint_sampling")
                if k in controls
            }
            if sc_keys:
                sc = replace(sc, **sc_keys)
        if adaptive_cbf:
            sc = replace(sc, adaptive_speed=True, adaptive_mode="cbf_predictive")

        return self.twin.scan_2d(sample, mode=mode, feedback=fb, scan_params=sc, **kwargs)
