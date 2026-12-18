"""Nanosurf ``.nhf`` real-data parser and experimental benchmark suite.

Disclosed third-party libraries:
- ``nanosurf`` (PyPI, v2.x, ``nanosurf.utils.io.nhf_reader.NHFFileReader``) for
  reading Nanosurf Studio HDF5-based ``.nhf`` measurement files and applying
  native channel calibration graphs.
- ``numpy`` and ``scipy`` for leveling, spectral estimation (2D isotropic PSD,
  1D fast-axis trace-retrace cross-spectral coherence), and statistical metrics.

All physical quantities are stored and returned in SI units (meters, seconds,
Newtons, Hz, Volts) unless explicitly suffixed (e.g., ``_nm``, ``_nN``) in
summary dictionaries.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from nanosurf.utils.io.nhf_reader import NHFFileReader
from scipy import signal as sp_signal
from scipy import stats as sp_stats


DEFAULT_NHF_DIR = (
    Path(__file__).resolve().parents[2] / "data" / "nanosurf_roughness_silicon"
)

_FILENAME_RE = re.compile(r"^([A-Za-z]+)_([A-Za-z]+)_(\d+)\.nhf$")


@dataclass(frozen=True)
class NHFScanMetadata:
    """Calibrated instrument and acquisition metadata extracted from an ``.nhf`` file."""

    filename: str
    filepath: str
    operator: str
    condition: str
    scan_index: int
    item_name: str
    measurement_name: str
    measurement_mode: str
    probe_model: str
    created_utc: str
    nx: int
    ny: int
    scan_size_x_m: float
    scan_size_y_m: float
    pixel_pitch_x_m: float
    pixel_pitch_y_m: float
    line_rate_hz: float
    scan_speed_m_s: float
    overscan_pct: float
    rotation_deg: float
    spring_constant_n_m: float
    resonance_freq_hz: float
    q_factor: float
    deflection_sensitivity_m_v: float
    nominal_tip_radius_m: float
    pid_gains: Tuple[float, float, float]
    setpoint_v: float
    setpoint_force_n: float
    wavemode_freq_hz: Optional[float] = None
    wavemode_amplitude_v: Optional[float] = None
    z_sensor_noise_coeffs: Tuple[float, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        d = dataclasses.asdict(self)
        d["pid_gains"] = list(self.pid_gains)
        d["z_sensor_noise_coeffs"] = list(self.z_sensor_noise_coeffs)
        return d


@dataclass
class NHFScan:
    """Parsed forward (trace) and backward (retrace) channels from one ``.nhf`` scan."""

    meta: NHFScanMetadata
    trace_height_m: np.ndarray
    retrace_height_m: np.ndarray
    trace_error_v: Optional[np.ndarray] = None
    retrace_error_v: Optional[np.ndarray] = None
    trace_deflection_v: Optional[np.ndarray] = None
    retrace_deflection_v: Optional[np.ndarray] = None
    trace_z_pos_m: Optional[np.ndarray] = None
    retrace_z_pos_m: Optional[np.ndarray] = None
    trace_x_pos_m: Optional[np.ndarray] = None
    retrace_x_pos_m: Optional[np.ndarray] = None
    trace_y_pos_m: Optional[np.ndarray] = None
    retrace_y_pos_m: Optional[np.ndarray] = None
    trace_baseline_v: Optional[np.ndarray] = None
    retrace_baseline_v: Optional[np.ndarray] = None

    @property
    def pixel_pitch_m(self) -> float:
        return 0.5 * (self.meta.pixel_pitch_x_m + self.meta.pixel_pitch_y_m)

    def plane_leveled(self) -> Tuple[np.ndarray, np.ndarray]:
        """Return 2D plane-leveled (trace, retrace) topography in meters."""
        return plane_level(self.trace_height_m), plane_level(self.retrace_height_m)

    def line_leveled(self, deg: int = 1) -> Tuple[np.ndarray, np.ndarray]:
        """Return row-wise polynomial-leveled (trace, retrace) topography in meters."""
        return line_level(self.trace_height_m, deg=deg), line_level(
            self.retrace_height_m, deg=deg
        )


@dataclass
class NHFScanBenchmarks:
    """Quantitative physical & spectral benchmarks computed on a real ``.nhf`` scan."""

    filename: str
    operator: str
    condition: str
    scan_index: int
    # Plane-leveled roughness metrics (m)
    rq_plane_m: float
    ra_plane_m: float
    rsk_plane: float
    rku_plane: float
    # Line-by-line (deg=1) leveled roughness metrics (m)
    rq_line_m: float
    ra_line_m: float
    rsk_line: float
    rku_line: float
    # Trace vs retrace metrics (m)
    trace_retrace_rmse_plane_m: float
    trace_retrace_rmse_line_m: float
    trace_retrace_corr_zero_lag: float
    # Sub-pixel causal feedback lag along fast-scan axis
    trace_retrace_lag_px: float
    trace_retrace_lag_m: float
    inferred_feedback_tau_s: float
    inferred_feedback_bw_hz: float
    trace_retrace_corr_aligned: float
    trace_retrace_rmse_aligned_m: float
    inferred_noise_floor_m: float
    # XY piezo hysteresis check & causal error correlation
    xy_pos_discrepancy_m: float
    corr_dzdx_err_fwd: float
    corr_dzdx_err_bwd: float
    err_rms_n: float
    slow_axis_drift_m: float
    # Spectral summary
    psd_slope_beta: float
    psd_hurst_H: float
    coherence_half_freq_inv_m: float
    mean_coherence_low_k: float
    mean_coherence_mid_k: float
    # Arrays (excluded from compact JSON unless requested)
    psd_k_inv_m: np.ndarray = field(repr=False)
    psd_2d_m4: np.ndarray = field(repr=False)
    coh_k_inv_m: np.ndarray = field(repr=False)
    coh_gamma2: np.ndarray = field(repr=False)
    coh_phase_rad: np.ndarray = field(repr=False)

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "filename": self.filename,
            "operator": self.operator,
            "condition": self.condition,
            "scan_index": self.scan_index,
            "rq_plane_nm": self.rq_plane_m * 1e9,
            "ra_plane_nm": self.ra_plane_m * 1e9,
            "rsk_plane": self.rsk_plane,
            "rku_plane": self.rku_plane,
            "rq_line_nm": self.rq_line_m * 1e9,
            "ra_line_nm": self.ra_line_m * 1e9,
            "rsk_line": self.rsk_line,
            "rku_line": self.rku_line,
            "trace_retrace_rmse_plane_nm": self.trace_retrace_rmse_plane_m * 1e9,
            "trace_retrace_rmse_line_nm": self.trace_retrace_rmse_line_m * 1e9,
            "trace_retrace_corr_zero_lag": self.trace_retrace_corr_zero_lag,
            "trace_retrace_lag_px": self.trace_retrace_lag_px,
            "trace_retrace_lag_nm": self.trace_retrace_lag_m * 1e9,
            "inferred_feedback_tau_ms": self.inferred_feedback_tau_s * 1e3,
            "inferred_feedback_bw_hz": self.inferred_feedback_bw_hz,
            "trace_retrace_corr_aligned": self.trace_retrace_corr_aligned,
            "trace_retrace_rmse_aligned_nm": self.trace_retrace_rmse_aligned_m * 1e9,
            "inferred_noise_floor_nm": self.inferred_noise_floor_m * 1e9,
            "xy_pos_discrepancy_nm": self.xy_pos_discrepancy_m * 1e9,
            "corr_dzdx_err_fwd": self.corr_dzdx_err_fwd,
            "corr_dzdx_err_bwd": self.corr_dzdx_err_bwd,
            "err_rms_nN": self.err_rms_n * 1e9,
            "slow_axis_drift_nm": self.slow_axis_drift_m * 1e9,
            "psd_slope_beta": self.psd_slope_beta,
            "psd_hurst_H": self.psd_hurst_H,
            "coherence_half_freq_inv_um": self.coherence_half_freq_inv_m * 1e-6,
            "mean_coherence_low_k": self.mean_coherence_low_k,
            "mean_coherence_mid_k": self.mean_coherence_mid_k,
        }


# ---------------------------------------------------------------------------
# Leveling & preprocessing utilities
# ---------------------------------------------------------------------------


def plane_level(z: np.ndarray) -> np.ndarray:
    """Subtract best-fit 2D least-squares plane ``a + b*x + c*y``."""
    z = np.asarray(z, dtype=np.float64)
    ny, nx = z.shape
    y = np.linspace(-0.5, 0.5, ny)
    x = np.linspace(-0.5, 0.5, nx)
    yy, xx = np.meshgrid(y, x, indexing="ij")
    design = np.column_stack([np.ones(z.size), xx.ravel(), yy.ravel()])
    coeffs, *_ = np.linalg.lstsq(design, z.ravel(), rcond=None)
    plane = (design @ coeffs).reshape(ny, nx)
    return z - plane


def line_level(z: np.ndarray, deg: int = 1) -> np.ndarray:
    """Row-wise polynomial baseline subtraction (standard AFM flattening)."""
    z = np.asarray(z, dtype=np.float64)
    ny, nx = z.shape
    x = np.linspace(-1.0, 1.0, nx)
    if deg == 0:
        return z - np.mean(z, axis=1, keepdims=True)
    if deg == 1:
        xm = x - x.mean()
        denom = float(np.dot(xm, xm))
        means = np.mean(z, axis=1, keepdims=True)
        z0 = z - means
        slopes = (z0 @ xm) / denom
        return z0 - slopes[:, None] * xm[None, :]
    # General polynomial degree via Vandermonde QR projection
    vander = np.vander(x, N=deg + 1, increasing=True)
    q_mat, _ = np.linalg.qr(vander)
    proj = (z @ q_mat) @ q_mat.T
    return z - proj


def _read_segment_channel(seg: Any, name: str) -> Optional[np.ndarray]:
    if name not in seg.channel:
        return None
    ds = seg.read_channel(name)
    ds.convert_to_matrix(ds.dataset_size_x, ds.dataset_size_y)
    arr = np.asarray(ds.dataset, dtype=np.float64)
    if np.isnan(arr).any():
        arr = np.where(np.isnan(arr), np.nanmedian(arr), arr)
    return arr


def _parse_filename(path: Path) -> Tuple[str, str, int]:
    m = _FILENAME_RE.match(path.name)
    if m:
        return m.group(1), m.group(2), int(m.group(3))
    return "Unknown", "Unknown", 0


def load_nhf_scan(filepath: str | os.PathLike[str], load_aux_channels: bool = True) -> NHFScan:
    """Load one Nanosurf ``.nhf`` file into a calibrated ``NHFScan`` object."""
    path = Path(filepath).resolve()
    nhf = NHFFileReader(str(path))
    if not nhf.measurement:
        raise ValueError(f"No measurements found in NHF file: {path}")

    mname = next(iter(nhf.measurement.keys()))
    meas = nhf.measurement[mname]
    attrs = meas.attribute
    fwd = meas.segment["Forward"]
    bwd = meas.segment["Backward"]

    rect_size = fwd.attribute.get("rect_axis_size")
    nx, ny = int(rect_size[0]), int(rect_size[1])
    rect_range = attrs.get("rect_axis_range", np.array([1e-6, 1e-6]))
    sx, sy = float(rect_range[0]), float(rect_range[1])
    line_rate = float(attrs.get("scan_line_rate", 1.0))
    # One full cycle covers trace (+x) and retrace (-x) -> 2 * scan_size_x * line_rate
    scan_speed = 2.0 * sx * line_rate

    k_n_m = float(attrs.get("spm_probe_calibration_spring_constant", 0.3))
    f0_hz = float(attrs.get("spm_probe_calibration_resonance_frequency", 300e3))
    q_fac = float(attrs.get("spm_probe_calibration_q_factor", 60.0))
    defl_sens = float(attrs.get("spm_probe_calibration_deflection_sensitivity", 3.5e-7))
    tip_r = float(attrs.get("spm_probe_nominal_tip_radius", 10e-9))
    pid_raw = attrs.get("z_ctrl_pid_gains", np.array([0.0, 0.0, 0.0]))
    pid_gains = (float(pid_raw[0]), float(pid_raw[1]), float(pid_raw[2]))
    sp_v = float(attrs.get("z_ctrl_setpoint_value", 0.0))
    sp_force_n = sp_v * defl_sens * k_n_m

    noise_coeffs = tuple(
        float(c) for c in attrs.get("z_sensor_noise_coefficients", ())
    )
    operator, condition, scan_idx = _parse_filename(path)

    # Store portable relative path (avoid leaking workstation home directories into JSON)
    try:
        rel_path = str(path.relative_to(Path(__file__).resolve().parents[2]))
    except ValueError:
        rel_path = path.name

    meta = NHFScanMetadata(
        filename=path.name,
        filepath=rel_path,
        operator=operator,
        condition=condition,
        scan_index=scan_idx,
        item_name=str(attrs.get("item_name", "")),
        measurement_name=str(mname),
        measurement_mode=str(attrs.get("measurement_mode", "unknown")),
        probe_model=str(attrs.get("spm_probe_model_name", "unknown")),
        created_utc=str(attrs.get("created", "")),
        nx=nx,
        ny=ny,
        scan_size_x_m=sx,
        scan_size_y_m=sy,
        pixel_pitch_x_m=sx / nx,
        pixel_pitch_y_m=sy / ny,
        line_rate_hz=line_rate,
        scan_speed_m_s=scan_speed,
        overscan_pct=float(attrs.get("scan_overscan", 0.0)),
        rotation_deg=float(attrs.get("rect_rotation", 0.0)),
        spring_constant_n_m=k_n_m,
        resonance_freq_hz=f0_hz,
        q_factor=q_fac,
        deflection_sensitivity_m_v=defl_sens,
        nominal_tip_radius_m=tip_r,
        pid_gains=pid_gains,
        setpoint_v=sp_v,
        setpoint_force_n=sp_force_n,
        wavemode_freq_hz=(
            float(attrs["wavemode_frequency"])
            if "wavemode_frequency" in attrs
            else None
        ),
        wavemode_amplitude_v=(
            float(attrs["wavemode_amplitude_value"])
            if "wavemode_amplitude_value" in attrs
            else None
        ),
        z_sensor_noise_coeffs=noise_coeffs,
    )

    zf = _read_segment_channel(fwd, "Topography")
    zb = _read_segment_channel(bwd, "Topography")
    if zf is None or zb is None:
        raise ValueError(f"Missing Topography channel in {path}")

    kwargs: Dict[str, Optional[np.ndarray]] = {}
    if load_aux_channels:
        kwargs["trace_error_v"] = _read_segment_channel(fwd, "Z-Controller In")
        kwargs["retrace_error_v"] = _read_segment_channel(bwd, "Z-Controller In")
        kwargs["trace_deflection_v"] = _read_segment_channel(fwd, "Deflection")
        kwargs["retrace_deflection_v"] = _read_segment_channel(bwd, "Deflection")
        kwargs["trace_z_pos_m"] = _read_segment_channel(fwd, "Position Z")
        kwargs["retrace_z_pos_m"] = _read_segment_channel(bwd, "Position Z")
        kwargs["trace_x_pos_m"] = _read_segment_channel(fwd, "Position X")
        kwargs["retrace_x_pos_m"] = _read_segment_channel(bwd, "Position X")
        kwargs["trace_y_pos_m"] = _read_segment_channel(fwd, "Position Y")
        kwargs["retrace_y_pos_m"] = _read_segment_channel(bwd, "Position Y")
        kwargs["trace_baseline_v"] = _read_segment_channel(fwd, "WaveMode Baseline")
        kwargs["retrace_baseline_v"] = _read_segment_channel(bwd, "WaveMode Baseline")

    return NHFScan(meta=meta, trace_height_m=zf, retrace_height_m=zb, **kwargs)


def load_all_nhf_scans(
    data_dir: str | os.PathLike[str] = DEFAULT_NHF_DIR,
    load_aux_channels: bool = True,
) -> List[NHFScan]:
    """Load all ``.nhf`` files in ``data_dir`` sorted by filename."""
    root = Path(data_dir)
    paths = sorted(root.glob("*.nhf"))
    if not paths:
        raise FileNotFoundError(f"No .nhf files found in {root}")
    return [load_nhf_scan(p, load_aux_channels=load_aux_channels) for p in paths]


# ---------------------------------------------------------------------------
# Spectral & lag-alignment benchmark calculations
# ---------------------------------------------------------------------------


def compute_2d_isotropic_psd(
    height_m: np.ndarray,
    dx_m: float,
    dy_m: Optional[float] = None,
    n_bins: int = 48,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute radially averaged 2D isotropic PSD ``C_2D(q)`` in ``m^4``.

    Uses a 2D separable Hann window normalized for exact Parseval variance
    conservation:
        ``integral_0^inf C_2D(q) * (q / (2*pi)) dq == Var(height_m)``
    where angular spatial frequency ``q = 2*pi * f`` has units ``rad/m``.
    We return linear spatial frequency ``k = 1 / lambda`` (units ``1/m``)
    alongside ``C_2D`` in ``m^4`` (standard AFM surface-metrology convention,
    Jacobs et al. 2017, Surf. Topogr.: Metrol. Prop. 5, 013001).
    """
    z = np.asarray(height_m, dtype=np.float64)
    z = z - np.mean(z)
    ny, nx = z.shape
    dy_m = dx_m if dy_m is None else dy_m

    wy = np.hanning(ny)
    wx = np.hanning(nx)
    win = np.outer(wy, wx)
    # Normalization so sum(|FFT|^2) * dkx * dky == Var(z)
    win_energy = float(np.sum(win**2))

    fft2 = np.fft.fft2(z * win)
    psd2d = (np.abs(fft2) ** 2) * (dx_m * dy_m) / win_energy

    fx = np.fft.fftfreq(nx, d=dx_m)
    fy = np.fft.fftfreq(ny, d=dy_m)
    fyy, fxx = np.meshgrid(fy, fx, indexing="ij")
    f_rad = np.hypot(fxx, fyy)

    f_min = max(1.0 / (nx * dx_m), 1.0 / (ny * dy_m))
    f_max = min(0.5 / dx_m, 0.5 / dy_m)
    edges = np.geomspace(f_min, f_max, n_bins + 1)

    k_centers: List[float] = []
    psd_vals: List[float] = []
    flat_f = f_rad.ravel()
    flat_p = psd2d.ravel()
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (flat_f >= lo) & (flat_f < hi)
        if np.any(mask):
            k_centers.append(float(np.sqrt(lo * hi)))
            psd_vals.append(float(np.mean(flat_p[mask])))

    return np.asarray(k_centers, dtype=np.float64), np.asarray(psd_vals, dtype=np.float64)


def fit_psd_slope(
    k_inv_m: np.ndarray,
    psd_m4: np.ndarray,
    k_lo_inv_m: float = 5.0e7,
    k_hi_inv_m: float = 1.8e8,
) -> Tuple[float, float]:
    """Fit power-law slope ``PSD(k) ~ k^(-beta)`` in the high-k scaling rolloff band.

    Polished silicon wafers exhibit a flat correlation plateau below ``k ~ 35/um``
    (wavelength > 30 nm) and a steep self-affine + tip-convolution rolloff in
    ``50..180 / um`` (wavelength 5.5..20 nm). Returns ``(beta, H)`` where
    ``H = (beta - 2) / 2`` for a 2D isotropic surface (``C_2D(k) ~ k^(-2 - 2H)``).
    """
    mask = (k_inv_m >= k_lo_inv_m) & (k_inv_m <= k_hi_inv_m) & (psd_m4 > 0)
    if np.sum(mask) < 4:
        mask = (psd_m4 > 0) & (k_inv_m > k_inv_m[0])
    log_k = np.log10(k_inv_m[mask])
    log_p = np.log10(psd_m4[mask])
    slope, _ = np.polyfit(log_k, log_p, 1)
    beta = float(-slope)
    hurst = float(0.5 * (beta - 2.0))
    return beta, hurst


def compute_trace_retrace_coherence(
    zf_m: np.ndarray,
    zb_m: np.ndarray,
    dx_m: float,
    nperseg: int = 128,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute row-averaged 1D fast-axis trace-retrace cross-spectral coherence.

    Inputs are scaled to dimensionless unit-RMS before Welch/CSD estimation to
    prevent float64 denominator underflow on sub-nanometer silicon roughness.
    Returns ``(k_inv_m, coherence_gamma2, phase_rad)`` averaged across all scan
    lines using Welch's method (overlapping Hann segments along the fast axis).
    """
    scale = max(float(np.std(zf_m)), 1e-15)
    zf = np.asarray(zf_m, dtype=np.float64) / scale
    zb = np.asarray(zb_m, dtype=np.float64) / scale
    ny, nx = zf.shape
    seg = min(nperseg, nx)
    fs = 1.0 / dx_m

    freqs, p_ff = sp_signal.welch(zf, fs=fs, nperseg=seg, axis=1)
    _, p_bb = sp_signal.welch(zb, fs=fs, nperseg=seg, axis=1)
    _, p_fb = sp_signal.csd(zf, zb, fs=fs, nperseg=seg, axis=1)

    s_ff = np.mean(p_ff, axis=0)
    s_bb = np.mean(p_bb, axis=0)
    s_fb = np.mean(p_fb, axis=0)

    denom = np.maximum(s_ff * s_bb, 1e-30 * float(np.max(s_ff * s_bb) + 1e-30))
    gamma2 = np.clip((np.abs(s_fb) ** 2) / denom, 0.0, 1.0)
    phase = np.angle(s_fb)
    # Exclude DC bin (k = 0)
    return freqs[1:], gamma2[1:], phase[1:]


def estimate_subpixel_fast_axis_lag(
    zf_m: np.ndarray, zb_m: np.ndarray, max_lag_px: int = 10
) -> Tuple[float, float, float, float]:
    """Estimate sub-pixel fast-axis shift ``lag`` maximizing ``corr(zf[:, x+lag], zb[:, x])``.

    Positive ``lag`` means Forward (trace) is shifted to larger ``x`` relative
    to Backward (retrace), matching causal Z-feedback delay in ``+x`` vs ``-x``.
    Returns ``(lag_px, corr_zero, corr_aligned, rmse_aligned_m)``.
    """
    zf = np.asarray(zf_m, dtype=np.float64)
    zb = np.asarray(zb_m, dtype=np.float64)
    lags = np.arange(-max_lag_px, max_lag_px + 1)
    corrs = np.zeros(len(lags), dtype=np.float64)

    for idx, lag in enumerate(lags):
        if lag == 0:
            a, b = zf, zb
        elif lag > 0:
            a, b = zf[:, lag:], zb[:, :-lag]
        else:
            a, b = zf[:, :lag], zb[:, -lag:]
        corrs[idx] = float(np.corrcoef(a.ravel(), b.ravel())[0, 1])

    zero_idx = max_lag_px
    corr_zero = float(corrs[zero_idx])
    best_idx = int(np.argmax(corrs))
    best_lag = float(lags[best_idx])

    # Parabolic sub-pixel interpolation around discrete peak
    if 0 < best_idx < len(lags) - 1:
        y0, y1, y2 = corrs[best_idx - 1], corrs[best_idx], corrs[best_idx + 1]
        denom = y0 - 2.0 * y1 + y2
        if abs(denom) > 1e-12:
            delta = 0.5 * (y0 - y2) / denom
            best_lag = float(lags[best_idx] + np.clip(delta, -0.5, 0.5))

    # Shift trace back by best_lag/2 and retrace forward by best_lag/2 via linear interp
    nx = zf.shape[1]
    x_grid = np.arange(nx, dtype=np.float64)
    half = 0.5 * best_lag
    margin = int(np.ceil(abs(half))) + 1
    x_eval = x_grid[margin : nx - margin]
    zf_al = np.empty((zf.shape[0], len(x_eval)), dtype=np.float64)
    zb_al = np.empty_like(zf_al)
    for r in range(zf.shape[0]):
        zf_al[r] = np.interp(x_eval + half, x_grid, zf[r])
        zb_al[r] = np.interp(x_eval - half, x_grid, zb[r])

    corr_aligned = float(np.corrcoef(zf_al.ravel(), zb_al.ravel())[0, 1])
    rmse_aligned = float(np.sqrt(np.mean((zf_al - zb_al) ** 2)))
    return best_lag, corr_zero, corr_aligned, rmse_aligned


def benchmark_nhf_scan(scan: NHFScan) -> NHFScanBenchmarks:
    """Compute the full experimental benchmark suite for a single ``NHFScan``."""
    zf_p, zb_p = scan.plane_leveled()
    zf_l, zb_l = scan.line_leveled(deg=1)

    rq_plane = float(np.std(zf_p))
    ra_plane = float(np.mean(np.abs(zf_p)))
    rsk_plane = float(sp_stats.skew(zf_p.ravel()))
    rku_plane = float(sp_stats.kurtosis(zf_p.ravel(), fisher=False))

    rq_line = float(np.std(zf_l))
    ra_line = float(np.mean(np.abs(zf_l)))
    rsk_line = float(sp_stats.skew(zf_l.ravel()))
    rku_line = float(sp_stats.kurtosis(zf_l.ravel(), fisher=False))

    tr_rmse_plane = float(np.sqrt(np.mean((zf_p - zb_p) ** 2)))
    tr_rmse_line = float(np.sqrt(np.mean((zf_l - zb_l) ** 2)))

    lag_px, corr_zero, corr_aligned, rmse_aligned = estimate_subpixel_fast_axis_lag(
        zf_l, zb_l
    )
    dx = scan.meta.pixel_pitch_x_m
    lag_m = lag_px * dx
    v_scan = max(scan.meta.scan_speed_m_s, 1e-12)
    tau_s = abs(lag_m) / (2.0 * v_scan)
    bw_hz = 1.0 / (2.0 * np.pi * tau_s) if tau_s > 1e-9 else float("inf")
    # Independent noise floor estimate from aligned forward-backward difference
    noise_floor_m = rmse_aligned / np.sqrt(2.0)

    # XY closed-loop sensor discrepancy
    xy_disc = 0.0
    if scan.trace_x_pos_m is not None and scan.retrace_x_pos_m is not None:
        dx_pos = float(np.median(scan.trace_x_pos_m - scan.retrace_x_pos_m))
        dy_pos = (
            float(np.median(scan.trace_y_pos_m - scan.retrace_y_pos_m))
            if (scan.trace_y_pos_m is not None and scan.retrace_y_pos_m is not None)
            else 0.0
        )
        xy_disc = float(np.hypot(dx_pos, dy_pos))

    # Causal slope-vs-error correlation
    corr_fwd, corr_bwd, err_rms_n = 0.0, 0.0, 0.0
    if scan.trace_error_v is not None and scan.retrace_error_v is not None:
        dzf = np.diff(scan.trace_height_m, axis=1)
        dzb = np.diff(scan.retrace_height_m, axis=1)
        ef = scan.trace_error_v[:, :-1]
        eb = scan.retrace_error_v[:, :-1]
        corr_fwd = float(np.corrcoef(dzf.ravel(), ef.ravel())[0, 1])
        corr_bwd = float(np.corrcoef(dzb.ravel(), eb.ravel())[0, 1])
        err_rms_n = float(
            np.std(scan.trace_error_v - scan.meta.setpoint_v)
            * scan.meta.deflection_sensitivity_m_v
            * scan.meta.spring_constant_n_m
        )

    # Slow-axis linear drift over full image
    row_means = np.mean(scan.trace_height_m, axis=1)
    slow_drift_m = float(row_means[-1] - row_means[0])

    # 2D isotropic PSD on line-leveled trace topography
    psd_k, psd_2d = compute_2d_isotropic_psd(
        zf_l, dx_m=scan.meta.pixel_pitch_x_m, dy_m=scan.meta.pixel_pitch_y_m
    )
    beta, hurst = fit_psd_slope(psd_k, psd_2d)

    # 1D fast-axis trace-retrace coherence
    coh_k, coh_g2, coh_phase = compute_trace_retrace_coherence(
        zf_l, zb_l, dx_m=scan.meta.pixel_pitch_x_m
    )
    below = np.where(coh_g2 < 0.5)[0]
    coh_half = float(coh_k[below[0]]) if len(below) > 0 else float(coh_k[-1])
    low_mask = coh_k <= 2.5e7  # <= 25 / um (wavelength >= 40 nm)
    mid_mask = (coh_k > 2.5e7) & (coh_k <= 8.0e7)  # 12.5..40 nm
    mean_low = float(np.mean(coh_g2[low_mask])) if np.any(low_mask) else 0.0
    mean_mid = float(np.mean(coh_g2[mid_mask])) if np.any(mid_mask) else 0.0

    return NHFScanBenchmarks(
        filename=scan.meta.filename,
        operator=scan.meta.operator,
        condition=scan.meta.condition,
        scan_index=scan.meta.scan_index,
        rq_plane_m=rq_plane,
        ra_plane_m=ra_plane,
        rsk_plane=rsk_plane,
        rku_plane=rku_plane,
        rq_line_m=rq_line,
        ra_line_m=ra_line,
        rsk_line=rsk_line,
        rku_line=rku_line,
        trace_retrace_rmse_plane_m=tr_rmse_plane,
        trace_retrace_rmse_line_m=tr_rmse_line,
        trace_retrace_corr_zero_lag=corr_zero,
        trace_retrace_lag_px=lag_px,
        trace_retrace_lag_m=lag_m,
        inferred_feedback_tau_s=tau_s,
        inferred_feedback_bw_hz=bw_hz,
        trace_retrace_corr_aligned=corr_aligned,
        trace_retrace_rmse_aligned_m=rmse_aligned,
        inferred_noise_floor_m=noise_floor_m,
        xy_pos_discrepancy_m=xy_disc,
        corr_dzdx_err_fwd=corr_fwd,
        corr_dzdx_err_bwd=corr_bwd,
        err_rms_n=err_rms_n,
        slow_axis_drift_m=slow_drift_m,
        psd_slope_beta=beta,
        psd_hurst_H=hurst,
        coherence_half_freq_inv_m=coh_half,
        mean_coherence_low_k=mean_low,
        mean_coherence_mid_k=mean_mid,
        psd_k_inv_m=psd_k,
        psd_2d_m4=psd_2d,
        coh_k_inv_m=coh_k,
        coh_gamma2=coh_g2,
        coh_phase_rad=coh_phase,
    )


def make_stratified_split(
    scans: Sequence[NHFScan],
    test_fraction: float = 0.4,
) -> Tuple[List[NHFScan], List[NHFScan]]:
    """Deterministic stratified train/test split across ``(operator, condition)`` groups.

    Within each ``(operator, condition)`` stratum sorted by ``scan_index``,
    the earlier scan(s) are assigned to ``train`` and the final ``ceil(n*test_fraction)``
    scan(s) are strictly held out in ``test`` (zero data leakage).
    """
    groups: Dict[Tuple[str, str], List[NHFScan]] = {}
    for s in scans:
        groups.setdefault((s.meta.operator, s.meta.condition), []).append(s)

    train: List[NHFScan] = []
    test: List[NHFScan] = []
    for key in sorted(groups.keys()):
        items = sorted(groups[key], key=lambda s: s.meta.scan_index)
        n_test = max(1, int(round(len(items) * test_fraction)))
        if len(items) - n_test < 1:
            n_test = max(0, len(items) - 1)
        train.extend(items[: len(items) - n_test])
        test.extend(items[len(items) - n_test :])
    return train, test


def aggregate_benchmarks(
    scans: Sequence[NHFScan], benchmarks: Sequence[NHFScanBenchmarks]
) -> Dict[str, Any]:
    """Build structured JSON summary grouped overall, by operator, and by condition."""
    train, test = make_stratified_split(scans)
    train_names = {s.meta.filename for s in train}
    test_names = {s.meta.filename for s in test}

    def _stats(items: Sequence[NHFScanBenchmarks]) -> Dict[str, Any]:
        if not items:
            return {}
        return {
            "count": len(items),
            "rq_plane_nm_mean": float(np.mean([b.rq_plane_m * 1e9 for b in items])),
            "rq_plane_nm_std": float(np.std([b.rq_plane_m * 1e9 for b in items])),
            "rq_line_nm_mean": float(np.mean([b.rq_line_m * 1e9 for b in items])),
            "rq_line_nm_std": float(np.std([b.rq_line_m * 1e9 for b in items])),
            "ra_line_nm_mean": float(np.mean([b.ra_line_m * 1e9 for b in items])),
            "trace_retrace_rmse_line_nm_mean": float(
                np.mean([b.trace_retrace_rmse_line_m * 1e9 for b in items])
            ),
            "trace_retrace_lag_px_mean": float(
                np.mean([b.trace_retrace_lag_px for b in items])
            ),
            "trace_retrace_lag_nm_mean": float(
                np.mean([b.trace_retrace_lag_m * 1e9 for b in items])
            ),
            "inferred_feedback_bw_hz_mean": float(
                np.mean([b.inferred_feedback_bw_hz for b in items])
            ),
            "inferred_noise_floor_nm_mean": float(
                np.mean([b.inferred_noise_floor_m * 1e9 for b in items])
            ),
            "trace_retrace_corr_zero_lag_mean": float(
                np.mean([b.trace_retrace_corr_zero_lag for b in items])
            ),
            "trace_retrace_corr_aligned_mean": float(
                np.mean([b.trace_retrace_corr_aligned for b in items])
            ),
            "corr_dzdx_err_fwd_mean": float(
                np.mean([b.corr_dzdx_err_fwd for b in items])
            ),
            "corr_dzdx_err_bwd_mean": float(
                np.mean([b.corr_dzdx_err_bwd for b in items])
            ),
            "psd_slope_beta_mean": float(np.mean([b.psd_slope_beta for b in items])),
            "psd_hurst_H_mean": float(np.mean([b.psd_hurst_H for b in items])),
            "coherence_half_freq_inv_um_mean": float(
                np.mean([b.coherence_half_freq_inv_m * 1e-6 for b in items])
            ),
            "xy_pos_discrepancy_nm_max": float(
                np.max([b.xy_pos_discrepancy_m * 1e9 for b in items])
            ),
        }

    operators = sorted({b.operator for b in benchmarks})
    conditions = sorted({b.condition for b in benchmarks})

    return {
        "disclosed_libraries": [
            "nanosurf (PyPI v2.x, nanosurf.utils.io.nhf_reader.NHFFileReader)",
            "numpy",
            "scipy",
        ],
        "dataset": "Nanosurf DriveAFM WaveMode Silicon Roughness (40 real .nhf scans)",
        "total_scans": len(benchmarks),
        "split": {
            "strategy": "stratified by (operator, condition), last scans held out",
            "train_count": len(train_names),
            "test_count": len(test_names),
            "train_files": sorted(train_names),
            "test_files": sorted(test_names),
        },
        "overall": _stats(benchmarks),
        "by_operator": {
            op: _stats([b for b in benchmarks if b.operator == op]) for op in operators
        },
        "by_condition": {
            cond: _stats([b for b in benchmarks if b.condition == cond])
            for cond in conditions
        },
        "per_scan": [
            {
                **b.to_summary_dict(),
                "split": "train" if b.filename in train_names else "test",
                "metadata": s.meta.to_dict(),
            }
            for s, b in zip(scans, benchmarks)
        ],
    }


def run_benchmark_suite(
    data_dir: str | os.PathLike[str] = DEFAULT_NHF_DIR,
    output_json: Optional[str | os.PathLike[str]] = None,
    output_npz: Optional[str | os.PathLike[str]] = None,
) -> Tuple[List[NHFScan], List[NHFScanBenchmarks], Dict[str, Any]]:
    """Parse all 40 ``.nhf`` scans, compute benchmarks, and optionally save outputs."""
    scans = load_all_nhf_scans(data_dir, load_aux_channels=True)
    benchmarks = [benchmark_nhf_scan(s) for s in scans]
    summary = aggregate_benchmarks(scans, benchmarks)

    if output_json is not None:
        out_p = Path(output_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(summary, indent=2))

    if output_npz is not None:
        npz_p = Path(output_npz)
        npz_p.parent.mkdir(parents=True, exist_ok=True)
        psd_k = benchmarks[0].psd_k_inv_m
        psd_stack = np.stack([b.psd_2d_m4 for b in benchmarks], axis=0)
        coh_k = benchmarks[0].coh_k_inv_m
        coh_g2_stack = np.stack([b.coh_gamma2 for b in benchmarks], axis=0)
        coh_phase_stack = np.stack([b.coh_phase_rad for b in benchmarks], axis=0)
        # Save one representative scan per operator (line-leveled) for plotting
        rep_arrays: Dict[str, np.ndarray] = {}
        for op in sorted({s.meta.operator for s in scans}):
            s_rep = next(s for s in scans if s.meta.operator == op)
            zf_l, zb_l = s_rep.line_leveled(deg=1)
            rep_arrays[f"rep_{op}_trace_m"] = zf_l.astype(np.float32)
            rep_arrays[f"rep_{op}_retrace_m"] = zb_l.astype(np.float32)
            if s_rep.trace_error_v is not None:
                rep_arrays[f"rep_{op}_trace_err_v"] = s_rep.trace_error_v.astype(
                    np.float32
                )
        np.savez_compressed(
            npz_p,
            filenames=np.array([b.filename for b in benchmarks]),
            operators=np.array([b.operator for b in benchmarks]),
            conditions=np.array([b.condition for b in benchmarks]),
            psd_k_inv_m=psd_k,
            psd_2d_m4=psd_stack,
            coh_k_inv_m=coh_k,
            coh_gamma2=coh_g2_stack,
            coh_phase_rad=coh_phase_stack,
            **rep_arrays,
        )

    return scans, benchmarks, summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Nanosurf .nhf benchmark suite on all 40 silicon roughness scans."
    )
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_NHF_DIR)
    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "outputs" / "nhf_benchmarks.json",
    )
    parser.add_argument(
        "--output-npz",
        type=Path,
        default=Path(__file__).resolve().parents[2]
        / "outputs"
        / "nhf_benchmark_arrays.npz",
    )
    args = parser.parse_args()
    _, _, summary = run_benchmark_suite(
        data_dir=args.data_dir,
        output_json=args.output_json,
        output_npz=args.output_npz,
    )
    print(f"Processed {summary['total_scans']} real Nanosurf .nhf scans.")
    print(
        f"Split: {summary['split']['train_count']} train / {summary['split']['test_count']} held-out test."
    )
    print("\n=== By Operator ===")
    for op, st in summary["by_operator"].items():
        print(
            f"  {op:6s} (n={st['count']:2d}): Rq_line={st['rq_line_nm_mean']:.3f}±{st['rq_line_nm_std']:.3f} nm, "
            f"TR_RMSE={st['trace_retrace_rmse_line_nm_mean']:.3f} nm, "
            f"lag={st['trace_retrace_lag_px_mean']:+.2f} px ({st['trace_retrace_lag_nm_mean']:.2f} nm), "
            f"BW={st['inferred_feedback_bw_hz_mean']:.0f} Hz, "
            f"noise={st['inferred_noise_floor_nm_mean']:.3f} nm, "
            f"r0={st['trace_retrace_corr_zero_lag_mean']:.3f}->ralign={st['trace_retrace_corr_aligned_mean']:.3f}, "
            f"PSD_beta={st['psd_slope_beta_mean']:.2f}, H={st['psd_hurst_H_mean']:.2f}"
        )


if __name__ == "__main__":
    main()
