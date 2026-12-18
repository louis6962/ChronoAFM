"""Dataclass parameter contracts and 2D sample models for the AFM Digital Twin.

All physical quantities are strictly in SI units unless explicitly noted
(phase angles in degrees [deg]):
- Lengths, heights, amplitudes, radii: meters [m]
- Forces: newtons [N]
- Spring constants: [N/m]
- Elastic moduli: pascals [Pa]
- Work of adhesion w = 2 * gamma_surf: [J/m^2]
- Viscoelastic dissipation eta: [Pa*s]
- Frequencies: hertz [Hz]
- Times: seconds [s]
- Velocities / drift rates: [m/s]
- Temperature: kelvin [K]
- Energy dissipation: joules per cycle [J/cycle]
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

K_BOLTZMANN = 1.380649e-23  # J/K


def _to_2d_field(val: float | np.ndarray, shape: tuple[int, int], name: str) -> np.ndarray:
    """Broadcast a scalar or validate a 2D array to contiguous float64."""
    if np.ndim(val) == 0:
        return np.full(shape, float(val), dtype=np.float64)
    arr = np.asarray(val, dtype=np.float64)
    if arr.shape != shape:
        raise ValueError(f"{name} shape {arr.shape} does not match height shape {shape}")
    return np.ascontiguousarray(arr, dtype=np.float64)


@dataclass
class Sample2D:
    """2D spatially varying AFM specimen representation in SI units.

    Attributes:
        height: Surface topography h(y, x) of shape (ny, nx) in [m].
        scan_size_x: Physical width along fast-scan X axis in [m].
        scan_size_y: Physical height along slow-scan Y axis in [m].
        modulus: Reduced Young's modulus E* in [Pa] (scalar or (ny, nx)).
            1/E* = (1 - nu_t^2)/E_t + (1 - nu_s^2)/E_s.
        adhesion: Work of adhesion w in [J/m^2] (scalar or (ny, nx)).
            Pull-off force is 2*pi*R*w (DMT) or 1.5*pi*R*w (JKR).
        viscosity: Viscoelastic dissipation coefficient eta in [Pa*s] (scalar or (ny, nx)).
        friction_coeff: Static lateral friction coefficient mu (dimensionless, scalar or (ny, nx)).
        friction_shear_stress: Interfacial shear stress tau_s in [Pa] for Bowden-Tabor
            contact-area friction contribution (scalar or (ny, nx)).
        name: Human-readable specimen label.
    """

    height: np.ndarray
    scan_size_x: float
    scan_size_y: float
    modulus: float | np.ndarray = 10e9
    adhesion: float | np.ndarray = 0.05
    viscosity: float | np.ndarray = 1e3
    friction_coeff: float | np.ndarray = 0.25
    friction_shear_stress: float | np.ndarray = 0.0
    name: str = "sample"

    def __post_init__(self) -> None:
        self.height = np.ascontiguousarray(np.asarray(self.height, dtype=np.float64))
        if self.height.ndim != 2:
            raise ValueError(f"height must be 2D (ny, nx), got shape {self.height.shape}")
        if self.scan_size_x <= 0.0 or self.scan_size_y <= 0.0:
            raise ValueError("scan_size_x and scan_size_y must be positive [m]")

    @property
    def shape(self) -> tuple[int, int]:
        return (int(self.height.shape[0]), int(self.height.shape[1]))

    @property
    def ny(self) -> int:
        return int(self.height.shape[0])

    @property
    def nx(self) -> int:
        return int(self.height.shape[1])

    @property
    def dx(self) -> float:
        return self.scan_size_x / max(self.nx - 1, 1)

    @property
    def dy(self) -> float:
        return self.scan_size_y / max(self.ny - 1, 1)

    @property
    def is_material_uniform(self) -> bool:
        """True if modulus, adhesion, and viscosity are all spatially scalar/constant."""
        for attr in (self.modulus, self.adhesion, self.viscosity):
            if np.ndim(attr) > 0:
                arr = np.asarray(attr, dtype=np.float64)
                if float(np.ptp(arr)) > 0.0:
                    return False
        return True

    def as_fields(
        self,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return contiguous float64 (ny, nx) arrays:
        (height, modulus, adhesion, viscosity, friction_coeff, friction_shear_stress).
        """
        s = self.shape
        return (
            self.height,
            _to_2d_field(self.modulus, s, "modulus"),
            _to_2d_field(self.adhesion, s, "adhesion"),
            _to_2d_field(self.viscosity, s, "viscosity"),
            _to_2d_field(self.friction_coeff, s, "friction_coeff"),
            _to_2d_field(self.friction_shear_stress, s, "friction_shear_stress"),
        )

    def mean_material(self) -> tuple[float, float, float]:
        """Return scalar (mean E*, mean w, mean eta)."""
        e_val = float(np.mean(self.modulus))
        w_val = float(np.mean(self.adhesion))
        eta_val = float(np.mean(self.viscosity))
        return e_val, w_val, eta_val

    @classmethod
    def step_grating(
        cls,
        nx: int = 128,
        ny: int = 128,
        scan_size_x: float = 2.0e-6,
        scan_size_y: float = 2.0e-6,
        step_height: float = 40e-9,
        n_periods: int = 3,
        edge_width: float = 8e-9,
        modulus: float = 100e9,
        adhesion: float = 0.05,
        viscosity: float = 5e2,
    ) -> Sample2D:
        """Silicon calibration step grating ideal for testing parachuting & overshoot."""
        x = np.linspace(0.0, scan_size_x, nx)
        period = scan_size_x / n_periods
        phase = (x % period) / period
        # Smoothly rounded transitions of width edge_width so gradients are physical
        sharpness = max(period / max(edge_width, 1e-10), 5.0)
        rising = 0.5 * (1.0 + np.tanh(sharpness * (phase - 0.25)))
        falling = 0.5 * (1.0 + np.tanh(sharpness * (0.75 - phase)))
        profile = step_height * rising * falling
        height = np.broadcast_to(profile[None, :], (ny, nx)).copy()
        return cls(
            height=height,
            scan_size_x=scan_size_x,
            scan_size_y=scan_size_y,
            modulus=modulus,
            adhesion=adhesion,
            viscosity=viscosity,
            name="step_grating",
        )

    @classmethod
    def polymer_blend(
        cls,
        nx: int = 128,
        ny: int = 128,
        scan_size_x: float = 1.0e-6,
        scan_size_y: float = 1.0e-6,
        matrix_modulus: float = 3.0e9,
        domain_modulus: float = 0.15e9,
        matrix_adhesion: float = 0.04,
        domain_adhesion: float = 0.12,
        matrix_viscosity: float = 2e2,
        domain_viscosity: float = 4e3,
        domain_height: float = 12e-9,
        seed: int = 42,
    ) -> Sample2D:
        """PS/LDPE-like heterogeneous polymer blend with modulus, adhesion & viscosity domains.

        Ideal for demonstrating tapping phase/dissipation contrast and contact elastic indentation.
        """
        rng = np.random.default_rng(seed)
        x = np.linspace(0.0, scan_size_x, nx)
        y = np.linspace(0.0, scan_size_y, ny)
        xx, yy = np.meshgrid(x, y)
        mask = np.zeros((ny, nx), dtype=np.float64)
        n_domains = 10
        for _ in range(n_domains):
            cx = rng.uniform(0.15 * scan_size_x, 0.85 * scan_size_x)
            cy = rng.uniform(0.15 * scan_size_y, 0.85 * scan_size_y)
            rad = rng.uniform(0.06 * scan_size_x, 0.13 * scan_size_x)
            r = np.hypot(xx - cx, yy - cy)
            blend = 0.5 * (1.0 - np.tanh((r - rad) / (0.015 * scan_size_x)))
            mask = np.maximum(mask, blend)

        # Gentle background roughness (0.5 nm RMS)
        bg = rng.normal(0.0, 0.5e-9, size=(ny, nx))
        height = domain_height * mask + bg
        modulus = matrix_modulus * (1.0 - mask) + domain_modulus * mask
        adhesion = matrix_adhesion * (1.0 - mask) + domain_adhesion * mask
        viscosity = matrix_viscosity * (1.0 - mask) + domain_viscosity * mask
        friction = 0.18 * (1.0 - mask) + 0.45 * mask
        return cls(
            height=height,
            scan_size_x=scan_size_x,
            scan_size_y=scan_size_y,
            modulus=modulus,
            adhesion=adhesion,
            viscosity=viscosity,
            friction_coeff=friction,
            name="polymer_blend",
        )

    @classmethod
    def nanoparticles(
        cls,
        nx: int = 128,
        ny: int = 128,
        scan_size_x: float = 0.5e-6,
        scan_size_y: float = 0.5e-6,
        n_particles: int = 14,
        radius_range: tuple[float, float] = (8e-9, 20e-9),
        seed: int = 7,
    ) -> Sample2D:
        """Hemispherical nanoparticles on a flat substrate (highlights tip-radius dilation)."""
        rng = np.random.default_rng(seed)
        x = np.linspace(0.0, scan_size_x, nx)
        y = np.linspace(0.0, scan_size_y, ny)
        xx, yy = np.meshgrid(x, y)
        height = np.zeros((ny, nx), dtype=np.float64)
        for _ in range(n_particles):
            cx = rng.uniform(0.12 * scan_size_x, 0.88 * scan_size_x)
            cy = rng.uniform(0.12 * scan_size_y, 0.88 * scan_size_y)
            r0 = rng.uniform(radius_range[0], radius_range[1])
            d2 = (xx - cx) ** 2 + (yy - cy) ** 2
            cap = np.sqrt(np.maximum(0.0, r0**2 - d2))
            height = np.maximum(height, cap)
        return cls(
            height=height,
            scan_size_x=scan_size_x,
            scan_size_y=scan_size_y,
            modulus=70e9,
            adhesion=0.06,
            viscosity=5e2,
            name="nanoparticles",
        )

    @classmethod
    def rough_surface(
        cls,
        nx: int = 128,
        ny: int = 128,
        scan_size_x: float = 2.0e-6,
        scan_size_y: float = 2.0e-6,
        rq: float = 15e-9,
        hurst: float = 0.8,
        cutoff_wavelength: float = 200e-9,
        modulus: float = 130e9,
        adhesion: float = 0.05,
        viscosity: float = 2e2,
        seed: int = 42,
    ) -> Sample2D:
        """Self-affine rough surface with isotropic power-law PSD (matches Si roughness)."""
        rng = np.random.default_rng(seed)
        kx = 2.0 * math.pi * np.fft.fftfreq(nx, d=scan_size_x / nx)
        ky = 2.0 * math.pi * np.fft.fftfreq(ny, d=scan_size_y / ny)
        kxx, kyy = np.meshgrid(kx, ky)
        kmag = np.hypot(kxx, kyy)
        k_roll = 2.0 * math.pi / max(cutoff_wavelength, 1e-10)
        psd = (1.0 + (kmag / k_roll) ** 2) ** (-(hurst + 1.0))
        psd[0, 0] = 0.0
        phases = rng.uniform(0.0, 2.0 * math.pi, size=(ny, nx))
        spectrum = np.sqrt(psd) * np.exp(1j * phases)
        h = np.fft.ifft2(spectrum).real
        h = h - np.mean(h)
        std = float(np.std(h))
        if std > 0.0:
            h = h * (rq / std)
        return cls(
            height=h,
            scan_size_x=scan_size_x,
            scan_size_y=scan_size_y,
            modulus=modulus,
            adhesion=adhesion,
            viscosity=viscosity,
            name="rough_surface",
        )


@dataclass
class TipParams:
    """AFM probe tip geometry and intermolecular cutoff parameters (SI)."""

    radius: float = 10e-9  # [m] nominal tip apex radius
    shape: Literal["parabolic", "spherical", "conical", "blunted", "double"] = "parabolic"
    half_angle_deg: float = 18.0  # [deg] cone half-angle
    flat_radius: float = 0.0  # [m] flat wear radius for 'blunted' tip
    double_tip_offset_xy: tuple[float, float] = (30e-9, 0.0)  # [m] secondary apex (dx, dy)
    double_tip_dz: float = 4e-9  # [m] secondary apex recession >= 0
    double_tip_radius: float = 15e-9  # [m] secondary apex radius
    intermolecular_a0: float = 0.2e-9  # [m] van der Waals / DMT cutoff distance a0

    def __post_init__(self) -> None:
        if self.radius <= 0.0:
            raise ValueError("Tip radius must be positive [m]")
        if self.intermolecular_a0 <= 0.0:
            raise ValueError("intermolecular_a0 must be positive [m]")


@dataclass
class CantileverParams:
    """AFM cantilever mechanical and thermal parameters (SI)."""

    k: float = 40.0  # [N/m] normal spring constant (use ~0.1-1.0 N/m for soft contact)
    f0: float = 300e3  # [Hz] fundamental eigenfrequency
    Q: float = 300.0  # [-] quality factor in air
    k_lateral: float = 100.0  # [N/m] torsional/lateral spring constant for friction
    drive_freq: float | None = None  # [Hz] excitation frequency (None -> f0)
    free_amplitude: float = 20e-9  # [m] free tapping oscillation amplitude A0
    temperature: float = 300.0  # [K] ambient temperature for Brownian thermal noise

    def __post_init__(self) -> None:
        if self.k <= 0.0 or self.f0 <= 0.0 or self.Q <= 0.0:
            raise ValueError("k, f0, and Q must all be strictly positive")
        if self.free_amplitude <= 0.0:
            raise ValueError("free_amplitude must be positive [m]")

    @property
    def omega0(self) -> float:
        return 2.0 * math.pi * self.f0

    @property
    def f_drive(self) -> float:
        return self.f0 if self.drive_freq is None else float(self.drive_freq)

    @property
    def omega_d(self) -> float:
        return 2.0 * math.pi * self.f_drive

    @property
    def mass(self) -> float:
        """Effective cantilever mass m = k / omega0^2 [kg]."""
        return self.k / (self.omega0**2)

    @property
    def damping(self) -> float:
        """Viscous hydrodynamic damping gamma = m * omega0 / Q = k / (omega0 * Q) [N*s/m]."""
        return self.k / (self.omega0 * self.Q)

    @property
    def drive_force(self) -> float:
        """Harmonic drive force amplitude F_d [N] yielding exact free amplitude A0 at f_drive."""
        r = self.omega_d / self.omega0
        return self.k * self.free_amplitude * math.hypot(1.0 - r * r, r / self.Q)

    @property
    def envelope_tau(self) -> float:
        """Cantilever oscillation envelope relaxation time tau_c = 2*Q / omega0 [s]."""
        return 2.0 * self.Q / self.omega0

    @property
    def thermal_force_psd(self) -> float:
        """One-sided Brownian thermal force PSD S_F = 4*k_B*T*k / (omega0*Q) [N^2/Hz]."""
        return 4.0 * K_BOLTZMANN * self.temperature * self.k / (self.omega0 * self.Q)

    @property
    def thermal_rms_deflection(self) -> float:
        """Equipartition RMS deflection sqrt(k_B * T / k) [m]."""
        return math.sqrt(K_BOLTZMANN * self.temperature / self.k)


@dataclass
class ContactModelParams:
    """Tip-sample conservative contact mechanics and viscoelasticity selection."""

    model: Literal["hertz", "dmt", "jkr"] = "dmt"
    viscoelastic_model: Literal["none", "kelvin_voigt", "sls"] = "kelvin_voigt"
    sls_modulus_ratio: float = 0.5  # E_1 / E_inf for Standard Linear Solid
    include_vdw: bool = True  # Include -H*R/(6*d^2) non-contact van der Waals tail


@dataclass
class FeedbackParams:
    """Finite-bandwidth PID Z-feedback controller and piezo actuator dynamics (SI)."""

    kp: float = 0.3  # [-] proportional gain (height-error units)
    ki: float = 3000.0  # [1/s] integral gain rate
    kd: float = 0.0  # [s] derivative gain
    bandwidth_hz: float = 2000.0  # [Hz] Z-piezo / feedback low-pass cutoff
    piezo_order: Literal[1, 2] = 2  # 1st or 2nd order actuator dynamics
    piezo_damping: float = 0.7  # [-] damping ratio zeta for 2nd order piezo
    creep_alpha: float = 0.02  # [-] piezo creep fractional amplitude
    creep_tau: float = 0.05  # [s] piezo creep relaxation time constant
    setpoint_force: float = 10e-9  # [N] contact-mode normal force setpoint
    setpoint_ratio: float = 0.6  # [-] tapping-mode amplitude setpoint ratio A_sp / A0
    z_min: float = -5e-6  # [m] Z-piezo lower rail
    z_max: float = 5e-6  # [m] Z-piezo upper rail

    def __post_init__(self) -> None:
        if self.bandwidth_hz <= 0.0:
            raise ValueError("bandwidth_hz must be positive [Hz]")
        if not (0.0 < self.setpoint_ratio < 1.0):
            raise ValueError("setpoint_ratio must lie strictly in (0, 1)")


@dataclass
class ScanParams:
    """2D raster scanning, drift, noise, and solver configuration (SI)."""

    scan_speed: float = 2.0e-6  # [m/s] tip fast-scan velocity
    line_rate_hz: float | None = None  # [Hz] optional override: v_x = 2 * L_x * line_rate_hz
    trace_retrace: bool = True  # scan both forward (trace) and backward (retrace)
    drift_rate_xy: tuple[float, float] = (0.0, 0.0)  # [m/s] lateral thermal drift (vx, vy)
    drift_rate_z: float = 0.0  # [m/s] vertical thermal Z drift
    noise_floor_z: float = 0.05e-9  # [m] readout/detector Z noise std
    include_thermal_noise: bool = True  # Brownian thermal cantilever noise
    include_tip_convolution: bool = True  # finite tip-radius morphological dilation
    seed: int = 42  # RNG seed
    substeps_per_pixel: int = 4  # feedback substeps per pixel along fast axis
    tapping_solver: Literal["ode_direct", "ode_envelope"] = "ode_direct"
    ode_steps_per_cycle: int = 32  # RK4 steps per cantilever drive cycle
    cycles_per_substep: int = 12  # ODE drive cycles per feedback substep in ode_direct
    envelope_settle_cycles: int = 120  # settling cycles per LUT point in ode_envelope
    envelope_lut_points: int = 220  # grid resolution for ODE steady-state transfer curves
    # WaveMode (off-resonance photothermal force-curve mode, e.g. Nanosurf DriveAFM 10 kHz)
    wavemode_freq: float = 10e3  # [Hz] photothermal modulation frequency f_wave << f0
    wavemode_amplitude: float = 30e-9  # [m] sinusoidal base modulation amplitude A_wave
    wavemode_solver: Literal["quasistatic", "ode_direct"] = "quasistatic"
    wavemode_samples_per_cycle: int = 36  # samples per wave period in quasistatic solver
    wavemode_baseline_bw_hz: float = 40.0  # [Hz] DriveAFM slow baseline tracker bandwidth
    wavemode_photodiode_lp_hz: float = 100e3  # [Hz] photodiode LP separating F_meas from 352 kHz ringing
    include_squeeze_film: bool = False  # optional hydrodynamic air squeeze-film drag b_sq(d)
    midpoint_sampling: bool = False  # ZOH midpoint sampling (s+0.5)/substeps (eliminates -T_px/(2S) bias)
    # Physics-aware closed-loop adaptive scan-speed controller (feature-flagged, default False)
    adaptive_speed: bool = False  # enable causal real-time v(x, t) modulation
    adaptive_mode: Literal["reactive", "cbf_predictive"] = "reactive"  # reactive vs Asymmetric CBF + Z-FF
    adaptive_v_min: float | None = None  # [m/s] braking speed (default: effective_scan_speed)
    adaptive_v_max: float | None = None  # [m/s] flat-terrace cruise speed (default: 8 * v_min)
    adaptive_error_ref: float | None = None  # [m] feedback error scale triggering braking
    adaptive_slope_ref: float = 0.08  # [m/m] causal piezo slope |dz_p/dx| triggering braking
    adaptive_slew_tau: float = 5e-4  # [s] XY scanner acceleration/braking time constant
    adaptive_use_line_memory: bool = True  # causal prior-line / trace gradient pre-braking
    adaptive_lookahead_px: int = 3  # causal lookahead window [px] on ALREADY-MEASURED prior line
    cbf_gamma: float = 0.6  # CBF barrier gain gamma_cbf for asymmetric zero-parachute / zero-crash
    cbf_alpha_down: float = 0.75  # downward saturation safety fraction alpha_down
    cbf_e_max_ratio: float = 0.45  # upward max safe error fraction of setpoint (zero tip crash)
    cbf_ff_gain: float = 0.65  # innovation-gated causal prior-line Z-feedforward gain beta_ff
    cbf_innovation_ref: float = 2.0e-9  # [m] innovation scale gating off feedforward on novel defects

    def effective_scan_speed(self, scan_size_x: float) -> float:
        """Return tip fast-axis speed [m/s], respecting line_rate_hz if specified."""
        if self.line_rate_hz is not None:
            if self.line_rate_hz <= 0.0:
                raise ValueError("line_rate_hz must be positive")
            return 2.0 * scan_size_x * float(self.line_rate_hz)
        if self.scan_speed <= 0.0:
            raise ValueError("scan_speed must be positive [m/s]")
        return float(self.scan_speed)


@dataclass
class ScanResult:
    """Multi-channel 2D AFM scan output (strict SI units, phase in degrees)."""

    mode: str
    trace_height: np.ndarray
    retrace_height: np.ndarray | None
    trace_error: np.ndarray
    retrace_error: np.ndarray | None
    trace_amplitude: np.ndarray | None = None
    retrace_amplitude: np.ndarray | None = None
    trace_phase: np.ndarray | None = None
    retrace_phase: np.ndarray | None = None
    trace_dissipation: np.ndarray | None = None
    retrace_dissipation: np.ndarray | None = None
    trace_peak_force: np.ndarray | None = None
    retrace_peak_force: np.ndarray | None = None
    trace_min_force: np.ndarray | None = None
    retrace_min_force: np.ndarray | None = None
    trace_lateral_force: np.ndarray | None = None
    retrace_lateral_force: np.ndarray | None = None
    trace_adhesion: np.ndarray | None = None
    retrace_adhesion: np.ndarray | None = None
    trace_modulus: np.ndarray | None = None
    retrace_modulus: np.ndarray | None = None
    trace_deformation: np.ndarray | None = None
    retrace_deformation: np.ndarray | None = None
    trace_baseline: np.ndarray | None = None
    retrace_baseline: np.ndarray | None = None
    trace_scan_speed: np.ndarray | None = None
    retrace_scan_speed: np.ndarray | None = None
    convolved_height: np.ndarray | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ForceCurveResult:
    """Single-point approach & retract force-distance or tapping APD spectroscopy curve."""

    mode: str
    z_approach: np.ndarray
    z_retract: np.ndarray
    distance_approach: np.ndarray
    distance_retract: np.ndarray
    force_approach: np.ndarray
    force_retract: np.ndarray
    deflection_approach: np.ndarray
    deflection_retract: np.ndarray
    amplitude_approach: np.ndarray | None = None
    amplitude_retract: np.ndarray | None = None
    phase_approach: np.ndarray | None = None
    phase_retract: np.ndarray | None = None
    dissipation_approach: np.ndarray | None = None
    dissipation_retract: np.ndarray | None = None
    peak_force_approach: np.ndarray | None = None
    peak_force_retract: np.ndarray | None = None
    pull_off_force: float = 0.0
    snap_in_distance: float = 0.0
    hysteresis_energy: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)
