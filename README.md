# ChronoAFM: A Self-Calibrating 3-Mode 2D AFM Digital Twin

Evan McCulley · ML for Microscopy Hackathon 3 (2026)

ChronoAFM is a physics-based two-dimensional Atomic Force Microscopy (AFM) digital twin for Contact, nonlinear ordinary differential equation Tapping, and 10 kHz off-resonance photothermal WaveMode imaging. It is validated on 40 real Nanosurf DriveAFM silicon scans across four operators (with operator Diana strictly held out), 237 coupled three-mode parameter sweeps, and causal Control Barrier Function (CBF) scan-speed control.

## Method

Every imaging mode, calibration step, active probe, and velocity controller operates on one forward imaging operator:

$$y_{\pm}(x, y) = \mathcal{H}_{\phi}\!\left[\,\mathcal{M}_{\psi}^{\mathrm{mode}}\!\left((h \oplus g)(x, y),\,E^{*},\,w,\,\eta;\;u,\,\pm v\right)\,\right] + \varepsilon$$

Here $h \oplus g$ denotes finite tip-sample morphological dilation, $\mathcal{M}_{\psi}^{\mathrm{mode}}$ models tip-sample contact mechanics and cantilever dynamics (Hertz, Derjaguin-Muller-Toporov (DMT), and Johnson-Kendall-Roberts (JKR) forces, Kelvin-Voigt and Standard Linear Solid viscoelasticity, nonlinear tapping dynamics, and 10 kHz photothermal WaveMode), and $\mathcal{H}_{\phi}$ models closed-loop proportional-integral Z-feedback with a first-order piezo pole and first-order Debye viscoelastic creep. Reversing scan direction ($v \to -v$) cancels unknown surface height identically in the trace-retrace cross-spectrum, yielding $\arg S_{FB}(f) = -2\,\arg H_{\mathrm{cl}}(f)$.

![ChronoAFM Architecture and Nonlinear Tapping Physics](submission/figures/fig1_architecture_physics.png)

### Quick Start

Run the five-stage closed-loop demonstration on a real Nanosurf `.nhf` wafer in 14 to 22 s cold (5.5 s warm JIT; falls back automatically to `--synthetic` if the optional dataset is not downloaded locally):

```bash
PYTHONPATH=src uv run python examples/run_closed_loop_demo.py
PYTHONPATH=src uv run python examples/run_closed_loop_demo.py --holdout-diana
```

```python
from afm_twin import ClosedLoopAFMTwin

twin = ClosedLoopAFMTwin.nanosurf_driveafm()
cal = twin.identify(trace_m, retrace_m, meta)
inv = twin.invert(trace_m, retrace_m)
probe = twin.design_probe(f_max=20e-9)
risk = twin.certify(h_mean, h_std, controls, mode="contact")
res = twin.scan(sample, controls, mode="contact", adaptive_cbf=True)
```

## Real Nanosurf Validation

We evaluate the simulator against 40 real silicon roughness scans acquired on a Nanosurf DriveAFM (1 × 1 µm, 500 × 500 pixels, 2 nm pitch, 4 µm/s, WM0.3PTD probes, 10 kHz WaveMode, read with `nanosurf` `NHFFileReader`; [official Nanosurf dataset](https://drive.google.com/drive/folders/1m50TdDieflzEdYgxog-fE4PaQb3Xp78E)). Operators Albert, Bob, and Clara form the development split, and operator Diana (7 test scans) is strictly held out.

Cross-spectral analysis finds a hardware-invariant FPGA integrator constant of 2.451e-4 m/(s·V) with 0.17% spread across all four operators and 0.998 coherence. Adding first-order Debye creep cuts held-out Diana cross-spectrum phase error from 1.17° to 0.36° in 39.8 ms (1.15° in 8.1 ms from 32 scan lines). From I-Gain and WaveMode metadata alone, the scaling law reduces blind retrace Root Mean Square Error (RMSE) on unseen Diana scans by 52.7% with zero retrace pixels (17.5% integral gain offset), rising to 57.3% in direct 10 kHz WaveMode simulation (4 pm causal lag error, 0.147 dec 2D power spectral density match), 59.3% with 32-line phase locking, and 59.6% with full-scan two-dimensional Wiener inversion (0.32 pm symmetry lag residual).

![Held-Out Nanosurf DriveAFM Validation on Operator Diana](submission/figures/fig2_nanosurf_diana_validation.png)

| Held-Out Diana Validation Metric (7 Unseen Scans) | Result | Physical Basis |
|---|---|---|
| FPGA integrator invariance K_I^(V) | 2.451e-4 m/(s·V) | 0.17% spread across 4 operators (0.998 coherence, −89.94°) |
| Creep-coupled Bode phase RMSE (full / 32 lines) | 0.36° / 1.15° | First-order piezo pole + Debye creep (vs. 1.17° without creep) |
| Tier 0: cross-operator prior transfer | −17.9% RMSE | Frozen Albert, Bob, and Clara median parameters |
| Tier 1: zero-retrace FPGA metadata law | −52.7% RMSE (r = 0.927) | I-Gain + WaveMode metadata only (+17.5% Diana k_i offset) |
| Tier 2: direct 10 kHz WaveMode twin (500 × 500) | −57.3% RMSE (r = 0.940) | 4 pm causal lag error; 0.147 dec 2D PSD match |
| Tier 2: 32-line lock (8.1 ms) / full scan (39.8 ms) | −59.3% / −59.6% RMSE | Two-dimensional anisotropic Wiener filter (r = 0.947) |
| 2D zero-phase trace-retrace symmetry lag residual | 0.32 pm (Diana) / 1.05 pm (dev) | Exact cancellation of odd-order feedback lag (+3.01 dB SNR) |

## Closed-Loop Demonstration

Stages 1 to 3 execute directly on real Nanosurf silicon scans (Diana_C_8.nhf and Albert_A_1.nhf), identifying feedback dynamics in 32 lines, inverting topography with zero-phase symmetry, checking anomaly health via coherence residual, and synthesizing a wear-capped (20 nN) D-optimal Fisher Information Matrix (FIM) active probe schedule that resolves passive silicon mechanical insensitivity. Stages 4 and 5 then stress-test contact-mode CBF control on that exact inverted silicon wafer augmented with a synthetic 4 nm atomic-step terrace and an unmemorized 4 nm mid-frame defect.

![Unbroken Five-Stage Closed-Loop Demonstration on Held-Out Diana_C_8.nhf](submission/figures/fig3_hero_closed_loop_nhf.png)

| Stage | Held-Out Diana_C_8.nhf (2425 s⁻¹ Loop) | Default Albert_A_1.nhf (800 s⁻¹ Loop) |
|---|---|---|
| 1. Identify (32 lines) | 0.99° Bode RMSE; K_I^(V) = 2.451e-4 | 1.90° Bode RMSE; K_I^(V) = 2.455e-4 |
| 2. Invert and health | 1.32 px → 0.32 pm sym lag; healthy | 2.99 px → 2.9 pm sym lag; healthy |
| 3. Design probe (20 nN cap) | cond(J) 1.00e6 → 11.0 (90,753×); vetoes 35 nN | cond(J) 5.93e5 → 13.5 (43,973×); vetoes 35 nN |
| 4. Certify pre-flight | Fast 24 µm/s: 0.74 nm RMSE (4× worse); CBF 0.19 nm | Fast 24 µm/s vetoed (1.71 nN > 1.4 nN); CBF safe |
| 5. Contact CBF + IFT | 9.87× speed; 0.19 nm (−74.3%); 0% para; −40% force | 5.79× speed; 0.32 nm (−71.9%, beats slow 0.41 nm) |

## Parameter Sweeps

Across 237 coupled two-dimensional simulations (`src/validation/parameter_sweeps.py`, 3.7 to 6.1 s on 10 CPU cores), Contact DMT indentation scales 100× over reduced modulus from 0.1 to 100 GPa, Tapping phase shifts from 105.6° to 41.0°, and 10 kHz WaveMode recovers reduced modulus with 2.95% median error (and 0.42% matrix / 10.9% soft domain error on zero-ground-truth polymer blends). Tip radii from 2 to 30 nm broaden nanoparticle widths from 1.14× to 2.16× in exact agreement with parabolic dilation, while nanoscale wafer roughness retention falls from 0.938 to 0.654.

At 40 µm/s target speed (k_i = 2500 s⁻¹), constant-speed scanning reaches up to 37.8% parachuting across the speed-gain phase diagram, whereas causal CBF reduces tracking RMSE by 87.0% in Contact (7.28× physical speedup), 94.9% in Tapping (7.35×), and 88.8% in WaveMode (6.94×) with 0% parachuting. Across a 96-scenario stress benchmark (1.10M pixels/s), causal CBF achieves 9.85× speedup, 0.99 nm RMSE, 0% parachuting, and 0 force violations compared with 18,854 violations under constant fast scanning, with exact 0.0 bitwise causality. PyTorch CPU Implicit Function Theorem (IFT) adjoints pass finite-difference gradcheck (2.36e-7 DMT, 1.32e-8 JKR, 8.08e-8 end-to-end) for 200.5 ms five-parameter identification (0.46% max error), and coherence-residual anomaly detection achieves 0.9556 raw and 0.9243 noise-corrected ROC-AUC.

![Parameter and Scan-Setting Sensitivity Sweeps Across All Three AFM Modes](submission/figures/fig4_parameter_sweeps.png)

## Limitations and Code

Passive sub-nanonewton imaging on rigid silicon (Young's modulus near 165 GPa, reduced modulus near 85 GPa against a silicon tip) cannot separate elasticity from adhesion without active load excitation, which directly motivates our active FIM probe synthesizer. Severe fractured double tips require nonlinear morphological deconvolution, and thermal drift is modeled linearly over single-frame durations rather than multi-hour piezo aging. Additional derivations, constrained four-dimensional Tapping Bayesian optimization (15/16 wins over ParEGO, p = 0.00015), and blind morphological double-tip deconvolution (0.00 nm flat-surface bias) appear in [`docs/METHODS.md`](docs/METHODS.md).

| Command (from repository root) | Purpose | Wall Time |
|---|---|---|
| `uv run --extra dev pytest tests/` | Full physics, WaveMode, IFT, and closed-loop suite (43 tests) | 20 to 40 s |
| `PYTHONPATH=src uv run python examples/run_closed_loop_demo.py` | Five-stage hero demo (automatic `--synthetic` fallback) | 14 to 22 s cold / 5.5 s warm |
| `PYTHONPATH=src uv run python src/validation/parameter_sweeps.py` | 237 coupled three-mode sensitivity sweeps | 3.7 to 6.1 s (10 CPU cores) |
| `PYTHONPATH=src uv run python src/make_canonical_207.py` | Re-render all four canonical 300-DPI figures | 3 to 5 s |

All code executes purely on CPU (163k pixels/s Contact, 580k pixels/s cached Tapping envelope, 72k to 152k pixels/s WaveMode) with zero language model calls and is released under the MIT License using standard open-source scientific Python (`numpy`, `scipy`, `numba`, `torch` CPU autograd, `nanosurf`, `matplotlib`). AI coding assistants aided software engineering; all physics derivations, 43 unit tests, and held-out experimental validations were independently verified.
