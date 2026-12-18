# ChronoAFM: A Self-Calibrating 3-Mode 2D AFM Digital Twin

Evan McCulley · ML for Microscopy Hackathon 3 (2026)

## Method

Atomic Force Microscopy (AFM) images couple surface geometry with tip-sample contact mechanics, nonlinear cantilever motion, and finite-bandwidth Z-feedback. ChronoAFM models all of these effects under one forward operator from true topography, tip geometry, mechanical properties, and scanner settings to forward (trace) and backward (retrace) scans: y_±(x, y) = H_phi[ M_psi^mode((h ⊕ g)(x, y), E*, w, eta; u, ±v) ] + eps.

The engine runs purely on CPU with NumPy and Numba and makes zero language model calls across three imaging modes. Contact mode solves Hertz, Derjaguin-Muller-Toporov (DMT), and Johnson-Kendall-Roberts (JKR) mechanics with friction and Kelvin-Voigt or Standard Linear Solid dissipation at 163k pixels/s. Tapping mode integrates the nonlinear driven cantilever differential equation, reproducing the 35.3° bistable hysteresis loop and matching Cleveland energy dissipation within 0.024% at 580k pixels/s. Off-resonance 10 kHz photothermal WaveMode models the 14 nm drive preset, 40 Hz Z-piezo baseline tracker, 100 kHz photodiode filter, and 352 kHz post-pull-off ringing at 72k to 152k pixels/s, recovering polymer reduced elastic modulus within 0.42% in the stiff matrix (3.013 vs. 3.00 GPa) and 10.9% in soft domains (0.166 vs. 0.15 GPa) without ground truth.

Reversing scan direction (v to -v) cancels unknown topography in the trace-retrace cross-spectrum, locking a first-order Z-piezo pole and first-order Debye viscoelastic creep in 8.1 ms from 32 scan lines (0.36° full-scan phase error with creep versus 1.17° without). Dual-channel 2D Wiener inversion cuts lag to a 0.32 pm trace-retrace symmetry residual on held-out scans, while the coherence residual separates physical anomalies from benign lag at 0.9556 raw and 0.9243 noise-corrected ROC-AUC. PyTorch CPU Implicit Function Theorem (IFT) adjoints pass gradcheck (2.36e-7 DMT, 1.32e-8 JKR, 8.08e-8 end-to-end) for 200.5 ms five-parameter identification (0.46% max error). Wear-capped 20 nN Fisher Information Matrix (FIM) probes break passive silicon mechanical insensitivity, and causal Control Barrier Function (CBF) velocity control with cross-line Z-pre-shaping prevents parachuting.

![Figure 1. (a) Four-stage closed-loop architecture of ChronoAFM built around one forward imaging operator. (b) Simulated nonlinear tapping approach and retract curves reproducing the 35.3° attractive-to-repulsive bistable hysteresis loop and 0.024% Cleveland energy balance.](figures/fig1_architecture_physics.png)

## Real Nanosurf Validation

We validate the digital twin on 40 real silicon roughness scans from a Nanosurf DriveAFM in 10 kHz WaveMode (1 × 1 µm, 500 × 500 pixels, 2 nm pitch, 4 µm/s, WM0.3PTD probes, read with nanosurf NHFFileReader). Operators Albert, Bob, and Clara form the development split, while operator Diana (7 test scans) stays strictly held out. Cross-spectral analysis finds a hardware-invariant FPGA integrator constant of 2.451e-4 m/(s·V) with 0.17% spread across all four operators and 0.998 coherence. Using I-Gain and WaveMode metadata alone cuts blind retrace Root Mean Square Error (RMSE) on held-out Diana by 52.7% with zero retrace pixels (+17.5% gain offset), rising to 57.3% in direct 10 kHz WaveMode simulation (4 pm causal lag error, 0.147 dec 2D PSD), 59.3% from 32-line online locking (8.1 ms), and 59.6% from full-scan inversion (0.36° Bode RMSE versus 1.17° without creep). Across all four operators, two-dimensional dual-channel zero-phase inversion leaves a 0.32 pm symmetry lag residual on Diana and 1.05 pm across development scans while increasing signal-to-noise ratio by 3.01 dB.

## Closed-Loop Demonstration

On held-out Diana_C_8.nhf, Stages 1 to 3 run directly on the real scan (0.99° 32-line fit, 0.32 pm zero-phase symmetry lag residual, and 90,753× FIM conditioning collapse while vetoing an unsafe 35 nN probe). Stages 4 and 5 then stress-test contact-mode CBF on that inverted silicon wafer augmented with a synthetic 4 nm atomic-step terrace and an unmemorized 4 nm mid-frame defect (Figure 2). Fast 24 µm/s scanning yields 0.73 nm RMSE and 1.34 nN peak force (and is vetoed pre-flight on slower Albert_A_1.nhf at 1.71 nN > 1.4 nN cap), whereas causal CBF achieves 9.87× physical speedup at 0.19 nm RMSE (−74.3%), 0% parachuting, and 0.80 nN peak force (−40%). Across 237 three-mode sensitivity sweeps (3.7 to 6.1 s on 10 CPU cores), WaveMode recovers reduced modulus with 2.95% median error over 0.1 to 100 GPa, tip radii from 2 to 30 nm match parabolic broadening (1.14× to 2.16×), and causal CBF yields 6.94× to 7.35× physical speedup at 0% parachuting (−87.0% Contact, −94.9% Tapping, −88.8% WaveMode RMSE).

![Figure 2. Five-stage closed-loop demonstration on held-out Diana_C_8.nhf. (a) Causal CBF scan velocity across the inverted real silicon wafer augmented with a synthetic 4 nm terrace and mid-frame defect. (b) Cross-section comparing fast constant-speed overshoot (0.73 nm RMSE) against causal CBF tracking (0.19 nm RMSE, 9.87× physical speedup, 0% parachuting).](figures/fig3_hero_closed_loop_nhf.png)

| Benchmark | Quantitative Result | Scope |
|---|---|---|
| Held-out Diana 3-tier ladder | −17.9% → −52.7% (0-RT) → −57.3% (WM) → −59.6% | 7 unseen scans; 0.36° Bode; 0.147 dec PSD |
| 5-stage hero (Diana_C_8.nhf) | 0.99° Bode; 0.32 pm lag; 90,753× FIM; 9.87× CBF | Contact CBF on real Si + synth 4 nm feature (−74.3% RMSE) |
| 5-stage hero (Albert_A_1.nhf) | 24 µm/s vetoed (1.71 > 1.4 nN); CBF safe at 5.79× | Contact CBF on real Si + synth 4 nm feature (0.32 nm RMSE) |
| 237 3-mode parameter sweeps | 2.95% E* err; 1.14×–2.16× FWHM; 6.94×–7.35× CBF | −87.0% Contact (7.3×), −94.9% Tapping (7.4×), −88.8% WM (6.9×) |
| 96-scenario CBF stress race | 9.85× speed; 0.99 nm RMSE; 0% para; 0 force viol. | Bitwise 0.0 causality check vs. 18,854 fast violations |

## Limitations and Code

Passive sub-nanonewton imaging on rigid silicon (Young's modulus near 165 GPa, reduced modulus near 85 GPa against a silicon tip) cannot separate elasticity from adhesion without active load excitation, which motivates our FIM probe designer. Fractured double tips require nonlinear morphological erosion, and thermal drift is modeled linearly over single frames rather than multi-hour piezo aging. Constrained four-dimensional Tapping Bayesian optimization (15/16 wins over ParEGO, p = 0.00015) and blind morphological double-tip deconvolution (0.00 nm flat bias) appear in docs/METHODS.md. The MIT-licensed code runs on CPU with standard Python packages (NumPy, SciPy, Numba, PyTorch CPU, nanosurf, Matplotlib) and passes 43/43 tests; AI assistants aided coding, and all physics and held-out checks were independently verified. Run `PYTHONPATH=src uv run python examples/run_closed_loop_demo.py` to reproduce the hero loop in 14 to 22 s cold (5.5 s warm, auto synthetic fallback).
