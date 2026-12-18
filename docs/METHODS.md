# Challenge 2.7 — Mathematical Methods, Benchmarks & Appendix

This document provides the mathematical formulation of `ClosedLoopAFMTwin`, full experimental validation receipts, and extended Appendix methods (constrained multi-objective Bayesian optimization and blind morphological double-tip deconvolution).

---

## 1. Unified Forward Operator

All three AFM imaging modes — **Contact**, **Nonlinear ODE Tapping**, and **10 kHz Photothermal WaveMode** — share one composable physical operator:

$$y_{\pm}(x, y) = \mathcal{H}_{\phi}\!\left[\,\mathcal{M}_{\psi}^{\mathrm{mode}}\!\left((h \oplus g)(x, y),\,E^{*},\,w,\,\eta;\;u,\,\pm v\right)\,\right] + \varepsilon$$

1. **Finite Tip-Sample Morphological Dilation ($h \oplus g$):** Exact 2D Legendre-Fenchel parabolic dilation ($O(N)$ separable exact transform) plus arbitrary cone/blunt/double-tip 2D structuring elements.
2. **Mode-Specific Nanomechanics & Cantilever Dynamics ($\mathcal{M}_{\psi}^{\mathrm{mode}}$):**
   - **Contact:** Exact DMT and JKR indentation with lateral friction tilt ($\mu F_N$), Kelvin-Voigt and Standard Linear Solid (SLS) viscoelasticity (`163k px/s`).
   - **Nonlinear ODE Tapping:** Full driven damped cantilever ODE with attractive vdW + repulsive DMT/JKR forces, capturing the `35.3 deg` attractive $\leftrightarrow$ repulsive bistable hysteresis loop and Cleveland energy dissipation (`0.024%` KV / `1.25%` SLS accuracy), accelerated via exact cached steady-state envelope interpolation (`580k px/s` on `500x500`).
   - **10 kHz Off-Resonance Photothermal WaveMode:** First-principles DriveAFM model (`10 kHz << 350 kHz` cantilever resonance, `14 nm` preset amplitude, `40 Hz` **low-pass** baseline tracker, `100 kHz` anti-alias LP filter, `352 kHz` post-pull-off cantilever ringing `1.84 nN` gated from Z-feedback, zero-order-hold midpoint cycle sampling). On a zero-ground-truth 2D viscoelastic polymer blend (`outputs/physics_checks.json`), retract DMT inversion recovers matrix modulus to `3.013 vs 3.000 GPa` (**`0.42%` error**), soft-domain modulus to `0.166 vs 0.150 GPa` (`10.9%` error), and matrix adhesion to `<0.01%` (`2.5132 vs 2.5133 nN`; `72–152k px/s`; Float64 parity $r = 0.99993$, L2 `0.093 nm`).
3. **Closed-Loop Feedback & First-Order Debye Z-Piezo Creep ($\mathcal{H}_{\phi}$):** Discrete PI controller coupled with a first-order Z-piezo actuation pole and **first-order Debye / viscoelastic creep** transfer function:
   $$C(i\omega) = 1 + \frac{\alpha_c}{1 + i\omega\tau_c}$$

---

## 2. Time-Reversal System Identification & Exact 2D Zero-Phase Inversion (`zero_shot_sysid.py`)

Because trace ($+v$) and retrace ($-v$) sample the identical topography $h(x, y)$ in opposite directions along $x$, their spatial cross-spectrum eliminates unknown surface height identically:

$$S_{FB}(k_x) = \mathbb{E}\!\left[Y_+(k_x)\,Y_-^*(k_x)\right] = H_{\mathrm{cl}}(+i v k_x)\,H_{\mathrm{cl}}^*(-i v k_x)\,S_{hh}(k_x) \implies \arg S_{FB}(k_x) = -2\,\arg H_{\mathrm{cl}}(i v k_x)$$

- **Hardware FPGA Invariance:** Across all 40 real Nanosurf DriveAFM `.nhf` scans (`Albert`, `Bob`, `Clara`, and held-out `Diana`, read via `nanosurf` `NHFFileReader`), the cross-spectrum between measured Z-deflection error and piezo actuator rate reveals a universal hardware FPGA integrator constant $K_I^{(V)} = 2.451\text{–}2.455 \times 10^{-4}\text{ m/(s}\cdot\text{V)}$ (`0.17%` spread across 4 operators, coherence $\gamma^2 = 0.998$, phase $-89.94^\circ$). Combining `I-Gain` + WaveMode scan metadata predicts unseen `Diana` $k_i$ within `+17.5%` and reduces blind retrace RMSE by **`−52.67%`** with zero retrace pixels.
- **Debye Creep-Coupled Bode Fit:** Adding first-order Debye creep $C(i\omega) = 1 + \alpha_c/(1 + i\omega\tau_c)$ on top of the first-order piezo pole reduces held-out `Diana` full-scan Bode phase RMSE from **`1.17 deg` $\to$ `0.36 deg`** (`39.8 ms`) and **`0.99–1.15 deg`** from just 32 lines (`8.1 ms`).
- **Exact 2D Dual-Channel Zero-Phase MMSE Inversion:** Combining $Y_+$ and $Y_-$ with the Hermitian-conjugate Wiener operator $\hat{H}_{\mathrm{ZP}} = (H_+^* Y_+ + H_-^* Y_-) / (|H_+|^2 + |H_-|^2 + \lambda(k_x, k_y))$ cancels every odd-order phase lag identically (`+3.01 dB` SNR gain), reducing real trace-retrace symmetry lag residual to **`0.32 pm` (held-out `Diana_C_8.nhf`)** and **`1.05 pm` (dev suite)** (2.9 pm on `Albert_A_1.nhf`).
- **Calibration-Free Nonlinear Anomaly Detector ($1 - \gamma^2_{TR}$):** Any linear causal controller preserves unit trace-retrace coherence $\gamma^2_{TR}(k) = 1$ in the noiseless limit regardless of lag. Tip breakage, plastic gouging, and parachuting break time-reversal symmetry ($1 - \gamma^2_{TR}(k) > 0$). Across the 76-case benchmark (`outputs/frontier_opt_sweep.json`), the raw detector achieves **`0.9556` ROC-AUC** and the noise-corrected excess detector achieves **`0.9243` ROC-AUC** (vs naive T–R RMSE `0.7903`), with `37x` separation between true physical anomalies and benign high-speed controller lag decoys.

---

## 3. Implicit Differentiability, Active FIM Probes & Causal CBF Control

- **Exact $O(1)$-Memory Implicit Differentiation (`diff_twin.py`, PyTorch CPU Autograd):** Differentiating directly through fixed-point contact roots and closed-loop feedback trajectories via the Implicit Function Theorem avoids unrolled-graph memory blowup and matches centered finite differences to `2.36e-7` (DMT), `1.32e-8` (JKR), and `8.08e-8` (end-to-end). Joint 5-parameter inverse SysID converges in **`200.5 ms`** with **`0.46%` max parameter error**.
- **Wear-Capped D-Optimal Active Probe Synthesis (`active_probe_fim.py`):** Under passive `0.5 nN` imaging on rigid silicon (Young's modulus `~165 GPa`, reduced contact modulus $E^* \approx 85\text{ GPa}$), the $8\times 8$ log-parameter Fisher Information Matrix is nearly singular (`cond(J) = 1.00e6–1.86e6`, `E*` CRLB > `1000%`). Optimizing a $K=3$ multi-mode WaveMode protocol under a hard wear cap (`f_max = 20 nN`, automatically vetoing unsafe `35 nN` probes) collapses `cond(J)` by **`90,753x`** (`-> 11.0`, `E*` CRLB `8.68%`) on held-out `Diana_C_8.nhf` and **`130,242x`** (`-> 14.3`, `E*/w` MLE `285% -> 5.7%/7.8%`, `16/16` wins) on synthetic rigid-silicon benchmarks.
- **Causal Asymmetric CBF + Innovation-Gated Z-Pre-Shaping (`cbf_risk.py`):** Using strictly causal telemetry (bitwise `0.0e+00` zero-lookahead check against truncated future arrays), an asymmetric Control Barrier Function modulates fast-axis velocity $v(x, y)$ to cruise at $v_{\max}$ on flat terraces and brake preemptively into steep edges, while innovation-gated cross-line Z-pre-shaping anticipates correlated slow-axis topography. Across 96 coupled scenarios (`1.10M px/s` on 10 cores), this delivers **`9.85x` real speedup**, `0.99 nm` RMSE, **`0.00%` parachuting**, and **`0` force violations** (vs `18,854` constant-fast). Across the 3-mode parameter sweep at $v_{\max} = 40\ \mu\text{m/s}$, true physical scan-time speedup ($T_{\mathrm{slow}} / T_{\mathrm{cbf}}$) is **`7.28x` (Contact, `−87.0%` RMSE)**, **`7.35x` (Tapping, `−94.9%` RMSE)**, and **`6.94x` (WaveMode, `−88.8%` RMSE)** with **`0.0%` parachuting**.

---

## 4. Appendix: Extended Frontier Modules

### A1. Constrained 4D ARD Physics-Prior Batch `qEHVI` (`src/validation/physics_qehvi.py`)
To co-optimize continuous **Tapping-mode** imaging settings against the multi-objective Pareto frontier subject to hard safety constraints (`parachuting <= 5%`, `F_peak <= F_max`), `src/validation/physics_qehvi.py` pairs a closed-form physics-prior mean function with a 4D Automatic Relevance Determination (ARD) Gaussian Process and constrained batch `qEHVI`. Across a 16-seed benchmark (`4,608` AFM scans in `35.0 s`) spanning both **`step_nanostructure`** (`HV 0.3633` vs `0.3397` ParEGO / `0.3251` random) and **`soft_nanoparticles`** (`HV 0.9306` vs `0.9196` ParEGO / `0.9057` random), physics-prior `qEHVI` wins **`15/16` seeds** ($p = 0.00015$), cuts constraint violations by **`−38%`**, and achieves **`1.73x` sample efficiency**.

### A2. Exact Matsunaga Blind Morphological Double-Tip Deconvolution (`src/validation/zero_shot_sysid.py`)
When an AFM tip suffers mechanical fracture or contamination into a secondary asperity (double tip), linear Wiener filtering cannot invert the non-linear max-plus dilation $y = h \oplus g$. Our exact Matsunaga `amax`/`amin` blind morphological tip estimation and iterative erosion achieves **`0.00 nm` flat-terrace bias** (eliminating the downward bias of naive dilation/erosion) and improves peak-feature recovery by **`+31.4%`** over a noiseless linear oracle on synthetic double-tip benchmarks.
