"""Verification and hygiene tests for Challenge 2.7 validation & optimization modules."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

_CHALLENGE_DIR = Path(__file__).resolve().parents[1]
_SRC_DIR = _CHALLENGE_DIR / "src"
for _p in (str(_CHALLENGE_DIR), str(_SRC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    import pytest  # type: ignore[import-not-found]
except ImportError:
    pytest = None

from src.validation.autonomous_opt import (
    Matern52GP,
    compute_hypervolume,
    control_to_unit,
    pareto_mask,
    unit_to_control,
)
from src.validation.nhf_loader import (
    DEFAULT_NHF_DIR,
    benchmark_nhf_scan,
    compute_2d_isotropic_psd,
    compute_trace_retrace_coherence,
    estimate_subpixel_fast_axis_lag,
    line_level,
    load_all_nhf_scans,
    load_nhf_scan,
    make_stratified_split,
    plane_level,
)
from src.validation.zero_shot_sysid import (
    DEV_OPERATORS,
    HOLDOUT_FIREWALL_OPERATOR,
    closed_loop_transfer,
    measure_fpga_integrator_constant,
    morph_dilate_exact_torch,
    zero_shot_phase_locking_sysid,
)


def test_parseval_psd_and_coherence_on_synthetic() -> None:
    rng = np.random.default_rng(0)
    dx = 2e-9
    z = rng.normal(0.0, 0.25e-9, size=(256, 256))
    k, psd = compute_2d_isotropic_psd(z, dx_m=dx, n_bins=32)
    assert np.all(k > 0) and np.all(psd > 0)
    # Approximate radial integral sum(2*pi*k * PSD * dk) should match variance within ~25%
    dk = np.gradient(k)
    var_est = float(np.sum(2.0 * np.pi * k * psd * dk))
    var_true = float(np.var(z))
    assert 0.65 * var_true < var_est < 1.35 * var_true

    # Known +2 pixel shift + noise -> coherence high at low k and lag recovered within 0.15 px
    x = np.linspace(0, 1, 256)
    base = np.sin(2 * np.pi * 6 * x) + 0.5 * np.cos(2 * np.pi * 13 * x)
    zf = np.tile(base, (64, 1)) * 1e-9 + rng.normal(0, 0.05e-9, size=(64, 256))
    zb = np.roll(np.tile(base, (64, 1)), -2, axis=1) * 1e-9 + rng.normal(
        0, 0.05e-9, size=(64, 256)
    )
    lag, r0, r_al, rmse_al = estimate_subpixel_fast_axis_lag(zf, zb)
    assert abs(lag - 2.0) < 0.15
    assert r_al > r0 and r_al > 0.98
    ck, cg, _ = compute_trace_retrace_coherence(zf, zb, dx_m=dx, nperseg=128)
    assert np.max(cg) > 0.90 and np.all((cg >= 0.0) & (cg <= 1.0))


_HAS_NHF_DATA = (DEFAULT_NHF_DIR / "Albert_A_1.nhf").exists()


def _skip_if_no_nhf(fn):
    if pytest is not None:
        return pytest.mark.skipif(
            not _HAS_NHF_DATA,
            reason="Nanosurf .nhf dataset not present in data/nanosurf_roughness_silicon/",
        )(fn)
    return fn


@_skip_if_no_nhf
def test_nhf_loading_and_strict_split_hygiene() -> None:
    if not _HAS_NHF_DATA:
        return
    scans = load_all_nhf_scans(DEFAULT_NHF_DIR, load_aux_channels=False)
    assert len(scans) == 40
    train, test = make_stratified_split(scans, test_fraction=0.4)
    train_names = {s.meta.filename for s in train}
    test_names = {s.meta.filename for s in test}
    assert len(train_names & test_names) == 0, "Zero overlap between train and test splits!"
    assert len(train) + len(test) == 40
    # Every operator and every condition present in both train and test
    assert {s.meta.operator for s in test} == {"Albert", "Bob", "Clara", "Diana"}
    assert {s.meta.condition for s in test} == {"A", "B", "C"}

    # Benchmark one full file with aux channels
    s0 = load_nhf_scan(DEFAULT_NHF_DIR / "Albert_A_1.nhf", load_aux_channels=True)
    bm = benchmark_nhf_scan(s0)
    assert 0.10 < bm.rq_line_m * 1e9 < 0.30
    assert bm.xy_pos_discrepancy_m < 1e-10
    assert bm.corr_dzdx_err_fwd > 0.75 and bm.corr_dzdx_err_bwd < -0.75
    assert bm.trace_retrace_lag_px > 2.0


def test_pareto_hypervolume_and_gp_surrogate() -> None:
    # Control roundtrip
    u = np.array([0.25, 0.6, 0.5, 0.8])
    c = unit_to_control(u)
    u2 = control_to_unit(c)
    assert np.allclose(u, u2, atol=1e-6)

    # Pareto dominance & hypervolume monotonicity
    pts = np.array([[1.0, 3.0], [2.0, 2.0], [3.0, 1.0], [2.5, 2.5]])
    pm = pareto_mask(pts)
    assert pm.tolist() == [True, True, True, False]
    ref = np.array([4.0, 4.0])
    hv1 = compute_hypervolume(pts[:2], ref, n_mc=10000)
    hv2 = compute_hypervolume(pts, ref, n_mc=10000)
    assert hv2 > hv1 > 0.0

    # GP fits smooth function accurately
    rng = np.random.default_rng(7)
    X = rng.uniform(0, 1, size=(25, 2))
    y = np.sin(3.0 * X[:, 0]) + np.cos(2.0 * X[:, 1])
    gp = Matern52GP()
    gp.fit(X, y)
    mu, std = gp.predict(X[:5])
    assert np.sqrt(np.mean((mu - y[:5]) ** 2)) < 0.05
    assert np.all(std > 0)


def test_zero_shot_phase_locking_and_off_manifold_veto() -> None:
    # 1. Exact 1st-order dominant-pole cross-spectrum phase stays < 180 deg across DriveAFM band (10..700 Hz)
    freqs = np.array([10.0, 100.0, 400.0, 700.0])
    h = closed_loop_transfer(freqs, kp=0.05, ki_inv_s=1200.0, bandwidth_hz=2500.0, piezo_damping=0.9, piezo_order=1)
    phase_deg = np.degrees(-2.0 * np.angle(h))
    assert np.all((phase_deg > 0.0) & (phase_deg < 180.0)), f"Unexpected 1st-order phase: {phase_deg}"
    assert np.all(np.diff(phase_deg) > 0.0)

    # 2. Off-manifold veto triggers on unexcited pure white noise
    rng = np.random.default_rng(99)
    n1 = rng.normal(0.0, 0.1e-9, size=(64, 256))
    n2 = rng.normal(0.0, 0.1e-9, size=(64, 256))
    veto = zero_shot_phase_locking_sysid(n1, n2, dx_m=2e-9, scan_speed_m_s=4e-6)
    assert veto.vetoed_fallback is True

    # 3-4. Real .nhf SysID & FPGA invariance (runs when Nanosurf dataset is present)
    if _HAS_NHF_DATA:
        s_alb = load_nhf_scan(DEFAULT_NHF_DIR / "Albert_A_1.nhf", load_aux_channels=True)
        res_creep = zero_shot_phase_locking_sysid(
            s_alb.trace_height_m,
            s_alb.retrace_height_m,
            dx_m=s_alb.meta.pixel_pitch_x_m,
            scan_speed_m_s=s_alb.meta.scan_speed_m_s,
            use_creep=True,
        )
        assert res_creep.vetoed_fallback is False
        assert np.degrees(res_creep.phase_fit_rmse_rad) < 1.0, (
            f"Creep Bode RMSE too high: {np.degrees(res_creep.phase_fit_rmse_rad):.2f} deg"
        )

        # Operator-invariant FPGA constant K_I^(V) ~ 2.45e-4 m/(s*V), g2_EZ > 0.99
        fpga = measure_fpga_integrator_constant(s_alb)
        assert abs(fpga["ki_v_m_s_v"] - 2.45e-4) / 2.45e-4 < 0.02
        assert fpga["coherence_ez"] > 0.99

    # 5. Exact zero flat-surface bias in morphological dilation (fixes +0.78 nm LogSumExp bias)
    import torch

    flat = torch.full((1, 1, 24, 24), 3.7, dtype=torch.float32)
    g = torch.ones((7, 7), dtype=torch.float32)
    g[3, 3] = 0.0
    assert float(torch.max(torch.abs(morph_dilate_exact_torch(flat, g) - flat)).item()) == 0.0

    # 6. Fast 32-line zero-shot SysID on Bob_A_1 achieves < 3 deg Bode error
    if _HAS_NHF_DATA and (DEFAULT_NHF_DIR / "Bob_A_1.nhf").exists():
        s_bob = load_nhf_scan(DEFAULT_NHF_DIR / "Bob_A_1.nhf", load_aux_channels=False)
        res = zero_shot_phase_locking_sysid(
            s_bob.trace_height_m,
            s_bob.retrace_height_m,
            dx_m=s_bob.meta.pixel_pitch_x_m,
            scan_speed_m_s=s_bob.meta.scan_speed_m_s,
            max_lines=32,
            use_creep=True,
        )
        assert res.vetoed_fallback is False
        assert res.sysid_wall_time_ms < 250.0
        assert np.degrees(res.phase_fit_rmse_rad) < 3.0
    assert HOLDOUT_FIREWALL_OPERATOR not in DEV_OPERATORS


def test_single_owner_closed_loop_transfer_parity() -> None:
    """Verify single-owner ``afm_twin.closed_loop_transfer`` across validation + torch parity."""
    import torch

    from src.afm_twin import closed_loop_transfer as canonical_h_cl
    from src.afm_twin.diff_twin import closed_loop_transfer_torch
    from src.validation import physics_qehvi, zero_shot_sysid

    assert zero_shot_sysid.closed_loop_transfer is canonical_h_cl
    assert physics_qehvi.closed_loop_transfer is canonical_h_cl
    assert not hasattr(physics_qehvi, "closed_loop_transfer_with_creep")

    freqs = np.array([1.0, 10.0, 100.0, 400.0, 1200.0, 2500.0], dtype=np.float64)
    omega_t = torch.tensor(2.0 * np.pi * freqs, dtype=torch.float64)
    for piezo_order in (1, 2):
        for creep_alpha in (0.0, 0.25):
            h_np = canonical_h_cl(
                freqs,
                kp=0.05,
                ki_inv_s=1200.0,
                bandwidth_hz=2500.0,
                piezo_damping=0.85,
                piezo_order=piezo_order,
                creep_alpha=creep_alpha,
                creep_tau_s=0.015,
            )
            h_th = closed_loop_transfer_torch(
                omega_t,
                kp=torch.tensor(0.05, dtype=torch.float64),
                ki=torch.tensor(1200.0, dtype=torch.float64),
                bandwidth_hz=torch.tensor(2500.0, dtype=torch.float64),
                piezo_order=piezo_order,
                piezo_damping=0.85,
                creep_alpha=creep_alpha,
                creep_tau=0.015,
            ).numpy()
            max_err = float(np.max(np.abs(h_np - h_th)))
            assert max_err < 1e-12, f"order={piezo_order}, creep={creep_alpha}: max_err={max_err}"


if __name__ == "__main__":
    test_parseval_psd_and_coherence_on_synthetic()
    test_nhf_loading_and_strict_split_hygiene()
    test_pareto_hypervolume_and_gp_surrogate()
    test_zero_shot_phase_locking_and_off_manifold_veto()
    test_single_owner_closed_loop_transfer_parity()
    print("All validation hygiene & math tests PASSED!")
