"""Unified end-to-end validation runner for Challenge 2.7 (AFM Digital Twin).

Executes:
  1. ``nhf_loader`` — All 40 real Nanosurf ``.nhf`` Silicon Roughness benchmarks
  2. ``inverse_fit`` — 2-stage PyTorch + ``AFMDigitalTwin`` inverse calibration
     (25 train / 15 held-out test + Leave-One-Operator-Out + blind trace->retrace)
  3. ``sweeps`` — 8 physical parameter sensitivity sweeps + spectroscopy + 2D polymer blend
  4. ``autonomous_opt`` — Multi-objective ParEGO GP-BO (oracle + self-supervised)

Writes both individual module artifacts and consolidated ``outputs/metrics.json``
plus canonical schema aliases so downstream figure and report pipelines
can ingest all verified numbers cleanly.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict

from .autonomous_opt import run_autonomous_opt_suite
from .inverse_fit import run_inverse_calibration_suite
from .nhf_loader import DEFAULT_NHF_DIR, run_benchmark_suite
from .sweeps import run_all_sweeps


def run_full_validation_pipeline(
    data_dir: Path = DEFAULT_NHF_DIR,
    outputs_dir: Path = Path(__file__).resolve().parents[2] / "outputs",
    workers: int = 4,
    bo_init: int = 16,
    bo_rounds: int = 12,
    bo_batch: int = 4,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    outputs_dir.mkdir(parents=True, exist_ok=True)

    _, _, nhf_summary = run_benchmark_suite(
        data_dir=data_dir,
        output_json=outputs_dir / "nhf_benchmarks.json",
        output_npz=outputs_dir / "nhf_benchmark_arrays.npz",
    )
    inv_report = run_inverse_calibration_suite(
        data_dir=data_dir,
        output_json=outputs_dir / "inverse_fit_metrics.json",
        output_npz=outputs_dir / "inverse_fit_arrays.npz",
        max_workers=min(4, workers),
    )
    sweeps_report = run_all_sweeps(
        output_json=outputs_dir / "sweeps_metrics.json",
        output_npz=outputs_dir / "sweeps_arrays.npz",
        max_workers=workers,
    )
    bo_report = run_autonomous_opt_suite(
        inverse_fit_json=outputs_dir / "inverse_fit_metrics.json",
        output_json=outputs_dir / "autonomous_opt_metrics.json",
        output_npz=outputs_dir / "autonomous_opt_arrays.npz",
        n_init=bo_init,
        n_rounds=bo_rounds,
        batch_size=bo_batch,
        max_workers=workers,
    )

    combined = {
        "challenge": "2.7 - Physics-Based 2D Contact + Tapping AFM Digital Twin",
        "total_validation_wall_time_s": float(time.perf_counter() - t0),
        "disclosed_libraries": ["nanosurf", "numpy", "scipy", "torch"],
        "nhf_benchmark": nhf_summary,
        "inverse_fit": inv_report,
        "sweeps": sweeps_report,
        "autonomous_opt": bo_report,
    }
    (outputs_dir / "validation_metrics.json").write_text(json.dumps(combined, indent=2))
    return combined


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full Challenge 2.7 validation pipeline.")
    root = Path(__file__).resolve().parents[2]
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_NHF_DIR)
    parser.add_argument("--outputs-dir", type=Path, default=root / "outputs")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--bo-init", type=int, default=16)
    parser.add_argument("--bo-rounds", type=int, default=12)
    parser.add_argument("--bo-batch", type=int, default=4)
    args = parser.parse_args()

    res = run_full_validation_pipeline(
        data_dir=args.data_dir,
        outputs_dir=args.outputs_dir,
        workers=args.workers,
        bo_init=args.bo_init,
        bo_rounds=args.bo_rounds,
        bo_batch=args.bo_batch,
    )
    print(f"Full validation pipeline completed in {res['total_validation_wall_time_s']:.1f} s.")


if __name__ == "__main__":
    main()
