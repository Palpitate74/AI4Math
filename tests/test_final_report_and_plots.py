"""Offline tests for capstone Matplotlib figures, Chinese PDF report builder,
zero `.env.local` access guarantee, and report evidence auditing.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from ble_agent.final_experiment import run_final_experiment
from ble_agent.final_graph import run_final_iteration
from ble_agent.final_models import FinalMethodConfig
from ble_agent.final_report import (
    _audit_benchmark_alignment,
    _audit_capstone_evidence,
    _truncate_words,
    build_final_report,
)
from ble_agent.final_runtime import final_execution_identity
from ble_agent.models import ScenarioConfig
from ble_agent.plotting import generate_all_capstone_figures
from ble_agent.runtime import ROOT, atomic_json, data_digest, generator_identity

sys.path.insert(0, str(ROOT / "scripts"))
import run_final as run_final_script  # noqa: E402


def _run_tiny_finalized_diagnostic(tmp_path: Path, monkeypatch, run_id: str = "tiny_report_run") -> Path:
    base = tmp_path / "artifacts_final"
    run_dir = base / run_id
    monkeypatch.setenv("BLE_ARTIFACT_DIR", str(run_dir))

    proto_dir = run_dir / "protocol"
    digests = {}
    tiny_seeds = {
        "final_validation": 61001,
        "final_calibration": 65001,
        "final_holdout_id": 71001,
        "final_holdout_ood": 81001,
    }
    for split, s0 in tiny_seeds.items():
        items = [
            ScenarioConfig(name="clean_15", seed=s0, trials=6, beacon_count=10).to_dict(),
            ScenarioConfig(name="nlos_10", seed=s0 + 1, trials=6, beacon_count=10, outlier_rate=0.35).to_dict(),
            ScenarioConfig(name="collinear_15", seed=s0 + 2, trials=6, beacon_count=10, layout="collinear").to_dict(),
            ScenarioConfig(name="calibration_15", seed=s0 + 3, trials=6, beacon_count=10, calibration_bias=3.0).to_dict(),
        ]
        atomic_json(proto_dir / f"{split}_scenarios.json", items, exclusive=True)
        digests[split] = data_digest(items)

    manifest = {
        "provenance": "pre_run_snapshot",
        "protocol_version": "capstone-v1",
        "created_at_utc": "2026-12-12T00:00:00+00:00",
        "scenario_digests": digests,
        "generator": generator_identity(),
        "execution": final_execution_identity(),
    }
    atomic_json(proto_dir / "manifest.json", manifest, exclusive=True)

    base_cfg = FinalMethodConfig()
    base_exp = run_final_experiment(base_cfg, split="final_validation", label="exp_base", persist=True)
    best_method = base_cfg.to_dict()
    best_id = base_exp["experiment_id"]
    archive_ids = [best_id]

    for idx in range(1, 4):
        st = run_final_iteration(
            policy="diagnostic",
            iteration_index=idx,
            budget=3,
            evaluated_count=idx - 1,
            min_stop_evaluations=4,
            best_method=FinalMethodConfig(**best_method),
            best_experiment_id=best_id,
            archive_ids=archive_ids,
        )
        best_method = st["best_method"]
        best_id = st["best_experiment_id"]
        if st.get("candidate_experiment_id") and st["candidate_experiment_id"] not in archive_ids:
            archive_ids.append(st["candidate_experiment_id"])

    from ble_agent.logging import read_iterations
    summary = {
        "run_id": run_id,
        "protocol_version": "capstone-v1",
        "policy": "diagnostic",
        "budget": 3,
        "min_stop_evaluations": 4,
        "status": "in_progress",
        "completed_iterations": 0,
        "baseline_validation": base_exp["experiment_id"],
        "final_validation": best_id,
        "final_method": best_method,
        "archive_ids": archive_ids,
        "comparisons": {},
        "protocol": {
            "snapshot": manifest,
            "validation_seeds": [61001, 61002, 61003, 61004],
            "calibration_seeds": [65001, 65002, 65003, 65004],
            "holdout_id_seeds": [71001, 71002, 71003, 71004],
            "holdout_ood_seeds": [81001, 81002, 81003, 81004],
        },
    }
    summary_path = run_dir / "summary.json"
    run_final_script.recover_final_summary(summary, read_iterations())
    run_final_script.finalize_capstone_run(summary, summary_path)
    return base


def test_offline_report_and_figures_never_touch_env_local(tmp_path: Path, monkeypatch):
    base = _run_tiny_finalized_diagnostic(tmp_path, monkeypatch, run_id="tiny_pdf_run")

    # Create a tiny synthetic benchmark_summary to exercise fig5 + section 6
    bench_dir = base / "benchmarks" / "tiny_bench"
    run_summary = json.loads((base / "tiny_pdf_run" / "summary.json").read_text(encoding="utf-8"))
    sel_id_exp = json.loads((base / "tiny_pdf_run" / "experiments" / f"{run_summary['holdout_id']['selected']}.json").read_text(encoding="utf-8"))
    sel_ood_exp = json.loads((base / "tiny_pdf_run" / "experiments" / f"{run_summary['holdout_ood']['selected']}.json").read_text(encoding="utf-8"))
    nls_id_exp = json.loads((base / "tiny_pdf_run" / "experiments" / f"{run_summary['holdout_id']['midterm_nls']}.json").read_text(encoding="utf-8"))
    nls_ood_exp = json.loads((base / "tiny_pdf_run" / "experiments" / f"{run_summary['holdout_ood']['midterm_nls']}.json").read_text(encoding="utf-8"))
    bench_summary = {
        "benchmark_id": "tiny_bench",
        "budget": 3,
        "random_seeds": 2,
        "canonical_search_space_size": 1200,
        "references": {
            "midterm_nls": {"holdout_id_metrics": nls_id_exp["metrics"], "holdout_ood_metrics": nls_ood_exp["metrics"]},
        },
        "policies": {
            "diagnostic": {
                "budget": 3,
                "evaluated_count": 3,
                "accepted_count": 2,
                "validation_curve_cep90": [25.0, 14.0, 9.0, 6.0],
                "final_validation_metrics": {"cep90_m": 6.0},
                "holdout_id_metrics": sel_id_exp["metrics"],
                "holdout_ood_metrics": sel_ood_exp["metrics"],
            },
            "random": {
                "budget": 3,
                "n_seeds": 2,
                "validation_curve_median": [25.0, 20.0, 17.0, 15.0],
                "validation_curve_q25": [25.0, 18.0, 15.0, 13.0],
                "validation_curve_q75": [25.0, 22.0, 19.0, 17.0],
                "validation_cep90_stats": {"median": 15.0, "min": 13.0, "max": 17.0},
                "holdout_id_cep90_stats": {"median": 14.0, "min": 12.0, "max": 16.0},
                "holdout_ood_cep90_stats": {"median": 18.0, "min": 16.0, "max": 20.0},
                "holdout_id_failure_mean": 0.05,
                "holdout_ood_failure_mean": 0.10,
            },
        },
    }
    atomic_json(bench_dir / "benchmark_summary.json", bench_summary)

    with patch("ble_agent.runtime.load_local_config", side_effect=AssertionError("Report MUST NOT load .env.local")):
        pdf_path = build_final_report("tiny_pdf_run", benchmark_id="tiny_bench", artifact_base=base)

    assert pdf_path.exists()
    raw_pdf = pdf_path.read_bytes()
    assert raw_pdf.startswith(b"%PDF")
    assert len(raw_pdf) > 25_000

    fig_dir = base / "tiny_pdf_run" / "report" / "figures"
    for fname in (
        "fig1_ecdf_id_ood.png",
        "fig2_scenario_breakdown.png",
        "fig3_bootstrap_forest.png",
        "fig4_conformal_uq.png",
        "fig5_equal_budget_convergence.png",
    ):
        fp = fig_dir / fname
        assert fp.exists() and fp.stat().st_size > 5_000


def test_capstone_evidence_auditor_catches_freeze_order_violation(tmp_path: Path, monkeypatch):
    base = _run_tiny_finalized_diagnostic(tmp_path, monkeypatch, run_id="tiny_audit_run")
    run_dir = base / "tiny_audit_run"
    summary, _, _, warnings = _audit_capstone_evidence(run_dir, "tiny_audit_run")
    assert warnings == []

    # Push frozen_at_utc into the future -> auditor must flag holdout before freeze
    summary["frozen_at_utc"] = "2099-01-01T00:00:00+00:00"
    atomic_json(run_dir / "summary.json", summary)
    _, _, _, warnings2 = _audit_capstone_evidence(run_dir, "tiny_audit_run")
    assert any("早于冻结时间" in w for w in warnings2)


def test_truncate_words_preserves_word_boundaries_and_benchmark_alignment(tmp_path: Path, monkeypatch):
    sample = "Redescending Cauchy loss will suppress heavy positive NLOS range outliers, reducing CEP90 and failure rate"
    out = _truncate_words(sample, max_chars=75)
    assert out.endswith("...")
    assert len(out) <= 75
    # Verify last word before ellipsis is a complete token from the original sentence
    last_word = out[:-3].split()[-1]
    assert last_word in sample.split()
    assert _truncate_words("short text", max_chars=50) == "short text"
    # Never split decimal numbers like 0.375 at '.'
    dec = _truncate_words("slice_5 cep90=32.93 with temporal_std=2.08 and ambiguity_rate=0.375 extra tail", max_chars=66)
    assert not dec.endswith("=0...")

    base = _run_tiny_finalized_diagnostic(tmp_path, monkeypatch, run_id="tiny_align_run")
    run_dir = base / "tiny_align_run"
    manifest = json.loads((run_dir / "protocol" / "manifest.json").read_text(encoding="utf-8"))
    assert _audit_benchmark_alignment(run_dir, {"protocol_manifest": manifest}, "ok_bench") == []

    bad_manifest = json.loads(json.dumps(manifest))
    bad_manifest["scenario_digests"]["final_holdout_id"] = "tampered_digest"
    warns = _audit_benchmark_alignment(run_dir, {"protocol_manifest": bad_manifest}, "bad_bench")
    assert any("scenario_digests" in w for w in warns)
