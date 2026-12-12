"""Offline tests for capstone LangGraph agent, branching, structured retry feedback,
early stop, zero-collision data splits, manifest tamper guard, and equal-budget benchmark.
"""
from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from ble_agent.final_agent import (
    ProposalValidationError,
    apply_final_proposal,
    enumerate_canonical_space,
    validate_final_proposal,
)
from ble_agent.final_experiment import run_final_experiment
from ble_agent.final_graph import run_final_iteration
from ble_agent.final_models import FinalMethodConfig, canonical_method_key
from ble_agent.final_runtime import (
    FINAL_SPLITS,
    freeze_final_scenarios,
    validate_disjoint_rng_streams,
)
from ble_agent.models import ScenarioConfig
from ble_agent.runtime import ROOT, atomic_json, generator_identity


def test_all_four_final_config_splits_zero_collision_and_observable():
    split_scenarios = {}
    for split in FINAL_SPLITS:
        path = ROOT / "configs" / f"{split}_scenarios.json"
        assert path.exists(), f"Missing {path}"
        raw = json.loads(path.read_text(encoding="utf-8"))
        assert len(raw) == 6
        split_scenarios[split] = [ScenarioConfig(**item).to_dict() for item in raw]
    # Must raise nothing — verifies zero overlap with midterm/legacy & mod-10007 collision-free
    validate_disjoint_rng_streams(split_scenarios)

    # Inject a mod-10007 collision with midterm seed 41001 and verify rejection
    bad = {"final_validation": [dict(split_scenarios["final_validation"][0], seed=41001 + 10007)]}
    with pytest.raises(RuntimeError, match="collides mod"):
        validate_disjoint_rng_streams(bad)


def test_canonical_dedup_and_search_space_integrity():
    space = enumerate_canonical_space()
    keys = [c.canonical_key() for c in space]
    assert len(keys) == len(set(keys))
    assert len(space) > 1000

    # NLS with uniform weighting ignores loss_scale_m, bias_reg_lambda, soft_weight_floor, irls_iterations
    a = FinalMethodConfig(loss_family="nls", loss_scale_m=4.0, soft_weight_floor=0.02, irls_iterations=6)
    b = FinalMethodConfig(loss_family="nls", loss_scale_m=12.0, soft_weight_floor=0.15, irls_iterations=14)
    assert canonical_method_key(a) == canonical_method_key(b)


def test_proposal_validation_coordinated_changes_and_inactive_guard():
    base = FinalMethodConfig()
    # Coordinated 2-field change activating bias_reg_lambda together with bias_mode -> valid
    prop = validate_final_proposal({
        "action": "propose",
        "parent_experiment_id": "exp_0",
        "changes": [
            {"field": "bias_mode", "value": "joint_tikhonov"},
            {"field": "bias_reg_lambda", "value": 8.0},
        ],
        "diagnostic_evidence": "abs_residual_median_over_mad is elevated on slice_6.",
        "hypothesis": "Joint Tikhonov bias estimation removes multiplicative RSSI offset.",
        "rationale": "Activate bias_mode=joint_tikhonov with lambda=8.0 to balance bias recovery and collinear shrinkage.",
    })
    cand = apply_final_proposal(base, prop)
    assert cand.bias_mode == "joint_tikhonov"
    assert cand.bias_reg_lambda == 8.0

    # Changing bias_reg_lambda while bias_mode remains fixed_zero -> INACTIVE_FIELD
    bad_inactive = validate_final_proposal({
        "action": "propose",
        "parent_experiment_id": "exp_0",
        "changes": [{"field": "bias_reg_lambda", "value": 2.0}],
        "diagnostic_evidence": "Checking inactive field guard on baseline.",
        "hypothesis": "Should fail because bias_mode is still fixed_zero.",
        "rationale": "Validator must reject inactive parameter mutations cleanly.",
    })
    with pytest.raises(ProposalValidationError) as exc_info:
        apply_final_proposal(base, bad_inactive)
    assert exc_info.value.code == "INACTIVE_FIELD"

    # Extra unknown field or >2 changes -> INVALID_SCHEMA
    with pytest.raises(ProposalValidationError) as exc_extra:
        validate_final_proposal({
            "action": "propose",
            "parent_experiment_id": "exp_0",
            "changes": [
                {"field": "loss_family", "value": "huber"},
                {"field": "init_strategy", "value": "multistart_pca_reflect"},
                {"field": "bias_mode", "value": "joint_tikhonov"},
            ],
            "diagnostic_evidence": "Too many simultaneous mutations in one step.",
            "hypothesis": "Should fail max-2 changes constraint.",
            "rationale": "Max 2 coordinated fields per iteration.",
        })
    assert exc_extra.value.code == "INVALID_SCHEMA"


def _setup_tiny_capstone_run(tmp_path: Path, monkeypatch) -> Path:
    """Create a fast isolated capstone run directory with tiny 4-trial-per-scenario splits."""
    run_dir = tmp_path / "run_tiny"
    monkeypatch.setenv("BLE_ARTIFACT_DIR", str(run_dir))

    # Build tiny valid manifests in protocol/ directly matching tiny scenarios
    proto_dir = run_dir / "protocol"
    digests = {}
    tiny_base_seeds = {
        "final_validation": 61001,
        "final_calibration": 65001,
        "final_holdout_id": 71001,
        "final_holdout_ood": 81001,
    }
    for split, s0 in tiny_base_seeds.items():
        items = [
            ScenarioConfig(name="clean_15", seed=s0, trials=4, beacon_count=10).to_dict(),
            ScenarioConfig(name="nlos_10", seed=s0 + 1, trials=4, beacon_count=10, outlier_rate=0.35).to_dict(),
            ScenarioConfig(name="collinear_15", seed=s0 + 2, trials=4, beacon_count=10, layout="collinear").to_dict(),
            ScenarioConfig(name="calibration_15", seed=s0 + 3, trials=4, beacon_count=10, calibration_bias=3.0).to_dict(),
        ]
        atomic_json(proto_dir / f"{split}_scenarios.json", items, exclusive=True)
        from ble_agent.runtime import data_digest
        digests[split] = data_digest(items)

    from ble_agent.final_runtime import final_execution_identity
    atomic_json(
        proto_dir / "manifest.json",
        {
            "provenance": "pre_run_snapshot",
            "protocol_version": "capstone-v1",
            "created_at_utc": "2026-12-12T00:00:00+00:00",
            "scenario_digests": digests,
            "generator": generator_identity(),
            "execution": final_execution_identity(),
        },
        exclusive=True,
    )
    return run_dir


def test_langgraph_agent_retry_feedback_branching_and_early_stop(tmp_path: Path, monkeypatch):
    _setup_tiny_capstone_run(tmp_path, monkeypatch)
    base_cfg = FinalMethodConfig()
    base_exp = run_final_experiment(base_cfg, split="final_validation", label="exp_base", persist=True)

    # Mock API call sequence:
    # Iter 1, attempt 1: returns INACTIVE_FIELD (bias_reg_lambda while fixed_zero)
    # Iter 1, attempt 2: sees sanitized feedback mentioning INACTIVE_FIELD and fixes with coordinated 2-field proposal!
    seen_feedbacks: list[str | None] = []
    responses = [
        {
            "action": "propose",
            "parent_experiment_id": "exp_base",
            "changes": [{"field": "bias_reg_lambda", "value": 2.0}],
            "diagnostic_evidence": "High residual median offset detected on slice_4.",
            "hypothesis": "Adjusting bias regularization will correct range scale.",
            "rationale": "Intentionally invalid inactive field to test retry feedback.",
        },
        {
            "action": "propose",
            "parent_experiment_id": "exp_base",
            "changes": [
                {"field": "loss_family", "value": "welsch"},
                {"field": "init_strategy", "value": "multistart_pca_reflect"},
            ],
            "diagnostic_evidence": "High heavy-tail ratio and PCA aspect ratio > 15 on slice_3.",
            "hypothesis": "Redescending Welsch + PCA-reflect resolves NLOS outliers and mirror basins.",
            "rationale": "Coordinated 2-field intervention on verified active fields.",
        },
    ]

    def fake_api(**kwargs):
        seen_feedbacks.append(kwargs.get("feedback"))
        idx = len(seen_feedbacks) - 1
        raw = responses[idx]
        trace = {
            "provider": "openai_compatible",
            "model": "mock-deepseek",
            "prompt_version": "capstone-v1.0",
            "response_id": f"resp_mock_{idx}",
            "raw_response": json.dumps(raw),
            "usage": {"prompt_tokens": 500, "completion_tokens": 120, "total_tokens": 620, "cached_tokens": 0},
            "prompt_chars": 3200,
            "inference_seconds": 0.05,
        }
        return raw, trace

    with patch("ble_agent.final_graph.request_final_model_proposal", side_effect=fake_api):
        state1 = run_final_iteration(
            policy="api",
            iteration_index=1,
            budget=6,
            evaluated_count=0,
            min_stop_evaluations=2,
            best_method=base_cfg,
            best_experiment_id=base_exp["experiment_id"],
            archive_ids=[base_exp["experiment_id"]],
        )

    assert len(seen_feedbacks) == 2
    assert seen_feedbacks[0] is None
    assert seen_feedbacks[1] is not None and "INACTIVE_FIELD" in seen_feedbacks[1]
    assert state1["record"]["status"] == "evaluated"
    assert state1["candidate_method"]["loss_family"] == "welsch"
    assert state1["candidate_method"]["init_strategy"] == "multistart_pca_reflect"

    # Now test branching from non-best parent (exp_base) AND premature stop rejection -> valid stop once evaluated_count >= min_stop
    archive_ids = [base_exp["experiment_id"], state1["candidate_experiment_id"]]
    stop_payload = {
        "action": "stop",
        "parent_experiment_id": None,
        "changes": [],
        "diagnostic_evidence": "All failure modes addressed with near-zero tail error.",
        "hypothesis": "Further iterations will yield diminishing validation gains.",
        "rationale": "Terminate early once minimum evaluation guardrail is met.",
    }
    branch_payload = {
        "action": "propose",
        "parent_experiment_id": "exp_base",
        "changes": [{"field": "bias_mode", "value": "joint_tikhonov"}],
        "diagnostic_evidence": "Testing independent branch directly from baseline.",
        "hypothesis": "Joint bias alone isolates calibration gain.",
        "rationale": "Explicit non-greedy branching from exp_base.",
    }
    call_idx = {"n": 0}

    def fake_api_branch(**kwargs):
        call_idx["n"] += 1
        raw = stop_payload if call_idx["n"] == 1 else branch_payload
        trace = {
            "provider": "openai_compatible",
            "model": "mock-deepseek",
            "prompt_version": "capstone-v1.0",
            "response_id": f"resp_branch_{call_idx['n']}",
            "raw_response": json.dumps(raw),
            "usage": {"prompt_tokens": 520, "completion_tokens": 100, "total_tokens": 620, "cached_tokens": 0},
            "prompt_chars": 3400,
            "inference_seconds": 0.04,
        }
        return raw, trace

    with patch("ble_agent.final_graph.request_final_model_proposal", side_effect=fake_api_branch):
        state2 = run_final_iteration(
            policy="api",
            iteration_index=2,
            budget=6,
            evaluated_count=1,
            min_stop_evaluations=2,
            best_method=FinalMethodConfig(**state1["best_method"]),
            best_experiment_id=state1["best_experiment_id"],
            archive_ids=archive_ids,
        )
    # Attempt 1 (stop at evaluated_count=1 < 2) must be rejected; Attempt 2 (branch from exp_base) succeeds!
    assert state2["record"]["status"] == "evaluated"
    assert state2["proposal"]["parent_experiment_id"] == "exp_base"
    assert state2["record"]["proposal_attempts"][0]["error_code"] == "PREMATURE_STOP"

    # Once evaluated_count >= min_stop_evaluations (2 >= 2), stop succeeds cleanly
    def fake_api_stop(**kwargs):
        return stop_payload, {
            "provider": "openai_compatible",
            "model": "mock-deepseek",
            "prompt_version": "capstone-v1.0",
            "response_id": "resp_stop_ok",
            "raw_response": json.dumps(stop_payload),
            "usage": {"prompt_tokens": 510, "completion_tokens": 90, "total_tokens": 600, "cached_tokens": 0},
            "prompt_chars": 3300,
            "inference_seconds": 0.03,
        }

    with patch("ble_agent.final_graph.request_final_model_proposal", side_effect=fake_api_stop):
        state3 = run_final_iteration(
            policy="api",
            iteration_index=3,
            budget=6,
            evaluated_count=2,
            min_stop_evaluations=2,
            best_method=FinalMethodConfig(**state2["best_method"]),
            best_experiment_id=state2["best_experiment_id"],
            archive_ids=archive_ids + [state2["candidate_experiment_id"]],
        )
    assert state3["stopped"] is True
    assert state3["record"]["status"] == "stopped"


def test_manifest_tamper_rejected(tmp_path: Path, monkeypatch):
    run_dir = _setup_tiny_capstone_run(tmp_path, monkeypatch)
    # Tamper with frozen validation snapshot
    snap = run_dir / "protocol" / "final_validation_scenarios.json"
    data = json.loads(snap.read_text(encoding="utf-8"))
    data[0]["trials"] = 99
    snap.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(RuntimeError, match="tampered"):
        freeze_final_scenarios(["final_validation"])


def test_equal_budget_benchmark_local_policies_and_random_seeds(tmp_path: Path, monkeypatch):
    import sys

    sys.path.insert(0, str(ROOT / "scripts"))
    import run_final_benchmark as bench_script

    _setup_tiny_capstone_run(tmp_path, monkeypatch)
    base_val = run_final_experiment(FinalMethodConfig(), "final_validation", label="b-base", persist=False)
    cache: dict = {}
    space = enumerate_canonical_space()

    res_diag = bench_script._run_local_policy(
        policy="diagnostic", budget=3, base_val=base_val, cache=cache
    )
    res_coord = bench_script._run_local_policy(
        policy="coordinate", budget=3, base_val=base_val, cache=cache
    )
    res_rand = bench_script._run_local_policy(
        policy="random", budget=3, base_val=base_val, cache=cache, seed=88001, space=space
    )
    for res in (res_diag, res_coord, res_rand):
        assert res["evaluated_count"] == 3
        assert len(res["validation_curve_cep90"]) == 4
        # Best-so-far CEP90 curve must be monotone non-increasing
        assert all(
            res["validation_curve_cep90"][i + 1] <= res["validation_curve_cep90"][i] + 1e-12
            for i in range(3)
        )


def test_coordinate_proposal_round_robin_across_incumbent_updates():
    """Cyclic coordinate search must advance across coordinates even when incumbent updates."""
    from ble_agent.final_agent import final_coordinate_proposal

    cur = FinalMethodConfig()
    tried = {cur.canonical_key()}
    touched_fields: list[str] = []
    for step in range(6):
        summary = {
            "experiment_id": f"exp_{step}",
            "method": cur.to_dict(),
            "metrics": {"cep90_m": 25.0 - step},
        }
        prop = final_coordinate_proposal(
            best_summary=summary,
            tried_keys=tried,
            evaluated_count=step,
            min_stop_evaluations=10,
        )
        assert prop.action == "propose" and len(prop.changes) == 1
        field = prop.changes[0].field
        touched_fields.append(field)
        cand = apply_final_proposal(cur, prop)
        tried.add(cand.canonical_key())
        # Simulate accepting every move: coordinate search must NOT restart at loss_family
        cur = cand

    assert {"loss_family", "init_strategy", "bias_mode", "weight_mode"}.issubset(set(touched_fields))
    assert touched_fields[:4] == ["loss_family", "init_strategy", "bias_mode", "weight_mode"]


