"""Capstone experiment execution, strict identity checks, and deterministic acceptance."""
from __future__ import annotations

import importlib.metadata
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np

from .diagnostics import build_agent_diagnostics, compute_trial_observables
from .final_models import (
    FinalExperimentResult,
    FinalMethodConfig,
    FinalTrialResult,
    canonical_method_dict,
)
from .final_runtime import FINAL_SPLITS, freeze_final_scenarios
from .final_solvers import localize_final
from .metrics import slice_trials, summarize_trials
from .models import MethodConfig, ScenarioConfig, TrialResult
from .runtime import (
    ROOT,
    artifact_root,
    atomic_json,
    data_digest,
    generator_identity,
    validate_identifier,
)
from .simulator import simulate_observations
from .solvers import localize as localize_midterm


def load_final_scenarios(split: str) -> list[ScenarioConfig]:
    if split not in FINAL_SPLITS:
        raise ValueError(f"unsupported capstone split: {split}")
    snapshot = artifact_root() / "protocol" / f"{split}_scenarios.json"
    if (artifact_root() / "protocol" / "manifest.json").exists():
        freeze_final_scenarios([split])
    source = snapshot if snapshot.exists() else ROOT / "configs" / f"{split}_scenarios.json"
    raw = json.loads(source.read_text(encoding="utf-8"))
    return [ScenarioConfig(**item) for item in raw]


def final_experiment_path(experiment_id: str) -> Path:
    return artifact_root() / "experiments" / f"{validate_identifier(experiment_id)}.json"


def read_final_experiment(experiment_id: str) -> dict[str, Any]:
    with final_experiment_path(experiment_id).open(encoding="utf-8") as handle:
        return json.load(handle)


def expected_final_identity(split: str) -> dict[str, Any]:
    scenarios = load_final_scenarios(split)
    keys = [f"{s.name}:{s.seed}:{i}" for s in scenarios for i in range(s.trials)]
    return {
        "split": split,
        "scenario_sha256": data_digest([s.to_dict() for s in scenarios]),
        "generator": generator_identity(),
        "pair_order_sha256": data_digest(keys),
    }


def complete_final_data_identity(record: dict[str, Any]) -> bool:
    identity = record.get("data_identity")
    scenarios, keys = record.get("scenarios"), record.get("trial_keys")
    if not isinstance(identity, dict) or set(identity) != {
        "split",
        "scenario_sha256",
        "generator",
        "pair_order_sha256",
    }:
        return False
    if identity["split"] not in FINAL_SPLITS:
        return False
    if not isinstance(scenarios, list) or not scenarios or not isinstance(keys, list) or not keys:
        return False
    if not all(isinstance(k, str) for k in keys) or len(set(keys)) != len(keys):
        return False
    generator = identity["generator"]
    if not isinstance(generator, dict) or set(generator) != {"version", "numpy", "source_sha256"}:
        return False
    if not all(isinstance(generator[k], str) and generator[k] for k in ["version", "numpy"]):
        return False
    hashes = generator["source_sha256"]
    if not isinstance(hashes, dict) or set(hashes) != {"simulator.py", "calibration.py", "models.py"}:
        return False
    if not all(
        isinstance(v, str) and len(v) == 64 and all(c in "0123456789abcdef" for c in v)
        for v in hashes.values()
    ):
        return False
    return identity["scenario_sha256"] == data_digest(scenarios) and identity["pair_order_sha256"] == data_digest(keys)


def _environment_metadata() -> dict[str, Any]:
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "dependencies": {
            name: importlib.metadata.version(name)
            for name in ["numpy", "scipy", "langgraph", "pydantic"]
        },
    }


def _to_base_trial(trial: FinalTrialResult) -> TrialResult:
    return TrialResult(
        error_m=trial.error_m,
        converged=trial.converged,
        runtime_ms=trial.runtime_ms,
        mobile_true=trial.mobile_true,
        mobile_scores=trial.mobile_scores,
    )


def run_final_experiment(
    method: FinalMethodConfig,
    split: str,
    *,
    label: str | None = None,
    persist: bool = True,
) -> dict[str, Any]:
    """Run a capstone solver on a fresh capstone split with full observable diagnostics."""
    scenarios = load_final_scenarios(split)
    final_trials: list[FinalTrialResult] = []
    base_trials: list[TrialResult] = []
    rows: list[tuple[dict[str, Any], TrialResult]] = []
    trial_keys: list[str] = []
    strata: list[str] = []

    for scenario in scenarios:
        s_dict = scenario.to_dict()
        for index in range(scenario.trials):
            observations = simulate_observations(scenario, index)
            obs_inputs = observations.solver_inputs()
            started = time.perf_counter()
            solver = localize_final(obs_inputs, method)
            runtime_ms = (time.perf_counter() - started) * 1000.0
            error_m = float(np.linalg.norm(solver.estimate - observations.true_position))
            obs_diag = compute_trial_observables(obs_inputs, solver)
            mobile_scores = np.maximum(np.asarray(solver.temporal_instability, dtype=float), 0.0)

            ft = FinalTrialResult(
                stratum=scenario.name,
                error_m=error_m,
                converged=solver.converged,
                runtime_ms=runtime_ms,
                uq_scale_m=solver.local_uq_scale_m,
                estimated_bias_dbm=solver.estimated_bias_dbm,
                gdop=solver.gdop,
                condition_number=solver.condition_number,
                beacon_pca_aspect_ratio=float(obs_diag["beacon_pca_aspect_ratio"]),
                multistart_spread_m=solver.multistart_spread_m,
                reflection_selected=solver.reflection_selected,
                weight_collapse_fraction=float(obs_diag["weight_collapse_fraction"]),
                residual_median_m=float(obs_diag["residual_median_m"]),
                residual_mad_m=float(obs_diag["residual_mad_m"]),
                abs_residual_q50_m=float(obs_diag["abs_residual_q50_m"]),
                abs_residual_q90_m=float(obs_diag["abs_residual_q90_m"]),
                residual_skewness=float(obs_diag["residual_skewness"]),
                residual_kurtosis=float(obs_diag["residual_kurtosis"]),
                temporal_std_q50=float(obs_diag["temporal_std_q50"]),
                temporal_std_q90=float(obs_diag["temporal_std_q90"]),
                mobile_true=observations.mobile_mask,
                mobile_scores=mobile_scores,
            )
            bt = _to_base_trial(ft)
            final_trials.append(ft)
            base_trials.append(bt)
            rows.append((s_dict, bt))
            trial_keys.append(f"{scenario.name}:{scenario.seed}:{index}")
            strata.append(scenario.name)

    scenario_dicts = [s.to_dict() for s in scenarios]
    agent_diagnostics, slice_name_map = build_agent_diagnostics(final_trials, scenario_dicts)
    exp_id = label or f"{split}-{method.loss_family}-{uuid4().hex[:8]}"
    result = FinalExperimentResult(
        experiment_id=exp_id,
        split=split,
        method=method.to_dict(),
        method_kind="capstone",
        canonical_method=canonical_method_dict(method),
        scenarios=scenarios,
        metrics=summarize_trials(base_trials),
        slices=slice_trials(rows),
        agent_diagnostics=agent_diagnostics,
        slice_name_map=slice_name_map,
        trials=final_trials,
        environment=_environment_metadata(),
    )
    record = result.to_dict()
    record["trial_errors_m"] = [t.error_m for t in final_trials]
    record["trial_uq_scales_m"] = [t.uq_scale_m for t in final_trials]
    record["trial_estimated_bias_dbm"] = [t.estimated_bias_dbm for t in final_trials]
    record["trial_strata"] = strata
    record["trial_keys"] = trial_keys
    record["data_identity"] = {
        "split": split,
        "scenario_sha256": data_digest(scenario_dicts),
        "generator": generator_identity(),
        "pair_order_sha256": data_digest(trial_keys),
    }
    record["metric_scope"] = (
        "static 2D target localization on synthetic scenarios; helper drift is observation corruption, "
        "not target motion tracking"
    )
    if persist:
        atomic_json(final_experiment_path(exp_id), record, exclusive=True)
    return record


def run_midterm_reference_experiment(
    method: MethodConfig,
    split: str,
    *,
    label: str,
    persist: bool = True,
) -> dict[str, Any]:
    """Evaluate an unmodified midterm MethodConfig on a fresh capstone split for exact pairing."""
    scenarios = load_final_scenarios(split)
    base_trials: list[TrialResult] = []
    rows: list[tuple[dict[str, Any], TrialResult]] = []
    trial_keys: list[str] = []
    strata: list[str] = []
    uq_scales: list[float] = []

    for scenario in scenarios:
        s_dict = scenario.to_dict()
        for index in range(scenario.trials):
            observations = simulate_observations(scenario, index)
            started = time.perf_counter()
            solver = localize_midterm(observations.solver_inputs(), method)
            runtime_ms = (time.perf_counter() - started) * 1000.0
            error_m = float(np.linalg.norm(solver.estimate - observations.true_position))
            bt = TrialResult(
                error_m=error_m,
                converged=solver.converged,
                runtime_ms=runtime_ms,
                mobile_true=observations.mobile_mask,
                mobile_scores=np.maximum(np.asarray(solver.mobile_scores, dtype=float), 0.0),
            )
            base_trials.append(bt)
            rows.append((s_dict, bt))
            trial_keys.append(f"{scenario.name}:{scenario.seed}:{index}")
            strata.append(scenario.name)
            uq_scales.append(float(solver.confidence_radius_m))

    scenario_dicts = [s.to_dict() for s in scenarios]
    record = {
        "experiment_id": label,
        "split": split,
        "method_kind": "midterm_reference",
        "method": method.to_dict(),
        "canonical_method": method.to_dict(),
        "scenarios": scenario_dicts,
        "metrics": summarize_trials(base_trials),
        "slices": slice_trials(rows),
        "agent_diagnostics": {},
        "slice_name_map": {},
        "environment": _environment_metadata(),
        "trial_errors_m": [t.error_m for t in base_trials],
        "trial_uq_scales_m": uq_scales,
        "trial_strata": strata,
        "trial_keys": trial_keys,
        "data_identity": {
            "split": split,
            "scenario_sha256": data_digest(scenario_dicts),
            "generator": generator_identity(),
            "pair_order_sha256": data_digest(trial_keys),
        },
        "metric_scope": "unmodified midterm solver evaluated on fresh capstone split for paired comparison",
    }
    if persist:
        atomic_json(final_experiment_path(label), record, exclusive=True)
    return record


def load_validation_record_for_gate(experiment_id: str) -> dict[str, Any]:
    """Load full validation experiment record for internal deterministic gating only."""
    record = read_final_experiment(experiment_id)
    if record["split"] != "final_validation":
        raise ValueError("agent may only inspect final_validation experiments during tuning")
    if any(s.get("metadata_mode", "observable") == "oracle" for s in record["scenarios"]):
        raise ValueError("oracle metadata is forbidden during agent tuning")
    return {
        "experiment_id": record["experiment_id"],
        "method": record["method"],
        "canonical_method": record.get("canonical_method"),
        "data_identity": record.get("data_identity"),
        "scenarios": record["scenarios"],
        "trial_keys": record.get("trial_keys"),
        "metrics": record["metrics"],
        "clean_slices": [r for r in record["slices"] if r.get("clean")],
        "agent_diagnostics": record.get("agent_diagnostics", {}),
    }


def final_validation_summary(experiment_id: str) -> dict[str, Any]:
    """Zero-leakage, compact summary safe to send to the LLM or diagnostic policy."""
    gate_rec = load_validation_record_for_gate(experiment_id)
    return {
        "experiment_id": gate_rec["experiment_id"],
        "method": gate_rec["method"],
        "canonical_method": gate_rec["canonical_method"],
        "metrics": {
            k: round(float(v), 6) if isinstance(v, (int, float)) else v
            for k, v in gate_rec["metrics"].items()
            if k != "mobile_detection"
        },
        "diagnostics": gate_rec["agent_diagnostics"],
    }


def final_accepted_against(
    current: dict[str, Any],
    candidate: dict[str, Any],
    clean_degradation_limit: float = 0.10,
) -> tuple[bool, str]:
    """Deterministic validation acceptance gate matching midterm rigor."""
    if not complete_final_data_identity(current) or not complete_final_data_identity(candidate):
        return False, "Rejected: complete data identity/pair evidence missing or invalid."
    if current.get("data_identity") != candidate.get("data_identity"):
        return False, "Rejected: complete data identity mismatched."
    if current.get("scenarios") != candidate.get("scenarios") or current.get("trial_keys") != candidate.get("trial_keys"):
        return False, "Rejected: scenario configurations or trial pair order mismatch."
    a, b = current["metrics"], candidate["metrics"]
    if b["cep90_m"] >= a["cep90_m"]:
        return False, "Rejected: validation CEP90 did not strictly improve."
    if b["median_error_m"] > a["median_error_m"] * (1.0 + clean_degradation_limit):
        return False, "Rejected: overall median error degraded beyond 10%."
    if b.get("failure_rate_over_30m", 0.0) > a.get("failure_rate_over_30m", 0.0) + 1e-12:
        return False, "Rejected: >30m failure rate increased."
    if b.get("convergence_rate", 1.0) < a.get("convergence_rate", 1.0) - 0.05:
        return False, "Rejected: numerical success rate declined by >5 percentage points."
    ca = {s["slice"]: s for s in current.get("clean_slices", [])}
    cb = {s["slice"]: s for s in candidate.get("clean_slices", [])}
    if set(ca) != set(cb):
        return False, "Rejected: clean-slice identities do not match."
    for key, val in ca.items():
        if cb[key]["cep90_m"] > val["cep90_m"] + max(val["cep90_m"] * clean_degradation_limit, 0.25):
            return False, f"Rejected: clean-slice CEP90 degraded: {key}."
    return True, "Accepted: CEP90 strictly improved; median, failures, clean guardrail and convergence passed."
