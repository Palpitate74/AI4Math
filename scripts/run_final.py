"""Isolated capstone research-agent workflow: pre-run manifest, zero-leakage LangGraph loop,
decision-chain recovery, Split Conformal calibration, and frozen ID/OOD holdout evaluation.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ble_agent.calibration_uq import (
    evaluate_conformal_uq,
    fit_split_conformal,
    per_scenario_paired_bootstrap,
    stratified_paired_bootstrap,
)
from ble_agent.final_experiment import (
    expected_final_identity,
    final_experiment_path,
    load_final_scenarios,
    read_final_experiment,
    run_final_experiment,
    run_midterm_reference_experiment,
)
from ble_agent.final_graph import run_final_iteration
from ble_agent.final_models import FinalMethodConfig, canonical_method_dict
from ble_agent.final_runtime import FINAL_SPLITS, configure_final_run, freeze_final_scenarios
from ble_agent.logging import orphan_response_events, read_iterations
from ble_agent.metrics import paired_bootstrap
from ble_agent.models import MethodConfig
from ble_agent.runtime import atomic_json

BASELINE_METHOD = FinalMethodConfig()  # nls, centroid, fixed_zero, uniform

MIDTERM_REFERENCES: dict[str, MethodConfig] = {
    "midterm_nls": MethodConfig(name="nls"),
    "midterm_winner": MethodConfig(name="huber", loss_scale_m=8.0, use_temporal_weight=True),
}

# Descriptive mechanism ablations (NEVER exposed to the agent's search archive)
DESCRIPTIVE_ABLATIONS: dict[str, FinalMethodConfig] = {
    "ablation_huber_outer": FinalMethodConfig(
        loss_family="huber", loss_scale_m=8.0, init_strategy="centroid",
        bias_mode="fixed_zero", weight_mode="temporal",
    ),
    "ablation_welsch_outer": FinalMethodConfig(
        loss_family="welsch", loss_scale_m=6.0, init_strategy="centroid",
        bias_mode="fixed_zero", weight_mode="temporal",
    ),
    "ablation_pca_reflect": FinalMethodConfig(
        loss_family="huber", loss_scale_m=8.0, init_strategy="multistart_pca_reflect",
        bias_mode="fixed_zero", weight_mode="temporal",
    ),
    "ablation_joint_bias": FinalMethodConfig(
        loss_family="huber", loss_scale_m=8.0, init_strategy="multistart_pca_reflect",
        bias_mode="joint_tikhonov", bias_reg_lambda=8.0, weight_mode="temporal",
    ),
}


def persist_summary(path: Path, summary: dict[str, Any]) -> None:
    atomic_json(path, summary)


def aggregate_cost_accounting(records: list[dict[str, Any]]) -> dict[str, Any]:
    total_calls = 0
    total_retries = 0
    prompt_tokens = 0
    completion_tokens = 0
    cached_tokens = 0
    total_tokens = 0
    total_api_seconds = 0.0
    prompt_chars: list[int] = []
    first_try_valid = 0
    total_rounds_with_attempts = 0
    models_seen: list[str] = []

    for rec in records:
        attempts = rec.get("proposal_attempts") or []
        if attempts:
            total_rounds_with_attempts += 1
            if attempts[0].get("status") == "valid":
                first_try_valid += 1
            total_retries += max(len(attempts) - 1, 0)
        for trace in rec.get("model_traces") or []:
            total_calls += 1
            model_name = trace.get("model")
            if model_name and model_name not in models_seen:
                models_seen.append(str(model_name))
            usage = trace.get("usage") or {}
            prompt_tokens += int(usage.get("prompt_tokens") or 0)
            completion_tokens += int(usage.get("completion_tokens") or 0)
            cached_tokens += int(usage.get("cached_tokens") or 0)
            total_tokens += int(usage.get("total_tokens") or 0)
            total_api_seconds += float(trace.get("inference_seconds") or 0.0)
            if "prompt_chars" in trace:
                prompt_chars.append(int(trace["prompt_chars"]))

    return {
        "models": models_seen,
        "total_api_calls": total_calls,
        "total_validation_retries": total_retries,
        "first_attempt_valid_rate": round(first_try_valid / total_rounds_with_attempts, 4)
        if total_rounds_with_attempts
        else 0.0,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "cached_tokens": cached_tokens,
        "total_tokens": total_tokens,
        "total_api_seconds": round(total_api_seconds, 4),
        "mean_prompt_chars": round(sum(prompt_chars) / len(prompt_chars), 1) if prompt_chars else 0.0,
        "max_prompt_chars": max(prompt_chars) if prompt_chars else 0,
    }


def recover_final_summary(summary: dict[str, Any], records: list[dict[str, Any]]) -> dict[str, Any]:
    """Deterministically replay the immutable decision chain to rebuild summary state."""
    if len(records) < summary.get("completed_iterations", 0):
        raise RuntimeError("Decision audit tail missing; cannot roll back recorded capstone progress")
    best_id = summary["baseline_validation"]
    best_method = BASELINE_METHOD.to_dict()
    archive_ids = [best_id]
    evaluated = 0
    accepted_count = 0
    errors = 0
    stopped_early = False

    for index, record in enumerate(records, 1):
        if record["iteration_index"] != index:
            raise RuntimeError("Capstone decision chain iteration_index mismatch or gap")
        if record.get("input_best_experiment_id") != best_id:
            raise RuntimeError("Capstone decision chain input_best_experiment_id mismatch")
        if record["policy"] != summary["policy"]:
            raise RuntimeError("Capstone decision policy mismatch")
        status = record["status"]
        if status == "error":
            errors += 1
        elif status == "stopped":
            stopped_early = True
        elif status == "evaluated":
            evaluated += 1
            cand_id = record.get("candidate_experiment_id")
            if not cand_id:
                raise RuntimeError("Evaluated capstone decision missing candidate_experiment_id")
            if cand_id not in archive_ids:
                archive_ids.append(cand_id)
            if record["decision"].get("accepted"):
                accepted_count += 1
                best_id = cand_id
                best_method = record["candidate_method"]
        else:
            raise RuntimeError(f"Unknown capstone decision status: {status}")

    if summary.get("frozen_at_utc") and (
        summary["final_validation"] != best_id or summary["final_method"] != best_method
    ):
        raise RuntimeError("Frozen capstone selection disagrees with immutable decision chain")

    summary.update(
        completed_iterations=len(records),
        evaluated_iterations=evaluated,
        accepted_iterations=accepted_count,
        error_iterations=errors,
        stopped_early=stopped_early,
        archive_ids=archive_ids,
        final_validation=best_id,
        final_method=best_method,
        final_canonical_method=canonical_method_dict(best_method),
        cost_accounting=aggregate_cost_accounting(records),
    )
    return summary


def ensure_capstone_experiment(method: FinalMethodConfig, split: str, label: str) -> dict[str, Any]:
    """Run or verify an existing capstone experiment without overwriting."""
    if not final_experiment_path(label).exists():
        run_final_experiment(method, split, label=label, persist=True)
    record = read_final_experiment(label)
    if record.get("method") != method.to_dict() or record.get("data_identity") != expected_final_identity(split):
        raise RuntimeError(f"Existing capstone experiment {label} mismatches frozen method/data")
    scenarios = [s.to_dict() for s in load_final_scenarios(split)]
    keys = [f"{s['name']}:{s['seed']}:{i}" for s in scenarios for i in range(s["trials"])]
    if record["scenarios"] != scenarios or record.get("trial_keys") != keys or len(record["trial_errors_m"]) != len(keys):
        raise RuntimeError(f"Existing capstone experiment {label} payload mismatch")
    return record


def ensure_midterm_reference(method: MethodConfig, split: str, label: str) -> dict[str, Any]:
    """Run or verify an unmodified midterm baseline on a fresh capstone split."""
    if not final_experiment_path(label).exists():
        run_midterm_reference_experiment(method, split, label=label, persist=True)
    record = read_final_experiment(label)
    if record.get("method") != method.to_dict() or record.get("data_identity") != expected_final_identity(split):
        raise RuntimeError(f"Existing midterm reference {label} mismatches frozen method/data")
    return record


def _assert_aligned(a: dict[str, Any], b: dict[str, Any]) -> None:
    if (
        a["data_identity"] != b["data_identity"]
        or a["scenarios"] != b["scenarios"]
        or a["trial_keys"] != b["trial_keys"]
        or a["trial_strata"] != b["trial_strata"]
    ):
        raise RuntimeError("Paired bootstrap experiments do not share exact data identity / pair order")


def finalize_capstone_run(summary: dict[str, Any], path: Path) -> None:
    if summary["policy"] == "api" and summary["evaluated_iterations"] < 3:
        raise RuntimeError("Need >=3 evaluated rounds before finalizing an API capstone run")

    if not summary.get("frozen_at_utc"):
        summary["frozen_at_utc"] = datetime.now(timezone.utc).isoformat()
        summary["status"] = "finalizing"
        summary["calibration"] = {}
        summary["holdout_id"] = {}
        summary["holdout_ood"] = {}
        summary["paired_bootstrap_id"] = {}
        summary["paired_bootstrap_ood"] = {}
        summary["stratified_bootstrap_id"] = {}
        summary["stratified_bootstrap_ood"] = {}
        summary["per_scenario_bootstrap_id"] = {}
        summary["per_scenario_bootstrap_ood"] = {}
        summary["conformal_uq"] = {}
        persist_summary(path, summary)

    selected_cfg = FinalMethodConfig(**summary["final_method"])

    # 1. Dedicated post-freeze Split Conformal calibration on untouched final_calibration
    cal_selected = ensure_capstone_experiment(selected_cfg, "final_calibration", "cal-selected")
    cal_baseline = ensure_capstone_experiment(BASELINE_METHOD, "final_calibration", "cal-baseline-nls")
    summary["calibration"]["selected"] = cal_selected["experiment_id"]
    summary["calibration"]["baseline_nls"] = cal_baseline["experiment_id"]
    cal_fit_selected = fit_split_conformal(
        cal_selected["trial_errors_m"], cal_selected["trial_uq_scales_m"], alpha=0.10
    )
    cal_fit_baseline = fit_split_conformal(
        cal_baseline["trial_errors_m"], cal_baseline["trial_uq_scales_m"], alpha=0.10
    )
    summary["conformal_uq"]["calibration_fit_selected"] = cal_fit_selected
    summary["conformal_uq"]["calibration_fit_baseline_nls"] = cal_fit_baseline
    persist_summary(path, summary)

    # 2. Evaluate all frozen methods on ID and OOD holdouts (missing-only recovery)
    for split, prefix, bucket in (
        ("final_holdout_id", "holdout-id", "holdout_id"),
        ("final_holdout_ood", "holdout-ood", "holdout_ood"),
    ):
        for ref_name, ref_cfg in MIDTERM_REFERENCES.items():
            rec = ensure_midterm_reference(ref_cfg, split, f"{prefix}-{ref_name}")
            summary[bucket][ref_name] = rec["experiment_id"]
            persist_summary(path, summary)
        for abl_name, abl_cfg in DESCRIPTIVE_ABLATIONS.items():
            rec = ensure_capstone_experiment(abl_cfg, split, f"{prefix}-{abl_name}")
            summary[bucket][abl_name] = rec["experiment_id"]
            persist_summary(path, summary)
        rec_base = ensure_capstone_experiment(BASELINE_METHOD, split, f"{prefix}-capstone_nls")
        summary[bucket]["capstone_nls"] = rec_base["experiment_id"]
        rec_sel = ensure_capstone_experiment(selected_cfg, split, f"{prefix}-selected")
        summary[bucket]["selected"] = rec_sel["experiment_id"]
        persist_summary(path, summary)

    # 3. Ordinary, Stratified, and Per-Scenario Paired Bootstrap against midterm_nls and midterm_winner
    for bucket, ord_key, strat_key, persc_key, seed_base in (
        ("holdout_id", "paired_bootstrap_id", "stratified_bootstrap_id", "per_scenario_bootstrap_id", 92001),
        ("holdout_ood", "paired_bootstrap_ood", "stratified_bootstrap_ood", "per_scenario_bootstrap_ood", 93001),
    ):
        selected_rec = read_final_experiment(summary[bucket]["selected"])
        for offset, ref_name in enumerate(("midterm_nls", "midterm_winner")):
            ref_rec = read_final_experiment(summary[bucket][ref_name])
            _assert_aligned(ref_rec, selected_rec)
            comp_key = f"selected_vs_{ref_name}"
            if comp_key not in summary[ord_key]:
                summary[ord_key][comp_key] = paired_bootstrap(
                    ref_rec["trial_errors_m"], selected_rec["trial_errors_m"],
                    seed=seed_base + offset, repeats=2000,
                )
            if comp_key not in summary[strat_key]:
                summary[strat_key][comp_key] = stratified_paired_bootstrap(
                    ref_rec["trial_errors_m"], selected_rec["trial_errors_m"],
                    selected_rec["trial_strata"], seed=seed_base + 10 + offset, repeats=2000,
                )
            if comp_key not in summary[persc_key]:
                summary[persc_key][comp_key] = per_scenario_paired_bootstrap(
                    ref_rec["trial_errors_m"], selected_rec["trial_errors_m"],
                    selected_rec["trial_strata"], seed=seed_base + 100 + offset * 20, repeats=2000,
                )
        # Also compare every descriptive method vs midterm_nls under stratified bootstrap
        nls_rec = read_final_experiment(summary[bucket]["midterm_nls"])
        for idx, (name, exp_id) in enumerate(sorted(summary[bucket].items())):
            if name in {"midterm_nls", "selected"}:
                continue
            cand_rec = read_final_experiment(exp_id)
            _assert_aligned(nls_rec, cand_rec)
            key = f"{name}_vs_midterm_nls"
            if key not in summary[strat_key]:
                summary[strat_key][key] = stratified_paired_bootstrap(
                    nls_rec["trial_errors_m"], cand_rec["trial_errors_m"],
                    cand_rec["trial_strata"], seed=seed_base + 50 + idx, repeats=2000,
                )
        persist_summary(path, summary)

    # 4. Evaluate Split Conformal UQ coverage on ID (exchangeable) and OOD (shift)
    id_sel = read_final_experiment(summary["holdout_id"]["selected"])
    ood_sel = read_final_experiment(summary["holdout_ood"]["selected"])
    id_base = read_final_experiment(summary["holdout_id"]["capstone_nls"])
    ood_base = read_final_experiment(summary["holdout_ood"]["capstone_nls"])
    summary["conformal_uq"]["holdout_id_selected"] = evaluate_conformal_uq(
        id_sel["trial_errors_m"], id_sel["trial_uq_scales_m"], cal_fit_selected,
        strata=id_sel["trial_strata"], split_scope="id_exchangeable",
    )
    summary["conformal_uq"]["holdout_ood_selected"] = evaluate_conformal_uq(
        ood_sel["trial_errors_m"], ood_sel["trial_uq_scales_m"], cal_fit_selected,
        strata=ood_sel["trial_strata"], split_scope="ood_distribution_shift",
    )
    summary["conformal_uq"]["holdout_id_baseline_nls"] = evaluate_conformal_uq(
        id_base["trial_errors_m"], id_base["trial_uq_scales_m"], cal_fit_baseline,
        strata=id_base["trial_strata"], split_scope="id_exchangeable",
    )
    summary["conformal_uq"]["holdout_ood_baseline_nls"] = evaluate_conformal_uq(
        ood_base["trial_errors_m"], ood_base["trial_uq_scales_m"], cal_fit_baseline,
        strata=ood_base["trial_strata"], split_scope="ood_distribution_shift",
    )

    summary["status"] = "completed"
    persist_summary(path, summary)


def workflow(args, root: Path) -> None:
    path = root / "summary.json"
    if path.exists():
        summary = json.loads(path.read_text(encoding="utf-8"))
        if summary["policy"] != args.policy:
            raise RuntimeError("Use a different run-id for a different policy")
        if summary.get("status") == "completed":
            print("Completed frozen capstone run preserved; no model or experiment was rerun.")
            return
        if summary.get("frozen_at_utc") and not args.finalize:
            raise RuntimeError("Frozen capstone run allows --finalize recovery only, never further tuning")
        manifest = freeze_final_scenarios(FINAL_SPLITS)
        if summary["protocol"].get("snapshot") != manifest:
            raise RuntimeError("Capstone summary and pre-run protocol manifest mismatch")
    else:
        manifest = freeze_final_scenarios(FINAL_SPLITS)
        val = load_final_scenarios("final_validation")
        cal = load_final_scenarios("final_calibration")
        hid = load_final_scenarios("final_holdout_id")
        hood = load_final_scenarios("final_holdout_ood")
        summary = {
            "run_id": args.run_id,
            "protocol_version": "capstone-v1",
            "policy": args.policy,
            "budget": int(args.budget),
            "min_stop_evaluations": int(args.min_stop),
            "status": "in_progress",
            "completed_iterations": 0,
            "evaluated_iterations": 0,
            "accepted_iterations": 0,
            "error_iterations": 0,
            "stopped_early": False,
            "comparisons": {},
            "archive_ids": [],
            "final_method": BASELINE_METHOD.to_dict(),
            "final_canonical_method": canonical_method_dict(BASELINE_METHOD),
            "cost_accounting": {},
            "protocol": {
                "scope": "static 2D BLE crowdsourced localization with outer-weighted M-estimation, PCA-reflect multistart, joint Tikhonov bias estimation, and Split Conformal UQ",
                "snapshot": manifest,
                "validation_trials": sum(s.trials for s in val),
                "calibration_trials": sum(s.trials for s in cal),
                "holdout_id_trials": sum(s.trials for s in hid),
                "holdout_ood_trials": sum(s.trials for s in hood),
                "validation_seeds": [s.seed for s in val],
                "calibration_seeds": [s.seed for s in cal],
                "holdout_id_seeds": [s.seed for s in hid],
                "holdout_ood_seeds": [s.seed for s in hood],
                "zero_leakage": "Agent sees anonymized slice_1..slice_6 observable diagnostics only; no latent simulator parameters or scenario names",
                "selection": "Agent evaluated archive only; descriptive ablations are excluded from agent search archive",
                "acceptance": "CEP90 strictly improves vs global best; median <=110%; >30m failures do not increase; guardrail clean CEP90 <= best+max(10%,0.25m); convergence decline <=5pp",
                "bootstrap": "2000 stratified + ordinary paired resamples against unmodified midterm_nls and midterm_winner on fresh disjoint ID and OOD holdouts",
                "conformal_uq": "Finite-sample Split Conformal (alpha=0.10) fit on untouched final_calibration split",
            },
        }
        persist_summary(path, summary)

    # Initial baseline for the agent archive
    if "baseline_validation" not in summary:
        base_rec = ensure_capstone_experiment(BASELINE_METHOD, "final_validation", "val-baseline-nls")
        summary["baseline_validation"] = base_rec["experiment_id"]
        summary["final_validation"] = base_rec["experiment_id"]
        summary["archive_ids"] = [base_rec["experiment_id"]]
        persist_summary(path, summary)
        print(json.dumps({"baseline_validation": base_rec["metrics"]}, ensure_ascii=False))

    # Descriptive validation comparisons (NEVER added to summary["archive_ids"])
    for ref_name, ref_cfg in MIDTERM_REFERENCES.items():
        if ref_name not in summary["comparisons"]:
            rec = ensure_midterm_reference(ref_cfg, "final_validation", f"val-ref-{ref_name}")
            summary["comparisons"][ref_name] = rec["experiment_id"]
            persist_summary(path, summary)
    for abl_name, abl_cfg in DESCRIPTIVE_ABLATIONS.items():
        if abl_name not in summary["comparisons"]:
            rec = ensure_capstone_experiment(abl_cfg, "final_validation", f"val-{abl_name}")
            summary["comparisons"][abl_name] = rec["experiment_id"]
            persist_summary(path, summary)

    recover_final_summary(summary, read_iterations())
    persist_summary(path, summary)
    if orphan_response_events():
        raise RuntimeError(
            "Interrupted model response evidence preserved; reconcile manually or use a new run-id"
        )

    if not summary.get("frozen_at_utc"):
        records = read_iterations()
        if records and records[-1]["status"] == "error" and args.budget > summary["evaluated_iterations"]:
            raise RuntimeError("Run blocked after audited error; use new run-id or finalize existing selection")
        while (not summary.get("stopped_early")) and summary["evaluated_iterations"] < args.budget:
            next_iter = summary["completed_iterations"] + 1
            output = run_final_iteration(
                policy=args.policy,
                iteration_index=next_iter,
                budget=args.budget,
                evaluated_count=summary["evaluated_iterations"],
                best_method=FinalMethodConfig(**summary["final_method"]),
                best_experiment_id=summary["final_validation"],
                archive_ids=summary["archive_ids"],
                validation_split="final_validation",
                min_stop_evaluations=args.min_stop,
            )
            recover_final_summary(summary, read_iterations())
            persist_summary(path, summary)
            rec = output["record"]
            print(json.dumps({
                "iteration": next_iter,
                "status": rec["status"],
                "evaluated_iterations": summary["evaluated_iterations"],
                "proposal": rec.get("proposal"),
                "decision": rec.get("decision"),
            }, ensure_ascii=False))
            if rec["status"] == "error":
                summary["status"] = "blocked_api" if args.policy == "api" else "blocked_policy"
                persist_summary(path, summary)
                raise SystemExit("Stopped after audited error; no fallback or fabricated success")

    if args.finalize:
        finalize_capstone_run(summary, path)
    else:
        summary["status"] = "validation_completed"
        persist_summary(path, summary)

    print(json.dumps({
        "run_id": args.run_id,
        "status": summary["status"],
        "evaluated_iterations": summary["evaluated_iterations"],
        "accepted_iterations": summary["accepted_iterations"],
        "stopped_early": summary["stopped_early"],
        "final_method": summary["final_method"],
        "cost_accounting": summary["cost_accounting"],
    }, ensure_ascii=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--policy", choices=["api", "diagnostic", "coordinate"], default="api")
    parser.add_argument("--budget", type=int, default=10, help="Candidate evaluation budget (1..20)")
    parser.add_argument("--min-stop", type=int, default=4, help="Minimum evaluations before agent may stop")
    parser.add_argument("--finalize", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.budget <= 20:
        parser.error("budget must be between 1 and 20")
    if not 1 <= args.min_stop <= args.budget:
        parser.error("min-stop must be between 1 and budget")

    root = configure_final_run(args.run_id)
    root.mkdir(parents=True, exist_ok=True)
    try:
        import fcntl
    except ImportError:
        workflow(args, root)
        return
    with (root / ".run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("This capstone run is already active") from None
        workflow(args, root)


if __name__ == "__main__":
    main()
