"""Equal-budget capstone benchmark comparing api (LLM Agent), zero-leakage diagnostic,
deterministic coordinate search, and multi-seed random search under identical guardrails.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from ble_agent.calibration_uq import (
    evaluate_conformal_uq,
    fit_split_conformal,
    stratified_paired_bootstrap,
)
from ble_agent.final_agent import (
    apply_final_proposal,
    enumerate_canonical_space,
    final_coordinate_proposal,
    final_diagnostic_proposal,
    sample_random_config,
)
from ble_agent.final_experiment import (
    final_accepted_against,
    run_final_experiment,
    run_midterm_reference_experiment,
)
from ble_agent.final_models import FinalMethodConfig, canonical_method_dict, canonical_method_key
from ble_agent.final_runtime import FINAL_SPLITS, configure_final_run, freeze_final_scenarios
from ble_agent.models import MethodConfig
from ble_agent.runtime import ROOT, atomic_json

BASELINE_METHOD = FinalMethodConfig()
MIDTERM_NLS = MethodConfig(name="nls")
MIDTERM_WINNER = MethodConfig(name="huber", loss_scale_m=8.0, use_temporal_weight=True)


def _gate_view(record: dict[str, Any]) -> dict[str, Any]:
    return {
        "experiment_id": record["experiment_id"],
        "method": record["method"],
        "canonical_method": record["canonical_method"],
        "data_identity": record["data_identity"],
        "scenarios": record["scenarios"],
        "trial_keys": record["trial_keys"],
        "metrics": record["metrics"],
        "clean_slices": [s for s in record["slices"] if s.get("clean")],
        "agent_diagnostics": record["agent_diagnostics"],
    }


def _agent_view(record: dict[str, Any]) -> dict[str, Any]:
    return {
        "experiment_id": record["experiment_id"],
        "method": record["method"],
        "canonical_method": record["canonical_method"],
        "metrics": {
            k: round(float(v), 6) if isinstance(v, (int, float)) else v
            for k, v in record["metrics"].items()
            if k != "mobile_detection"
        },
        "diagnostics": record["agent_diagnostics"],
    }


def _eval_cached(
    cache: dict[tuple, dict[str, Any]],
    cfg: FinalMethodConfig,
    split: str,
    label: str,
) -> dict[str, Any]:
    key = (split, cfg.canonical_key())
    if key not in cache:
        cache[key] = run_final_experiment(cfg, split, label=label, persist=False)
    return cache[key]


def _run_local_policy(
    *,
    policy: str,
    budget: int,
    base_val: dict[str, Any],
    cache: dict[tuple, dict[str, Any]],
    seed: int | None = None,
    space: list[FinalMethodConfig] | None = None,
) -> dict[str, Any]:
    """Run one deterministic or seeded policy for exactly up to `budget` evaluations."""
    best_rec = base_val
    best_cfg = BASELINE_METHOD
    archive: list[dict[str, Any]] = [_agent_view(base_val)]
    tried: set[tuple] = {BASELINE_METHOD.canonical_key()}
    curve: list[float] = [float(base_val["metrics"]["cep90_m"])]
    steps: list[dict[str, Any]] = []
    accepted_count = 0
    rng = np.random.default_rng(seed) if seed is not None else None

    for step in range(1, budget + 1):
        if policy == "random":
            assert rng is not None
            cand_cfg = sample_random_config(rng, tried, space=space)
            proposal_summary = {"action": "random_sample", "method": cand_cfg.to_dict()}
        elif policy == "diagnostic":
            prop = final_diagnostic_proposal(
                best_summary=_agent_view(best_rec),
                archive=archive,
                tried_keys=tried,
                evaluated_count=step - 1,
                min_stop_evaluations=budget + 1,  # use full budget in benchmark
            )
            cand_cfg = apply_final_proposal(best_cfg, prop)
            proposal_summary = prop.model_dump()
        elif policy == "coordinate":
            prop = final_coordinate_proposal(
                best_summary=_agent_view(best_rec),
                tried_keys=tried,
                evaluated_count=step - 1,
                min_stop_evaluations=budget + 1,
            )
            cand_cfg = apply_final_proposal(best_cfg, prop)
            proposal_summary = prop.model_dump()
        else:
            raise ValueError(f"unsupported local benchmark policy: {policy}")

        tried.add(cand_cfg.canonical_key())
        cand_rec = _eval_cached(cache, cand_cfg, "final_validation", f"bench-{policy}-{seed or 0}-{step}")
        accepted, reason = final_accepted_against(_gate_view(best_rec), _gate_view(cand_rec))
        archive.append(_agent_view(cand_rec))
        if accepted:
            accepted_count += 1
            best_rec = cand_rec
            best_cfg = cand_cfg
        curve.append(float(best_rec["metrics"]["cep90_m"]))
        steps.append({
            "step": step,
            "candidate_method": cand_cfg.to_dict(),
            "candidate_cep90_m": float(cand_rec["metrics"]["cep90_m"]),
            "candidate_cep50_m": float(cand_rec["metrics"]["median_error_m"]),
            "accepted": accepted,
            "reason": reason,
            "best_cep90_m": float(best_rec["metrics"]["cep90_m"]),
            "proposal": proposal_summary,
        })

    return {
        "policy": policy,
        "seed": seed,
        "budget": budget,
        "evaluated_count": len(steps),
        "accepted_count": accepted_count,
        "validation_curve_cep90": curve,
        "final_method": best_cfg.to_dict(),
        "final_canonical_method": canonical_method_dict(best_cfg),
        "final_validation_metrics": best_rec["metrics"],
        "steps": steps,
    }


def _import_api_run(api_run_id: str, manifest: dict[str, Any], budget: int) -> dict[str, Any]:
    run_dir = ROOT / "artifacts" / "final" / api_run_id
    summary_path = run_dir / "summary.json"
    if not summary_path.exists():
        raise RuntimeError(f"API run summary not found: {summary_path}")
    api_summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if api_summary.get("policy") != "api":
        raise RuntimeError(f"Run {api_run_id} is not an api run")
    api_snap = api_summary.get("protocol", {}).get("snapshot", {})
    if api_snap.get("scenario_digests") != manifest.get("scenario_digests"):
        raise RuntimeError("Imported API run scenario digests do not match benchmark manifest")
    if api_snap.get("generator") != manifest.get("generator"):
        raise RuntimeError("Imported API run generator identity does not match benchmark manifest")

    base_exp = json.loads((run_dir / "experiments" / f"{api_summary['baseline_validation']}.json").read_text(encoding="utf-8"))
    iter_file = run_dir / "iterations" / "agent_iterations.jsonl"
    records = [json.loads(line) for line in iter_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    best_cep90 = float(base_exp["metrics"]["cep90_m"])
    curve = [best_cep90]
    steps = []
    evaluated = 0
    for rec in records:
        if rec.get("status") != "evaluated":
            continue
        evaluated += 1
        if evaluated > budget:
            break
        dec = rec["decision"]
        cand_cep90 = float(dec["candidate_metrics"]["cep90_m"])
        if dec.get("accepted"):
            best_cep90 = cand_cep90
        curve.append(best_cep90)
        steps.append({
            "step": evaluated,
            "iteration_index": rec["iteration_index"],
            "candidate_method": rec["candidate_method"],
            "candidate_cep90_m": cand_cep90,
            "candidate_cep50_m": float(dec["candidate_metrics"]["median_error_m"]),
            "accepted": bool(dec.get("accepted")),
            "reason": dec.get("reason"),
            "best_cep90_m": best_cep90,
        })
    # Pad curve flat if agent stopped early so curve length aligns to budget+1
    while len(curve) < budget + 1:
        curve.append(best_cep90)

    final_val = json.loads((run_dir / "experiments" / f"{api_summary['final_validation']}.json").read_text(encoding="utf-8"))
    return {
        "policy": "api",
        "source_run_id": api_run_id,
        "budget": budget,
        "evaluated_count": evaluated,
        "accepted_count": int(api_summary.get("accepted_iterations", 0)),
        "stopped_early": bool(api_summary.get("stopped_early", False)),
        "validation_curve_cep90": curve,
        "final_method": api_summary["final_method"],
        "final_canonical_method": canonical_method_dict(api_summary["final_method"]),
        "final_validation_metrics": final_val["metrics"],
        "cost_accounting": api_summary.get("cost_accounting", {}),
        "steps": steps,
    }


def _evaluate_method_on_holdouts(
    cfg: FinalMethodConfig,
    cache: dict[tuple, dict[str, Any]],
    tag: str,
) -> dict[str, Any]:
    cal_rec = _eval_cached(cache, cfg, "final_calibration", f"bench-cal-{tag}")
    id_rec = _eval_cached(cache, cfg, "final_holdout_id", f"bench-id-{tag}")
    ood_rec = _eval_cached(cache, cfg, "final_holdout_ood", f"bench-ood-{tag}")
    cal_fit = fit_split_conformal(cal_rec["trial_errors_m"], cal_rec["trial_uq_scales_m"], alpha=0.10)
    uq_id = evaluate_conformal_uq(
        id_rec["trial_errors_m"], id_rec["trial_uq_scales_m"], cal_fit,
        strata=id_rec["trial_strata"], split_scope="id_exchangeable",
    )
    uq_ood = evaluate_conformal_uq(
        ood_rec["trial_errors_m"], ood_rec["trial_uq_scales_m"], cal_fit,
        strata=ood_rec["trial_strata"], split_scope="ood_distribution_shift",
    )
    return {
        "holdout_id_metrics": id_rec["metrics"],
        "holdout_ood_metrics": ood_rec["metrics"],
        "conformal_uq_id": {
            "normalized_coverage": uq_id["normalized_conformal"]["empirical_coverage"],
            "normalized_mean_radius_m": uq_id["normalized_conformal"]["mean_radius_m"],
            "raw_fisher_coverage": uq_id["raw_fisher"]["empirical_coverage"],
        },
        "conformal_uq_ood": {
            "normalized_coverage": uq_ood["normalized_conformal"]["empirical_coverage"],
            "normalized_mean_radius_m": uq_ood["normalized_conformal"]["mean_radius_m"],
            "raw_fisher_coverage": uq_ood["raw_fisher"]["empirical_coverage"],
        },
        "_id_rec": id_rec,
        "_ood_rec": ood_rec,
    }


def run_benchmark(args) -> Path:
    root = configure_final_run(args.benchmark_id, subdir="benchmarks")
    root.mkdir(parents=True, exist_ok=True)
    manifest = freeze_final_scenarios(FINAL_SPLITS)

    cache: dict[tuple, dict[str, Any]] = {}
    base_val = _eval_cached(cache, BASELINE_METHOD, "final_validation", "bench-baseline-val")
    space = enumerate_canonical_space()

    # Reference midterm baselines on fresh ID & OOD holdouts
    ref_id_nls = run_midterm_reference_experiment(MIDTERM_NLS, "final_holdout_id", label="ref-id-nls", persist=False)
    ref_id_win = run_midterm_reference_experiment(MIDTERM_WINNER, "final_holdout_id", label="ref-id-win", persist=False)
    ref_ood_nls = run_midterm_reference_experiment(MIDTERM_NLS, "final_holdout_ood", label="ref-ood-nls", persist=False)
    ref_ood_win = run_midterm_reference_experiment(MIDTERM_WINNER, "final_holdout_ood", label="ref-ood-win", persist=False)

    results: dict[str, Any] = {}
    holdout_records: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {}

    # 1. Diagnostic & Coordinate deterministic policies
    for policy in ("diagnostic", "coordinate"):
        res = _run_local_policy(policy=policy, budget=args.budget, base_val=base_val, cache=cache)
        ev = _evaluate_method_on_holdouts(FinalMethodConfig(**res["final_method"]), cache, policy)
        holdout_records[policy] = (ev.pop("_id_rec"), ev.pop("_ood_rec"))
        res.update(ev)
        results[policy] = res

    # 2. Multi-seed Random Search
    random_runs: list[dict[str, Any]] = []
    random_id_recs: list[dict[str, Any]] = []
    random_ood_recs: list[dict[str, Any]] = []
    for idx in range(args.random_seeds):
        rseed = 88001 + idx
        res = _run_local_policy(
            policy="random", budget=args.budget, base_val=base_val, cache=cache, seed=rseed, space=space
        )
        ev = _evaluate_method_on_holdouts(FinalMethodConfig(**res["final_method"]), cache, f"rand-{rseed}")
        id_r, ood_r = ev.pop("_id_rec"), ev.pop("_ood_rec")
        random_id_recs.append(id_r)
        random_ood_recs.append(ood_r)
        res.update(ev)
        random_runs.append(res)

    curves = np.asarray([r["validation_curve_cep90"] for r in random_runs], dtype=float)
    val_ceps = np.asarray([r["final_validation_metrics"]["cep90_m"] for r in random_runs], dtype=float)
    id_ceps = np.asarray([r["holdout_id_metrics"]["cep90_m"] for r in random_runs], dtype=float)
    ood_ceps = np.asarray([r["holdout_ood_metrics"]["cep90_m"] for r in random_runs], dtype=float)
    id_fails = np.asarray([r["holdout_id_metrics"]["failure_rate_over_30m"] for r in random_runs], dtype=float)
    ood_fails = np.asarray([r["holdout_ood_metrics"]["failure_rate_over_30m"] for r in random_runs], dtype=float)
    median_idx = int(np.argsort(val_ceps)[len(val_ceps) // 2])
    holdout_records["random_median_seed"] = (random_id_recs[median_idx], random_ood_recs[median_idx])

    results["random"] = {
        "policy": "random",
        "budget": args.budget,
        "n_seeds": args.random_seeds,
        "seeds": [88001 + i for i in range(args.random_seeds)],
        "canonical_search_space_size": len(space),
        "validation_curve_median": np.median(curves, axis=0).tolist(),
        "validation_curve_q25": np.percentile(curves, 25, axis=0).tolist(),
        "validation_curve_q75": np.percentile(curves, 75, axis=0).tolist(),
        "validation_cep90_stats": {
            "mean": float(np.mean(val_ceps)),
            "std": float(np.std(val_ceps)),
            "median": float(np.median(val_ceps)),
            "q25": float(np.percentile(val_ceps, 25)),
            "q75": float(np.percentile(val_ceps, 75)),
            "min": float(np.min(val_ceps)),
            "max": float(np.max(val_ceps)),
        },
        "holdout_id_cep90_stats": {
            "mean": float(np.mean(id_ceps)),
            "std": float(np.std(id_ceps)),
            "median": float(np.median(id_ceps)),
            "min": float(np.min(id_ceps)),
            "max": float(np.max(id_ceps)),
        },
        "holdout_ood_cep90_stats": {
            "mean": float(np.mean(ood_ceps)),
            "std": float(np.std(ood_ceps)),
            "median": float(np.median(ood_ceps)),
            "min": float(np.min(ood_ceps)),
            "max": float(np.max(ood_ceps)),
        },
        "holdout_id_failure_mean": float(np.mean(id_fails)),
        "holdout_ood_failure_mean": float(np.mean(ood_fails)),
        "median_seed_index": median_idx,
        "median_seed": 88001 + median_idx,
        "median_seed_method": random_runs[median_idx]["final_method"],
        "runs": [
            {
                "seed": r["seed"],
                "final_method": r["final_method"],
                "accepted_count": r["accepted_count"],
                "val_cep90_m": r["final_validation_metrics"]["cep90_m"],
                "id_cep90_m": r["holdout_id_metrics"]["cep90_m"],
                "ood_cep90_m": r["holdout_ood_metrics"]["cep90_m"],
                "validation_curve_cep90": r["validation_curve_cep90"],
            }
            for r in random_runs
        ],
    }

    # 3. Optional imported API run
    pairwise_bootstrap: dict[str, Any] = {}
    if args.import_api_run:
        api_res = _import_api_run(args.import_api_run, manifest, args.budget)
        ev = _evaluate_method_on_holdouts(FinalMethodConfig(**api_res["final_method"]), cache, "api")
        holdout_records["api"] = (ev.pop("_id_rec"), ev.pop("_ood_rec"))
        api_res.update(ev)
        results["api"] = api_res

        api_id, api_ood = holdout_records["api"]
        for offset, other in enumerate(("diagnostic", "coordinate", "random_median_seed")):
            oth_id, oth_ood = holdout_records[other]
            pairwise_bootstrap[f"api_vs_{other}_id"] = stratified_paired_bootstrap(
                oth_id["trial_errors_m"], api_id["trial_errors_m"], api_id["trial_strata"],
                seed=94001 + offset, repeats=2000,
            )
            pairwise_bootstrap[f"api_vs_{other}_ood"] = stratified_paired_bootstrap(
                oth_ood["trial_errors_m"], api_ood["trial_errors_m"], api_ood["trial_strata"],
                seed=94101 + offset, repeats=2000,
            )

    summary = {
        "benchmark_id": args.benchmark_id,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "budget": int(args.budget),
        "random_seeds": int(args.random_seeds),
        "canonical_search_space_size": len(space),
        "protocol_manifest": manifest,
        "references": {
            "midterm_nls": {
                "holdout_id_metrics": ref_id_nls["metrics"],
                "holdout_ood_metrics": ref_ood_nls["metrics"],
            },
            "midterm_winner": {
                "holdout_id_metrics": ref_id_win["metrics"],
                "holdout_ood_metrics": ref_ood_win["metrics"],
            },
        },
        "policies": results,
        "pairwise_stratified_bootstrap": pairwise_bootstrap,
    }
    out_path = root / "benchmark_summary.json"
    atomic_json(out_path, summary)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark-id", required=True)
    parser.add_argument("--budget", type=int, default=10)
    parser.add_argument("--random-seeds", type=int, default=10)
    parser.add_argument("--import-api-run", default=None, help="Existing completed capstone api run-id to include")
    args = parser.parse_args()
    if not 1 <= args.budget <= 20:
        parser.error("budget must be between 1 and 20")
    if not 1 <= args.random_seeds <= 50:
        parser.error("random-seeds must be between 1 and 50")
    out = run_benchmark(args)
    print(f"Benchmark saved to {out}")


if __name__ == "__main__":
    main()
