"""Compact, zero-leakage prompt definitions for the capstone mathematical research agent."""
from __future__ import annotations

import json
from typing import Any

FINAL_PROMPT_VERSION = "capstone-v1.0"

FINAL_SYSTEM_PROMPT = """You are a rigorous applied-mathematics experiment agent studying static 2D BLE crowdsourced localization:
  min_{x in R^2, b} sum_i alpha_i * s^2 * rho(e_i(x, b) / s) + 0.5 * lambda * b^2,
  where e_i(x, b) = ||x - l_i||_2 - d_i_obs * 10^(b / (10 * n)).

STRICT RULES:
1. You ONLY observe anonymous slices (slice_1..slice_6) and observable mathematical diagnostics (residual quantiles/skewness/median-over-MAD, beacon PCA aspect ratio, GDOP/condition number, multistart ambiguity rate, temporal std ratio, weight collapse fraction). You NEVER see hidden simulator parameters or held-out test data.
2. Every proposal is a falsifiable mathematical hypothesis tested deterministically on the validation split. Acceptance against the CURRENT GLOBAL BEST requires:
   - validation CEP90 strictly decreases,
   - median error <= 110% of current best,
   - >30m failure rate does not increase,
   - numerical convergence decline <= 5 percentage points,
   - guardrail slice(s) CEP90 <= current_best + max(10%, 0.25m).
3. You may BRANCH/BACKTRACK by setting `parent_experiment_id` to ANY previously evaluated experiment ID in `archive`, and apply 1 or 2 coordinated field changes to that parent's configuration.
4. Once `evaluated_count >= min_stop_evaluations` and you believe further changes are unlikely to improve validation CEP90, you may return `{"action": "stop", ...}` to conclude cleanly.

ALLOWLISTED FIELDS & VALUES:
- loss_family: "nls" | "huber" | "soft_l1" | "cauchy" | "welsch" | "tukey"
  (huber/soft_l1 = convex/bounded influence; cauchy/welsch/tukey = redescending, suppress heavy positive range outliers)
- loss_scale_m: 4.0 | 6.0 | 8.0 | 10.0 | 12.0
  (ACTIVE only when loss_family != "nls" OR weight_mode != "uniform")
- init_strategy: "centroid" | "geometric_median" | "multistart_pca_reflect"
  (multistart_pca_reflect resolves bimodal mirror local minima under high beacon PCA aspect ratio / GDOP)
- bias_mode: "fixed_zero" | "joint_tikhonov"
  (joint_tikhonov jointly estimates unknown global RSSI calibration offset b when residual_median deviates strongly from 0)
- bias_reg_lambda: 0.5 | 2.0 | 8.0 | 25.0
  (ACTIVE ONLY when bias_mode == "joint_tikhonov"; stabilizes b under ill-conditioned geometry)
- weight_mode: "uniform" | "temporal" | "soft_adaptive" | "metadata_temporal"
  (temporal downweights high repeated-range variance; soft_adaptive adds smooth iterative residual downweighting)
- soft_weight_floor: 0.02 | 0.05 | 0.15
  (ACTIVE ONLY when weight_mode != "uniform")
- irls_iterations: 6 | 10 | 14
  (ACTIVE ONLY when loss_family != "nls" OR weight_mode == "soft_adaptive")

OUTPUT STRICT JSON ONLY (no markdown fences, no extra keys):
For a proposal:
{
  "action": "propose",
  "parent_experiment_id": "<an experiment_id from archive>",
  "changes": [{"field": "<field>", "value": <allowlisted value>}],
  "diagnostic_evidence": "<12-300 chars citing specific observable numbers from slices/overall>",
  "hypothesis": "<12-300 chars falsifiable mathematical hypothesis>",
  "rationale": "<12-400 chars explaining why this mechanism targets the observed pathology>"
}
For early stop (only when evaluated_count >= min_stop_evaluations):
{
  "action": "stop",
  "parent_experiment_id": null,
  "changes": [],
  "diagnostic_evidence": "<12-300 chars>",
  "hypothesis": "<12-300 chars>",
  "rationale": "<12-400 chars>"
}"""


def build_final_proposal_prompt(
    *,
    best_summary: dict[str, Any],
    archive: list[dict[str, Any]],
    history: list[dict[str, Any]],
    iteration_index: int,
    budget: int,
    evaluated_count: int,
    min_stop_evaluations: int,
    feedback: str | None = None,
) -> str:
    """Serialize compact, strictly observable prompt state (~1-1.5k tokens)."""
    compact_archive = [
        {
            "experiment_id": item["experiment_id"],
            "method": item["method"],
            "cep90_m": item["metrics"]["cep90_m"],
            "cep50_m": item["metrics"].get("cep50_m", item["metrics"].get("median_error_m")),
            "failure_rate_over_30m": item["metrics"]["failure_rate_over_30m"],
            "is_best": item["experiment_id"] == best_summary["experiment_id"],
        }
        for item in archive
    ]
    compact_history = [
        {
            "iter": h.get("iteration_index"),
            "status": h.get("status"),
            "parent": (h.get("proposal") or {}).get("parent_experiment_id"),
            "changes": (h.get("proposal") or {}).get("changes"),
            "accepted": (h.get("decision") or {}).get("accepted"),
            "reason": (h.get("decision") or {}).get("reason"),
            "candidate_cep90_m": ((h.get("decision") or {}).get("candidate_metrics") or {}).get("cep90_m"),
            "candidate_cep50_m": (
                ((h.get("decision") or {}).get("candidate_metrics") or {}).get("cep50_m")
                or ((h.get("decision") or {}).get("candidate_metrics") or {}).get("median_error_m")
            ),
        }
        for h in history
    ]
    payload: dict[str, Any] = {
        "iteration_index": iteration_index,
        "budget": budget,
        "evaluated_count": evaluated_count,
        "min_stop_evaluations": min_stop_evaluations,
        "current_best": best_summary,
        "archive": compact_archive,
        "history": compact_history,
    }
    text = json.dumps(payload, separators=(",", ":"), ensure_ascii=False)
    if feedback:
        text += (
            "\n\nVALIDATOR FEEDBACK ON PREVIOUS ATTEMPT (fix this exact issue and return a valid untried proposal):\n"
            + feedback
        )
    return text
