"""Capstone proposal schema, actionable secret-free validation, and search policies."""
from __future__ import annotations

import itertools
import json
import os
import time
from dataclasses import asdict
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from .final_models import FINAL_ALLOWED_VALUES, FinalMethodConfig, canonical_method_key
from .final_prompts import FINAL_PROMPT_VERSION, FINAL_SYSTEM_PROMPT, build_final_proposal_prompt
from .runtime import load_local_config


class ProposalValidationError(ValueError):
    """Structured local validation error with a safe, actionable message for LLM retry."""

    def __init__(self, code: str, safe_message: str):
        super().__init__(f"[{code}] {safe_message}")
        self.code = code
        self.safe_message = safe_message


class FieldChange(BaseModel):
    model_config = ConfigDict(extra="forbid")
    field: Literal[
        "loss_family",
        "loss_scale_m",
        "init_strategy",
        "bias_mode",
        "bias_reg_lambda",
        "weight_mode",
        "soft_weight_floor",
        "irls_iterations",
    ]
    value: Any

    @field_validator("value")
    @classmethod
    def ensure_allowlisted(cls, value: Any, info):
        field = info.data.get("field")
        if field in {"loss_family", "init_strategy", "bias_mode", "weight_mode"}:
            valid_type = isinstance(value, str)
        elif field == "irls_iterations":
            valid_type = type(value) is int
        else:
            valid_type = type(value) in (int, float)
        if not valid_type or field not in FINAL_ALLOWED_VALUES:
            raise ValueError(f"incorrect type for field '{field}'")
        normalized = float(value) if field in {"loss_scale_m", "bias_reg_lambda", "soft_weight_floor"} else value
        if normalized not in FINAL_ALLOWED_VALUES[field]:
            allowed = sorted(FINAL_ALLOWED_VALUES[field])
            raise ValueError(f"value for '{field}' not in allowlist {allowed}")
        return normalized


class FinalProposal(BaseModel):
    model_config = ConfigDict(extra="forbid")
    action: Literal["propose", "stop"] = "propose"
    parent_experiment_id: str | None = None
    changes: list[FieldChange] = Field(default_factory=list)
    diagnostic_evidence: str = Field(min_length=12, max_length=300)
    hypothesis: str = Field(min_length=12, max_length=300)
    rationale: str = Field(min_length=12, max_length=400)

    @model_validator(mode="after")
    def validate_action_shape(self):
        if self.action == "stop":
            if self.changes:
                raise ValueError("action='stop' requires empty changes=[]")
            if self.parent_experiment_id is not None:
                raise ValueError("action='stop' requires parent_experiment_id=null")
            return self
        if not self.parent_experiment_id:
            raise ValueError("action='propose' requires a non-null parent_experiment_id from archive")
        if not 1 <= len(self.changes) <= 2:
            raise ValueError("action='propose' requires 1 or 2 field changes")
        fields = [c.field for c in self.changes]
        if len(set(fields)) != len(fields):
            raise ValueError("changes must target distinct fields")
        return self


def validate_final_proposal(raw: dict[str, Any]) -> FinalProposal:
    if not isinstance(raw, dict):
        raise ProposalValidationError("INVALID_SCHEMA", "Response must be a single JSON object.")
    try:
        return FinalProposal.model_validate(raw)
    except ValidationError as exc:
        parts = []
        for err in exc.errors()[:3]:
            loc = ".".join(str(x) for x in err.get("loc", ())) or "root"
            msg = err.get("msg", "invalid value")
            parts.append(f"{loc}: {msg}")
        raise ProposalValidationError(
            "INVALID_SCHEMA",
            "Schema validation failed (" + "; ".join(parts) + "). Follow the exact JSON schema and length/allowlist bounds.",
        ) from None


def apply_final_proposal(parent: FinalMethodConfig, proposal: FinalProposal) -> FinalMethodConfig:
    """Apply 1-2 coordinated changes to parent config, enforcing active-field & non-noop rules."""
    if proposal.action != "propose":
        raise ProposalValidationError("INVALID_SCHEMA", "Cannot apply a stop action as a method change.")
    updated = dict(asdict(parent))
    parent_active = parent.active_fields()
    changed_fields: list[str] = []
    for change in proposal.changes:
        if change.field in parent_active and updated[change.field] == change.value:
            raise ProposalValidationError(
                "NO_OP",
                f"Field '{change.field}' is already {change.value!r} on the chosen parent_experiment_id.",
            )
        updated[change.field] = change.value
        changed_fields.append(change.field)

    candidate = FinalMethodConfig(**updated)
    active = candidate.active_fields()
    inactive = [f for f in changed_fields if f not in active]
    if inactive:
        raise ProposalValidationError(
            "INACTIVE_FIELD",
            f"Field(s) {inactive} are inactive under the resulting configuration "
            f"(loss_family={candidate.loss_family}, bias_mode={candidate.bias_mode}, weight_mode={candidate.weight_mode}). "
            f"Active fields for that configuration are {sorted(active)}.",
        )
    if canonical_method_key(candidate) == canonical_method_key(parent):
        raise ProposalValidationError(
            "NO_OP",
            "Resulting configuration is canonically identical to its parent.",
        )
    return candidate


def enumerate_canonical_space() -> list[FinalMethodConfig]:
    """Enumerate all canonically distinct valid FinalMethodConfig instances (deterministic order)."""
    seen: set[tuple] = set()
    configs: list[FinalMethodConfig] = []
    ordered_fields = [
        sorted(FINAL_ALLOWED_VALUES["loss_family"]),
        sorted(FINAL_ALLOWED_VALUES["loss_scale_m"]),
        sorted(FINAL_ALLOWED_VALUES["init_strategy"]),
        sorted(FINAL_ALLOWED_VALUES["bias_mode"]),
        sorted(FINAL_ALLOWED_VALUES["bias_reg_lambda"]),
        sorted(FINAL_ALLOWED_VALUES["weight_mode"]),
        sorted(FINAL_ALLOWED_VALUES["soft_weight_floor"]),
        sorted(FINAL_ALLOWED_VALUES["irls_iterations"]),
    ]
    for lf, ls, init_s, bm, bl, wm, floor, irls in itertools.product(*ordered_fields):
        cfg = FinalMethodConfig(
            loss_family=lf,
            loss_scale_m=float(ls),
            init_strategy=init_s,
            bias_mode=bm,
            bias_reg_lambda=float(bl),
            weight_mode=wm,
            soft_weight_floor=float(floor),
            irls_iterations=int(irls),
        )
        key = cfg.canonical_key()
        if key not in seen:
            seen.add(key)
            configs.append(cfg)
    return configs


def sample_random_config(
    rng: np.random.Generator,
    tried_keys: set[tuple],
    space: list[FinalMethodConfig] | None = None,
) -> FinalMethodConfig:
    """Uniformly sample one untried canonical FinalMethodConfig (true global Random Search)."""
    candidates = [cfg for cfg in (space or enumerate_canonical_space()) if cfg.canonical_key() not in tried_keys]
    if not candidates:
        raise RuntimeError("No untried canonical configurations remain in search space")
    idx = int(rng.integers(0, len(candidates)))
    return candidates[idx]


def final_diagnostic_proposal(
    *,
    best_summary: dict[str, Any],
    archive: list[dict[str, Any]],
    tried_keys: set[tuple],
    evaluated_count: int,
    min_stop_evaluations: int = 4,
) -> FinalProposal:
    """Zero-leakage deterministic mathematical diagnostic baseline.

    Inspects ONLY anonymized observable diagnostics in best_summary['diagnostics']
    (residual heavy-tail, skewness, PCA aspect ratio, residual median/MAD, temporal std ratio).
    Never reads scenario names or simulator latent parameters.
    """
    best_id = best_summary["experiment_id"]
    cur = FinalMethodConfig(**best_summary["method"])
    diag = best_summary["diagnostics"]
    slices = diag.get("slices", [])
    overall = diag.get("overall", {})

    max_tail = max((s.get("abs_residual_q90_over_q50", 1.0) for s in slices), default=1.0)
    min_skew = min((s.get("residual_skewness_median", 0.0) for s in slices), default=0.0)
    max_aspect = max((s.get("beacon_pca_aspect_ratio_q90", 1.0) for s in slices), default=1.0)
    max_gdop = max((s.get("gdop_q90", 1.0) for s in slices), default=1.0)
    max_bias_sig = max((s.get("abs_residual_median_over_mad", 0.0) for s in slices), default=0.0)
    max_temp_sig = max((s.get("temporal_std_q90_over_q50", 1.0) for s in slices), default=1.0)

    candidates: list[tuple[list[dict[str, Any]], str, str, str]] = []

    # 1. Heavy-tail / negative-skew residual signature -> robust / redescending M-estimator
    if cur.loss_family == "nls" and (max_tail > 2.5 or min_skew < -0.5):
        candidates.append((
            [{"field": "loss_family", "value": "huber"}, {"field": "loss_scale_m", "value": 6.0}],
            f"Observable residual heavy-tail ratio={max_tail:.2f}, min skewness={min_skew:.2f} across slices.",
            "Switching from squared loss to outer-weighted Huber M-estimation will suppress heavy positive range outliers.",
            "Convex Huber caps outlier influence while preserving global convergence before testing redescending losses.",
        ))

    # 2. High PCA aspect ratio / GDOP -> non-convex collinear mirror ambiguity -> multistart_pca_reflect
    if cur.init_strategy != "multistart_pca_reflect" and (max_aspect > 4.0 or max_gdop > 3.0):
        candidates.append((
            [{"field": "init_strategy", "value": "multistart_pca_reflect"}],
            f"Observable beacon PCA aspect ratio q90={max_aspect:.2f} and GDOP q90={max_gdop:.2f}.",
            "PCA-normal multistart with exact principal-axis mirror reflection will escape collinear mirror local minima.",
            "Near-collinear anchor geometry induces a bimodal distance objective where centroid starts fall into mirror basins.",
        ))

    # 3. Elevated temporal std ratio -> temporal reliability weighting
    if cur.weight_mode == "uniform" and max_temp_sig > 2.0:
        candidates.append((
            [{"field": "weight_mode", "value": "temporal"}, {"field": "soft_weight_floor", "value": 0.05}],
            f"Observable temporal range std q90/q50={max_temp_sig:.2f} indicates subset range instability.",
            "Adding smooth temporal stability prior weights will downweight unstable helpers without hard weight collapse.",
            "Outer weighting preserves exact M-estimation scale while damping temporally inconsistent range measurements.",
        ))

    # 4. Systematic residual median offset -> joint Tikhonov RSSI calibration bias estimation
    if cur.bias_mode == "fixed_zero" and max_bias_sig > 0.6:
        candidates.append((
            [{"field": "bias_mode", "value": "joint_tikhonov"}, {"field": "bias_reg_lambda", "value": 8.0}],
            f"Observable |residual_median|/MAD reaches {max_bias_sig:.2f}, signaling global multiplicative range bias.",
            "Jointly estimating (x, y, b) with Tikhonov regularization lambda=8.0 will remove systematic calibration shift.",
            "Moderate Tikhonov damping keeps b identifiable on surrounding geometry while preventing collinear confounding.",
        ))

    # 5. Redescending loss & scale/lambda/weight refinements
    for lf in ("welsch", "cauchy", "tukey", "soft_l1", "huber"):
        if cur.loss_family != lf:
            candidates.append((
                [{"field": "loss_family", "value": lf}],
                f"Overall tail/median={overall.get('tail_to_median_ratio', 0):.2f}, max abs_res q90/q50={max_tail:.2f}.",
                f"Testing {lf} outer-weighted M-estimation may further reduce tail CEP90 under asymmetric outliers.",
                f"Comparing redescending vs bounded-influence loss family {lf} on the same observable diagnostics.",
            ))

    if cur.bias_mode == "joint_tikhonov":
        for lam in (2.0, 0.5, 25.0, 8.0):
            if cur.bias_reg_lambda != lam:
                candidates.append((
                    [{"field": "bias_reg_lambda", "value": lam}],
                    f"Estimated bias std={overall.get('std_estimated_bias_dbm', 0):.3f} dBm, |res_med|/MAD={max_bias_sig:.2f}.",
                    f"Tuning Tikhonov regularization lambda={lam} balances bias recovery against degenerate-geometry shrinkage.",
                    f"Checking sensitivity of joint (x, y, b) estimation to regularization strength {lam} m^2/dBm^2.",
                ))

    for scale in (4.0, 6.0, 10.0, 12.0, 8.0):
        if cur.loss_scale_m != scale:
            candidates.append((
                [{"field": "loss_scale_m", "value": scale}],
                f"Overall abs_residual q50={overall.get('abs_residual_q50_m', 0):.2f}m, q90={overall.get('abs_residual_q90_m', 0):.2f}m.",
                f"Adjusting robust scale s={scale}m may better separate Gaussian core residuals from heavy-tail outliers.",
                f"Aligning loss scale s={scale}m with observed residual dispersion improves M-estimator efficiency.",
            ))

    for wm in ("soft_adaptive", "temporal", "metadata_temporal"):
        if cur.weight_mode != wm:
            candidates.append((
                [{"field": "weight_mode", "value": wm}],
                f"Temporal std q90/q50={max_temp_sig:.2f}, weight collapse={overall.get('weight_collapse_fraction', 0):.3f}.",
                f"Switching weight_mode to {wm} may better downweight inconsistent observations without collapsing geometry.",
                f"Evaluating {wm} weighting mode against current observable diagnostics.",
            ))

    for fl in (0.02, 0.15, 0.05):
        if cur.soft_weight_floor != fl:
            candidates.append((
                [{"field": "soft_weight_floor", "value": fl}],
                f"Weight collapse fraction={overall.get('weight_collapse_fraction', 0):.3f}, GDOP q90={max_gdop:.2f}.",
                f"Setting soft_weight_floor={fl} adjusts downweighting aggressiveness vs geometric stability.",
                f"Checking soft weight floor {fl} impact on validation CEP90 and clean guardrail.",
            ))

    for changes, evidence, hyp, rat in candidates:
        raw = {
            "action": "propose",
            "parent_experiment_id": best_id,
            "changes": changes,
            "diagnostic_evidence": evidence[:300],
            "hypothesis": hyp[:300],
            "rationale": rat[:400],
        }
        try:
            prop = validate_final_proposal(raw)
            cand = apply_final_proposal(cur, prop)
        except ProposalValidationError:
            continue
        if cand.canonical_key() not in tried_keys:
            return prop

    if evaluated_count >= min_stop_evaluations:
        return validate_final_proposal({
            "action": "stop",
            "parent_experiment_id": None,
            "changes": [],
            "diagnostic_evidence": f"Current best CEP90={best_summary['metrics']['cep90_m']:.4f}m across {evaluated_count} evaluations.",
            "hypothesis": "All diagnostic-guided mathematical interventions have been tested; gains have saturated.",
            "rationale": "Stopping cleanly because no untried diagnostic-priority change remains.",
        })
    raise RuntimeError("Diagnostic policy exhausted candidate list before min_stop_evaluations")


def final_coordinate_proposal(
    *,
    best_summary: dict[str, Any],
    tried_keys: set[tuple],
    evaluated_count: int,
    min_stop_evaluations: int = 4,
) -> FinalProposal:
    """Deterministic cyclic (round-robin) coordinate-search baseline under equal budget.

    Advances the starting coordinate index modulo the number of coordinates on each
    evaluation step so incumbent updates never restart the sweep at coordinate 0.
    """
    best_id = best_summary["experiment_id"]
    cur = FinalMethodConfig(**best_summary["method"])
    sweep: list[tuple[str, list[Any]]] = [
        ("loss_family", ["huber", "cauchy", "welsch", "tukey", "soft_l1", "nls"]),
        ("init_strategy", ["multistart_pca_reflect", "geometric_median", "centroid"]),
        ("bias_mode", ["joint_tikhonov", "fixed_zero"]),
        ("weight_mode", ["temporal", "soft_adaptive", "metadata_temporal", "uniform"]),
        ("loss_scale_m", [6.0, 4.0, 10.0, 12.0, 8.0]),
        ("bias_reg_lambda", [2.0, 25.0, 0.5, 8.0]),
        ("soft_weight_floor", [0.02, 0.15, 0.05]),
        ("irls_iterations", [14, 6, 10]),
    ]
    n_coords = len(sweep)
    start_idx = evaluated_count % n_coords
    for offset in range(n_coords):
        field, values = sweep[(start_idx + offset) % n_coords]
        for val in values:
            raw = {
                "action": "propose",
                "parent_experiment_id": best_id,
                "changes": [{"field": field, "value": val}],
                "diagnostic_evidence": (
                    f"Cyclic coordinate step {evaluated_count + 1} inspecting incumbent "
                    f"CEP90={best_summary['metrics']['cep90_m']:.4f}m."
                ),
                "hypothesis": f"Round-robin coordinate move {field}={val} from current best may reduce validation CEP90.",
                "rationale": "Deterministic cyclic (round-robin) one-factor-at-a-time coordinate baseline under equal budget.",
            }
            try:
                prop = validate_final_proposal(raw)
                cand = apply_final_proposal(cur, prop)
            except ProposalValidationError:
                continue
            if cand.canonical_key() not in tried_keys:
                return prop
    if evaluated_count >= min_stop_evaluations:
        return validate_final_proposal({
            "action": "stop",
            "parent_experiment_id": None,
            "changes": [],
            "diagnostic_evidence": f"Coordinate sweep exhausted local neighborhood at CEP90={best_summary['metrics']['cep90_m']:.4f}m.",
            "hypothesis": "No untried single-coordinate move remains around the current incumbent.",
            "rationale": "Stopping coordinate baseline cleanly at local optimum.",
        })
    raise RuntimeError("Coordinate policy has no untried active single-field moves")


def _extract_usage_dict(usage_obj: Any) -> dict[str, Any]:
    if usage_obj is None:
        return {}
    raw = usage_obj.model_dump() if hasattr(usage_obj, "model_dump") else dict(usage_obj)
    prompt_tokens = int(raw.get("prompt_tokens") or raw.get("input_tokens") or 0)
    completion_tokens = int(raw.get("completion_tokens") or raw.get("output_tokens") or 0)
    total_tokens = int(raw.get("total_tokens") or (prompt_tokens + completion_tokens))
    # DeepSeek / OpenAI prompt caching fields
    cached = int(raw.get("prompt_cache_hit_tokens") or 0)
    details = raw.get("prompt_tokens_details") or {}
    if isinstance(details, dict) and not cached:
        cached = int(details.get("cached_tokens") or 0)
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
        "cached_tokens": cached,
    }


def request_final_model_proposal(
    *,
    best_summary: dict[str, Any],
    archive: list[dict[str, Any]],
    history: list[dict[str, Any]],
    iteration_index: int,
    budget: int,
    evaluated_count: int,
    min_stop_evaluations: int = 4,
    feedback: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Single bounded LLM call with zero shell/file/holdout access and full trace metadata."""
    load_local_config()
    provider = os.getenv("AGENT_PROVIDER", "openai")
    model = os.getenv("AGENT_MODEL")
    if not model:
        raise RuntimeError("Set AGENT_MODEL in the explicit project configuration")
    prompt = build_final_proposal_prompt(
        best_summary=best_summary,
        archive=archive,
        history=history,
        iteration_index=iteration_index,
        budget=budget,
        evaluated_count=evaluated_count,
        min_stop_evaluations=min_stop_evaluations,
        feedback=feedback,
    )
    started = time.perf_counter()
    timeout = float(os.getenv("AGENT_TIMEOUT_SECONDS", "90"))
    if provider == "openai":
        from openai import OpenAI

        key = os.getenv("OPENAI_API_KEY")
        if not key:
            raise RuntimeError("OPENAI_API_KEY not configured")
        client = OpenAI(
            api_key=key,
            base_url=os.getenv("OPENAI_BASE_URL", "https://api.deepseek.com"),
            timeout=timeout,
            max_retries=0,
        )
        response = client.chat.completions.create(
            model=model,
            temperature=0,
            max_tokens=1000,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": FINAL_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
        )
        text = response.choices[0].message.content or ""
        finish_reason = response.choices[0].finish_reason
        usage = _extract_usage_dict(response.usage)
    elif provider == "anthropic":
        import anthropic

        if not (os.getenv("ANTHROPIC_API_KEY") or os.getenv("ANTHROPIC_AUTH_TOKEN")):
            raise RuntimeError("Anthropic credentials not configured")
        client = anthropic.Anthropic(timeout=timeout, max_retries=0)
        response = client.messages.create(
            model=model,
            max_tokens=1000,
            temperature=0,
            system=FINAL_SYSTEM_PROMPT,
            messages=[{"role": "user", "content": prompt}],
        )
        text = "".join(block.text for block in response.content if block.type == "text")
        finish_reason = response.stop_reason
        usage = _extract_usage_dict(response.usage)
    else:
        raise ValueError("AGENT_PROVIDER must be openai or anthropic")

    trace = {
        "provider": provider,
        "model": model,
        "response_id": response.id,
        "prompt_version": FINAL_PROMPT_VERSION,
        "prompt_chars": len(prompt),
        "raw_response": text,
        "finish_reason": finish_reason,
        "usage": usage,
        "inference_seconds": round(time.perf_counter() - started, 4),
    }
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = stripped.strip("`")
        if stripped.lower().startswith("json"):
            stripped = stripped[4:].strip()
    try:
        raw = json.loads(stripped)
    except json.JSONDecodeError:
        raw = {"invalid_json_response": True}
    return raw, trace
