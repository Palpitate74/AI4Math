"""Zero-leakage observable mathematical diagnostics for the capstone research agent.

Strips all latent simulator parameters (outlier_rate, mobile_rate, calibration_bias,
layout, scenario names) so the agent reasons strictly from observable numerical,
statistical, and geometric evidence.
"""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Any

import numpy as np

from .final_models import FinalSolverResult, FinalTrialResult
from .final_solvers import beacon_pca_axes
from .models import SolverObservations

# Keys that MUST NEVER appear in agent-facing diagnostic payloads
FORBIDDEN_AGENT_KEYS: set[str] = {
    "outlier_rate",
    "outlier_bias_m",
    "mobile_rate",
    "mobile_drift_m",
    "calibration_bias",
    "layout",
    "metadata_mode",
    "position_noise_std_m",
    "noise_std_m",
    "scenario_name",
    "trial_keys",
    "scenarios",
}

FORBIDDEN_SCENARIO_TOKENS: tuple[str, ...] = (
    "clean",
    "nlos",
    "helper_drift",
    "clustered",
    "collinear",
    "calibration",
    "ood_",
)


def _skewness_kurtosis(values: np.ndarray) -> tuple[float, float]:
    arr = np.asarray(values, dtype=float)
    if arr.size < 3:
        return 0.0, 0.0
    mean = float(np.mean(arr))
    centered = arr - mean
    m2 = float(np.mean(centered ** 2))
    if m2 <= 1e-12:
        return 0.0, 0.0
    m3 = float(np.mean(centered ** 3))
    m4 = float(np.mean(centered ** 4))
    skew = m3 / (m2 ** 1.5)
    excess_kurt = (m4 / (m2 * m2)) - 3.0
    return float(skew), float(excess_kurt)


def _spearman_corr(x: np.ndarray, y: np.ndarray) -> float:
    if x.size < 3 or float(np.std(x)) <= 1e-12 or float(np.std(y)) <= 1e-12:
        return 0.0
    rx = np.argsort(np.argsort(x)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    corr = float(np.corrcoef(rx, ry)[0, 1])
    return 0.0 if not math.isfinite(corr) else corr


def compute_trial_observables(
    observations: SolverObservations,
    solver_result: FinalSolverResult,
) -> dict[str, float | bool]:
    """Compute purely observable mathematical diagnostics for a single trial."""
    _, _, _, aspect_ratio = beacon_pca_axes(observations.reported_positions)
    res = np.asarray(solver_result.residuals, dtype=float)
    abs_res = np.abs(res)
    res_med = float(np.median(res))
    res_mad = float(np.median(np.abs(res - res_med)))
    abs_q50 = float(np.percentile(abs_res, 50))
    abs_q90 = float(np.percentile(abs_res, 90))
    skew, kurt = _skewness_kurtosis(res)

    temporal = np.asarray(observations.temporal_ranges_m, dtype=float)
    if temporal.shape[0] > 1:
        t_std = np.std(temporal, axis=0)
        t_q50 = float(np.percentile(t_std, 50))
        t_q90 = float(np.percentile(t_std, 90))
    else:
        t_q50 = 0.0
        t_q90 = 0.0

    weights = np.asarray(solver_result.weights, dtype=float)
    collapse_frac = float(np.mean(weights < 0.05))
    return {
        "beacon_pca_aspect_ratio": float(aspect_ratio),
        "weight_collapse_fraction": collapse_frac,
        "residual_median_m": res_med,
        "residual_mad_m": res_mad,
        "abs_residual_q50_m": abs_q50,
        "abs_residual_q90_m": abs_q90,
        "residual_skewness": skew,
        "residual_kurtosis": kurt,
        "temporal_std_q50": t_q50,
        "temporal_std_q90": t_q90,
    }


def _aggregate_observable_group(trials: list[FinalTrialResult]) -> dict[str, Any]:
    errors = np.asarray([t.error_m for t in trials], dtype=float)
    uq_scales = np.asarray([t.uq_scale_m for t in trials], dtype=float)
    conv = np.asarray([float(t.converged) for t in trials], dtype=float)
    gdop = np.asarray([t.gdop for t in trials], dtype=float)
    cond = np.asarray([t.condition_number for t in trials], dtype=float)
    aspect = np.asarray([t.beacon_pca_aspect_ratio for t in trials], dtype=float)
    spread = np.asarray([t.multistart_spread_m for t in trials], dtype=float)
    refl = np.asarray([float(t.reflection_selected) for t in trials], dtype=float)
    w_col = np.asarray([t.weight_collapse_fraction for t in trials], dtype=float)
    r_med = np.asarray([t.residual_median_m for t in trials], dtype=float)
    r_mad = np.asarray([t.residual_mad_m for t in trials], dtype=float)
    abs_q50 = np.asarray([t.abs_residual_q50_m for t in trials], dtype=float)
    abs_q90 = np.asarray([t.abs_residual_q90_m for t in trials], dtype=float)
    skew = np.asarray([t.residual_skewness for t in trials], dtype=float)
    kurt = np.asarray([t.residual_kurtosis for t in trials], dtype=float)
    t_q50 = np.asarray([t.temporal_std_q50 for t in trials], dtype=float)
    t_q90 = np.asarray([t.temporal_std_q90 for t in trials], dtype=float)
    est_b = np.asarray([t.estimated_bias_dbm for t in trials], dtype=float)

    cep50 = float(np.percentile(errors, 50))
    cep90 = float(np.percentile(errors, 90))
    mean_err = float(np.mean(errors))
    fail30 = float(np.mean(errors > 30.0))
    raw_factor = math.sqrt(-math.log(0.10))
    raw_cov = float(np.mean(errors <= raw_factor * np.maximum(uq_scales, 0.25)))

    med_res_med = float(np.median(r_med))
    med_res_mad = float(np.median(r_mad))
    med_abs_q50 = float(np.median(abs_q50))
    med_abs_q90 = float(np.median(abs_q90))
    med_t_q50 = float(np.median(t_q50))
    med_t_q90 = float(np.median(t_q90))

    return {
        "n_trials": len(trials),
        "cep50_m": round(cep50, 4),
        "cep90_m": round(cep90, 4),
        "mean_error_m": round(mean_err, 4),
        "failure_rate_over_30m": round(fail30, 6),
        "convergence_rate": round(float(np.mean(conv)), 4),
        "tail_to_median_ratio": round(cep90 / max(cep50, 0.05), 3),
        "residual_median_m": round(med_res_med, 4),
        "abs_residual_median_over_mad": round(abs(med_res_med) / max(med_res_mad, 0.1), 3),
        "abs_residual_q50_m": round(med_abs_q50, 4),
        "abs_residual_q90_m": round(med_abs_q90, 4),
        "abs_residual_q90_over_q50": round(med_abs_q90 / max(med_abs_q50, 0.1), 3),
        "residual_skewness_median": round(float(np.median(skew)), 3),
        "residual_kurtosis_median": round(float(np.median(kurt)), 3),
        "beacon_pca_aspect_ratio_q90": round(float(np.percentile(aspect, 90)), 3),
        "gdop_median": round(float(np.median(gdop)), 3),
        "gdop_q90": round(float(np.percentile(gdop, 90)), 3),
        "condition_number_q90": round(float(np.percentile(cond, 90)), 3),
        "multistart_ambiguity_rate": round(float(np.mean(spread > 5.0)), 4),
        "reflection_selected_rate": round(float(np.mean(refl)), 4),
        "temporal_std_q90_over_q50": round(med_t_q90 / max(med_t_q50, 0.1), 3),
        "weight_collapse_fraction": round(float(np.mean(w_col)), 4),
        "mean_estimated_bias_dbm": round(float(np.mean(est_b)), 4),
        "std_estimated_bias_dbm": round(float(np.std(est_b)), 4),
        "raw_fisher_coverage_90": round(raw_cov, 4),
        "error_scale_spearman": round(_spearman_corr(errors, uq_scales), 4),
    }


def build_agent_diagnostics(
    trials: list[FinalTrialResult],
    scenarios: list[dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, str]]:
    """Build anonymized, zero-leakage mathematical diagnostics + audit slice name map."""
    if not trials:
        raise ValueError("build_agent_diagnostics requires nonempty trials")
    by_stratum: dict[str, list[FinalTrialResult]] = defaultdict(list)
    for t in trials:
        by_stratum[t.stratum].append(t)

    # Deterministic scenario order as declared in split config
    ordered_names = [str(s["name"]) for s in scenarios]
    clean_by_name = {
        str(s["name"]): bool(
            s.get("outlier_rate", 0.0) == 0.0
            and s.get("mobile_rate", 0.0) == 0.0
            and s.get("calibration_bias", 0.0) == 0.0
        )
        for s in scenarios
    }
    slice_name_map: dict[str, str] = {}
    anon_slices: list[dict[str, Any]] = []
    for idx, real_name in enumerate(ordered_names, 1):
        anon_id = f"slice_{idx}"
        slice_name_map[anon_id] = real_name
        group = by_stratum.get(real_name, [])
        if not group:
            continue
        agg = _aggregate_observable_group(group)
        anon_slices.append({
            "slice_id": anon_id,
            "is_guardrail_slice": clean_by_name.get(real_name, False),
            **agg,
        })

    worst_slices = sorted(anon_slices, key=lambda s: s["cep90_m"], reverse=True)[:3]
    guardrail_slices = [s for s in anon_slices if s["is_guardrail_slice"]]
    diagnostics = {
        "residual_sign_convention": "e_i = ||x_hat - l_i||_2 - d_i_corrected (negative skew implies positive NLOS range outliers; nonzero residual median implies global scale/bias mismatch)",
        "overall": _aggregate_observable_group(trials),
        "slices": anon_slices,
        "worst_slices": [
            {k: s[k] for k in (
                "slice_id", "cep50_m", "cep90_m", "failure_rate_over_30m",
                "residual_median_m", "abs_residual_median_over_mad",
                "abs_residual_q90_over_q50", "residual_skewness_median",
                "beacon_pca_aspect_ratio_q90", "gdop_q90",
                "temporal_std_q90_over_q50", "multistart_ambiguity_rate",
            )}
            for s in worst_slices
        ],
        "guardrail_slices": [
            {"slice_id": s["slice_id"], "cep50_m": s["cep50_m"], "cep90_m": s["cep90_m"]}
            for s in guardrail_slices
        ],
    }
    return diagnostics, slice_name_map


def assert_zero_leakage(payload: Any, *, _parent_key: str | None = None) -> None:
    """Recursively verify that no forbidden simulator latent keys or real scenario names appear."""
    if isinstance(payload, dict):
        for key, value in payload.items():
            if key in FORBIDDEN_AGENT_KEYS:
                raise AssertionError(f"Forbidden latent key leaked into agent payload: {key}")
            assert_zero_leakage(value, _parent_key=str(key))
    elif isinstance(payload, list):
        for item in payload:
            assert_zero_leakage(item, _parent_key=_parent_key)
    elif isinstance(payload, str):
        if _parent_key == "residual_sign_convention":
            return
        lowered = payload.lower()
        for token in FORBIDDEN_SCENARIO_TOKENS:
            if token in lowered:
                raise AssertionError(f"Forbidden scenario name token leaked: {token} in {payload}")
