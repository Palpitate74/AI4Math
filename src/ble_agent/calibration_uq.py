"""Finite-sample Split Conformal UQ calibration and stratified paired bootstrap."""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Any

import numpy as np

from .metrics import paired_bootstrap

# sqrt(chi2_2(0.90) / 2) = sqrt(-ln(0.10)) for 2D isotropic Gaussian coverage baseline
_CHI2_2D_90_FACTOR = math.sqrt(-math.log(0.10))


def _finite_1d(values, name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"{name} must be a nonempty 1D array")
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} must contain only finite values")
    return arr


def conformal_quantile(scores: np.ndarray, alpha: float = 0.10) -> float:
    """Exact finite-sample split conformal quantile at order statistic ceil((n+1)(1-alpha))."""
    arr = _finite_1d(scores, "conformal scores")
    if not np.isfinite(alpha) or not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")
    n = arr.size
    k = min(max(int(math.ceil((n + 1) * (1.0 - alpha))), 1), n)
    sorted_scores = np.sort(arr)
    return float(sorted_scores[k - 1])


def wilson_interval(successes: int, total: int, z: float = 1.959963984540054) -> list[float]:
    """Wilson score 95% confidence interval for empirical coverage proportion."""
    if total <= 0:
        raise ValueError("total must be positive")
    if successes < 0 or successes > total:
        raise ValueError("successes must be in [0, total]")
    p = successes / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p)) / total + (z * z) / (4.0 * total * total))
    return [float(max(0.0, center - half)), float(min(1.0, center + half))]


def fit_split_conformal(
    cal_errors_m,
    cal_scales_m,
    *,
    alpha: float = 0.10,
    min_scale_m: float = 0.25,
) -> dict[str, Any]:
    """Fit constant and Fisher-normalized split conformal calibration quantiles."""
    errors = _finite_1d(cal_errors_m, "calibration errors")
    scales = _finite_1d(cal_scales_m, "calibration UQ scales")
    if errors.shape != scales.shape:
        raise ValueError("calibration errors and scales must have matching length")
    if np.any(errors < 0) or np.any(scales < 0):
        raise ValueError("calibration errors and scales must be nonnegative")
    if not np.isfinite(min_scale_m) or min_scale_m <= 0:
        raise ValueError("min_scale_m must be positive")

    eff_scales = np.maximum(scales, min_scale_m)
    norm_scores = errors / eff_scales
    q_const = conformal_quantile(errors, alpha=alpha)
    q_norm = conformal_quantile(norm_scores, alpha=alpha)
    n = int(errors.size)
    return {
        "alpha": float(alpha),
        "nominal_coverage": float(1.0 - alpha),
        "n_calibration": n,
        "min_scale_m": float(min_scale_m),
        "raw_fisher_factor": float(_CHI2_2D_90_FACTOR if abs(alpha - 0.10) < 1e-12 else math.sqrt(-math.log(alpha))),
        "constant_radius_m": q_const,
        "normalized_multiplier": q_norm,
        "finite_sample_bounds": [float(1.0 - alpha), float(min(1.0, 1.0 - alpha + 1.0 / (n + 1)))],
    }


def _summarize_radii(errors: np.ndarray, radii: np.ndarray, strata: list[str] | None) -> dict[str, Any]:
    covered = errors <= radii
    n = int(errors.size)
    hits = int(np.sum(covered))
    result: dict[str, Any] = {
        "n_trials": n,
        "empirical_coverage": float(hits / n),
        "coverage_wilson_ci95": wilson_interval(hits, n),
        "mean_radius_m": float(np.mean(radii)),
        "median_radius_m": float(np.median(radii)),
        "p90_radius_m": float(np.percentile(radii, 90)),
    }
    if strata is not None:
        by_stratum: dict[str, list[int]] = defaultdict(list)
        for idx, name in enumerate(strata):
            by_stratum[name].append(idx)
        per_slice = {}
        for name, indices in sorted(by_stratum.items()):
            idx_arr = np.asarray(indices, dtype=int)
            e_s = errors[idx_arr]
            r_s = radii[idx_arr]
            h_s = int(np.sum(e_s <= r_s))
            per_slice[name] = {
                "n_trials": int(idx_arr.size),
                "empirical_coverage": float(h_s / idx_arr.size),
                "coverage_wilson_ci95": wilson_interval(h_s, int(idx_arr.size)),
                "mean_radius_m": float(np.mean(r_s)),
                "median_radius_m": float(np.median(r_s)),
            }
        result["by_scenario"] = per_slice
    return result


def evaluate_conformal_uq(
    test_errors_m,
    test_scales_m,
    calibration: dict[str, Any],
    *,
    strata: list[str] | None = None,
    split_scope: str = "id_exchangeable",
) -> dict[str, Any]:
    """Evaluate raw Fisher, constant conformal, and Fisher-normalized conformal UQ."""
    errors = _finite_1d(test_errors_m, "test errors")
    scales = _finite_1d(test_scales_m, "test UQ scales")
    if errors.shape != scales.shape:
        raise ValueError("test errors and scales must have matching length")
    if strata is not None and len(strata) != errors.size:
        raise ValueError("strata length must match test errors")
    if np.any(errors < 0) or np.any(scales < 0):
        raise ValueError("test errors and scales must be nonnegative")

    min_scale = float(calibration["min_scale_m"])
    eff_scales = np.maximum(scales, min_scale)
    radii_raw = float(calibration["raw_fisher_factor"]) * eff_scales
    radii_const = np.full(errors.size, float(calibration["constant_radius_m"]), dtype=float)
    radii_norm = float(calibration["normalized_multiplier"]) * eff_scales

    nominal = float(calibration["nominal_coverage"])
    norm_summary = _summarize_radii(errors, radii_norm, strata)
    return {
        "split_scope": split_scope,
        "nominal_coverage": nominal,
        "coverage_shift_normalized": float(norm_summary["empirical_coverage"] - nominal),
        "raw_fisher": _summarize_radii(errors, radii_raw, strata),
        "constant_conformal": _summarize_radii(errors, radii_const, strata),
        "normalized_conformal": norm_summary,
    }


def stratified_paired_bootstrap(
    baseline_errors,
    candidate_errors,
    strata: list[str],
    *,
    seed: int = 92001,
    repeats: int = 2000,
) -> dict[str, Any]:
    """Stratified paired percentile bootstrap resampling independently within each scenario."""
    baseline = _finite_1d(baseline_errors, "baseline errors")
    candidate = _finite_1d(candidate_errors, "candidate errors")
    if baseline.shape != candidate.shape or len(strata) != baseline.size:
        raise ValueError("baseline, candidate, and strata must have matching 1D lengths")
    if np.any(baseline < 0) or np.any(candidate < 0):
        raise ValueError("paired errors must be nonnegative")
    if isinstance(repeats, bool) or not isinstance(repeats, (int, np.integer)) or repeats < 1:
        raise ValueError("repeats must be a positive integer")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")

    groups: dict[str, list[int]] = defaultdict(list)
    for idx, label in enumerate(strata):
        groups[str(label)].append(idx)
    ordered_groups = [(name, np.asarray(idxs, dtype=int)) for name, idxs in sorted(groups.items())]

    def stats(arr: np.ndarray) -> np.ndarray:
        return np.array([
            np.percentile(arr, 90),
            np.mean(arr > 30.0),
            np.median(arr),
            np.mean(arr),
        ])

    point = stats(candidate) - stats(baseline)
    rng = np.random.default_rng(seed)
    deltas = np.empty((repeats, 4), dtype=float)
    for r in range(repeats):
        sampled = np.concatenate([
            idxs[rng.integers(0, idxs.size, size=idxs.size)] for _, idxs in ordered_groups
        ])
        deltas[r] = stats(candidate[sampled]) - stats(baseline[sampled])

    ci = np.percentile(deltas, [2.5, 97.5], axis=0)
    names = ("cep90_m", "failure_rate_over_30m", "median_error_m", "mean_error_m")
    return {
        "comparison": "candidate_minus_baseline",
        "method": "stratified_paired_percentile_bootstrap",
        "n_pairs": int(baseline.size),
        "n_strata": len(ordered_groups),
        "stratum_sizes": {name: int(idxs.size) for name, idxs in ordered_groups},
        "seed": int(seed),
        "repeats": int(repeats),
        "bootstrap_scope": "stratified paired bootstrap preserving scenario counts; conditional on fixed scenario suite",
        **{
            name: {"point_estimate": float(point[i]), "ci95": ci[:, i].tolist()}
            for i, name in enumerate(names)
        },
    }


def per_scenario_paired_bootstrap(
    baseline_errors,
    candidate_errors,
    strata: list[str],
    *,
    seed: int = 92101,
    repeats: int = 2000,
) -> dict[str, dict[str, Any]]:
    """Run paired bootstrap independently for every scenario stratum."""
    baseline = _finite_1d(baseline_errors, "baseline errors")
    candidate = _finite_1d(candidate_errors, "candidate errors")
    if baseline.shape != candidate.shape or len(strata) != baseline.size:
        raise ValueError("baseline, candidate, and strata must have matching 1D lengths")
    groups: dict[str, list[int]] = defaultdict(list)
    for idx, label in enumerate(strata):
        groups[str(label)].append(idx)
    out: dict[str, dict[str, Any]] = {}
    for offset, (name, idxs) in enumerate(sorted(groups.items())):
        idx_arr = np.asarray(idxs, dtype=int)
        out[name] = paired_bootstrap(
            baseline[idx_arr],
            candidate[idx_arr],
            seed=int(seed) + offset,
            repeats=repeats,
        )
    return out
