"""Tests for Split Conformal UQ calibration, stratified paired bootstrap, and zero-leakage diagnostics."""
from __future__ import annotations

import json
import math

import numpy as np
import pytest

from ble_agent.calibration_uq import (
    conformal_quantile,
    evaluate_conformal_uq,
    fit_split_conformal,
    per_scenario_paired_bootstrap,
    stratified_paired_bootstrap,
    wilson_interval,
)
from ble_agent.diagnostics import (
    FORBIDDEN_AGENT_KEYS,
    FORBIDDEN_SCENARIO_TOKENS,
    assert_zero_leakage,
    build_agent_diagnostics,
    compute_trial_observables,
)
from ble_agent.final_models import FinalMethodConfig, FinalTrialResult
from ble_agent.final_prompts import build_final_proposal_prompt
from ble_agent.final_solvers import localize_final
from ble_agent.models import ScenarioConfig
from ble_agent.simulator import simulate_observations


def test_conformal_quantile_and_wilson_interval():
    scores = np.arange(1.0, 101.0)
    # ceil((100+1)*0.90) = ceil(90.9) = 91 => value 91.0
    assert conformal_quantile(scores, alpha=0.10) == 91.0
    lo, hi = wilson_interval(90, 100)
    assert 0.82 < lo < 0.90 < hi < 0.96
    assert wilson_interval(0, 10)[0] == pytest.approx(0.0, abs=1e-12)
    assert wilson_interval(10, 10)[1] == pytest.approx(1.0, abs=1e-12)


def test_split_conformal_exchangeable_coverage_and_heteroscedastic_sharpness():
    """On heteroscedastic exchangeable data (e_i ~ scale_i * |N(0,1)|), both constant and
    normalized split conformal achieve ~90% coverage, while normalized conformal is sharper
    on average (smaller mean radius) and adapts across low- vs high-uncertainty strata.
    """
    rng = np.random.default_rng(4242)
    n_cal, n_test = 600, 1200

    def sample(n: int):
        half = n // 2
        scales = np.concatenate([np.full(half, 2.0), np.full(n - half, 20.0)])
        strata = ["easy"] * half + ["hard"] * (n - half)
        # 2D Rayleigh radius proportional to scale
        errs = scales * np.sqrt(rng.exponential(scale=2.0, size=n))
        return errs, scales, strata

    cal_e, cal_s, _ = sample(n_cal)
    test_e, test_s, test_strata = sample(n_test)

    cal = fit_split_conformal(cal_e, cal_s, alpha=0.10)
    ev = evaluate_conformal_uq(test_e, test_s, cal, strata=test_strata)

    # Both conformal methods achieve close to 90% coverage
    assert 0.87 <= ev["constant_conformal"]["empirical_coverage"] <= 0.93
    assert 0.87 <= ev["normalized_conformal"]["empirical_coverage"] <= 0.93
    # Normalized conformal is dramatically sharper (lower mean radius) than constant radius
    assert ev["normalized_conformal"]["mean_radius_m"] < 0.70 * ev["constant_conformal"]["mean_radius_m"]
    # Per-stratum conditional coverage of normalized conformal stays well-calibrated on both easy & hard
    by_s = ev["normalized_conformal"]["by_scenario"]
    assert 0.85 <= by_s["easy"]["empirical_coverage"] <= 0.95
    assert 0.85 <= by_s["hard"]["empirical_coverage"] <= 0.95


def test_stratified_paired_bootstrap_reproducibility_and_point_estimate():
    rng = np.random.default_rng(101)
    strata = ["s1"] * 30 + ["s2"] * 30 + ["s3"] * 30
    base = np.concatenate([rng.uniform(2, 8, 30), rng.uniform(10, 25, 30), rng.uniform(20, 50, 30)])
    cand = np.maximum(base - 4.0, 0.2)

    r1 = stratified_paired_bootstrap(base, cand, strata, seed=92001, repeats=400)
    r2 = stratified_paired_bootstrap(base, cand, strata, seed=92001, repeats=400)
    assert r1 == r2
    assert r1["method"] == "stratified_paired_percentile_bootstrap"
    assert r1["stratum_sizes"] == {"s1": 30, "s2": 30, "s3": 30}
    expected_cep90_diff = float(np.percentile(cand, 90) - np.percentile(base, 90))
    assert math.isclose(r1["cep90_m"]["point_estimate"], expected_cep90_diff, abs_tol=1e-12)
    assert r1["cep90_m"]["ci95"][1] < 0.0

    per_s = per_scenario_paired_bootstrap(base, cand, strata, seed=92001, repeats=200)
    assert set(per_s.keys()) == {"s1", "s2", "s3"}
    assert per_s["s3"]["cep90_m"]["ci95"][1] < 0.0


def test_zero_leakage_diagnostics_strips_latent_params_and_scenario_names():
    scenarios = [
        ScenarioConfig(name="clean_15", seed=99101, trials=4, beacon_count=12),
        ScenarioConfig(name="nlos_10", seed=99102, trials=4, beacon_count=10, outlier_rate=0.35),
        ScenarioConfig(name="collinear_15", seed=99103, trials=4, beacon_count=12, layout="collinear"),
        ScenarioConfig(name="calibration_15", seed=99104, trials=4, beacon_count=12, calibration_bias=3.0),
    ]
    cfg = FinalMethodConfig(loss_family="nls")
    trials: list[FinalTrialResult] = []
    for s in scenarios:
        for t in range(s.trials):
            obs = simulate_observations(s, trial_index=t)
            res = localize_final(obs.solver_inputs(), cfg)
            ob = compute_trial_observables(obs.solver_inputs(), res)
            trials.append(
                FinalTrialResult(
                    stratum=s.name,
                    error_m=float(np.linalg.norm(res.estimate - obs.true_position)),
                    converged=res.converged,
                    runtime_ms=1.0,
                    uq_scale_m=res.local_uq_scale_m,
                    estimated_bias_dbm=res.estimated_bias_dbm,
                    gdop=res.gdop,
                    condition_number=res.condition_number,
                    beacon_pca_aspect_ratio=float(ob["beacon_pca_aspect_ratio"]),
                    multistart_spread_m=res.multistart_spread_m,
                    reflection_selected=res.reflection_selected,
                    weight_collapse_fraction=float(ob["weight_collapse_fraction"]),
                    residual_median_m=float(ob["residual_median_m"]),
                    residual_mad_m=float(ob["residual_mad_m"]),
                    abs_residual_q50_m=float(ob["abs_residual_q50_m"]),
                    abs_residual_q90_m=float(ob["abs_residual_q90_m"]),
                    residual_skewness=float(ob["residual_skewness"]),
                    residual_kurtosis=float(ob["residual_kurtosis"]),
                    temporal_std_q50=float(ob["temporal_std_q50"]),
                    temporal_std_q90=float(ob["temporal_std_q90"]),
                    mobile_true=obs.mobile_mask.astype(int),
                    mobile_scores=res.temporal_instability,
                )
            )

    diag, slice_map = build_agent_diagnostics(trials, [s.to_dict() for s in scenarios])
    # Must pass strict runtime leakage check
    assert_zero_leakage(diag)
    assert set(slice_map.keys()) == {"slice_1", "slice_2", "slice_3", "slice_4"}
    assert slice_map["slice_1"] == "clean_15"

    # Prompt built from diagnostics must stay compact (< 6 KB, vs midterm's 60.9 KB!)
    best_summary = {
        "experiment_id": "exp_001",
        "method": cfg.to_dict(),
        "canonical_method": cfg.canonical_dict(),
        "metrics": {"cep90_m": 25.0, "median_error_m": 4.0, "failure_rate_over_30m": 0.1},
        "diagnostics": diag,
    }
    prompt = build_final_proposal_prompt(
        best_summary=best_summary,
        archive=[{"experiment_id": "exp_001", "method": cfg.to_dict(), "canonical_method": cfg.canonical_dict(), "metrics": best_summary["metrics"]}],
        history=[],
        iteration_index=1,
        budget=10,
        evaluated_count=0,
        min_stop_evaluations=4,
    )
    assert len(prompt.encode("utf-8")) < 6500
    # Verify none of the real scenario names leaked into the prompt
    lower_prompt = prompt.lower()
    for token in ("clean_15", "nlos_10", "collinear_15", "calibration_15", "outlier_rate", "mobile_rate", "calibration_bias", "trial_keys"):
        assert token not in lower_prompt


def test_assert_zero_leakage_catches_forbidden_keys_and_scenario_tokens():
    for bad_key in ("outlier_rate", "mobile_rate", "calibration_bias", "layout", "trial_keys", "scenario_name"):
        with pytest.raises(AssertionError, match="leaked"):
            assert_zero_leakage({"overall": {bad_key: 0.25}})

    for bad_tok in FORBIDDEN_SCENARIO_TOKENS:
        with pytest.raises(AssertionError, match="leaked"):
            assert_zero_leakage({"slices": [{"slice_id": f"{bad_tok}_15"}]})

    assert "outlier_rate" in FORBIDDEN_AGENT_KEYS
