"""Tests for capstone mathematical solvers: normalized losses, outer MM/IRLS monotonicity,
PCA-reflect collinear mirror recovery, joint Tikhonov RSSI bias estimation, and Fisher UQ.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from ble_agent.calibration import PATH_LOSS_EXPONENT, range_to_rssi
from ble_agent.final_models import FINAL_ALLOWED_VALUES, FinalMethodConfig
from ble_agent.final_solvers import (
    _loss_rho_and_weight,
    _objective_value,
    _prior_weights,
    _run_mm_irls,
    beacon_pca_axes,
    localize_final,
)
from ble_agent.models import ScenarioConfig, SolverObservations
from ble_agent.simulator import simulate_observations


def _synthetic_obs(
    points: np.ndarray,
    true_target: np.ndarray,
    *,
    bias_dbm: float = 0.0,
    outliers: dict[int, float] | None = None,
    range_noise: np.ndarray | None = None,
    temporal_noise: np.ndarray | None = None,
) -> SolverObservations:
    true_d = np.linalg.norm(points - true_target[None, :], axis=1)
    # In path-loss model: rssi = A - 10n log10(d_true) + bias_dbm
    # => inverted d_obs = d_true * 10^(-bias_dbm / (10n))
    scale = 10.0 ** (-bias_dbm / (10.0 * PATH_LOSS_EXPONENT))
    ranges = true_d * scale
    if outliers:
        for idx, extra_m in outliers.items():
            ranges[idx] += extra_m
    if range_noise is not None:
        ranges = np.maximum(ranges + range_noise, 0.5)
    rssi = range_to_rssi(ranges)
    temporal = np.tile(ranges[None, :], (4, 1))
    if temporal_noise is not None:
        temporal = np.maximum(temporal + temporal_noise, 0.25)
    return SolverObservations(
        reported_positions=points,
        rssi_dbm=rssi,
        estimated_ranges_m=ranges,
        metadata_quality=np.full(len(points), 0.9),
        temporal_ranges_m=temporal,
        position_accuracy_m=np.full(len(points), 1.0),
        observation_age_s=np.full(len(points), 1.0),
    )


def test_all_six_loss_families_normalized_at_zero():
    u_small = np.array([1e-5, -1e-5])
    for family in FINAL_ALLOWED_VALUES["loss_family"]:
        rho0, w0 = _loss_rho_and_weight(np.array([0.0]), family)
        assert abs(float(rho0[0])) < 1e-12
        assert abs(float(w0[0]) - 1.0) < 1e-12
        rho_s, w_s = _loss_rho_and_weight(u_small, family)
        # rho(u) ~ 0.5 u^2 => rho''(0) = 1
        assert np.allclose(rho_s, 0.5 * (u_small ** 2), rtol=1e-4)
        assert np.allclose(w_s, 1.0, rtol=1e-4)
        # Monotone non-decreasing rho on [0, 5]
        grid = np.linspace(0.0, 5.0, 50)
        rho_g, w_g = _loss_rho_and_weight(grid, family)
        assert np.all(np.diff(rho_g) >= -1e-12)
        assert np.all(w_g >= 0.0)


@pytest.mark.parametrize("loss_family", sorted(FINAL_ALLOWED_VALUES["loss_family"]))
def test_noiseless_exact_recovery_all_losses(loss_family: str):
    angles = np.linspace(0, 2 * math.pi, 10, endpoint=False)
    points = 25.0 * np.column_stack([np.cos(angles), np.sin(angles)])
    target = np.array([7.5, -4.2])
    obs = _synthetic_obs(points, target)
    cfg = FinalMethodConfig(loss_family=loss_family, loss_scale_m=6.0, init_strategy="centroid")
    res = localize_final(obs, cfg)
    assert res.converged
    assert np.linalg.norm(res.estimate - target) < 1e-4


def test_redescending_losses_strongly_beat_nls_under_heavy_nlos_outliers():
    angles = np.linspace(0, 2 * math.pi, 12, endpoint=False)
    points = 28.0 * np.column_stack([np.cos(angles), np.sin(angles)])
    target = np.array([3.0, -5.0])
    obs = _synthetic_obs(points, target, outliers={0: 75.0, 3: 65.0, 7: 90.0})

    err_nls = np.linalg.norm(localize_final(obs, FinalMethodConfig(loss_family="nls")).estimate - target)
    err_welsch = np.linalg.norm(
        localize_final(obs, FinalMethodConfig(loss_family="welsch", loss_scale_m=6.0)).estimate - target
    )
    err_cauchy = np.linalg.norm(
        localize_final(obs, FinalMethodConfig(loss_family="cauchy", loss_scale_m=6.0)).estimate - target
    )
    err_tukey = np.linalg.norm(
        localize_final(obs, FinalMethodConfig(loss_family="tukey", loss_scale_m=6.0)).estimate - target
    )
    assert err_nls > 4.0
    assert err_welsch < 0.2
    assert err_cauchy < 0.8
    assert err_tukey < 0.2


def test_pca_reflect_escapes_collinear_mirror_local_minimum():
    """Near-collinear beacons with slight asymmetry create a spurious mirror basin on y < 0;
    centroid/single-start can fall into it, while multistart_pca_reflect explicitly checks the
    mirror across the beacon PCA axis and recovers the true target on y > 0.
    """
    xs = np.linspace(-30.0, 30.0, 12)
    ys = np.array([0.0, 0.2, -0.1, 0.3, -0.2, 0.1, 0.0, -0.15, 0.25, -0.1, 0.15, 2.5])
    points = np.column_stack([xs, ys])
    target = np.array([4.0, 20.0])
    obs = _synthetic_obs(points, target)

    # Confirm PCA aspect ratio detects near-collinearity
    _, _, _, aspect = beacon_pca_axes(points)
    assert aspect > 10.0

    # Even starting from the wrong mirror side (4.0, -20.0) directly in MM/IRLS would get trapped
    # unless multistart_pca_reflect probes both sides and explicitly reflects across the PCA axis.
    cfg_reflect = FinalMethodConfig(
        loss_family="huber", loss_scale_m=6.0, init_strategy="multistart_pca_reflect"
    )
    res = localize_final(obs, cfg_reflect)
    assert np.linalg.norm(res.estimate - target) < 1e-3
    assert res.multistart_candidates >= 3


def test_joint_tikhonov_recovers_positive_and_negative_bias_noiseless():
    angles = np.linspace(0, 2 * math.pi, 14, endpoint=False)
    points = 30.0 * np.column_stack([np.cos(angles), np.sin(angles)])
    target = np.array([6.0, -7.5])

    for true_bias in (3.5, -4.0):
        obs = _synthetic_obs(points, target, bias_dbm=true_bias)
        cfg_fixed = FinalMethodConfig(loss_family="huber", bias_mode="fixed_zero")
        cfg_joint = FinalMethodConfig(
            loss_family="huber", bias_mode="joint_tikhonov", bias_reg_lambda=0.0
        )
        res_fixed = localize_final(obs, cfg_fixed)
        res_joint = localize_final(obs, cfg_joint)
        assert abs(res_joint.estimated_bias_dbm - true_bias) < 1e-3
        assert np.linalg.norm(res_joint.estimate - target) < 1e-3
        # Fixed zero cannot eliminate the bias-induced residual
        assert np.linalg.norm(res_fixed.residuals) > 5.0


def test_tikhonov_regularization_shrinks_bias_under_collinear_geometry():
    xs = np.linspace(-25.0, 25.0, 10)
    points = np.column_stack([xs, np.zeros_like(xs)])
    target = np.array([0.0, 18.0])
    obs = _synthetic_obs(points, target, bias_dbm=3.0)

    res_weak = localize_final(
        obs, FinalMethodConfig(loss_family="huber", bias_mode="joint_tikhonov", bias_reg_lambda=0.5)
    )
    res_strong = localize_final(
        obs, FinalMethodConfig(loss_family="huber", bias_mode="joint_tikhonov", bias_reg_lambda=25.0)
    )
    assert abs(res_strong.estimated_bias_dbm) < abs(res_weak.estimated_bias_dbm)
    assert abs(res_strong.estimated_bias_dbm) <= 15.0


def test_mm_irls_monotone_objective_descent():
    rng = np.random.default_rng(1234)
    angles = np.linspace(0, 2 * math.pi, 14, endpoint=False)
    points = 26.0 * np.column_stack([np.cos(angles), np.sin(angles)])
    target = np.array([5.0, -3.0])
    obs = _synthetic_obs(
        points, target, outliers={1: 45.0, 6: 60.0}, range_noise=rng.normal(0, 1.5, len(points))
    )

    for family in ("huber", "cauchy", "welsch", "tukey"):
        cfg = FinalMethodConfig(loss_family=family, loss_scale_m=6.0, irls_iterations=10)
        alpha, _ = _prior_weights(
            obs.metadata_quality, obs.temporal_ranges_m, cfg.weight_mode, cfg.loss_scale_m, cfg.soft_weight_floor
        )
        start = np.array([25.0, 25.0], dtype=float)
        init_obj = _objective_value(start, points, obs.estimated_ranges_m, alpha, family, cfg.loss_scale_m, False, 0.0)
        theta, _, final_obj, _, _, _ = _run_mm_irls(
            start, 0.0, points, obs.estimated_ranges_m, alpha, cfg
        )
        assert final_obj <= init_obj + 1e-9
        assert np.isfinite(theta).all()


def test_gdop_and_uq_scale_increase_under_degenerate_geometry():
    target = np.array([5.0, 10.0])
    # Well-conditioned surrounding ring
    angles = np.linspace(0, 2 * math.pi, 12, endpoint=False)
    ring_pts = 25.0 * np.column_stack([np.cos(angles), np.sin(angles)])
    # Ill-conditioned clustered beacons on one side
    clust_angles = np.linspace(-0.2, 0.2, 12)
    clust_pts = 25.0 * np.column_stack([np.cos(clust_angles), np.sin(clust_angles)])

    rng = np.random.default_rng(7)
    noise = rng.normal(0.0, 1.5, 12)
    obs_ring = _synthetic_obs(ring_pts, target, range_noise=noise)
    obs_clust = _synthetic_obs(clust_pts, target, range_noise=noise)

    cfg = FinalMethodConfig(loss_family="huber", init_strategy="multistart_pca_reflect")
    r_ring = localize_final(obs_ring, cfg)
    r_clust = localize_final(obs_clust, cfg)
    assert r_clust.gdop > r_ring.gdop
    assert r_clust.condition_number > r_ring.condition_number
    assert r_clust.local_uq_scale_m > r_ring.local_uq_scale_m


def test_solver_boundary_strictly_uses_solver_observations_only():
    scenario = ScenarioConfig(name="boundary_check", seed=99001, trials=1, beacon_count=12)
    full_obs = simulate_observations(scenario, trial_index=0)
    public_obs = full_obs.solver_inputs()
    assert not hasattr(public_obs, "true_position")
    assert not hasattr(public_obs, "outlier_mask")
    assert not hasattr(public_obs, "mobile_mask")
    res_from_public = localize_final(public_obs, FinalMethodConfig(loss_family="welsch"))
    res_from_full = localize_final(full_obs, FinalMethodConfig(loss_family="welsch"))
    assert np.allclose(res_from_public.estimate, res_from_full.estimate)
    assert abs(res_from_public.local_uq_scale_m - res_from_full.local_uq_scale_m) < 1e-12
