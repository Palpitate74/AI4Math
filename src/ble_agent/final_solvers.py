"""Capstone localization solvers: outer-weighted MM/IRLS, PCA-reflect multistart,
joint Tikhonov RSSI bias estimation, and local Fisher/sandwich UQ scale.

Strictly respects the observable-only SolverObservations boundary.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.optimize import least_squares

from .calibration import PATH_LOSS_EXPONENT
from .final_models import (
    VALID_BIAS_MODES,
    VALID_INIT_STRATEGIES,
    VALID_LOSS_FAMILIES,
    VALID_WEIGHT_MODES,
    FinalMethodConfig,
    FinalSolverResult,
)
from .models import ObservationSet, SolverObservations

_LN10_OVER_10N = math.log(10.0) / (10.0 * PATH_LOSS_EXPONENT)
_TUKEY_C = 2.5
_INNER_MAX_NFEV = 250
_BIAS_BOUND_DBM = 15.0
_REDESCENDING_LOSSES = {"cauchy", "welsch", "tukey"}


def _loss_rho_and_weight(u: np.ndarray, family: str) -> tuple[np.ndarray, np.ndarray]:
    """Return normalized rho(u) and IRLS weight w(u)=rho'(u)/u with rho''(0)=1."""
    u = np.asarray(u, dtype=float)
    u2 = u * u
    abs_u = np.abs(u)
    if family == "nls":
        return 0.5 * u2, np.ones_like(u)
    if family == "huber":
        quad = abs_u <= 1.0
        rho = np.where(quad, 0.5 * u2, abs_u - 0.5)
        weight = np.where(quad, 1.0, 1.0 / np.maximum(abs_u, 1e-12))
        return rho, weight
    if family == "soft_l1":
        root = np.sqrt(1.0 + u2)
        return root - 1.0, 1.0 / root
    if family == "cauchy":
        return 0.5 * np.log1p(u2), 1.0 / (1.0 + u2)
    if family == "welsch":
        exp_neg = np.exp(-np.minimum(u2, 700.0))
        return 0.5 * (1.0 - exp_neg), exp_neg
    if family == "tukey":
        c2 = _TUKEY_C * _TUKEY_C
        z = np.minimum(u2 / c2, 1.0)
        one_minus_z = 1.0 - z
        rho = (c2 / 6.0) * (1.0 - one_minus_z * one_minus_z * one_minus_z)
        weight = np.where(abs_u < _TUKEY_C, one_minus_z * one_minus_z, 0.0)
        return rho, weight
    raise ValueError(f"unknown loss family: {family}")


def _validate_inputs(
    observations: SolverObservations, method: FinalMethodConfig
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if method.loss_family not in VALID_LOSS_FAMILIES:
        raise ValueError(f"unknown loss_family: {method.loss_family}")
    if method.init_strategy not in VALID_INIT_STRATEGIES:
        raise ValueError(f"unknown init_strategy: {method.init_strategy}")
    if method.bias_mode not in VALID_BIAS_MODES:
        raise ValueError(f"unknown bias_mode: {method.bias_mode}")
    if method.weight_mode not in VALID_WEIGHT_MODES:
        raise ValueError(f"unknown weight_mode: {method.weight_mode}")
    if not np.isfinite(method.loss_scale_m) or method.loss_scale_m <= 0:
        raise ValueError("loss_scale_m must be finite and positive")
    if not np.isfinite(method.bias_reg_lambda) or method.bias_reg_lambda < 0:
        raise ValueError("bias_reg_lambda must be finite and nonnegative")
    if not np.isfinite(method.soft_weight_floor) or not 0.0 < method.soft_weight_floor <= 1.0:
        raise ValueError("soft_weight_floor must be in (0, 1]")
    if (
        isinstance(method.irls_iterations, bool)
        or not isinstance(method.irls_iterations, (int, np.integer))
        or method.irls_iterations < 1
    ):
        raise ValueError("irls_iterations must be a positive integer")

    points = np.asarray(observations.reported_positions, dtype=float)
    ranges = np.asarray(observations.estimated_ranges_m, dtype=float)
    metadata = np.asarray(observations.metadata_quality, dtype=float)
    temporal = np.asarray(observations.temporal_ranges_m, dtype=float)
    rssi = np.asarray(observations.rssi_dbm, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 3:
        raise ValueError("reported_positions must have shape (n, 2), n >= 3")
    n = len(points)
    if ranges.shape != (n,) or metadata.shape != (n,) or rssi.shape != (n,):
        raise ValueError("ranges, metadata and RSSI must have one value per helper")
    if temporal.ndim != 2 or temporal.shape[0] < 1 or temporal.shape[1] != n:
        raise ValueError("temporal_ranges_m must have shape (windows, n), windows >= 1")
    if not all(np.isfinite(arr).all() for arr in (points, ranges, metadata, temporal, rssi)):
        raise ValueError("solver inputs must be finite")
    if np.any(ranges <= 0) or np.any(temporal <= 0):
        raise ValueError("ranges must be positive metres")
    if np.any((metadata < 0) | (metadata > 1)):
        raise ValueError("metadata_quality must be in [0, 1]")
    return points, ranges, metadata, temporal


def _corrected_ranges(ranges: np.ndarray, bias_dbm: float) -> np.ndarray:
    return ranges * math.exp(_LN10_OVER_10N * float(bias_dbm))


def _residuals_and_jacobian(
    theta: np.ndarray, points: np.ndarray, ranges: np.ndarray, joint_bias: bool
) -> tuple[np.ndarray, np.ndarray]:
    pos = theta[:2]
    bias = float(theta[2]) if joint_bias else 0.0
    diff = pos[None, :] - points
    dist = np.linalg.norm(diff, axis=1)
    corr_ranges = _corrected_ranges(ranges, bias)
    residuals = dist - corr_ranges

    safe_dist = np.where(dist > 1e-9, dist, 1.0)
    jx = np.where((dist > 1e-9)[:, None], diff / safe_dist[:, None], 0.0)
    if not joint_bias:
        return residuals, jx
    jb = -_LN10_OVER_10N * corr_ranges
    return residuals, np.column_stack([jx, jb])


def _objective_value(
    theta: np.ndarray,
    points: np.ndarray,
    ranges: np.ndarray,
    prior_weights: np.ndarray,
    loss_family: str,
    scale: float,
    joint_bias: bool,
    bias_reg_lambda: float,
) -> float:
    residuals, _ = _residuals_and_jacobian(theta, points, ranges, joint_bias)
    rho, _ = _loss_rho_and_weight(residuals / scale, loss_family)
    val = float(np.sum(prior_weights * (scale * scale) * rho))
    if joint_bias and bias_reg_lambda > 0.0:
        b = float(theta[2])
        val += 0.5 * bias_reg_lambda * b * b
    return val


def _prior_weights(
    metadata: np.ndarray,
    temporal: np.ndarray,
    weight_mode: str,
    scale: float,
    floor: float,
) -> tuple[np.ndarray, np.ndarray]:
    if temporal.shape[0] > 1:
        instability = np.std(temporal, axis=0) / scale
    else:
        instability = np.zeros(temporal.shape[1], dtype=float)
    if weight_mode == "uniform":
        return np.ones(len(metadata), dtype=float), np.zeros(len(metadata), dtype=float)
    temporal_raw = 1.0 / (1.0 + instability * instability)
    if weight_mode in {"temporal", "soft_adaptive"}:
        weights = floor + (1.0 - floor) * temporal_raw
        return np.clip(weights, floor, 1.0), instability
    if weight_mode == "metadata_temporal":
        combined = np.clip(metadata, 0.0, 1.0) * temporal_raw
        weights = floor + (1.0 - floor) * combined
        return np.clip(weights, floor, 1.0), instability
    raise ValueError(f"unknown weight_mode: {weight_mode}")


def _geometric_median(points: np.ndarray, max_iter: int = 50, tol: float = 1e-6) -> np.ndarray:
    """Vardi-Zhang stabilized Weiszfeld geometric median in R^2."""
    x = np.mean(points, axis=0).astype(float)
    for _ in range(max_iter):
        diff = points - x[None, :]
        dists = np.linalg.norm(diff, axis=1)
        zero_mask = dists < 1e-10
        nonzero = ~zero_mask
        if not np.any(nonzero):
            break
        inv_d = 1.0 / dists[nonzero]
        w_sum = float(np.sum(inv_d))
        t_x = np.sum(points[nonzero] * inv_d[:, None], axis=0) / w_sum
        n_zero = int(np.sum(zero_mask))
        if n_zero > 0:
            r_vec = np.sum((points[nonzero] - x[None, :]) * inv_d[:, None], axis=0)
            r_norm = float(np.linalg.norm(r_vec))
            if r_norm <= n_zero:
                break
            gamma = min(1.0, n_zero / r_norm)
            x_next = (1.0 - gamma) * t_x + gamma * x
        else:
            x_next = t_x
        if float(np.linalg.norm(x_next - x)) < tol:
            x = x_next
            break
        x = x_next
    return x


def beacon_pca_axes(points: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Return (mean, principal_axis v1, normal_axis v2, aspect_ratio s1/s2)."""
    pts = np.asarray(points, dtype=float)
    mean = np.mean(pts, axis=0)
    centered = pts - mean[None, :]
    _, singular_values, vt = np.linalg.svd(centered, full_matrices=False)
    v1 = vt[0]
    v2 = vt[1] if vt.shape[0] > 1 else np.array([-v1[1], v1[0]], dtype=float)
    s1 = float(singular_values[0]) if len(singular_values) >= 1 else 0.0
    s2 = float(singular_values[1]) if len(singular_values) >= 2 else 0.0
    aspect = s1 / max(s2, 1e-4)
    return mean, v1, v2, float(aspect)


def _damped_linearized_trilateration(points: np.ndarray, ranges: np.ndarray) -> np.ndarray:
    """Closed-form damped linearized trilateration anchored at the nearest beacon."""
    anchor = int(np.argmin(ranges))
    p0 = points[anchor]
    d0 = float(ranges[anchor])
    mask = np.arange(len(points)) != anchor
    pk = points[mask]
    dk = ranges[mask]
    # 2 (p0 - pk)^T x = dk^2 - d0^2 + ||p0||^2 - ||pk||^2
    A = 2.0 * (p0[None, :] - pk)
    rhs = (dk * dk) - (d0 * d0) + float(np.dot(p0, p0)) - np.sum(pk * pk, axis=1)
    # Weight closer beacons slightly higher and damp around beacon centroid
    w = 1.0 / np.maximum(dk, 2.0)
    Aw = A * w[:, None]
    rw = rhs * w
    center = np.mean(points, axis=0)
    reg = 1e-2 * (float(np.mean(Aw * Aw)) + 1.0)
    lhs = Aw.T @ Aw + reg * np.eye(2)
    rhs_reg = Aw.T @ rw + reg * center
    try:
        sol = np.linalg.solve(lhs, rhs_reg)
    except np.linalg.LinAlgError:
        return center
    # Clip to reasonable bounding box around reported beacons
    lo = np.min(points, axis=0) - 80.0
    hi = np.max(points, axis=0) + 80.0
    return np.clip(sol, lo, hi)


def _initial_candidates(points: np.ndarray, ranges: np.ndarray, strategy: str) -> list[np.ndarray]:
    if strategy == "centroid":
        return [np.mean(points, axis=0)]
    if strategy == "geometric_median":
        return [_geometric_median(points)]
    if strategy == "multistart_pca_reflect":
        mean, _, v2, _ = beacon_pca_axes(points)
        centered = points - mean[None, :]
        _, sv, _ = np.linalg.svd(centered, full_matrices=False)
        sigma1_sq_mean = (float(sv[0]) ** 2) / len(points) if len(sv) > 0 else 0.0
        h_perp = float(np.clip(math.sqrt(max(float(np.median(ranges * ranges)) - sigma1_sq_mean, 9.0)), 3.0, 50.0))
        inv_w = 1.0 / np.maximum(ranges, 1.0) ** 2
        inv_centroid = np.average(points, axis=0, weights=inv_w)
        raw = [
            _geometric_median(points),
            inv_centroid,
            _damped_linearized_trilateration(points, ranges),
            mean + h_perp * v2,
            mean - h_perp * v2,
        ]
        deduped: list[np.ndarray] = []
        for cand in raw:
            if not np.isfinite(cand).all():
                continue
            if all(float(np.linalg.norm(cand - prev)) >= 2.0 for prev in deduped):
                deduped.append(cand.astype(float))
        return deduped or [mean]
    raise ValueError(f"unknown init_strategy: {strategy}")


def _solve_quadratic_subproblem(
    theta0: np.ndarray,
    points: np.ndarray,
    ranges: np.ndarray,
    weights: np.ndarray,
    joint_bias: bool,
    bias_reg_lambda: float,
) -> tuple[np.ndarray, bool, int]:
    """Minimize 0.5 * sum_i w_i * e_i(theta)^2 + 0.5 * lambda * b^2 with exact Jacobian."""
    eff_w = np.clip(weights, 0.0, None)
    # Safeguard against rank-deficient all-zero weight collapse (e.g., Tukey cutoff)
    if int(np.sum(eff_w > 1e-6)) < 3:
        res0, _ = _residuals_and_jacobian(theta0, points, ranges, joint_bias)
        keep = np.argsort(np.abs(res0))[:3]
        eff_w = eff_w.copy()
        eff_w[keep] = np.maximum(eff_w[keep], 1e-3)
    sqrt_w = np.sqrt(eff_w)
    use_reg = joint_bias and bias_reg_lambda > 0.0
    sqrt_lam = math.sqrt(bias_reg_lambda) if use_reg else 0.0

    # Parameterize over delta = theta - theta0 starting at exact 0 so SciPy TRF
    # always initializes trust-region radius Delta_0 = 1.0 (avoiding premature ftol
    # termination when ||theta0|| ~ 1e-15) and remains strictly translation-invariant.
    theta0 = np.asarray(theta0, dtype=float)
    delta0 = np.zeros_like(theta0)

    def fun(delta: np.ndarray) -> np.ndarray:
        theta = theta0 + delta
        res, _ = _residuals_and_jacobian(theta, points, ranges, joint_bias)
        weighted = sqrt_w * res
        if use_reg:
            return np.append(weighted, sqrt_lam * theta[2])
        return weighted

    def jac(delta: np.ndarray) -> np.ndarray:
        theta = theta0 + delta
        _, jmat = _residuals_and_jacobian(theta, points, ranges, joint_bias)
        wj = sqrt_w[:, None] * jmat
        if use_reg:
            reg_row = np.array([[0.0, 0.0, sqrt_lam]], dtype=float)
            return np.vstack([wj, reg_row])
        return wj

    if joint_bias:
        b0 = float(theta0[2])
        bounds = (
            np.array([-np.inf, -np.inf, -_BIAS_BOUND_DBM - b0], dtype=float),
            np.array([np.inf, np.inf, _BIAS_BOUND_DBM - b0], dtype=float),
        )
        fit = least_squares(
            fun, x0=delta0, jac=jac, bounds=bounds, loss="linear", max_nfev=_INNER_MAX_NFEV
        )
    else:
        fit = least_squares(
            fun, x0=delta0, jac=jac, loss="linear", max_nfev=_INNER_MAX_NFEV
        )
    sol = (theta0 + fit.x).astype(float)
    if joint_bias:
        sol[2] = float(np.clip(sol[2], -_BIAS_BOUND_DBM, _BIAS_BOUND_DBM))
    return sol, bool(fit.success), int(fit.nfev)


def _run_mm_irls(
    start_pos: np.ndarray,
    start_bias: float,
    points: np.ndarray,
    ranges: np.ndarray,
    prior_weights: np.ndarray,
    method: FinalMethodConfig,
) -> tuple[np.ndarray, np.ndarray, float, bool, int, int]:
    """Run outer-weighted MM/IRLS from a single initial point.

    Returns (theta, effective_weights, objective_val, converged, outer_iters, total_nfev).
    """
    joint_bias = method.bias_mode == "joint_tikhonov"
    lam = float(method.bias_reg_lambda) if joint_bias else 0.0
    scale = float(method.loss_scale_m)
    floor = float(method.soft_weight_floor)
    theta = (
        np.array([start_pos[0], start_pos[1], float(np.clip(start_bias, -_BIAS_BOUND_DBM, _BIAS_BOUND_DBM))], dtype=float)
        if joint_bias
        else np.array([start_pos[0], start_pos[1]], dtype=float)
    )
    total_nfev = 0
    converged = True

    # Pure NLS without iterative soft-adaptive reweighting is a single quadratic solve
    if method.loss_family == "nls" and method.weight_mode != "soft_adaptive":
        eff_w = prior_weights.copy()
        theta, converged, nfev = _solve_quadratic_subproblem(theta, points, ranges, eff_w, joint_bias, lam)
        total_nfev += nfev
        obj = _objective_value(theta, points, ranges, prior_weights, "nls", scale, joint_bias, lam)
        return theta, eff_w, obj, converged, 1, total_nfev

    # Convex Huber warm-start for non-convex redescending M-estimators
    if method.loss_family in _REDESCENDING_LOSSES:
        warm_obj = _objective_value(theta, points, ranges, prior_weights, "huber", scale, joint_bias, lam)
        for _ in range(5):
            res, _ = _residuals_and_jacobian(theta, points, ranges, joint_bias)
            _, lw = _loss_rho_and_weight(res / scale, "huber")
            w_step = prior_weights * lw
            cand, _, nfev = _solve_quadratic_subproblem(theta, points, ranges, w_step, joint_bias, lam)
            total_nfev += nfev
            cand_obj = _objective_value(cand, points, ranges, prior_weights, "huber", scale, joint_bias, lam)
            if cand_obj <= warm_obj + 1e-12:
                delta = float(np.linalg.norm(cand - theta))
                theta, warm_obj = cand, cand_obj
                if delta < 1e-5:
                    break
            else:
                break

    if method.weight_mode == "soft_adaptive":
        # Smooth iterative reweighting (prior_weights * smooth_residual_weight * loss_weight)
        # followed by a mandatory final fixed-weight solve so estimate & weights match strictly.
        res, _ = _residuals_and_jacobian(theta, points, ranges, joint_bias)
        _, lw = _loss_rho_and_weight(res / scale, method.loss_family)
        res_soft = floor + (1.0 - floor) / (1.0 + (res / scale) ** 2)
        eff_w = np.clip(prior_weights * res_soft * lw, 0.0, 1.0)
        outer_iters = 0
        for it in range(1, method.irls_iterations + 1):
            outer_iters = it
            cand, ok, nfev = _solve_quadratic_subproblem(theta, points, ranges, eff_w, joint_bias, lam)
            total_nfev += nfev
            converged = ok
            theta = cand
            res, _ = _residuals_and_jacobian(theta, points, ranges, joint_bias)
            _, lw = _loss_rho_and_weight(res / scale, method.loss_family)
            res_soft = floor + (1.0 - floor) / (1.0 + (res / scale) ** 2)
            next_w = np.clip(prior_weights * res_soft * lw, 0.0, 1.0)
            max_diff = float(np.max(np.abs(next_w - eff_w)))
            eff_w = next_w
            if max_diff < 1e-3:
                break
        # Final fixed-weight fit ensuring returned coordinates match returned weights
        theta, converged, nfev = _solve_quadratic_subproblem(theta, points, ranges, eff_w, joint_bias, lam)
        total_nfev += nfev
        obj = _objective_value(theta, points, ranges, prior_weights, method.loss_family, scale, joint_bias, lam)
        return theta, eff_w, obj, converged, outer_iters, total_nfev

    # Exact outer-weighted MM/IRLS with monotone descent verification
    cur_obj = _objective_value(theta, points, ranges, prior_weights, method.loss_family, scale, joint_bias, lam)
    res, _ = _residuals_and_jacobian(theta, points, ranges, joint_bias)
    _, lw = _loss_rho_and_weight(res / scale, method.loss_family)
    eff_w = prior_weights * lw
    outer_iters = 0
    for it in range(1, method.irls_iterations + 1):
        outer_iters = it
        cand, ok, nfev = _solve_quadratic_subproblem(theta, points, ranges, eff_w, joint_bias, lam)
        total_nfev += nfev
        converged = ok
        # Monotonicity safeguard via backtracking along MM step
        accepted_step = False
        best_step_theta = theta
        best_step_obj = cur_obj
        for step_scale in (1.0, 0.5, 0.25, 0.125, 0.0625):
            trial_theta = theta + step_scale * (cand - theta)
            if joint_bias:
                trial_theta[2] = float(np.clip(trial_theta[2], -_BIAS_BOUND_DBM, _BIAS_BOUND_DBM))
            trial_obj = _objective_value(
                trial_theta, points, ranges, prior_weights, method.loss_family, scale, joint_bias, lam
            )
            if trial_obj <= cur_obj + 1e-12:
                best_step_theta = trial_theta
                best_step_obj = trial_obj
                accepted_step = True
                break
        step_norm = float(np.linalg.norm(best_step_theta - theta))
        theta = best_step_theta
        cur_obj = best_step_obj
        res, _ = _residuals_and_jacobian(theta, points, ranges, joint_bias)
        _, lw = _loss_rho_and_weight(res / scale, method.loss_family)
        eff_w = prior_weights * lw
        if (not accepted_step) or step_norm < 1e-5:
            break
    return theta, eff_w, cur_obj, converged, outer_iters, total_nfev


def _local_fisher_uq(
    theta: np.ndarray,
    points: np.ndarray,
    ranges: np.ndarray,
    eff_weights: np.ndarray,
    joint_bias: bool,
    bias_reg_lambda: float,
) -> tuple[float, float, float]:
    """Compute (gdop, condition_number, local_uq_scale_m) via Gauss-Newton sandwich covariance."""
    residuals, jmat = _residuals_and_jacobian(theta, points, ranges, joint_bias)
    w = np.clip(eff_weights, 0.0, None)
    d = jmat.shape[1]
    jx = jmat[:, :2]
    hxx = jx.T @ (w[:, None] * jx)
    eigvals = np.linalg.eigvalsh(hxx)
    lam_max = float(max(eigvals[-1], 1e-9))
    lam_min = float(max(eigvals[0], 1e-9))
    cond = math.sqrt(lam_max / lam_min)
    hxx_reg = hxx + 1e-4 * np.eye(2)
    gdop = math.sqrt(float(np.trace(np.linalg.inv(hxx_reg))))

    reg = np.diag([1e-4, 1e-4, max(float(bias_reg_lambda), 1e-4)]) if joint_bias else np.diag([1e-4, 1e-4])
    h_full = jmat.T @ (w[:, None] * jmat) + reg
    h_inv = np.linalg.inv(h_full)
    w_sum = float(np.sum(w))
    dof = max(w_sum - d, 1.0)
    sigma_r = max(math.sqrt(float(np.sum(w * residuals * residuals)) / dof), 0.25)
    meat = jmat.T @ ((w * w)[:, None] * jmat) + 1e-4 * np.eye(d)
    cov = (sigma_r * sigma_r) * (h_inv @ meat @ h_inv)
    uq_scale = math.sqrt(max(float(np.trace(cov[:2, :2])), 1e-8))
    return float(gdop), float(cond), float(uq_scale)


def _localize_final_inputs(observations: SolverObservations, method: FinalMethodConfig) -> FinalSolverResult:
    """Observable-only capstone localization entry point."""
    points, ranges, metadata, temporal = _validate_inputs(observations, method)
    prior_w, instability = _prior_weights(
        metadata, temporal, method.weight_mode, float(method.loss_scale_m), float(method.soft_weight_floor)
    )
    starts = _initial_candidates(points, ranges, method.init_strategy)
    solutions: list[tuple[np.ndarray, np.ndarray, float, bool, int, int, bool]] = []
    total_nfev = 0
    for pos0 in starts:
        theta, eff_w, obj, conv, out_it, nfev = _run_mm_irls(pos0, 0.0, points, ranges, prior_w, method)
        total_nfev += nfev
        solutions.append((theta, eff_w, obj, conv, out_it, nfev, False))

    best_idx = int(np.argmin([sol[2] for sol in solutions]))
    best_theta, best_w, best_obj, best_conv, best_out_it, _, _ = solutions[best_idx]
    reflection_selected = False

    if method.init_strategy == "multistart_pca_reflect":
        mean, _, v2, _ = beacon_pca_axes(points)
        offset = best_theta[:2] - mean
        mirror_pos = best_theta[:2] - 2.0 * float(np.dot(offset, v2)) * v2
        if float(np.linalg.norm(mirror_pos - best_theta[:2])) > 1.0:
            mirror_bias = float(best_theta[2]) if method.bias_mode == "joint_tikhonov" else 0.0
            m_theta, m_w, m_obj, m_conv, m_out_it, m_nfev = _run_mm_irls(
                mirror_pos, mirror_bias, points, ranges, prior_w, method
            )
            total_nfev += m_nfev
            solutions.append((m_theta, m_w, m_obj, m_conv, m_out_it, m_nfev, True))
            if m_obj + 1e-9 < best_obj:
                best_theta, best_w, best_obj, best_conv, best_out_it = (
                    m_theta, m_w, m_obj, m_conv, m_out_it
                )
                reflection_selected = True
        # Also mark reflection_selected if the winning start sits on the opposite PCA side from start 0
        if not reflection_selected and len(solutions) > 1:
            side0 = float(np.dot(solutions[0][0][:2] - mean, v2))
            side_best = float(np.dot(best_theta[:2] - mean, v2))
            if side0 * side_best < 0 and best_obj + 1e-6 < solutions[0][2]:
                reflection_selected = True

    # Observable multimodality metric: max spatial distance among near-optimal distinct minima
    near_thresh = best_obj * 1.15 + 1e-6
    spread = 0.0
    for sol in solutions:
        if sol[2] <= near_thresh:
            spread = max(spread, float(np.linalg.norm(sol[0][:2] - best_theta[:2])))

    joint_bias = method.bias_mode == "joint_tikhonov"
    est_bias = float(best_theta[2]) if joint_bias else 0.0
    residuals, _ = _residuals_and_jacobian(best_theta, points, ranges, joint_bias)
    raw_unbiased = np.linalg.norm(best_theta[:2][None, :] - points, axis=1) - ranges
    gdop, cond, uq_scale = _local_fisher_uq(
        best_theta, points, ranges, best_w, joint_bias, float(method.bias_reg_lambda) if joint_bias else 0.0
    )

    return FinalSolverResult(
        estimate=best_theta[:2].copy(),
        estimated_bias_dbm=est_bias,
        residuals=residuals,
        raw_unbiased_residuals=raw_unbiased,
        weights=best_w.copy(),
        converged=bool(best_conv),
        outer_iterations=int(best_out_it),
        inner_nfev=int(total_nfev),
        objective_value=float(best_obj),
        gdop=gdop,
        condition_number=cond,
        local_uq_scale_m=uq_scale,
        multistart_candidates=len(solutions),
        multistart_spread_m=float(spread),
        reflection_selected=bool(reflection_selected),
        temporal_instability=instability,
    )


def localize_final(observations: SolverObservations | ObservationSet, method: FinalMethodConfig) -> FinalSolverResult:
    """Public capstone solver entry point enforcing the SolverObservations boundary."""
    if isinstance(observations, ObservationSet):
        observations = observations.solver_inputs()
    if not isinstance(observations, SolverObservations):
        raise TypeError("observations must be SolverObservations or ObservationSet")
    return _localize_final_inputs(observations, method)
