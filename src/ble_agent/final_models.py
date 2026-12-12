"""Capstone data models strictly layered over the existing observable boundary."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal

import numpy as np

from .models import ScenarioConfig

LossFamily = Literal["nls", "huber", "soft_l1", "cauchy", "welsch", "tukey"]
InitStrategy = Literal["centroid", "geometric_median", "multistart_pca_reflect"]
BiasMode = Literal["fixed_zero", "joint_tikhonov"]
WeightMode = Literal["uniform", "temporal", "soft_adaptive", "metadata_temporal"]

VALID_LOSS_FAMILIES: set[str] = {"nls", "huber", "soft_l1", "cauchy", "welsch", "tukey"}
VALID_INIT_STRATEGIES: set[str] = {"centroid", "geometric_median", "multistart_pca_reflect"}
VALID_BIAS_MODES: set[str] = {"fixed_zero", "joint_tikhonov"}
VALID_WEIGHT_MODES: set[str] = {"uniform", "temporal", "soft_adaptive", "metadata_temporal"}

FINAL_ALLOWED_VALUES: dict[str, set[Any]] = {
    "loss_family": set(VALID_LOSS_FAMILIES),
    "loss_scale_m": {4.0, 6.0, 8.0, 10.0, 12.0},
    "init_strategy": set(VALID_INIT_STRATEGIES),
    "bias_mode": set(VALID_BIAS_MODES),
    "bias_reg_lambda": {0.5, 2.0, 8.0, 25.0},
    "weight_mode": set(VALID_WEIGHT_MODES),
    "soft_weight_floor": {0.02, 0.05, 0.15},
    "irls_iterations": {6, 10, 14},
}


@dataclass(frozen=True)
class FinalMethodConfig:
    """Parameterized robust M-estimation, initialization, bias, and weighting solver."""

    loss_family: LossFamily = "nls"
    loss_scale_m: float = 8.0
    init_strategy: InitStrategy = "centroid"
    bias_mode: BiasMode = "fixed_zero"
    bias_reg_lambda: float = 8.0
    weight_mode: WeightMode = "uniform"
    soft_weight_floor: float = 0.05
    irls_iterations: int = 10

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def active_fields(self) -> set[str]:
        active = {"loss_family", "init_strategy", "bias_mode", "weight_mode"}
        if self.loss_family != "nls" or self.weight_mode != "uniform":
            active.add("loss_scale_m")
        if self.bias_mode == "joint_tikhonov":
            active.add("bias_reg_lambda")
        if self.weight_mode != "uniform":
            active.add("soft_weight_floor")
        if self.loss_family != "nls" or self.weight_mode == "soft_adaptive":
            active.add("irls_iterations")
        return active

    def canonical_dict(self) -> dict[str, Any]:
        active = self.active_fields()
        raw = self.to_dict()
        return {
            key: (
                float(val)
                if isinstance(val, (int, float)) and not isinstance(val, bool) and key != "irls_iterations"
                else val
            )
            if key in active
            else None
            for key, val in raw.items()
        }

    def canonical_key(self) -> tuple[tuple[str, Any], ...]:
        return tuple(sorted(self.canonical_dict().items()))


def canonical_method_key(method: FinalMethodConfig | dict[str, Any]) -> tuple[tuple[str, Any], ...]:
    cfg = method if isinstance(method, FinalMethodConfig) else FinalMethodConfig(**method)
    return cfg.canonical_key()


def canonical_method_dict(method: FinalMethodConfig | dict[str, Any]) -> dict[str, Any]:
    cfg = method if isinstance(method, FinalMethodConfig) else FinalMethodConfig(**method)
    return cfg.canonical_dict()


@dataclass
class FinalSolverResult:
    """Observable-only solver outputs, including exact geometry & local Fisher UQ scale."""

    estimate: np.ndarray
    estimated_bias_dbm: float
    residuals: np.ndarray
    raw_unbiased_residuals: np.ndarray
    weights: np.ndarray
    converged: bool
    outer_iterations: int
    inner_nfev: int
    objective_value: float
    gdop: float
    condition_number: float
    local_uq_scale_m: float
    multistart_candidates: int
    multistart_spread_m: float
    reflection_selected: bool
    temporal_instability: np.ndarray


@dataclass
class FinalTrialResult:
    """Per-trial evaluation record combining error with observable mathematical diagnostics."""

    stratum: str
    error_m: float
    converged: bool
    runtime_ms: float
    uq_scale_m: float
    estimated_bias_dbm: float
    gdop: float
    condition_number: float
    beacon_pca_aspect_ratio: float
    multistart_spread_m: float
    reflection_selected: bool
    weight_collapse_fraction: float
    residual_median_m: float
    residual_mad_m: float
    abs_residual_q50_m: float
    abs_residual_q90_m: float
    residual_skewness: float
    residual_kurtosis: float
    temporal_std_q50: float
    temporal_std_q90: float
    mobile_true: np.ndarray
    mobile_scores: np.ndarray


@dataclass
class FinalExperimentResult:
    """Serializable capstone experiment record."""

    experiment_id: str
    split: str
    method: dict[str, Any]
    method_kind: str
    canonical_method: dict[str, Any]
    scenarios: list[ScenarioConfig]
    metrics: dict[str, Any]
    slices: list[dict[str, Any]]
    agent_diagnostics: dict[str, Any]
    slice_name_map: dict[str, str]
    trials: list[FinalTrialResult]
    environment: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "experiment_id": self.experiment_id,
            "split": self.split,
            "method_kind": self.method_kind,
            "method": self.method,
            "canonical_method": self.canonical_method,
            "scenarios": [scenario.to_dict() for scenario in self.scenarios],
            "metrics": self.metrics,
            "slices": self.slices,
            "agent_diagnostics": self.agent_diagnostics,
            "slice_name_map": self.slice_name_map,
            "environment": self.environment,
        }
