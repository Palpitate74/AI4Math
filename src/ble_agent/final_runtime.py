"""Isolated capstone runtime, pre-run protocol snapshots, and RNG collision guards."""
from __future__ import annotations

import hashlib
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .models import ScenarioConfig
from .runtime import ROOT, artifact_root, atomic_json, data_digest, generator_identity

FINAL_SPLITS: tuple[str, ...] = (
    "final_validation",
    "final_calibration",
    "final_holdout_id",
    "final_holdout_ood",
)

# Already-disclosed midterm & legacy seeds that must never collide with capstone splits
DISCLOSED_SEEDS: set[int] = {
    1101, 1102, 2201, 2202, 2203, 3301, 3302, 3303,
    41001, 41002, 41003, 41004, 41005, 41006,
    51001, 51002, 51003, 51004, 51005, 51006,
}
_SIMULATOR_TRIAL_STRIDE = 10_007

_FINAL_EXECUTION_MODULES: tuple[str, ...] = (
    "final_models.py",
    "final_solvers.py",
    "calibration_uq.py",
    "diagnostics.py",
    "final_runtime.py",
    "final_experiment.py",
    "final_prompts.py",
    "final_agent.py",
    "final_graph.py",
)


def configure_final_run(run_id: str, *, subdir: str = "") -> Path:
    """Point BLE_ARTIFACT_DIR to an isolated artifacts/final/[subdir/]<run_id> folder."""
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,79}", run_id):
        raise ValueError("run-id must be a safe alphanumeric identifier")
    base = ROOT / "artifacts" / "final"
    if subdir:
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,79}", subdir):
            raise ValueError("subdir must be a safe alphanumeric identifier")
        path = base / subdir / run_id
    else:
        path = base / run_id
    os.environ["BLE_ARTIFACT_DIR"] = str(path)
    return path


def final_execution_identity() -> dict[str, Any]:
    import scipy

    hashes: dict[str, str] = {}
    for name in _FINAL_EXECUTION_MODULES:
        file_path = ROOT / "src" / "ble_agent" / name
        if file_path.exists():
            hashes[name] = hashlib.sha256(file_path.read_bytes()).hexdigest()
    runner = ROOT / "scripts" / "run_final.py"
    if runner.exists():
        hashes["scripts/run_final.py"] = hashlib.sha256(runner.read_bytes()).hexdigest()
    return {"version": "capstone-v1", "scipy": scipy.__version__, "source_sha256": hashes}


def validate_disjoint_rng_streams(split_scenarios: dict[str, list[dict[str, Any]]]) -> None:
    """Verify strictly disjoint seeds and zero mod-10007 RNG collisions across splits & midterm."""
    seen_seeds: dict[int, str] = {}
    seen_mod: dict[int, str] = {}
    disclosed_mod = {s % _SIMULATOR_TRIAL_STRIDE: s for s in DISCLOSED_SEEDS}

    for split, items in split_scenarios.items():
        for item in items:
            seed = int(item["seed"])
            if seed in DISCLOSED_SEEDS:
                raise RuntimeError(f"Split {split} reuses disclosed seed {seed}")
            residue = seed % _SIMULATOR_TRIAL_STRIDE
            if residue in disclosed_mod:
                raise RuntimeError(
                    f"Split {split} seed {seed} collides mod {_SIMULATOR_TRIAL_STRIDE} with disclosed seed {disclosed_mod[residue]}"
                )
            if seed in seen_seeds:
                raise RuntimeError(f"Duplicate seed {seed} across {seen_seeds[seed]} and {split}")
            if residue in seen_mod:
                raise RuntimeError(
                    f"RNG stream mod-{_SIMULATOR_TRIAL_STRIDE} collision for seed {seed} ({split}) with {seen_mod[residue]}"
                )
            if item.get("metadata_mode", "observable") != "observable":
                raise RuntimeError(f"Split {split} scenario {item.get('name')} must use observable metadata")
            seen_seeds[seed] = f"{split}:{item.get('name')}"
            seen_mod[residue] = f"{split}:{item.get('name')}(seed={seed})"


def freeze_final_scenarios(splits: list[str] | tuple[str, ...] = FINAL_SPLITS) -> dict[str, Any]:
    """Pre-run snapshot & manifest for capstone runs. Refuses retroactive registration or drift."""
    for split in splits:
        if split not in FINAL_SPLITS:
            raise ValueError(f"unsupported capstone snapshot split: {split}")

    directory = artifact_root() / "protocol"
    manifest_path = directory / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("generator") != generator_identity():
            raise RuntimeError("Generator changed; use a new capstone run-id")
        if manifest.get("execution") != final_execution_identity():
            raise RuntimeError("Capstone solver/agent execution code changed; use a new run-id")
        for split in splits:
            snap_file = directory / f"{split}_scenarios.json"
            if not snap_file.exists():
                raise RuntimeError(f"Missing frozen capstone snapshot for {split}")
            raw = json.loads(snap_file.read_text(encoding="utf-8"))
            if data_digest(raw) != manifest["scenario_digests"].get(split):
                raise RuntimeError(f"Frozen capstone scenario snapshot tampered: {split}")
        return manifest

    if any((artifact_root() / "experiments").glob("*.json")):
        raise RuntimeError("Existing experiments lack pre-run capstone manifest; use a new run-id")

    expanded_by_split: dict[str, list[dict[str, Any]]] = {}
    for split in splits:
        raw = json.loads((ROOT / "configs" / f"{split}_scenarios.json").read_text(encoding="utf-8"))
        expanded_by_split[split] = [ScenarioConfig(**item).to_dict() for item in raw]
    validate_disjoint_rng_streams(expanded_by_split)

    digests: dict[str, str] = {}
    for split, expanded in expanded_by_split.items():
        target = directory / f"{split}_scenarios.json"
        if not target.exists():
            atomic_json(target, expanded, exclusive=True)
        digests[split] = data_digest(expanded)

    manifest = {
        "provenance": "pre_run_snapshot",
        "protocol_version": "capstone-v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "scenario_digests": digests,
        "generator": generator_identity(),
        "execution": final_execution_identity(),
    }
    atomic_json(manifest_path, manifest, exclusive=True)
    return manifest
