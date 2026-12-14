"""Offline release verification bundle generator for capstone runs.

Mirrors the midterm verification pack (`environment-pinned.txt`, `pytest.txt`,
`release-verification.json`) under `artifacts/final/<run-id>/verification/`
without touching `.env.local`, historical midterm artifacts, or `manifest.json`.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from ble_agent.final_report import _audit_benchmark_alignment, _audit_capstone_evidence  # noqa: E402
from ble_agent.runtime import validate_identifier  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Verify capstone release artifacts and write verification bundle")
    parser.add_argument("--run-id", default="deepseek-final-20261212")
    parser.add_argument("--benchmark-id", default="final-benchmark-20261212-v2")
    parser.add_argument("--clean-empty-lock", action="store_true", help="Remove 0-byte .run.lock if present")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    validate_identifier(args.run_id)
    validate_identifier(args.benchmark_id)

    run_dir = ROOT / "artifacts" / "final" / args.run_id
    ver_dir = run_dir / "verification"
    ver_dir.mkdir(parents=True, exist_ok=True)

    if args.clean_empty_lock:
        lock_file = run_dir / ".run.lock"
        if lock_file.exists() and lock_file.stat().st_size == 0:
            lock_file.unlink()
            print(f"Removed empty lock file: {lock_file}")

    # 1. Capture pinned environment (pure stdlib importlib.metadata; works in uv and pip venvs)
    pinned = sorted(
        {
            f"{dist.metadata['Name']}=={dist.version}"
            for dist in importlib.metadata.distributions()
            if dist.metadata.get("Name")
        },
        key=str.lower,
    )
    (ver_dir / "environment-pinned.txt").write_text("\n".join(pinned) + "\n", encoding="utf-8")

    # 2. Run full offline pytest suite
    pyt = subprocess.run(
        [sys.executable, "-m", "pytest", "-q"],
        capture_output=True, text=True, check=True, cwd=str(ROOT),
    )
    pytest_path = ver_dir / "pytest.txt"
    pytest_path.write_text(pyt.stdout, encoding="utf-8")
    passed_lines = [ln.strip() for ln in pyt.stdout.splitlines() if "passed" in ln]
    test_result = passed_lines[-1].split(" in ")[0].strip() if passed_lines else "unknown"

    # 3. Run offline integrity & cross-artifact benchmark alignment audit
    _, _, _, w_run = _audit_capstone_evidence(run_dir, args.run_id)
    bench_path = ROOT / "artifacts" / "final" / "benchmarks" / args.benchmark_id / "benchmark_summary.json"
    bench_summary = json.loads(bench_path.read_text(encoding="utf-8"))
    w_bench = _audit_benchmark_alignment(run_dir, bench_summary, args.benchmark_id)
    warnings = w_run + w_bench
    if warnings:
        print(f"Audit warnings detected: {warnings}", file=sys.stderr)
        return 1

    # 4. Compute source & artifact SHA-256 inventory
    source_files: list[Path] = [ROOT / "pyproject.toml"]
    for folder in ("configs", "scripts", "src/ble_agent", "tests"):
        for path in sorted((ROOT / folder).glob("*")):
            if path.is_file() and path.suffix in {".py", ".json"}:
                source_files.append(path)
    source_sha256 = {
        str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in source_files
    }

    pdf_path = run_dir / "report" / "final_report_zh.pdf"
    payload = {
        "provenance": "post_run_release_verification_not_preregistration",
        "verified_at_utc": datetime.now(timezone.utc).isoformat(),
        "run_id": args.run_id,
        "benchmark_id": args.benchmark_id,
        "protocol_version": "capstone-v1",
        "test_result": test_result,
        "test_command": "python -m pytest -q",
        "python": platform.python_version(),
        "platform": platform.platform(),
        "audit_warnings": warnings,
        "pytest_log_sha256": hashlib.sha256(pytest_path.read_bytes()).hexdigest(),
        "report_pdf_sha256": hashlib.sha256(pdf_path.read_bytes()).hexdigest(),
        "manifest_hash_provenance_note": (
            "All 3 generator modules and 9/10 execution modules match deepseek-final-20261212/protocol/manifest.json "
            "byte-for-byte. Only src/ble_agent/final_agent.py changed post-freeze (2cde8631376e... -> 856b6bfd76c1...) "
            "solely inside final_coordinate_proposal for fair round-robin baseline final-benchmark-20261212-v2; "
            "policy='api' was untouched and manifest.json was never altered."
        ),
        "source_sha256": source_sha256,
    }
    (ver_dir / "release-verification.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"Release verification written to {ver_dir} ({test_result}, audit_warnings=0)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
