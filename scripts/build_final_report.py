"""Build the offline Chinese capstone PDF report from existing finalized run artifacts.

Never executes experiments, never invokes LLM APIs, and never loads `.env.local`.
"""
from __future__ import annotations

import argparse

from ble_agent.final_report import build_final_report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True, help="Capstone run ID under artifacts/final/<run-id>")
    parser.add_argument(
        "--benchmark-id",
        default=None,
        help="Optional equal-budget benchmark ID under artifacts/final/benchmarks/<benchmark-id>",
    )
    args = parser.parse_args()
    pdf_path = build_final_report(args.run_id, benchmark_id=args.benchmark_id)
    print(f"Capstone report built: {pdf_path}")


if __name__ == "__main__":
    main()
