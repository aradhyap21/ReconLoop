"""Command-line interface: ``python -m reconloop`` (or ``python main.py``).

Usage::

    python -m reconloop --seed 42                 # full run (agent needs credentials)
    python -m reconloop --seed 42 --no-agent      # deterministic layers only
    python -m reconloop --skip-generate --data-dir path/to/csvs
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import date
from pathlib import Path

from dotenv import load_dotenv

from reconloop.agent.agent import agent_model
from reconloop.data.generator import generate
from reconloop.pipeline import run_pipeline

logger = logging.getLogger("reconloop")


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the ReconLoop reconciliation pipeline.")
    parser.add_argument("--seed", type=int, default=42,
                        help="Seed for synthetic data generation, in [0, 2^32-1] (default 42).")
    parser.add_argument("--data-dir", type=Path, default=Path("data/generated"),
                        help="Directory for input CSVs and ground_truth.json.")
    parser.add_argument("--output-dir", type=Path, default=Path("output"),
                        help="Directory for reconciliation_output.json, metrics.json, run_summary.json.")
    parser.add_argument("--skip-generate", action="store_true",
                        help="Use the files already in --data-dir instead of generating them.")
    parser.add_argument("--no-agent", action="store_true",
                        help="Do not call Claude; leftover rows are reported as UNEXPLAINED.")
    parser.add_argument("--no-eval", action="store_true",
                        help="Skip evaluation against ground_truth.json.")
    parser.add_argument("--no-traces", action="store_true",
                        help="Do not write per-case agent traces.")
    parser.add_argument("--as-of", type=date.fromisoformat, default=None,
                        help="Reconciliation date YYYY-MM-DD (default: last bank value date).")
    parser.add_argument("--log-level", default="INFO",
                        choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point.

    Returns:
        0 on success, 1 on any fatal error (traceback is logged).
    """
    args = _parse_args(argv)
    logging.basicConfig(level=args.log_level, format="%(levelname)s %(name)s: %(message)s")
    for name in ("matcher", "reconloop"):
        logging.getLogger(name).setLevel(min(logging.DEBUG if args.log_level == "DEBUG" else logging.INFO,
                                             logging.getLevelName(args.log_level)))
    load_dotenv()

    try:
        if not args.skip_generate:
            generate(args.seed, args.data_dir)
            logger.info("generated synthetic data (seed=%d) in %s", args.seed, args.data_dir)
        result = run_pipeline(
            args.data_dir, args.output_dir,
            use_agent=not args.no_agent, as_of=args.as_of,
            evaluate_output=not args.no_eval, write_traces=not args.no_traces,
        )
    except Exception:  # noqa: BLE001 - top-level guard: log traceback, exit non-zero
        logger.exception("pipeline failed")
        return 1

    s = result.agent_stats
    print("\nRun summary")
    print(f"  transactions      : {len(result.records)}")
    print(f"  resolved by layer : {json.dumps(result.layer_counts)}")
    print(f"  agent             : {result.agent_status} (model={agent_model()}, cases={s.cases}, "
          f"api_calls={s.api_calls}, tool_calls={s.tool_calls}, "
          f"tokens in/out={s.input_tokens}/{s.output_tokens})")
    print(f"  elapsed           : {result.elapsed_s}s")
    for label, path in result.files.items():
        print(f"  {label:<18}: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
