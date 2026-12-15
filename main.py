"""ReconLoop pipeline entry point.

Runs every stage in order::

    generate → load → exact → tolerance → refund tracer → state classifier
             → agent → write reconciliation_output.json → evaluate (metrics.json)

Usage::

    python main.py --seed 42                 # full run (agent needs credentials)
    python main.py --seed 42 --no-agent      # deterministic layers only
    python main.py --skip-generate --data-dir path/to/csvs

``ground_truth.json`` is opened only in the final evaluation step.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from agent.agent import (
    AgentResolution,
    AgentRunStats,
    agent_model,
    client_has_credentials,
    make_client,
    run_agent_layer,
)
from agent.tools import TOOL_REGISTRY
from data.generator import generate
from data.loader import BankRow, SettlementRow, load_bank_statement, load_settlement_report
from eval.harness import MetricsReport, evaluate
from eval.output_writer import OutputRecord, write_output
from matcher.exact import BatchResolution, build_bank_index, run_exact_pass
from matcher.refund_tracer import RefundTraceResolution, run_refund_tracer
from matcher.state_classifier import (
    ClassifiedRow,
    _load_holidays_from_env,
    run_state_classifier,
)
from matcher.tolerance import run_tolerance_pass

logger = logging.getLogger("reconloop")

AgentRunner = Callable[[list[SettlementRow], list[BankRow], AgentRunStats, Path | None],
                       list[AgentResolution]]
"""Signature of the agent stage, injectable for tests."""


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------


@dataclass
class PipelineResult:
    """Everything a pipeline run produced.

    Attributes:
        records:        One output record per settlement row, in report order.
        layer_counts:   Number of rows resolved by each layer.
        agent_stats:    Usage counters for the agent layer.
        agent_status:   ``ran``, ``disabled``, ``no_credentials`` or ``not_needed``.
        as_of:          Reconciliation date used by the pending rule.
        metrics:        Evaluation metrics, or ``None`` if evaluation was skipped.
        elapsed_s:      Wall-clock duration of the run in seconds.
    """

    records: list[OutputRecord]
    layer_counts: dict[str, int]
    agent_stats: AgentRunStats
    agent_status: str
    as_of: date
    metrics: MetricsReport | None = None
    elapsed_s: float = 0.0
    files: dict[str, str] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def week_index(d: date) -> int:
    """Return the Monday-based calendar-week index of *d* (settlement period)."""
    return (d.toordinal() - 1) // 7


def group_batches(rows: list[SettlementRow]) -> dict[str, list[SettlementRow]]:
    """Group settlement rows by ``settlement_id``, preserving report order."""
    batches: dict[str, list[SettlementRow]] = {}
    for row in rows:
        batches.setdefault(row.settlement_id, []).append(row)
    return batches


def _net(rows: list[SettlementRow]) -> int:
    return sum(r.amount - r.fee - r.tax for r in rows)


def _agent_unavailable(rows: list[SettlementRow], reason: str) -> list[AgentResolution]:
    """UNEXPLAINED results for rows the agent layer could not process."""
    return [
        AgentResolution(
            entity_id=row.entity_id,
            resolution="exception",
            matched_bank_row=None,
            confidence=0.0,
            category="UNEXPLAINED",
            rationale=reason,
        )
        for row in rows
    ]


def _default_agent_runner(
    rows: list[SettlementRow],
    bank_rows: list[BankRow],
    stats: AgentRunStats,
    trace_dir: Path | None,
) -> list[AgentResolution]:
    client = make_client()
    if not client_has_credentials(client):
        raise _NoCredentials()
    return run_agent_layer(rows, bank_rows, client, TOOL_REGISTRY, stats, trace_dir)


class _NoCredentials(Exception):
    """Raised when no Anthropic credentials are configured."""


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------


def run_pipeline(
    data_dir: Path,
    output_dir: Path,
    *,
    use_agent: bool = True,
    as_of: date | None = None,
    evaluate_output: bool = True,
    write_traces: bool = True,
    agent_runner: AgentRunner | None = None,
) -> PipelineResult:
    """Run all reconciliation stages on the CSVs in *data_dir*.

    Args:
        data_dir:        Directory holding ``settlement_report.csv``,
                         ``bank_statement.csv`` and (for evaluation)
                         ``ground_truth.json``.
        output_dir:      Directory for ``reconciliation_output.json``,
                         ``metrics.json``, ``run_summary.json`` and traces.
        use_agent:       Send leftover rows to the Claude agent layer.
        as_of:           Reconciliation date for the pending rule; defaults to
                         the bank statement's last value date.
        evaluate_output: Compare the output against ground truth.
        write_traces:    Write one JSON trace per agent case.
        agent_runner:    Replacement agent stage (tests inject a mock here).

    Returns:
        A :class:`PipelineResult`.
    """
    started = time.monotonic()
    output_dir.mkdir(parents=True, exist_ok=True)

    # ---- load -----------------------------------------------------------
    rows = load_settlement_report(data_dir / "settlement_report.csv")
    bank_rows = load_bank_statement(data_dir / "bank_statement.csv")
    logger.info("loaded %d settlement rows and %d bank rows", len(rows), len(bank_rows))
    rows_by_entity = {r.entity_id: r for r in rows}
    batches = group_batches(rows)
    bank_by_utr = {b.utr: b for b in bank_rows}
    if as_of is None:
        as_of = max((b.value_date for b in bank_rows), default=date.today())

    records: dict[str, OutputRecord] = {}

    # ---- exact + tolerance ---------------------------------------------
    bank_index, duplicate_utrs = build_bank_index(bank_rows)
    exact_resolved, residual_ids, dup_entity_ids = run_exact_pass(batches, bank_index, duplicate_utrs)
    tol_resolved, residual_ids = run_tolerance_pass(residual_ids, batches, bank_index)

    def record_batch(res: BatchResolution) -> None:
        paid = [rows_by_entity[e] for e in res.rows]
        net = _net(paid)
        credit = bank_index[res.bank_utr].credit_amount
        if res.pass_name == "exact":
            category = "EXACT_MATCH"
            rationale = f"EXACT_MATCH: batch net={net} paise equals bank credit={credit} paise (utr={res.bank_utr})"
        else:
            category = res.category or "ROUNDING"
            rationale = (
                f"ROUNDING: batch net={net} paise vs bank credit={credit} paise; "
                f"drift={credit - net} paise (utr={res.bank_utr})"
            )
        for entity_id in res.rows:
            records[entity_id] = OutputRecord(
                entity_id=entity_id, resolution="matched", matched_bank_row=res.bank_utr,
                confidence=1.0, category=category, rationale=rationale,
                resolved_by=res.pass_name,
            )

    for res in exact_resolved + tol_resolved:
        record_batch(res)
    for entity_id in dup_entity_ids:
        row = rows_by_entity[entity_id]
        records[entity_id] = OutputRecord(
            entity_id=entity_id, resolution="exception", matched_bank_row=None,
            confidence=1.0, category="DATA_INSUFFICIENT",
            rationale=f"DATA_INSUFFICIENT: settlement_utr={row.settlement_utr} appears on more than one bank row",
            resolved_by="exact",
        )
    logger.debug("exact=%d batches, tolerance=%d batches", len(exact_resolved), len(tol_resolved))

    # ---- cross-period refund tracer ------------------------------------
    consumed: set[str] = {res.bank_utr for res in exact_resolved + tol_resolved}
    carry: dict[str, list[SettlementRow]] = {}
    for sid, batch in batches.items():
        leftover = [r for r in batch if r.entity_id not in records]
        if leftover:
            carry[sid] = leftover

    bank_by_week: dict[int, list[BankRow]] = {}
    for b in bank_rows:
        bank_by_week.setdefault(week_index(b.value_date), []).append(b)

    by_period: dict[int, list[str]] = {}
    for sid in carry:
        period = week_index(min(r.created_at for r in batches[sid]).date())
        by_period.setdefault(period, []).append(sid)

    refund_resolved: list[tuple[RefundTraceResolution, int]] = []
    residual_entities: list[str] = []
    for period in sorted(by_period):
        window = {1: bank_by_week.get(period + 1, []), 2: bank_by_week.get(period + 2, [])}
        resolved, still = run_refund_tracer(by_period[period], carry, window, consumed)
        refund_resolved.extend((r, period) for r in resolved)
        residual_entities.extend(still)

    for ref, _period in refund_resolved:
        row = rows_by_entity[ref.entity_id]
        records[ref.entity_id] = OutputRecord(
            entity_id=ref.entity_id, resolution="matched", matched_bank_row=ref.bank_utr,
            confidence=1.0, category="CROSS_PERIOD_REFUND",
            rationale=(
                f"CROSS_PERIOD_REFUND: refund amount={row.amount} paise deducted by bank "
                f"adjustment {ref.bank_utr} in period N+{ref.period_offset}"
            ),
            resolved_by="refund_tracer",
        )

    # ---- state classifier ----------------------------------------------
    report_order = {r.entity_id: i for i, r in enumerate(rows)}
    residual_entities.sort(key=report_order.__getitem__)
    classified, unresolved_ids = run_state_classifier(
        residual_entities, rows_by_entity, batches, _load_holidays_from_env(),
        as_of=as_of, bank_utrs=set(bank_by_utr),
    )
    for c in classified:
        records[c.entity_id] = _classified_record(c)

    # ---- agent ----------------------------------------------------------
    stats = AgentRunStats()
    unresolved_rows = [rows_by_entity[e] for e in unresolved_ids]
    agent_results: list[AgentResolution]
    if not unresolved_rows:
        agent_status, agent_results = "not_needed", []
    elif not use_agent:
        agent_status = "disabled"
        agent_results = _agent_unavailable(unresolved_rows, "Agent layer disabled (--no-agent)")
    else:
        runner = agent_runner or _default_agent_runner
        trace_dir = output_dir / "agent_traces" if write_traces else None
        try:
            agent_results = runner(unresolved_rows, bank_rows, stats, trace_dir)
            agent_status = "ran"
        except _NoCredentials:
            logger.warning("no Anthropic credentials configured; skipping the agent layer")
            agent_status = "no_credentials"
            agent_results = _agent_unavailable(
                unresolved_rows, "Agent API unavailable: no Anthropic credentials configured"
            )
    for a in agent_results:
        records[a.entity_id] = OutputRecord(
            entity_id=a.entity_id, resolution=a.resolution, matched_bank_row=a.matched_bank_row,
            confidence=a.confidence, category=a.category, rationale=a.rationale,
            resolved_by="agent",
        )

    # ---- output ---------------------------------------------------------
    ordered: list[OutputRecord] = []
    for row in rows:
        rec = records.get(row.entity_id)
        if rec is None:  # should never happen; Requirement 6.3 safety net
            rec = OutputRecord(
                entity_id=row.entity_id, resolution="unresolved", matched_bank_row=None,
                confidence=0.0, category="UNEXPLAINED",
                rationale="No layer produced a resolution", resolved_by="agent",
            )
        ordered.append(rec)

    output_path = output_dir / "reconciliation_output.json"
    write_output(ordered, output_path)

    layer_counts: dict[str, int] = {}
    for rec in ordered:
        layer_counts[rec.resolved_by] = layer_counts.get(rec.resolved_by, 0) + 1

    result = PipelineResult(
        records=ordered, layer_counts=layer_counts, agent_stats=stats,
        agent_status=agent_status, as_of=as_of,
        files={"output": str(output_path)},
    )

    # ---- evaluation (only phase that reads ground truth) ---------------
    if evaluate_output:
        metrics_path = output_dir / "metrics.json"
        result.metrics = evaluate(data_dir / "ground_truth.json", output_path, metrics_path)
        result.files["metrics"] = str(metrics_path)

    result.elapsed_s = round(time.monotonic() - started, 3)
    summary_path = output_dir / "run_summary.json"
    _write_summary(result, summary_path)
    result.files["summary"] = str(summary_path)
    return result


def _classified_record(c: ClassifiedRow) -> OutputRecord:
    return OutputRecord(
        entity_id=c.entity_id, resolution=c.resolution, matched_bank_row=None,
        confidence=1.0, category=c.category, rationale=c.rationale,
        resolved_by="state_classifier",
    )


def _write_summary(result: PipelineResult, path: Path) -> None:
    """Write run statistics (layer counts, agent usage, timing) as JSON."""
    total = len(result.records)
    deterministic = total - result.layer_counts.get("agent", 0)
    summary: dict[str, Any] = {
        "total_transactions": total,
        "as_of": result.as_of.isoformat(),
        "layer_counts": result.layer_counts,
        "deterministic_share": round(deterministic / total, 4) if total else 0.0,
        "agent_status": result.agent_status,
        "agent_model": agent_model(),
        "agent": asdict(result.agent_stats),
        "elapsed_s": result.elapsed_s,
    }
    with path.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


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
