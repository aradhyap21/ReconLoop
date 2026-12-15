"""End-to-end tests for the ReconLoop pipeline (reconloop.pipeline / reconloop.cli).

The agent layer runs for real against a scripted fake Anthropic client, so the
whole loop (request → tool call → tool result → final JSON) is exercised
without network access.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from reconloop import cli, pipeline
from reconloop.agent.runner import AgentRunStats, run_agent_layer
from reconloop.agent.tools import TOOL_REGISTRY
from reconloop.io.loader import BankRow, SettlementRow
from reconloop.synthetic.generator import generate

SEED = 42


# ---------------------------------------------------------------------------
# Scripted fake client
# ---------------------------------------------------------------------------


@dataclass
class _Block:
    type: str
    text: str = ""
    name: str = ""
    id: str = ""
    input: dict[str, Any] = field(default_factory=dict)


@dataclass
class _Usage:
    input_tokens: int = 200
    output_tokens: int = 50


@dataclass
class _Response:
    content: list[_Block]
    stop_reason: str
    model: str = "claude-sonnet-5-5"
    usage: _Usage = field(default_factory=_Usage)


_FIELD = re.compile(r"^\s+(\w+):\s+(\S+)", re.MULTILINE)
_CANDIDATE = re.compile(
    r"UTR: (\S+), date: \S+, credit: (-?\d+) paise, gap_vs_batch_net: (-?\d+) paise, "
    r"narration: (.*)$",
    re.MULTILINE,
)


def _reference_matches(report_utr: str, bank_utr: str, narration: str) -> bool:
    """Same UTR, a one-character typo, or the report UTR quoted in the narration."""
    if bank_utr == report_utr or report_utr in narration:
        return True
    return (
        len(bank_utr) == len(report_utr)
        and sum(a != b for a, b in zip(bank_utr, report_utr, strict=True)) == 1
    )


class _FakeMessages:
    """Behaves like a careful model: measure the best candidate, then decide.

    Matches only when the reference is reconcilable AND the amount is exact or
    explained by one deduction; an unexplained shortfall is an exception.
    """

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> _Response:
        self.calls.append(kwargs)
        messages = kwargs["messages"]
        first = messages[0]["content"]
        fields = dict(_FIELD.findall(first))
        report_utr = fields["settlement_utr"]
        candidates = _CANDIDATE.findall(first)
        if not candidates:
            return self._final(
                "exception",
                None,
                0.9,
                "UNEXPLAINED",
                "No bank credit is close to this transaction.",
            )
        candidates.sort(key=lambda c: not _reference_matches(report_utr, c[0], c[3]))
        utr, credit, _gap, narration = candidates[0]

        if len(messages) == 1:
            pair = {
                "settlement_row": {
                    "amount": int(fields["batch_amount"]),
                    "fee": int(fields["batch_fee"]),
                    "tax": int(fields["batch_tax"]),
                },
                "bank_row": {"utr": utr, "credit_amount": int(credit)},
            }
            return _Response(
                content=[
                    _Block(
                        type="tool_use",
                        name="compute_variance",
                        id="tu_1",
                        input={"candidate_pair": pair},
                    )
                ],
                stop_reason="tool_use",
            )

        result = json.loads(messages[-1]["content"][0]["content"])
        if _reference_matches(report_utr, utr, narration):
            if result["gap_paise"] == 0 and utr != report_utr:
                return self._final(
                    "matched",
                    utr,
                    0.92,
                    "REFERENCE_MISMATCH",
                    "Amount is exact and the reference differs only by a typo "
                    "or appears in the narration.",
                )
            if result.get("likely_category") in ("TAX_DEDUCTION", "FEE_DEDUCTION"):
                return self._final(
                    "matched",
                    utr,
                    0.93,
                    result["likely_category"],
                    "The bank credit is short by exactly one deduction.",
                )
        return self._final(
            "exception",
            None,
            0.85,
            "PARTIAL_PAYMENT",
            "The bank paid less than the batch net and the gap is unexplained.",
        )

    @staticmethod
    def _final(
        resolution: str, utr: str | None, confidence: float, category: str, rationale: str
    ) -> _Response:
        payload = {
            "resolution": resolution,
            "matched_bank_row": utr,
            "confidence": confidence,
            "category": category,
            "rationale": rationale,
        }
        return _Response(
            content=[_Block(type="text", text=json.dumps(payload))], stop_reason="end_turn"
        )


class _FakeBeta:
    def __init__(self) -> None:
        self.messages = _FakeMessages()


class FakeClient:
    """Minimal stand-in for ``anthropic.Anthropic`` (only ``beta.messages``)."""

    def __init__(self) -> None:
        self.beta = _FakeBeta()


def _fake_runner(client: FakeClient) -> pipeline.AgentRunner:
    def runner(
        rows: list[SettlementRow],
        bank_rows: list[BankRow],
        stats: AgentRunStats,
        trace_dir: Path | None,
        batches: dict[str, list[SettlementRow]],
    ) -> list[Any]:
        return run_agent_layer(
            rows,
            bank_rows,
            client,
            TOOL_REGISTRY,  # type: ignore[arg-type]
            stats,
            trace_dir,
            batches,
        )

    return runner


@pytest.fixture()
def dataset(tmp_path: Path) -> Path:
    data_dir = tmp_path / "data"
    generate(SEED, data_dir)
    return data_dir


def _gt(data_dir: Path) -> dict[str, Any]:
    return json.loads((data_dir / "ground_truth.json").read_text())


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_full_pipeline_with_agent(
    dataset: Path, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    client = FakeClient()
    out = tmp_path / "out"
    with caplog.at_level(logging.WARNING):
        result = pipeline.run_pipeline(dataset, out, agent_runner=_fake_runner(client))

    records = json.loads((out / "reconciliation_output.json").read_text())
    gt = _gt(dataset)
    assert len(records) == len(gt)
    assert {r["entity_id"] for r in records} == set(gt)

    metrics = json.loads((out / "metrics.json").read_text())
    assert set(metrics) == {
        "match_rate",
        "precision",
        "recall",
        "per_category",
        "confusion_cases",
        "per_case",
    }
    assert metrics["match_rate"] == 1.0 and metrics["precision"] == 1.0
    assert "100% match rate" in caplog.text  # 100% triggers the "likely a bug" warning

    # Every layer contributed
    assert set(result.layer_counts) == {
        "exact",
        "tolerance",
        "deduction",
        "refund_tracer",
        "state_classifier",
        "agent",
    }
    assert result.agent_status == "ran"

    # The duplicated-GST batch is closed by the deduction rule, not the agent
    deduction = [r for r in records if r["resolved_by"] == "deduction"]
    assert len(deduction) == 1 and deduction[0]["category"] == "TAX_DEDUCTION"

    # The agent handles exactly the agent-only scenarios, and gets each one right
    agent_records = {r["entity_id"]: r for r in records if r["resolved_by"] == "agent"}
    by_case: dict[str, list[dict[str, Any]]] = {}
    for eid, rec in agent_records.items():
        by_case.setdefault(gt[eid]["case"], []).append(rec)
    assert sorted(by_case) == ["no_bank_match", "short_credit", "utr_in_narration", "utr_typo"]
    for case in ("utr_typo", "utr_in_narration"):
        assert all(
            r["resolution"] == "matched" and r["category"] == "REFERENCE_MISMATCH"
            for r in by_case[case]
        )
    assert all(r["resolution"] == "exception" for r in by_case["short_credit"])
    assert [r["category"] for r in by_case["no_bank_match"]] == ["UNEXPLAINED"]
    for eid in agent_records:
        assert (out / "agent_traces" / f"{eid}.json").exists()
    assert all(c == {"correct": c["correct"], "incorrect": 0} for c in metrics["per_case"].values())

    summary = json.loads((out / "run_summary.json").read_text())
    assert summary["total_transactions"] == len(gt)
    assert summary["deterministic_share"] >= 0.85
    assert summary["agent"]["api_calls"] == len(client.beta.messages.calls)


def test_pipeline_without_agent(dataset: Path, tmp_path: Path) -> None:
    result = pipeline.run_pipeline(dataset, tmp_path / "out", use_agent=False)
    assert result.agent_status == "disabled"
    assert result.metrics is not None
    # Rules never false-match, and the only misses are the agent-only matches
    gt = _gt(dataset)
    assert 0.95 < result.metrics.match_rate < 1.0
    assert result.metrics.precision == 1.0
    missed = {gt[c["entity_id"]]["case"] for c in result.metrics.confusion_cases}
    assert missed == {"utr_typo", "utr_in_narration"}
    assert result.metrics.per_case["short_credit"] == {"correct": 2, "incorrect": 0}
    assert all(r.category == "UNEXPLAINED" for r in result.records if r.resolved_by == "agent")


def test_agent_tool_loop_on_deduction_case(dataset: Path, tmp_path: Path) -> None:
    """The agent can still explain a duplicated-GST row through a real tool call."""
    from reconloop.io.loader import load_bank_statement, load_settlement_report

    rows = load_settlement_report(dataset / "settlement_report.csv")
    bank = load_bank_statement(dataset / "bank_statement.csv")
    out = pipeline.run_pipeline(dataset, tmp_path / "out", use_agent=False, evaluate_output=False)
    gst_id = next(r.entity_id for r in out.records if r.resolved_by == "deduction")
    gst_row = next(r for r in rows if r.entity_id == gst_id)

    client = FakeClient()
    stats = AgentRunStats()
    [result] = run_agent_layer(
        [gst_row],
        bank,
        client,
        TOOL_REGISTRY,  # type: ignore[arg-type]
        stats,
        tmp_path / "traces",
    )

    assert result.resolution == "matched" and result.category == "TAX_DEDUCTION"
    assert result.matched_bank_row == gst_row.settlement_utr
    assert stats.tool_calls == 1
    assert (tmp_path / "traces" / f"{gst_id}.json").exists()


def test_every_record_has_required_fields_and_valid_values(dataset: Path, tmp_path: Path) -> None:
    pipeline.run_pipeline(dataset, tmp_path / "out", use_agent=False, evaluate_output=False)
    records = json.loads((tmp_path / "out" / "reconciliation_output.json").read_text())
    assert not (tmp_path / "out" / "metrics.json").exists()
    for r in records:
        assert set(r) == {
            "entity_id",
            "resolution",
            "matched_bank_row",
            "confidence",
            "category",
            "rationale",
            "resolved_by",
        }
        assert r["resolution"] in {"matched", "pending", "exception", "unresolved"}
        assert (r["matched_bank_row"] is not None) == (r["resolution"] == "matched")
        assert 0.0 <= r["confidence"] <= 1.0
        assert r["rationale"]


def test_ground_truth_not_read_before_evaluation(
    dataset: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Matching and agent phases never open ground_truth.json."""
    (dataset / "ground_truth.json").rename(dataset / "hidden_gt.json")
    result = pipeline.run_pipeline(
        dataset, tmp_path / "out", use_agent=False, evaluate_output=False
    )
    assert len(result.records) > 0


def test_no_credentials_reports_unavailable(
    dataset: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for var in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"):
        monkeypatch.delenv(var, raising=False)

    class _NoCreds:
        api_key = auth_token = credentials = None

    monkeypatch.setattr(pipeline, "make_client", lambda: _NoCreds())
    result = pipeline.run_pipeline(dataset, tmp_path / "out")
    assert result.agent_status == "no_credentials"
    agent_rows = [r for r in result.records if r.resolved_by == "agent"]
    assert agent_rows and all(r.category == "UNEXPLAINED" for r in agent_rows)


def test_as_of_override_changes_pending(dataset: Path, tmp_path: Path) -> None:
    from datetime import date

    result = pipeline.run_pipeline(
        dataset, tmp_path / "out", use_agent=False, as_of=date(2030, 1, 1), evaluate_output=False
    )
    assert not any(r.resolution == "pending" for r in result.records)


def test_cli_success_and_failure(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    data_dir, out_dir = tmp_path / "d", tmp_path / "o"
    code = cli.main(
        [
            "--seed",
            "7",
            "--data-dir",
            str(data_dir),
            "--output-dir",
            str(out_dir),
            "--no-agent",
            "--log-level",
            "WARNING",
        ]
    )
    assert code == 0
    assert (out_dir / "reconciliation_output.json").exists()
    assert "Run summary" in capsys.readouterr().out

    empty = tmp_path / "empty"
    empty.mkdir()
    assert (
        cli.main(
            [
                "--skip-generate",
                "--data-dir",
                str(empty),
                "--output-dir",
                str(out_dir),
                "--log-level",
                "ERROR",
            ]
        )
        == 1
    )


def test_week_index_is_monday_based() -> None:
    from datetime import date

    assert pipeline.week_index(date(2024, 1, 1)) == pipeline.week_index(date(2024, 1, 7))
    assert pipeline.week_index(date(2024, 1, 8)) == pipeline.week_index(date(2024, 1, 1)) + 1


def test_python_m_reconloop_entry_point(tmp_path: Path) -> None:
    """``python -m reconloop`` runs the CLI."""
    import os
    import subprocess
    import sys

    repo = Path(__file__).resolve().parents[2]
    env = {**os.environ, "PYTHONPATH": str(repo / "src")}
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "reconloop",
            "--seed",
            "3",
            "--no-agent",
            "--log-level",
            "ERROR",
            "--data-dir",
            str(tmp_path / "d"),
            "--output-dir",
            str(tmp_path / "o"),
        ],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    assert (tmp_path / "o" / "metrics.json").exists()


def test_log_level_is_respected(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """--log-level WARNING suppresses INFO messages from reconloop loggers."""
    import logging

    root = logging.getLogger()
    saved = (root.level, list(root.handlers))
    root.handlers.clear()
    try:
        cli.main(
            [
                "--seed",
                "4",
                "--no-agent",
                "--log-level",
                "WARNING",
                "--data-dir",
                str(tmp_path / "d"),
                "--output-dir",
                str(tmp_path / "o"),
            ]
        )
    finally:
        root.handlers[:] = saved[1]
        root.setLevel(saved[0])
    assert "INFO reconloop" not in capsys.readouterr().err
