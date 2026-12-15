"""Tests for reconloop.dashboard.app (helpers directly, rendering via Streamlit AppTest)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from streamlit.testing.v1 import AppTest

from reconloop.dashboard import app

APP_PATH = str(Path(__file__).resolve().parents[3] / "src" / "reconloop" / "dashboard" / "app.py")

RECORDS: list[dict[str, Any]] = [
    {
        "entity_id": "pay_1",
        "resolution": "matched",
        "matched_bank_row": "UTR1",
        "confidence": 1.0,
        "category": "EXACT_MATCH",
        "rationale": "exact",
        "resolved_by": "exact",
    },
    {
        "entity_id": "pay_2",
        "resolution": "exception",
        "matched_bank_row": None,
        "confidence": 1.0,
        "category": "DISPUTED",
        "rationale": "DISPUTED: disp_1",
        "resolved_by": "state_classifier",
    },
    {
        "entity_id": "pay_3",
        "resolution": "matched",
        "matched_bank_row": "UTR3",
        "confidence": 0.93,
        "category": "TAX_DEDUCTION",
        "rationale": "GST twice",
        "resolved_by": "agent",
    },
    {
        "entity_id": "pay_4",
        "resolution": "exception",
        "matched_bank_row": None,
        "confidence": 0.0,
        "category": "UNEXPLAINED",
        "rationale": "nothing fits",
        "resolved_by": "agent",
    },
]
METRICS = {
    "match_rate": 0.75,
    "precision": 1.0,
    "recall": 0.5,
    "per_category": {
        "matched": {"correct": 1, "incorrect": 1},
        "disputed": {"correct": 1, "incorrect": 0},
    },
    "confusion_cases": [{"entity_id": "pay_3", "predicted": "unexplained", "actual": "matched"}],
}


def _write(dir_: Path, records: Any = RECORDS, metrics: Any = METRICS) -> None:
    if records is not None:
        (dir_ / "reconciliation_output.json").write_text(json.dumps(records))
    if metrics is not None:
        (dir_ / "metrics.json").write_text(json.dumps(metrics))


def _run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> AppTest:
    monkeypatch.setenv("RECONLOOP_OUTPUT_DIR", str(tmp_path))
    return AppTest.from_file(APP_PATH, default_timeout=30).run()


# ---- helpers ---------------------------------------------------------------


def test_exception_rows_default_excludes_matched() -> None:
    rows = app.exception_rows(RECORDS, app.ALL_CATEGORIES, agent_only=False)
    assert [r["entity_id"] for r in rows] == ["pay_2", "pay_4"]
    assert list(rows[0]) == ["entity_id", "category", "rationale", "confidence"]


def test_exception_rows_agent_only_and_category() -> None:
    rows = app.exception_rows(RECORDS, app.ALL_CATEGORIES, agent_only=True)
    assert [r["entity_id"] for r in rows] == ["pay_3", "pay_4"]
    assert app.exception_rows(RECORDS, "DISPUTED", agent_only=True) == []
    assert [r["entity_id"] for r in app.exception_rows(RECORDS, "DISPUTED", False)] == ["pay_2"]


def test_category_counts_and_accuracy_table() -> None:
    assert app.category_counts(RECORDS) == {
        "EXACT_MATCH": 1,
        "TAX_DEDUCTION": 1,
        "DISPUTED": 1,
        "UNEXPLAINED": 1,
    }
    table = app.accuracy_table(METRICS)
    assert table[1] == {"category": "matched", "correct": 1, "incorrect": 1, "accuracy": "50.0%"}


def test_load_json_errors(tmp_path: Path) -> None:
    assert app.load_json(tmp_path / "nope.json", "missing") == (None, "missing")
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    data, err = app.load_json(bad, "missing")
    assert data is None and err is not None and err.startswith(app.PARSE_ERROR)


# ---- rendered app -----------------------------------------------------------


def test_missing_files_show_messages(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    at = _run(tmp_path, monkeypatch)
    errors = [e.value for e in at.error]
    assert app.MISSING_OUTPUT in errors and app.MISSING_METRICS in errors
    assert not at.exception


def test_missing_metrics_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _write(tmp_path, metrics=None)
    at = _run(tmp_path, monkeypatch)
    assert [e.value for e in at.error] == [app.MISSING_METRICS]
    assert at.metric[0].value == "4"
    assert not at.exception


def test_malformed_json_shows_parse_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _write(tmp_path)
    (tmp_path / "metrics.json").write_text("{oops")
    at = _run(tmp_path, monkeypatch)
    assert any(app.PARSE_ERROR in e.value for e in at.error)
    assert not at.exception


def test_full_render_metrics_filter_and_toggle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write(tmp_path)
    at = _run(tmp_path, monkeypatch)
    assert not at.exception and not at.error
    assert [m.value for m in at.metric] == ["4", "75.00%", "100.00%", "50.00%"]

    at.selectbox[0].set_value("ROUNDING").run()
    assert "No exceptions in this category" in [i.value for i in at.info]

    at.selectbox[0].set_value(app.ALL_CATEGORIES).run()
    at.toggle[0].set_value(True).run()
    assert not at.info
    exception_table = at.dataframe[-1].value
    assert list(exception_table["entity_id"]) == ["pay_3", "pay_4"]


# ---- per-scenario results ---------------------------------------------------

PER_CASE = {
    "short_credit": {"correct": 2, "incorrect": 0},
    "exact": {"correct": 140, "incorrect": 0},
    "utr_typo": {"correct": 1, "incorrect": 1},
    "mystery": {"correct": 0, "incorrect": 0},
}


def test_scenario_table_order_labels_and_accuracy() -> None:
    rows = app.scenario_table({"per_case": PER_CASE})
    assert [r["scenario"] for r in rows] == [
        "Exact match",
        "UTR typo",
        "Short credit (decoy)",
        "mystery",
    ]
    assert rows[0] == {
        "scenario": "Exact match",
        "handled_by": "Rules",
        "correct": 140,
        "incorrect": 0,
        "accuracy": 100.0,
    }
    assert rows[1]["handled_by"] == "Agent" and rows[1]["accuracy"] == 50.0
    assert rows[3]["handled_by"] == "—" and rows[3]["accuracy"] is None


def test_scenario_table_empty_and_agent_summary() -> None:
    assert app.scenario_table(METRICS) == []
    assert app.agent_scenario_summary([]) is None
    rows = app.scenario_table({"per_case": PER_CASE})
    assert app.agent_scenario_summary(rows) == "Agent-only scenarios: 3 of 4 rows correct"


def test_render_shows_scenario_table(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _write(tmp_path, metrics={**METRICS, "per_case": PER_CASE})
    at = _run(tmp_path, monkeypatch)
    assert not at.exception
    assert "Accuracy by scenario" in [h.value for h in at.subheader]
    assert "Agent-only scenarios: 3 of 4 rows correct" in [c.value for c in at.caption]
    tables = [d.value for d in at.dataframe]
    scenario_df = next(t for t in tables if "scenario" in t.columns)
    assert list(scenario_df["handled_by"]) == ["Rules", "Agent", "Agent", "—"]


def test_render_without_scenario_tags_explains(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write(tmp_path)
    at = _run(tmp_path, monkeypatch)
    assert any("no scenario tags" in c.value for c in at.caption)
