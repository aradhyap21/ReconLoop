"""Tests for eval/harness.py.

Covers:
- Property 19: Evaluation Metric Formulas        (sub-task 13.2)
- Property 20: Confusion Case Completeness       (sub-task 13.3)
- Unit tests                                     (sub-task 13.4)
"""

import json
import logging
import tempfile
from pathlib import Path
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from reconloop.eval.harness import MetricsReport, evaluate

# ---------------------------------------------------------------------------
# Hypothesis strategies
# ---------------------------------------------------------------------------

# Ground-truth vocabulary
RESOLUTION_VALUES = ["matched", "pending", "disputed", "data_insufficient", "unexplained"]

# Pipeline output (resolution, category) pairs and the ground-truth label each
# one canonicalises to.
PREDICTION_VALUES: dict[str, tuple[str, str]] = {
    "matched": ("matched", "ROUNDING"),
    "pending": ("pending", "PENDING_SETTLEMENT"),
    "disputed": ("exception", "DISPUTED"),
    "data_insufficient": ("exception", "DATA_INSUFFICIENT"),
    "unexplained": ("exception", "UNEXPLAINED"),
    "unresolved": ("unresolved", "UNEXPLAINED"),
}


def _make_prediction(entity_id: str, label: str) -> dict[str, Any]:
    """Output record whose canonical label is *label*."""
    resolution, category = PREDICTION_VALUES[label]
    return _make_output_record(entity_id, resolution, category=category)


@st.composite
def prediction_strategy(draw: st.DrawFn) -> dict[str, str]:
    """Build a single prediction record with entity_id, predicted, and actual."""
    entity_id = draw(
        st.text(
            min_size=4,
            max_size=20,
            alphabet=st.characters(whitelist_categories=("Ll", "Lu", "Nd")),
        )
    )
    predicted = draw(st.sampled_from(sorted(PREDICTION_VALUES)))
    actual = draw(st.sampled_from(RESOLUTION_VALUES))
    return {"entity_id": entity_id, "predicted": predicted, "actual": actual}


# ---------------------------------------------------------------------------
# Fixture helpers
# ---------------------------------------------------------------------------


def _write_ground_truth(path: Path, entries: dict[str, dict[str, Any]]) -> None:
    """Write a ground_truth.json file."""
    with path.open("w", encoding="utf-8") as fh:
        json.dump(entries, fh, indent=2)


def _write_output(path: Path, records: list[dict[str, Any]]) -> None:
    """Write a reconciliation_output.json file."""
    with path.open("w", encoding="utf-8") as fh:
        json.dump(records, fh, indent=2)


def _make_gt_entry(resolution: str, bank_utr: str | None = None) -> dict[str, Any]:
    return {"resolution": resolution, "bank_utr": bank_utr}


def _make_output_record(
    entity_id: str,
    resolution: str,
    category: str = "UNEXPLAINED",
    matched_bank_row: str | None = None,
) -> dict[str, Any]:
    return {
        "entity_id": entity_id,
        "resolution": resolution,
        "matched_bank_row": matched_bank_row,
        "confidence": 1.0,
        "category": category,
        "rationale": "test",
        "resolved_by": "exact",
    }


def _run_evaluate(
    gt: dict[str, dict[str, Any]],
    output: list[dict[str, Any]],
) -> tuple[MetricsReport, dict[str, Any]]:
    """Write temp files, run evaluate(), return (report, metrics_json_dict)."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        gt_path = tmp / "ground_truth.json"
        out_path = tmp / "reconciliation_output.json"
        metrics_path = tmp / "metrics.json"

        _write_ground_truth(gt_path, gt)
        _write_output(out_path, output)

        report = evaluate(gt_path, out_path, metrics_path)

        with metrics_path.open(encoding="utf-8") as fh:
            metrics_json: dict[str, Any] = json.load(fh)

    return report, metrics_json


# ---------------------------------------------------------------------------
# Property 19: Evaluation Metric Formulas
# Feature: reconloop, Property 19: Evaluation metric formulas
# ---------------------------------------------------------------------------


@given(predictions=st.lists(prediction_strategy(), min_size=0, max_size=50))
@settings(max_examples=100)
def test_property_19_evaluation_metric_formulas(
    predictions: list[dict[str, str]],
) -> None:
    """**Validates: Requirements 7.1**

    Generate arbitrary (predicted, actual) classification pairs; compute TP, FP,
    FN, precision, recall, match_rate from first principles; assert harness
    produces identical values.

    # Feature: reconloop, Property 19: Evaluation metric formulas
    """
    # De-duplicate entity_ids so every id is unique
    seen_ids: set[str] = set()
    unique_preds: list[dict[str, str]] = []
    for i, p in enumerate(predictions):
        eid = f"{p['entity_id']}_{i}"
        if eid not in seen_ids:
            seen_ids.add(eid)
            unique_preds.append({**p, "entity_id": eid})

    # Build ground truth and output files from the prediction pairs
    gt: dict[str, dict[str, Any]] = {
        p["entity_id"]: _make_gt_entry(p["actual"]) for p in unique_preds
    }
    output_records: list[dict[str, Any]] = [
        _make_prediction(p["entity_id"], p["predicted"]) for p in unique_preds
    ]

    # First-principles calculations
    tp = sum(
        1 for p in unique_preds
        if p["predicted"] == "matched" and p["actual"] == "matched"
    )
    fp = sum(
        1 for p in unique_preds
        if p["predicted"] == "matched" and p["actual"] != "matched"
    )
    fn = sum(
        1 for p in unique_preds
        if p["actual"] == "matched" and p["predicted"] != "matched"
    )
    expected_precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    expected_recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0

    correct = sum(1 for p in unique_preds if p["predicted"] == p["actual"])
    total = len(unique_preds)
    expected_match_rate = correct / total if total > 0 else 0.0

    if not unique_preds:
        # No ground-truth entries → match_rate = 0.0 (0/0 edge case → 0.0)
        return

    report, _ = _run_evaluate(gt, output_records)

    assert abs(report.match_rate - expected_match_rate) < 1e-9, (
        f"match_rate: expected {expected_match_rate}, got {report.match_rate}"
    )
    assert abs(report.precision - expected_precision) < 1e-9, (
        f"precision: expected {expected_precision}, got {report.precision}"
    )
    assert abs(report.recall - expected_recall) < 1e-9, (
        f"recall: expected {expected_recall}, got {report.recall}"
    )


# ---------------------------------------------------------------------------
# Property 20: Confusion Case Completeness
# Feature: reconloop, Property 20: Confusion case completeness
# ---------------------------------------------------------------------------


@st.composite
def overlap_strategy(draw: st.DrawFn) -> tuple[
    dict[str, dict[str, Any]],
    list[dict[str, Any]],
    set[str],
    set[str],
]:
    """Build ground truth and output with varied overlap for confusion case testing.

    Returns:
        (gt_dict, output_records, missing_ids, mismatch_ids)
    """
    n_total = draw(st.integers(min_value=1, max_value=20))
    entity_ids = [f"pay_{i:04d}" for i in range(n_total)]

    gt: dict[str, dict[str, Any]] = {}
    output_records: list[dict[str, Any]] = []
    missing_ids: set[str] = set()
    mismatch_ids: set[str] = set()

    for eid in entity_ids:
        actual = draw(st.sampled_from(RESOLUTION_VALUES))
        gt[eid] = _make_gt_entry(actual)

        include_in_output = draw(st.booleans())
        if include_in_output:
            predicted = draw(st.sampled_from(sorted(PREDICTION_VALUES)))
            output_records.append(_make_prediction(eid, predicted))
            if predicted != actual:
                mismatch_ids.add(eid)
        else:
            # Entity present in GT but absent from output → predicted="missing"
            missing_ids.add(eid)
            mismatch_ids.add(eid)

    return gt, output_records, missing_ids, mismatch_ids


@given(data=overlap_strategy())
@settings(max_examples=100)
def test_property_20_confusion_case_completeness(
    data: tuple[
        dict[str, dict[str, Any]],
        list[dict[str, Any]],
        set[str],
        set[str],
    ],
) -> None:
    """**Validates: Requirements 7.5, 7.8**

    Every mismatched entity_id (including those absent from output) must
    appear in confusion_cases; absent entity_ids must appear with
    predicted="missing".

    # Feature: reconloop, Property 20: Confusion case completeness
    """
    gt, output_records, missing_ids, expected_mismatch_ids = data

    report, _ = _run_evaluate(gt, output_records)

    confusion_entity_ids = {c["entity_id"] for c in report.confusion_cases}

    # Every expected mismatch must be in confusion_cases
    for eid in expected_mismatch_ids:
        assert eid in confusion_entity_ids, (
            f"Expected confusion case for entity_id={eid!r} not found in "
            f"confusion_cases: {confusion_entity_ids}"
        )

    # Missing entity_ids must have predicted="missing"
    missing_cases = {
        c["entity_id"]: c["predicted"]
        for c in report.confusion_cases
        if c["predicted"] == "missing"
    }
    for eid in missing_ids:
        assert eid in missing_cases, (
            f"entity_id={eid!r} is missing from output but has no confusion_case "
            f"with predicted='missing'"
        )

    # No spurious confusion cases — only real mismatches should be listed
    for case in report.confusion_cases:
        assert case["entity_id"] in expected_mismatch_ids, (
            f"Unexpected confusion case for entity_id={case['entity_id']!r}; "
            f"predicted={case['predicted']!r}, actual={case['actual']!r}"
        )


# ---------------------------------------------------------------------------
# Unit tests (sub-task 13.4)
# ---------------------------------------------------------------------------


def test_unit_known_precision_recall_values() -> None:
    """Hand-crafted 10-row fixture with known TP/FP/FN values.

    Ground truth:
      6 rows → "matched"
      4 rows → "pending"

    Output predictions:
      5 of the 6 "matched" GT rows predicted as "matched"  → TP=5
      1 of the 6 "matched" GT rows predicted as "pending"  → FN=1
      2 of the 4 "pending" GT rows predicted as "matched"  → FP=2
      2 of the 4 "pending" GT rows predicted as "pending"  → TN=2 (correct)

    Expected:
      TP=5, FP=2, FN=1
      precision = 5/(5+2) ≈ 0.7143
      recall    = 5/(5+1) ≈ 0.8333
      correct   = 5 + 2 = 7 (5 correct matched + 2 correct pending)
      match_rate = 7/10 = 0.70
    """
    gt = {
        "pay_m1": _make_gt_entry("matched", "UTR001"),
        "pay_m2": _make_gt_entry("matched", "UTR002"),
        "pay_m3": _make_gt_entry("matched", "UTR003"),
        "pay_m4": _make_gt_entry("matched", "UTR004"),
        "pay_m5": _make_gt_entry("matched", "UTR005"),
        "pay_m6": _make_gt_entry("matched", "UTR006"),
        "pay_p1": _make_gt_entry("pending"),
        "pay_p2": _make_gt_entry("pending"),
        "pay_p3": _make_gt_entry("pending"),
        "pay_p4": _make_gt_entry("pending"),
    }
    output = [
        _make_output_record("pay_m1", "matched", matched_bank_row="UTR001"),
        _make_output_record("pay_m2", "matched", matched_bank_row="UTR002"),
        _make_output_record("pay_m3", "matched", matched_bank_row="UTR003"),
        _make_output_record("pay_m4", "matched", matched_bank_row="UTR004"),
        _make_output_record("pay_m5", "matched", matched_bank_row="UTR005"),
        _make_output_record("pay_m6", "pending"),    # FN: GT=matched, pred=pending
        _make_output_record("pay_p1", "matched"),    # FP: GT=pending, pred=matched
        _make_output_record("pay_p2", "matched"),    # FP: GT=pending, pred=matched
        _make_output_record("pay_p3", "pending"),    # correct
        _make_output_record("pay_p4", "pending"),    # correct
    ]

    report, metrics_json = _run_evaluate(gt, output)

    assert abs(report.precision - 5 / 7) < 1e-9, f"precision={report.precision}"
    assert abs(report.recall - 5 / 6) < 1e-9, f"recall={report.recall}"
    assert abs(report.match_rate - 0.7) < 1e-9, f"match_rate={report.match_rate}"

    # Verify metrics.json has the same values
    assert abs(metrics_json["precision"] - 5 / 7) < 1e-9
    assert abs(metrics_json["recall"] - 5 / 6) < 1e-9
    assert abs(metrics_json["match_rate"] - 0.7) < 1e-9


def test_unit_100_percent_match_rate_warning(caplog: pytest.LogCaptureFixture) -> None:
    """100% match rate triggers the expected warning log."""
    gt = {
        "pay_a": _make_gt_entry("matched", "UTR001"),
        "pay_b": _make_gt_entry("pending"),
    }
    output = [
        _make_output_record("pay_a", "matched", matched_bank_row="UTR001"),
        _make_output_record("pay_b", "pending"),
    ]

    with caplog.at_level(logging.WARNING, logger="eval.harness"):
        report, _ = _run_evaluate(gt, output)

    assert report.match_rate == 1.0
    assert any(
        "100% match rate detected" in record.message
        for record in caplog.records
    ), f"Expected 100% match rate warning. Got: {[r.message for r in caplog.records]}"


def test_unit_extra_entity_id_in_output_skipped_with_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Extra entity_id in output (not in ground truth) is logged and excluded from metrics."""
    gt = {
        "pay_known": _make_gt_entry("matched", "UTR001"),
    }
    output = [
        _make_output_record("pay_known", "matched", matched_bank_row="UTR001"),
        _make_output_record("pay_extra", "pending"),   # not in GT
    ]

    with caplog.at_level(logging.WARNING, logger="eval.harness"):
        report, _ = _run_evaluate(gt, output)

    # Warning must be logged for the extra entity_id
    assert any(
        "pay_extra" in record.message
        for record in caplog.records
    ), f"Expected warning for 'pay_extra'. Got: {[r.message for r in caplog.records]}"

    # Extra entity_id must NOT appear in confusion_cases
    confusion_ids = {c["entity_id"] for c in report.confusion_cases}
    assert "pay_extra" not in confusion_ids

    # Metrics should only reflect the known entity
    assert report.match_rate == 1.0  # pay_known is correct
    assert report.precision == 1.0
    assert report.recall == 1.0


def test_unit_missing_entity_id_counted_as_incorrect() -> None:
    """entity_id in ground truth but absent from output → predicted='missing' in confusion_cases."""
    gt = {
        "pay_present": _make_gt_entry("matched", "UTR001"),
        "pay_absent": _make_gt_entry("matched", "UTR002"),
    }
    output = [
        _make_output_record("pay_present", "matched", matched_bank_row="UTR001"),
        # pay_absent intentionally omitted
    ]

    report, _ = _run_evaluate(gt, output)

    # pay_absent must appear in confusion_cases with predicted="missing"
    missing_cases = [
        c for c in report.confusion_cases if c["entity_id"] == "pay_absent"
    ]
    assert len(missing_cases) == 1, (
        f"Expected exactly one confusion case for 'pay_absent', got {missing_cases}"
    )
    assert missing_cases[0]["predicted"] == "missing"
    assert missing_cases[0]["actual"] == "matched"

    # match_rate: 1 correct out of 2 total → 0.5
    assert abs(report.match_rate - 0.5) < 1e-9


def test_unit_metrics_json_written_with_correct_structure() -> None:
    """metrics.json contains all required top-level keys with correct types."""
    gt = {
        "pay_1": _make_gt_entry("matched", "UTR001"),
        "pay_2": _make_gt_entry("pending"),
    }
    output = [
        _make_output_record("pay_1", "matched", matched_bank_row="UTR001"),
        _make_output_record("pay_2", "pending"),
    ]

    _, metrics_json = _run_evaluate(gt, output)

    # Required top-level keys
    assert "match_rate" in metrics_json
    assert "precision" in metrics_json
    assert "recall" in metrics_json
    assert "per_category" in metrics_json
    assert "confusion_cases" in metrics_json

    # Types
    assert isinstance(metrics_json["match_rate"], float)
    assert isinstance(metrics_json["precision"], float)
    assert isinstance(metrics_json["recall"], float)
    assert isinstance(metrics_json["per_category"], dict)
    assert isinstance(metrics_json["confusion_cases"], list)

    # per_category structure
    for _cat, counts in metrics_json["per_category"].items():
        assert "correct" in counts
        assert "incorrect" in counts
        assert isinstance(counts["correct"], int)
        assert isinstance(counts["incorrect"], int)


def test_unit_human_readable_summary_printed_to_stdout(capsys: pytest.CaptureFixture[str]) -> None:
    """evaluate() prints a human-readable summary to stdout."""
    gt = {
        "pay_1": _make_gt_entry("matched", "UTR001"),
        "pay_2": _make_gt_entry("pending"),
        "pay_3": _make_gt_entry("exception"),
    }
    output = [
        _make_output_record("pay_1", "matched", matched_bank_row="UTR001"),
        _make_output_record("pay_2", "exception"),   # mismatch → confusion case
        _make_output_record("pay_3", "exception"),   # correct
    ]

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        gt_path = tmp / "ground_truth.json"
        out_path = tmp / "reconciliation_output.json"
        metrics_path = tmp / "metrics.json"

        _write_ground_truth(gt_path, gt)
        _write_output(out_path, output)

        evaluate(gt_path, out_path, metrics_path)

    captured = capsys.readouterr()
    stdout = captured.out

    # Summary must contain headline metric labels
    assert "Match Rate" in stdout or "match_rate" in stdout.lower()
    assert "Precision" in stdout or "precision" in stdout.lower()
    assert "Recall" in stdout or "recall" in stdout.lower()
    # Confusion case must be listed
    assert "pay_2" in stdout


def test_unit_all_correct_no_confusion_cases() -> None:
    """When all predictions match ground truth, confusion_cases is empty."""
    gt = {
        "pay_a": _make_gt_entry("matched", "UTR001"),
        "pay_b": _make_gt_entry("pending"),
        "pay_c": _make_gt_entry("unexplained"),
        "pay_d": _make_gt_entry("disputed"),
    }
    output = [
        _make_output_record("pay_a", "matched", matched_bank_row="UTR001"),
        _make_output_record("pay_b", "pending"),
        _make_output_record("pay_c", "exception"),
        _make_output_record("pay_d", "exception", category="DISPUTED"),
    ]

    report, _ = _run_evaluate(gt, output)

    assert report.confusion_cases == []
    assert report.match_rate == 1.0


def test_unit_precision_zero_when_no_matched_predicted() -> None:
    """precision=0.0 and recall=0.0 when nothing is predicted as matched."""
    gt = {
        "pay_1": _make_gt_entry("matched", "UTR001"),
        "pay_2": _make_gt_entry("matched", "UTR002"),
    }
    output = [
        _make_output_record("pay_1", "pending"),
        _make_output_record("pay_2", "pending"),
    ]

    report, _ = _run_evaluate(gt, output)

    assert report.precision == 0.0
    # FN=2, TP=0 → recall = 0/(0+2) = 0.0
    assert report.recall == 0.0
    assert report.match_rate == 0.0


def test_unit_per_category_counts_correct() -> None:
    """per_category accumulates correct/incorrect counts keyed by ground-truth resolution."""
    gt = {
        "pay_m1": _make_gt_entry("matched", "UTR001"),
        "pay_m2": _make_gt_entry("matched", "UTR002"),
        "pay_p1": _make_gt_entry("pending"),
        "pay_p2": _make_gt_entry("pending"),
    }
    output = [
        _make_output_record("pay_m1", "matched", matched_bank_row="UTR001"),  # correct matched
        _make_output_record("pay_m2", "pending"),                              # wrong → matched→pending
        _make_output_record("pay_p1", "pending"),                              # correct pending
        _make_output_record("pay_p2", "matched"),                              # wrong → pending→matched
    ]

    report, _ = _run_evaluate(gt, output)

    # matched category: 1 correct, 1 incorrect
    assert report.per_category["matched"]["correct"] == 1
    assert report.per_category["matched"]["incorrect"] == 1

    # pending category: 1 correct, 1 incorrect
    assert report.per_category["pending"]["correct"] == 1
    assert report.per_category["pending"]["incorrect"] == 1


def test_unit_empty_output_all_missing() -> None:
    """If output is empty, all GT entity_ids appear as confusion_cases with predicted='missing'."""
    gt = {
        "pay_1": _make_gt_entry("matched", "UTR001"),
        "pay_2": _make_gt_entry("pending"),
    }
    output: list[dict[str, Any]] = []

    report, _ = _run_evaluate(gt, output)

    assert report.match_rate == 0.0
    confusion_ids = {c["entity_id"] for c in report.confusion_cases}
    assert "pay_1" in confusion_ids
    assert "pay_2" in confusion_ids

    for case in report.confusion_cases:
        assert case["predicted"] == "missing"


def test_unit_canonical_label_mapping() -> None:
    """Output (resolution, category) pairs map onto the ground-truth vocabulary."""
    from reconloop.eval.harness import canonical_label

    assert canonical_label("matched", "ROUNDING") == "matched"
    assert canonical_label("pending", "PENDING_SETTLEMENT") == "pending"
    assert canonical_label("exception", "DISPUTED") == "disputed"
    assert canonical_label("exception", "DATA_INSUFFICIENT") == "data_insufficient"
    assert canonical_label("exception", "PENDING_SETTLEMENT") == "pending"
    assert canonical_label("exception", "UNEXPLAINED") == "unexplained"
    assert canonical_label("exception", None) == "unexplained"
    assert canonical_label("unresolved", "UNEXPLAINED") == "unresolved"
    assert canonical_label("disputed") == "disputed"


def test_unit_matched_with_wrong_utr_is_false_positive() -> None:
    """A matched prediction pointing at the wrong bank row is incorrect (FP)."""
    gt = {
        "pay_1": _make_gt_entry("matched", "UTR001"),
        "pay_2": _make_gt_entry("matched", "UTR002"),
    }
    output = [
        _make_output_record("pay_1", "matched", matched_bank_row="UTR001"),
        _make_output_record("pay_2", "matched", matched_bank_row="UTR999"),
    ]

    report, _ = _run_evaluate(gt, output)

    assert report.match_rate == 0.5
    assert report.precision == 0.5
    assert report.recall == 1.0
    assert report.confusion_cases == [
        {"entity_id": "pay_2", "predicted": "matched (wrong UTR)", "actual": "matched"}
    ]


def test_unit_per_case_breakdown() -> None:
    """Ground-truth ``case`` tags produce a per-scenario breakdown."""
    gt = {
        "pay_1": {"resolution": "matched", "bank_utr": "UTR1", "case": "utr_typo"},
        "pay_2": {"resolution": "matched", "bank_utr": "UTR1", "case": "utr_typo"},
        "pay_3": {"resolution": "unexplained", "bank_utr": None, "case": "short_credit"},
        "pay_4": _make_gt_entry("pending"),  # untagged: not in per_case
    }
    output = [
        _make_output_record("pay_1", "matched", matched_bank_row="UTR1"),
        _make_output_record("pay_2", "exception"),
        _make_output_record("pay_3", "exception", category="PARTIAL_PAYMENT"),
        _make_output_record("pay_4", "pending"),
    ]
    report, metrics_json = _run_evaluate(gt, output)
    assert report.per_case == {
        "short_credit": {"correct": 1, "incorrect": 0},
        "utr_typo": {"correct": 1, "incorrect": 1},
    }
    assert metrics_json["per_case"] == report.per_case
