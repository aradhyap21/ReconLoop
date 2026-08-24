"""Tests for eval/output_writer.py.

Covers:
- Property 17: Output Completeness and Schema  (sub-task 12.2)
- Property 18: Confidence Assignment by Layer   (sub-task 12.3)
- Unit tests                                    (sub-task 12.4)
"""

import json
import tempfile
from pathlib import Path
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from eval.output_writer import OutputRecord, write_output

# ---------------------------------------------------------------------------
# Hypothesis strategies
# ---------------------------------------------------------------------------

VALID_RESOLVED_BY = ["exact", "tolerance", "refund_tracer", "state_classifier", "agent"]
DETERMINISTIC_LAYERS = {"exact", "tolerance", "refund_tracer", "state_classifier"}

# Resolutions that are NOT "matched" — matched_bank_row must be null for these
NON_MATCHED_RESOLUTIONS = ["pending", "exception", "unresolved"]
ALL_RESOLUTIONS = ["matched"] + NON_MATCHED_RESOLUTIONS

VALID_CATEGORIES = [
    "FEE_DEDUCTION",
    "TAX_DEDUCTION",
    "ROUNDING",
    "PARTIAL_PAYMENT",
    "CROSS_PERIOD_REFUND",
    "PENDING_SETTLEMENT",
    "DISPUTED",
    "DATA_INSUFFICIENT",
    "UNEXPLAINED",
]


@st.composite
def resolution_strategy(draw: st.DrawFn) -> OutputRecord:
    """Build an arbitrary OutputRecord object for property tests."""
    resolved_by = draw(st.sampled_from(VALID_RESOLVED_BY))
    resolution = draw(st.sampled_from(ALL_RESOLUTIONS))
    confidence = draw(st.floats(min_value=0.0, max_value=1.0, allow_nan=False))

    # If resolution == "matched", supply a non-null matched_bank_row.
    if resolution == "matched":
        matched_bank_row: str | None = draw(
            st.text(min_size=1, max_size=30, alphabet=st.characters(whitelist_categories=("Ll", "Lu", "Nd")))
        )
    else:
        matched_bank_row = None

    return OutputRecord(
        entity_id=draw(
            st.text(min_size=4, max_size=20, alphabet=st.characters(whitelist_categories=("Ll", "Lu", "Nd", "Pd")))
        ),
        resolution=resolution,
        matched_bank_row=matched_bank_row,
        confidence=confidence,
        category=draw(st.sampled_from(VALID_CATEGORIES)),
        rationale=draw(st.text(min_size=1, max_size=100)),
        resolved_by=resolved_by,  # type: ignore[arg-type]
    )


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------


def _write_and_read(records: list[OutputRecord]) -> list[dict[str, Any]]:
    """Write records to a temp file and return the parsed JSON list."""
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".json", delete=False, encoding="utf-8"
    ) as tmp:
        tmp_path = Path(tmp.name)
    write_output(records, tmp_path)
    with tmp_path.open(encoding="utf-8") as fh:
        result: list[dict[str, Any]] = json.load(fh)
    tmp_path.unlink(missing_ok=True)
    return result


# ---------------------------------------------------------------------------
# Property 17: Output Completeness and Schema
# Feature: reconloop, Property 17: Output completeness and schema
# ---------------------------------------------------------------------------

REQUIRED_FIELDS = {
    "entity_id",
    "resolution",
    "matched_bank_row",
    "confidence",
    "category",
    "rationale",
    "resolved_by",
}


@given(records=st.lists(resolution_strategy(), min_size=0, max_size=50))
@settings(max_examples=100)
def test_property_17_output_completeness_and_schema(
    records: list[OutputRecord],
) -> None:
    """**Validates: Requirements 6.1, 6.2, 6.3**

    For N arbitrary OutputRecord objects, write and re-read; assert:
    - Exactly N records in output.
    - All 7 required fields present on every record.
    - No nulls except matched_bank_row where resolution != "matched".
    - resolved_by is a valid literal value.
    """
    # Give each record a unique entity_id so we can verify uniqueness.
    unique_records = []
    seen: set[str] = set()
    for i, rec in enumerate(records):
        eid = f"{rec.entity_id}_{i}"
        unique_records.append(
            OutputRecord(
                entity_id=eid,
                resolution=rec.resolution,
                matched_bank_row=rec.matched_bank_row,
                confidence=rec.confidence,
                category=rec.category,
                rationale=rec.rationale,
                resolved_by=rec.resolved_by,
            )
        )
        seen.add(eid)

    output = _write_and_read(unique_records)

    # Exactly N records
    assert len(output) == len(unique_records)

    # Unique entity_ids
    output_eids = [r["entity_id"] for r in output]
    assert len(output_eids) == len(set(output_eids))

    for row in output:
        # All 7 fields present
        assert REQUIRED_FIELDS.issubset(row.keys()), f"Missing fields: {REQUIRED_FIELDS - row.keys()}"

        resolution = row["resolution"]
        matched_bank_row = row["matched_bank_row"]

        # No nulls except matched_bank_row where resolution != "matched"
        for field in REQUIRED_FIELDS - {"matched_bank_row"}:
            assert row[field] is not None, f"Field {field!r} must not be null"

        if resolution == "matched":
            # matched_bank_row is non-null iff resolution == "matched"
            assert matched_bank_row is not None, (
                "matched_bank_row must be non-null when resolution=='matched'"
            )
        else:
            # Invariant: force null when not matched
            assert matched_bank_row is None, (
                f"matched_bank_row must be null when resolution=={resolution!r}, got {matched_bank_row!r}"
            )

        # resolved_by is a valid literal
        assert row["resolved_by"] in VALID_RESOLVED_BY, (
            f"resolved_by must be one of {VALID_RESOLVED_BY}, got {row['resolved_by']!r}"
        )


# ---------------------------------------------------------------------------
# Property 18: Confidence Assignment by Layer
# Feature: reconloop, Property 18: Confidence assignment by layer
# ---------------------------------------------------------------------------


@given(
    resolved_by=st.sampled_from(VALID_RESOLVED_BY),
    agent_confidence=st.floats(min_value=0.0, max_value=1.0, allow_nan=False),
    resolution=st.sampled_from(ALL_RESOLUTIONS),
    category=st.sampled_from(VALID_CATEGORIES),
)
@settings(max_examples=100)
def test_property_18_confidence_assignment_by_layer(
    resolved_by: str,
    agent_confidence: float,
    resolution: str,
    category: str,
) -> None:
    """**Validates: Requirements 6.4**

    For deterministic layers, confidence must be 1.0.
    For agent layer, confidence equals the input value.
    """
    matched_bank_row = "UTR123" if resolution == "matched" else None

    record = OutputRecord(
        entity_id="pay_test_001",
        resolution=resolution,
        matched_bank_row=matched_bank_row,
        confidence=agent_confidence,
        category=category,
        rationale="Test rationale.",
        resolved_by=resolved_by,  # type: ignore[arg-type]
    )

    output = _write_and_read([record])
    assert len(output) == 1
    out_record = output[0]

    if resolved_by in DETERMINISTIC_LAYERS:
        assert out_record["confidence"] == 1.0, (
            f"Deterministic layer {resolved_by!r} must have confidence=1.0, "
            f"got {out_record['confidence']}"
        )
    else:
        # resolved_by == "agent": preserve the input confidence, unless it's
        # an unresolved fallback (which overrides to 0.0)
        if resolution == "unresolved":
            assert out_record["confidence"] == 0.0
        else:
            assert out_record["confidence"] == agent_confidence, (
                f"Agent layer must preserve confidence={agent_confidence}, "
                f"got {out_record['confidence']}"
            )


# ---------------------------------------------------------------------------
# Unit tests (sub-task 12.4)
# ---------------------------------------------------------------------------


def _make_record(
    *,
    entity_id: str = "pay_001",
    resolution: str = "matched",
    matched_bank_row: str | None = "UTR000111",
    confidence: float = 0.95,
    category: str = "ROUNDING",
    rationale: str = "Drift of 1 paise.",
    resolved_by: str = "tolerance",
) -> OutputRecord:
    """Factory helper for unit tests."""
    return OutputRecord(
        entity_id=entity_id,
        resolution=resolution,
        matched_bank_row=matched_bank_row,
        confidence=confidence,
        category=category,
        rationale=rationale,
        resolved_by=resolved_by,  # type: ignore[arg-type]
    )


def test_unit_five_records_valid_json_all_fields() -> None:
    """A 5-record write produces valid JSON with all 7 required fields."""
    records = [
        _make_record(entity_id=f"pay_00{i}", resolved_by="exact") for i in range(5)
    ]
    output = _write_and_read(records)

    assert len(output) == 5
    for row in output:
        assert REQUIRED_FIELDS.issubset(row.keys())


def test_unit_fallback_unresolved_record() -> None:
    """resolution='unresolved' → confidence=0.0, matched_bank_row=null, category='UNEXPLAINED'."""
    record = _make_record(
        entity_id="pay_unresolved",
        resolution="unresolved",
        matched_bank_row=None,
        confidence=0.42,
        category="FEE_DEDUCTION",
        resolved_by="agent",
    )
    output = _write_and_read([record])

    assert len(output) == 1
    row = output[0]
    assert row["confidence"] == 0.0
    assert row["matched_bank_row"] is None
    assert row["category"] == "UNEXPLAINED"


def test_unit_matched_bank_row_null_when_not_matched() -> None:
    """If resolution != 'matched', matched_bank_row is null regardless of input."""
    # Provide a non-null matched_bank_row with a non-matched resolution.
    record = _make_record(
        entity_id="pay_pending",
        resolution="pending",
        matched_bank_row="UTR_SHOULD_BE_NULLED",
        confidence=1.0,
        category="PENDING_SETTLEMENT",
        rationale="Within UPI T+1 window.",
        resolved_by="state_classifier",
    )
    output = _write_and_read([record])

    assert output[0]["matched_bank_row"] is None


def test_unit_matched_bank_row_non_null_when_matched() -> None:
    """If resolution == 'matched', matched_bank_row is preserved as non-null."""
    record = _make_record(
        entity_id="pay_matched",
        resolution="matched",
        matched_bank_row="UTR_PRESERVED",
        confidence=1.0,
        category="ROUNDING",
        rationale="Exact match.",
        resolved_by="exact",
    )
    output = _write_and_read([record])

    assert output[0]["matched_bank_row"] == "UTR_PRESERVED"


def test_unit_deterministic_layers_get_confidence_1() -> None:
    """Records with deterministic resolved_by always get confidence=1.0 in output."""
    deterministic = ["exact", "tolerance", "refund_tracer", "state_classifier"]
    records = [
        _make_record(
            entity_id=f"pay_{layer}",
            resolution="matched",
            confidence=0.3,          # should be overridden
            resolved_by=layer,
        )
        for layer in deterministic
    ]
    output = _write_and_read(records)

    for row in output:
        assert row["confidence"] == 1.0, (
            f"resolved_by={row['resolved_by']!r} must have confidence=1.0"
        )


def test_unit_agent_layer_preserves_confidence() -> None:
    """Agent layer keeps the record's own confidence value."""
    record = _make_record(
        entity_id="pay_agent",
        resolution="matched",
        confidence=0.82,
        resolved_by="agent",
    )
    output = _write_and_read([record])

    assert output[0]["confidence"] == pytest.approx(0.82)


def test_unit_empty_records_writes_empty_array() -> None:
    """An empty records list writes a JSON array []."""
    output = _write_and_read([])
    assert output == []


def test_unit_exception_resolution_nulls_matched_bank_row() -> None:
    """resolution='exception' forces matched_bank_row to null."""
    record = _make_record(
        entity_id="pay_exc",
        resolution="exception",
        matched_bank_row="UTR_WRONG",
        confidence=0.0,
        category="DISPUTED",
        rationale="Active dispute.",
        resolved_by="state_classifier",
    )
    output = _write_and_read([record])
    assert output[0]["matched_bank_row"] is None


def test_unit_output_is_utf8_encoded() -> None:
    """Output file is valid UTF-8 and uses indent=2."""
    record = _make_record(
        entity_id="pay_unicode",
        rationale="Fee de₹uction of 1 paise.",
        resolved_by="exact",
    )
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".json", delete=False, encoding="utf-8"
    ) as tmp:
        tmp_path = Path(tmp.name)

    write_output([record], tmp_path)

    raw = tmp_path.read_text(encoding="utf-8")
    tmp_path.unlink(missing_ok=True)

    # Must be valid JSON
    parsed = json.loads(raw)
    assert len(parsed) == 1

    # indent=2 means lines should be indented with 2 spaces
    assert "  " in raw


def test_unit_all_seven_fields_always_present() -> None:
    """Every output record contains all 7 required fields, including for varied layers."""
    records = [
        _make_record(entity_id="pay_e1", resolved_by="exact", resolution="matched"),
        _make_record(entity_id="pay_e2", resolved_by="agent", resolution="exception",
                     matched_bank_row=None, category="UNEXPLAINED"),
        _make_record(entity_id="pay_e3", resolved_by="state_classifier",
                     resolution="pending", matched_bank_row=None,
                     category="PENDING_SETTLEMENT"),
    ]
    output = _write_and_read(records)
    for row in output:
        assert REQUIRED_FIELDS == set(row.keys()) & REQUIRED_FIELDS
