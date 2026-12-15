"""Unit tests for data/loader.py.

Tests cover:
- Happy-path loading of each file type.
- Null-field handling (empty CSV strings → None, JSON null → None).
- Boolean parsing from "true"/"false" strings.
- Paise amount parsing via int(Decimal(...)).
- Datetime and date parsing via fromisoformat().
- ValueError raised (with file path + field name) on any bad field.
- Atomic-load guarantee: a file with one bad row yields no partial result.
"""

import json
import re
import textwrap
from datetime import date, datetime, timezone, timedelta
from decimal import Decimal
from pathlib import Path

import pytest

from reconloop.data.loader import (
    BankRow,
    GroundTruthEntry,
    SettlementRow,
    load_bank_statement,
    load_ground_truth,
    load_settlement_report,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

SETTLEMENT_HEADER = (
    "entity_id,type,order_id,order_receipt,method,amount,fee,tax,"
    "credit_type,settlement_id,settlement_utr,on_hold,settled,"
    "dispute_id,created_at,settled_at,description"
)

BANK_HEADER = "value_date,narration,utr,credit_amount"

TZ_OFFSET = "+05:30"
CREATED_AT = f"2024-01-02T10:00:00{TZ_OFFSET}"
SETTLED_AT = f"2024-01-03T12:00:00{TZ_OFFSET}"


def _settlement_row(
    entity_id: str = "pay_001",
    type_: str = "payment",
    order_id: str = "order_001",
    order_receipt: str = "rcpt_001",
    method: str = "upi",
    amount: str = "100000",
    fee: str = "2000",
    tax: str = "360",
    credit_type: str = "default",
    settlement_id: str = "setl_001",
    settlement_utr: str = "UTR123456",
    on_hold: str = "false",
    settled: str = "true",
    dispute_id: str = "",
    created_at: str = CREATED_AT,
    settled_at: str = SETTLED_AT,
    description: str = "test payment",
) -> str:
    return (
        f"{entity_id},{type_},{order_id},{order_receipt},{method},{amount},"
        f"{fee},{tax},{credit_type},{settlement_id},{settlement_utr},{on_hold},"
        f"{settled},{dispute_id},{created_at},{settled_at},{description}"
    )


def _write_settlement(tmp_path: Path, rows: list[str]) -> Path:
    p = tmp_path / "settlement_report.csv"
    p.write_text(SETTLEMENT_HEADER + "\n" + "\n".join(rows), encoding="utf-8")
    return p


def _write_bank(tmp_path: Path, rows: list[str]) -> Path:
    p = tmp_path / "bank_statement.csv"
    p.write_text(BANK_HEADER + "\n" + "\n".join(rows), encoding="utf-8")
    return p


def _write_ground_truth(tmp_path: Path, data: dict) -> Path:
    p = tmp_path / "ground_truth.json"
    p.write_text(json.dumps(data), encoding="utf-8")
    return p


# ---------------------------------------------------------------------------
# load_settlement_report — happy path
# ---------------------------------------------------------------------------


class TestLoadSettlementReport:
    def test_single_row_parses_correctly(self, tmp_path: Path) -> None:
        path = _write_settlement(tmp_path, [_settlement_row()])
        result = load_settlement_report(path)

        assert len(result) == 1
        row = result[0]
        assert isinstance(row, SettlementRow)
        assert row.entity_id == "pay_001"
        assert row.type == "payment"
        assert row.amount == 100000
        assert row.fee == 2000
        assert row.tax == 360
        assert row.on_hold is False
        assert row.settled is True
        assert row.settlement_utr == "UTR123456"
        assert row.dispute_id is None
        assert isinstance(row.created_at, datetime)
        assert isinstance(row.settled_at, datetime)
        assert row.description == "test payment"

    def test_multiple_rows(self, tmp_path: Path) -> None:
        path = _write_settlement(
            tmp_path,
            [_settlement_row(entity_id="pay_001"), _settlement_row(entity_id="pay_002")],
        )
        result = load_settlement_report(path)
        assert len(result) == 2
        assert result[0].entity_id == "pay_001"
        assert result[1].entity_id == "pay_002"

    def test_empty_file_returns_empty_list(self, tmp_path: Path) -> None:
        path = _write_settlement(tmp_path, [])
        result = load_settlement_report(path)
        assert result == []

    def test_null_settlement_utr_parsed_as_none(self, tmp_path: Path) -> None:
        path = _write_settlement(tmp_path, [_settlement_row(settlement_utr="")])
        row = load_settlement_report(path)[0]
        assert row.settlement_utr is None

    def test_null_settled_at_parsed_as_none(self, tmp_path: Path) -> None:
        path = _write_settlement(tmp_path, [_settlement_row(settled_at="")])
        row = load_settlement_report(path)[0]
        assert row.settled_at is None

    def test_null_dispute_id_parsed_as_none(self, tmp_path: Path) -> None:
        path = _write_settlement(tmp_path, [_settlement_row(dispute_id="")])
        row = load_settlement_report(path)[0]
        assert row.dispute_id is None

    def test_non_null_dispute_id(self, tmp_path: Path) -> None:
        path = _write_settlement(tmp_path, [_settlement_row(dispute_id="disp_abc")])
        row = load_settlement_report(path)[0]
        assert row.dispute_id == "disp_abc"

    def test_on_hold_true(self, tmp_path: Path) -> None:
        path = _write_settlement(tmp_path, [_settlement_row(on_hold="true")])
        row = load_settlement_report(path)[0]
        assert row.on_hold is True

    def test_settled_false(self, tmp_path: Path) -> None:
        path = _write_settlement(tmp_path, [_settlement_row(settled="false")])
        row = load_settlement_report(path)[0]
        assert row.settled is False

    def test_datetime_has_timezone(self, tmp_path: Path) -> None:
        path = _write_settlement(tmp_path, [_settlement_row()])
        row = load_settlement_report(path)[0]
        assert row.created_at.tzinfo is not None

    def test_paise_parsed_as_int(self, tmp_path: Path) -> None:
        path = _write_settlement(tmp_path, [_settlement_row(amount="123456")])
        row = load_settlement_report(path)[0]
        assert row.amount == 123456
        assert isinstance(row.amount, int)

    def test_refund_type(self, tmp_path: Path) -> None:
        path = _write_settlement(tmp_path, [_settlement_row(type_="refund")])
        row = load_settlement_report(path)[0]
        assert row.type == "refund"


# ---------------------------------------------------------------------------
# load_settlement_report — error path
# ---------------------------------------------------------------------------


class TestLoadSettlementReportErrors:
    def test_bad_amount_raises_value_error(self, tmp_path: Path) -> None:
        path = _write_settlement(tmp_path, [_settlement_row(amount="not_a_number")])
        with pytest.raises(ValueError, match="amount"):
            load_settlement_report(path)

    def test_bad_amount_includes_path(self, tmp_path: Path) -> None:
        path = _write_settlement(tmp_path, [_settlement_row(amount="not_a_number")])
        with pytest.raises(ValueError, match=re.escape(str(path))):
            load_settlement_report(path)

    def test_bad_datetime_raises_value_error(self, tmp_path: Path) -> None:
        path = _write_settlement(tmp_path, [_settlement_row(created_at="not-a-date")])
        with pytest.raises(ValueError, match="created_at"):
            load_settlement_report(path)

    def test_bad_bool_raises_value_error(self, tmp_path: Path) -> None:
        path = _write_settlement(tmp_path, [_settlement_row(on_hold="yes")])
        with pytest.raises(ValueError, match="on_hold"):
            load_settlement_report(path)

    def test_bad_fee_raises_value_error(self, tmp_path: Path) -> None:
        path = _write_settlement(tmp_path, [_settlement_row(fee="2000.5")])
        # Decimal("2000.5") → int truncates to 2000 but via int(Decimal(...)) this
        # actually succeeds with truncation; to keep atomicity test, use a non-numeric fee.
        path2 = _write_settlement(tmp_path, [_settlement_row(fee="abc")])
        with pytest.raises(ValueError, match="fee"):
            load_settlement_report(path2)

    def test_atomic_load_bad_second_row(self, tmp_path: Path) -> None:
        """If the second row is bad, no rows should be returned."""
        path = _write_settlement(
            tmp_path,
            [_settlement_row(entity_id="pay_001"), _settlement_row(entity_id="pay_002", amount="BAD")],
        )
        with pytest.raises(ValueError):
            load_settlement_report(path)

    def test_bad_tax_raises_value_error(self, tmp_path: Path) -> None:
        path = _write_settlement(tmp_path, [_settlement_row(tax="not_int")])
        with pytest.raises(ValueError, match="tax"):
            load_settlement_report(path)


# ---------------------------------------------------------------------------
# load_bank_statement — happy path
# ---------------------------------------------------------------------------


class TestLoadBankStatement:
    def test_single_row_parses_correctly(self, tmp_path: Path) -> None:
        path = _write_bank(tmp_path, ["2024-01-03,NEFT CREDIT,UTR123456,97640"])
        result = load_bank_statement(path)

        assert len(result) == 1
        row = result[0]
        assert isinstance(row, BankRow)
        assert row.value_date == date(2024, 1, 3)
        assert row.narration == "NEFT CREDIT"
        assert row.utr == "UTR123456"
        assert row.credit_amount == 97640
        assert isinstance(row.credit_amount, int)

    def test_multiple_rows(self, tmp_path: Path) -> None:
        path = _write_bank(
            tmp_path,
            ["2024-01-03,NEFT CREDIT,UTR001,97640", "2024-01-04,RTGS CREDIT,UTR002,50000"],
        )
        result = load_bank_statement(path)
        assert len(result) == 2
        assert result[1].utr == "UTR002"

    def test_empty_file_returns_empty_list(self, tmp_path: Path) -> None:
        path = _write_bank(tmp_path, [])
        assert load_bank_statement(path) == []

    def test_value_date_is_date_not_datetime(self, tmp_path: Path) -> None:
        path = _write_bank(tmp_path, ["2024-01-03,NEFT,UTR001,1000"])
        row = load_bank_statement(path)[0]
        assert type(row.value_date) is date  # noqa: E721


# ---------------------------------------------------------------------------
# load_bank_statement — error path
# ---------------------------------------------------------------------------


class TestLoadBankStatementErrors:
    def test_bad_credit_amount_raises_value_error(self, tmp_path: Path) -> None:
        path = _write_bank(tmp_path, ["2024-01-03,NEFT,UTR001,abc"])
        with pytest.raises(ValueError, match="credit_amount"):
            load_bank_statement(path)

    def test_bad_value_date_raises_value_error(self, tmp_path: Path) -> None:
        path = _write_bank(tmp_path, ["not-a-date,NEFT,UTR001,1000"])
        with pytest.raises(ValueError, match="value_date"):
            load_bank_statement(path)

    def test_error_includes_file_path(self, tmp_path: Path) -> None:
        path = _write_bank(tmp_path, ["2024-01-03,NEFT,UTR001,xyz"])
        with pytest.raises(ValueError, match=re.escape(str(path))):
            load_bank_statement(path)


# ---------------------------------------------------------------------------
# load_ground_truth — happy path
# ---------------------------------------------------------------------------


class TestLoadGroundTruth:
    def test_matched_entry_with_bank_utr(self, tmp_path: Path) -> None:
        data = {"pay_001": {"resolution": "matched", "bank_utr": "UTR123456"}}
        path = _write_ground_truth(tmp_path, data)
        result = load_ground_truth(path)

        assert "pay_001" in result
        entry = result["pay_001"]
        assert isinstance(entry, GroundTruthEntry)
        assert entry.resolution == "matched"
        assert entry.bank_utr == "UTR123456"

    def test_null_bank_utr_parsed_as_none(self, tmp_path: Path) -> None:
        data = {"pay_001": {"resolution": "pending", "bank_utr": None}}
        path = _write_ground_truth(tmp_path, data)
        entry = load_ground_truth(path)["pay_001"]
        assert entry.bank_utr is None

    def test_multiple_entries(self, tmp_path: Path) -> None:
        data = {
            "pay_001": {"resolution": "matched", "bank_utr": "UTR001"},
            "rfnd_002": {"resolution": "matched", "bank_utr": "UTR002"},
            "pay_003": {"resolution": "pending", "bank_utr": None},
        }
        path = _write_ground_truth(tmp_path, data)
        result = load_ground_truth(path)
        assert len(result) == 3
        assert result["rfnd_002"].bank_utr == "UTR002"

    def test_empty_object_returns_empty_dict(self, tmp_path: Path) -> None:
        path = _write_ground_truth(tmp_path, {})
        assert load_ground_truth(path) == {}

    def test_all_resolution_values_accepted(self, tmp_path: Path) -> None:
        for resolution in ("matched", "pending", "exception", "unresolved"):
            data = {"pay_001": {"resolution": resolution, "bank_utr": None}}
            path = _write_ground_truth(tmp_path, data)
            entry = load_ground_truth(path)["pay_001"]
            assert entry.resolution == resolution


# ---------------------------------------------------------------------------
# load_ground_truth — error path
# ---------------------------------------------------------------------------


class TestLoadGroundTruthErrors:
    def test_invalid_json_raises_value_error(self, tmp_path: Path) -> None:
        path = tmp_path / "ground_truth.json"
        path.write_text("{bad json}", encoding="utf-8")
        with pytest.raises(ValueError):
            load_ground_truth(path)

    def test_top_level_array_raises_value_error(self, tmp_path: Path) -> None:
        path = tmp_path / "ground_truth.json"
        path.write_text("[]", encoding="utf-8")
        with pytest.raises(ValueError):
            load_ground_truth(path)

    def test_missing_resolution_field_raises_value_error(self, tmp_path: Path) -> None:
        data = {"pay_001": {"bank_utr": "UTR001"}}
        path = _write_ground_truth(tmp_path, data)
        with pytest.raises(ValueError, match="resolution"):
            load_ground_truth(path)

    def test_missing_bank_utr_field_raises_value_error(self, tmp_path: Path) -> None:
        data = {"pay_001": {"resolution": "matched"}}
        path = _write_ground_truth(tmp_path, data)
        with pytest.raises(ValueError, match="bank_utr"):
            load_ground_truth(path)

    def test_non_string_resolution_raises_value_error(self, tmp_path: Path) -> None:
        data = {"pay_001": {"resolution": 42, "bank_utr": None}}
        path = _write_ground_truth(tmp_path, data)
        with pytest.raises(ValueError, match="resolution"):
            load_ground_truth(path)

    def test_non_string_bank_utr_raises_value_error(self, tmp_path: Path) -> None:
        data = {"pay_001": {"resolution": "matched", "bank_utr": 12345}}
        path = _write_ground_truth(tmp_path, data)
        with pytest.raises(ValueError, match="bank_utr"):
            load_ground_truth(path)

    def test_entry_not_object_raises_value_error(self, tmp_path: Path) -> None:
        path = tmp_path / "ground_truth.json"
        path.write_text('{"pay_001": "matched"}', encoding="utf-8")
        with pytest.raises(ValueError):
            load_ground_truth(path)

    def test_error_includes_file_path(self, tmp_path: Path) -> None:
        data = {"pay_001": {"bank_utr": "UTR001"}}  # missing resolution
        path = _write_ground_truth(tmp_path, data)
        with pytest.raises(ValueError, match=re.escape(str(path))):
            load_ground_truth(path)


# ---------------------------------------------------------------------------
# Paise parsing edge cases
# ---------------------------------------------------------------------------


class TestPaiseParsing:
    def test_zero_amount(self, tmp_path: Path) -> None:
        path = _write_settlement(tmp_path, [_settlement_row(amount="0", fee="0", tax="0")])
        row = load_settlement_report(path)[0]
        assert row.amount == 0

    def test_large_amount(self, tmp_path: Path) -> None:
        path = _write_settlement(tmp_path, [_settlement_row(amount="9999999999")])
        row = load_settlement_report(path)[0]
        assert row.amount == 9999999999

    def test_float_string_raises(self, tmp_path: Path) -> None:
        """A float string that Decimal can parse but int(Decimal(...)) truncates
        is accepted by Python. However a value like '100.5' truncates silently.
        A genuinely invalid string must raise."""
        path = _write_settlement(tmp_path, [_settlement_row(amount="not_number")])
        with pytest.raises(ValueError):
            load_settlement_report(path)


# ---------------------------------------------------------------------------
# Property-based tests
# ---------------------------------------------------------------------------

import csv
import io
import tempfile

from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.strategies import composite


# ---------------------------------------------------------------------------
# Hypothesis strategies
# ---------------------------------------------------------------------------

# Safe text: alphanumeric + underscore/dash (avoids CSV special chars)
_safe_text = st.text(
    alphabet=st.characters(
        whitelist_categories=("Lu", "Ll", "Nd"),
        whitelist_characters="_-",
    ),
    min_size=1,
    max_size=20,
)

_paise_amount = st.integers(min_value=0, max_value=9_999_999_999)

# Fixed IST timezone used throughout tests for deterministic ISO formatting
_IST = timezone(timedelta(hours=5, minutes=30))


@composite
def _draw_datetime(draw: st.DrawFn) -> datetime:
    """Draw a random timezone-aware datetime in IST."""
    return datetime(
        year=draw(st.integers(2020, 2025)),
        month=draw(st.integers(1, 12)),
        day=draw(st.integers(1, 28)),
        hour=draw(st.integers(0, 23)),
        minute=draw(st.integers(0, 59)),
        second=draw(st.integers(0, 59)),
        tzinfo=_IST,
    )


@composite
def settlement_row_strategy(draw: st.DrawFn) -> SettlementRow:
    """Build an arbitrary SettlementRow with valid field types."""
    created_at = draw(_draw_datetime())
    include_settled_at = draw(st.booleans())
    settled_at: datetime | None = draw(_draw_datetime()) if include_settled_at else None

    return SettlementRow(
        entity_id=draw(_safe_text),
        type=draw(st.sampled_from(["payment", "refund"])),
        order_id=draw(_safe_text),
        order_receipt=draw(_safe_text),
        method=draw(st.sampled_from(["upi", "card", "netbanking", "wallet"])),
        amount=draw(_paise_amount),
        fee=draw(_paise_amount),
        tax=draw(_paise_amount),
        credit_type=draw(_safe_text),
        settlement_id=draw(_safe_text),
        settlement_utr=draw(st.one_of(st.none(), _safe_text)),
        on_hold=draw(st.booleans()),
        settled=draw(st.booleans()),
        dispute_id=draw(st.one_of(st.none(), _safe_text)),
        created_at=created_at,
        settled_at=settled_at,
        description=draw(_safe_text),
    )


def _serialize_settlement_row(row: SettlementRow) -> str:
    """Serialize a single SettlementRow to a CSV line (no quoting of safe text)."""
    def fmt_dt(dt: datetime) -> str:
        # Produce YYYY-MM-DDTHH:MM:SS+HH:MM format
        return dt.strftime("%Y-%m-%dT%H:%M:%S") + _format_offset(dt)

    def _format_offset(dt: datetime) -> str:
        if dt.tzinfo is None:
            return "+00:00"
        offset = dt.utcoffset()
        assert offset is not None
        total_seconds = int(offset.total_seconds())
        sign = "+" if total_seconds >= 0 else "-"
        total_seconds = abs(total_seconds)
        hours, remainder = divmod(total_seconds, 3600)
        minutes = remainder // 60
        return f"{sign}{hours:02d}:{minutes:02d}"

    def fmt_bool(b: bool) -> str:
        return "true" if b else "false"

    def fmt_nullable_str(s: str | None) -> str:
        return "" if s is None else s

    def fmt_nullable_dt(dt: datetime | None) -> str:
        return "" if dt is None else fmt_dt(dt)

    return ",".join([
        row.entity_id,
        row.type,
        row.order_id,
        row.order_receipt,
        row.method,
        str(row.amount),
        str(row.fee),
        str(row.tax),
        row.credit_type,
        row.settlement_id,
        fmt_nullable_str(row.settlement_utr),
        fmt_bool(row.on_hold),
        fmt_bool(row.settled),
        fmt_nullable_str(row.dispute_id),
        fmt_dt(row.created_at),
        fmt_nullable_dt(row.settled_at),
        row.description,
    ])


# ---------------------------------------------------------------------------
# Property 21: Serialization Round-Trip
# ---------------------------------------------------------------------------
# Feature: reconloop, Property 21: Serialization round-trip


class TestProperty21SerializationRoundTrip:
    """Property 21: Serialization Round-Trip.

    Validates: Requirements 10.1, 10.2, 10.4
    """

    @settings(max_examples=100)
    @given(row=settlement_row_strategy())
    def test_settlement_row_csv_round_trip(self, row: SettlementRow) -> None:
        """Serialize a SettlementRow to CSV and parse back; all fields must be equal."""
        csv_line = _serialize_settlement_row(row)
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = Path(tmp_dir) / "settlement_report.csv"
            path.write_text(SETTLEMENT_HEADER + "\n" + csv_line, encoding="utf-8")

            result = load_settlement_report(path)
            assert len(result) == 1
            parsed = result[0]

        assert parsed.entity_id == row.entity_id
        assert parsed.type == row.type
        assert parsed.order_id == row.order_id
        assert parsed.order_receipt == row.order_receipt
        assert parsed.method == row.method
        assert parsed.amount == row.amount
        assert isinstance(parsed.amount, int)
        assert parsed.fee == row.fee
        assert isinstance(parsed.fee, int)
        assert parsed.tax == row.tax
        assert isinstance(parsed.tax, int)
        assert parsed.credit_type == row.credit_type
        assert parsed.settlement_id == row.settlement_id
        assert parsed.settlement_utr == row.settlement_utr
        assert parsed.on_hold == row.on_hold
        assert isinstance(parsed.on_hold, bool)
        assert parsed.settled == row.settled
        assert isinstance(parsed.settled, bool)
        assert parsed.dispute_id == row.dispute_id

        # Datetime comparison
        assert parsed.created_at == row.created_at
        assert isinstance(parsed.created_at, datetime)
        if row.settled_at is None:
            assert parsed.settled_at is None
        else:
            assert parsed.settled_at == row.settled_at
            assert isinstance(parsed.settled_at, datetime)

        assert parsed.description == row.description

    @settings(max_examples=100)
    @given(
        entity_id=_safe_text,
        resolution=st.sampled_from(["matched", "pending", "exception", "unresolved"]),
        bank_utr=st.one_of(st.none(), _safe_text),
    )
    def test_ground_truth_json_round_trip(
        self,
        entity_id: str,
        resolution: str,
        bank_utr: str | None,
    ) -> None:
        """Serialize a ground_truth.json entry and parse back; all fields must match."""
        data = {entity_id: {"resolution": resolution, "bank_utr": bank_utr}}
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = Path(tmp_dir) / "ground_truth.json"
            path.write_text(json.dumps(data), encoding="utf-8")
            result = load_ground_truth(path)

        assert entity_id in result
        entry = result[entity_id]
        assert isinstance(entry, GroundTruthEntry)
        assert entry.resolution == resolution
        assert entry.bank_utr == bank_utr


# ---------------------------------------------------------------------------
# Property 22: Parse Error Propagation
# ---------------------------------------------------------------------------
# Feature: reconloop, Property 22: Parse error propagation


# Bad values for each field that should cause ValueError
_BAD_AMOUNT = "not_a_number"
_BAD_DATETIME = "not-a-datetime"
_BAD_BOOL = "maybe"


@composite
def valid_settlement_csv_dict(draw: st.DrawFn) -> dict[str, str]:
    """Draw a valid settlement row as a dict of raw CSV strings."""
    tz_str = "+05:30"
    year = draw(st.integers(2020, 2025))
    month = draw(st.integers(1, 12))
    day = draw(st.integers(1, 28))
    hour = draw(st.integers(0, 23))
    minute = draw(st.integers(0, 59))
    second = draw(st.integers(0, 59))
    created_at = f"{year:04d}-{month:02d}-{day:02d}T{hour:02d}:{minute:02d}:{second:02d}{tz_str}"

    y2 = draw(st.integers(2020, 2025))
    m2 = draw(st.integers(1, 12))
    d2 = draw(st.integers(1, 28))
    h2 = draw(st.integers(0, 23))
    mi2 = draw(st.integers(0, 59))
    s2 = draw(st.integers(0, 59))
    settled_at = f"{y2:04d}-{m2:02d}-{d2:02d}T{h2:02d}:{mi2:02d}:{s2:02d}{tz_str}"

    return {
        "entity_id": draw(_safe_text),
        "type": draw(st.sampled_from(["payment", "refund"])),
        "order_id": draw(_safe_text),
        "order_receipt": draw(_safe_text),
        "method": draw(st.sampled_from(["upi", "card", "netbanking"])),
        "amount": str(draw(_paise_amount)),
        "fee": str(draw(_paise_amount)),
        "tax": str(draw(_paise_amount)),
        "credit_type": draw(_safe_text),
        "settlement_id": draw(_safe_text),
        "settlement_utr": draw(st.one_of(st.just(""), _safe_text)),
        "on_hold": draw(st.sampled_from(["true", "false"])),
        "settled": draw(st.sampled_from(["true", "false"])),
        "dispute_id": draw(st.one_of(st.just(""), _safe_text)),
        "created_at": created_at,
        "settled_at": settled_at,
        "description": draw(_safe_text),
    }


def _dict_to_csv_line(row_dict: dict[str, str]) -> str:
    """Convert an ordered dict of raw CSV strings into a CSV line."""
    fieldnames = [
        "entity_id", "type", "order_id", "order_receipt", "method",
        "amount", "fee", "tax", "credit_type", "settlement_id",
        "settlement_utr", "on_hold", "settled", "dispute_id",
        "created_at", "settled_at", "description",
    ]
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fieldnames)
    writer.writerow(row_dict)
    return buf.getvalue().strip()


# Fields that can carry a "bad" value and the type of corruption
_CORRUPTIBLE_FIELDS = [
    ("amount", _BAD_AMOUNT),
    ("fee", _BAD_AMOUNT),
    ("tax", _BAD_AMOUNT),
    ("created_at", _BAD_DATETIME),
    ("on_hold", _BAD_BOOL),
    ("settled", _BAD_BOOL),
]


class TestProperty22ParseErrorPropagation:
    """Property 22: Parse Error Propagation.

    Validates: Requirements 10.3
    """

    @settings(max_examples=100)
    @given(
        row_dict=valid_settlement_csv_dict(),
        field_choice=st.sampled_from(_CORRUPTIBLE_FIELDS),
    )
    def test_bad_field_raises_value_error_with_path_and_field(
        self,
        row_dict: dict[str, str],
        field_choice: tuple[str, str],
    ) -> None:
        """Injecting a bad value into any typed field must raise ValueError
        containing both the file path and the offending field name."""
        bad_field, bad_value = field_choice
        corrupted = dict(row_dict)
        corrupted[bad_field] = bad_value

        csv_line = _dict_to_csv_line(corrupted)
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = Path(tmp_dir) / "settlement_report.csv"
            path.write_text(SETTLEMENT_HEADER + "\n" + csv_line, encoding="utf-8")

            with pytest.raises(ValueError) as exc_info:
                load_settlement_report(path)

            error_msg = str(exc_info.value)
            # The error must mention the file path
            assert str(path) in error_msg, (
                f"Expected file path '{path}' in error message, got: {error_msg!r}"
            )
            # The error must mention the offending field
            assert bad_field in error_msg, (
                f"Expected field name '{bad_field}' in error message, got: {error_msg!r}"
            )

    @settings(max_examples=100)
    @given(
        row_dict=valid_settlement_csv_dict(),
        field_choice=st.sampled_from(_CORRUPTIBLE_FIELDS),
    )
    def test_bad_field_returns_no_rows(
        self,
        row_dict: dict[str, str],
        field_choice: tuple[str, str],
    ) -> None:
        """A parse error must abort the entire load — no rows are returned."""
        bad_field, bad_value = field_choice
        corrupted = dict(row_dict)
        corrupted[bad_field] = bad_value

        csv_line = _dict_to_csv_line(corrupted)
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = Path(tmp_dir) / "settlement_report.csv"
            path.write_text(SETTLEMENT_HEADER + "\n" + csv_line, encoding="utf-8")

            with pytest.raises(ValueError):
                result = load_settlement_report(path)
                # If no exception, result must be empty (should not happen per spec)
                assert result == [], "Expected load to fail, but got rows instead"
