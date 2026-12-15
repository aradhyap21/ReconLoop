"""Tests for matcher/state_classifier.py.

Covers:
- Property 9:  State Classifier Triage Rules  (P9)
- Property 10: State Classifier Rule Ordering (P10)
- Property 11: State Classifier Output Schema (P11)
- Unit tests for individual rules and edge cases (sub-task 8.5)
"""

from __future__ import annotations

import string
from datetime import date, datetime, timedelta, timezone
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from reconloop.data.loader import SettlementRow
from reconloop.matcher.state_classifier import (
    ClassifiedRow,
    _compute_window_deadline,
    run_state_classifier,
)
from reconloop.types import CategoryCode

# ---------------------------------------------------------------------------
# Shared helpers / strategies
# ---------------------------------------------------------------------------

UTC = timezone.utc

# A timezone-aware datetime anchored well in the past so the settlement
# window has definitely closed and the row is NOT pending.
_OLD_DATE = datetime(2020, 1, 6, 10, 0, 0, tzinfo=UTC)   # Monday

# A recent "today-ish" created_at so the window is still open.
_RECENT_DATE_UPI = datetime.now(tz=UTC) - timedelta(days=0)
_RECENT_DATE_CARD = datetime.now(tz=UTC) - timedelta(days=1)


def _make_row(**overrides: Any) -> SettlementRow:
    """Build a minimal valid SettlementRow with sensible defaults."""
    defaults: dict[str, Any] = dict(
        entity_id="pay_TEST001",
        type="payment",
        order_id="ord_001",
        order_receipt="rcpt_001",
        method="card",
        amount=10000,
        fee=200,
        tax=36,
        credit_type="normal",
        settlement_id="setl_001",
        settlement_utr="UTR123",
        on_hold=False,
        settled=False,
        dispute_id=None,
        created_at=_OLD_DATE,
        settled_at=None,
        description="test payment",
    )
    defaults.update(overrides)
    return SettlementRow(**defaults)


# Hypothesis strategy: generate a safe entity_id string
entity_id_st = st.text(
    alphabet=string.ascii_lowercase + string.digits + "_",
    min_size=3,
    max_size=20,
).map(lambda s: "pay_" + s)

# Strategy: payment method
method_st = st.sampled_from(["upi", "card", "netbanking", "wallet"])

# Strategy: arbitrary date within a reasonable range (no weekends edge issues)
safe_date_st = st.dates(
    min_value=date(2024, 1, 1),
    max_value=date(2024, 12, 31),
)

# Strategy: a created_at datetime today or yesterday so the window is open
recent_created_at_st = st.sampled_from([
    datetime.now(tz=UTC) - timedelta(hours=2),
    datetime.now(tz=UTC) - timedelta(hours=14),
])

# Strategy: paise integer (small positive amounts for speed)
paise_st = st.integers(min_value=100, max_value=1_000_000)

# ---------------------------------------------------------------------------
# Composite strategy: SettlementRow with controlled fields
# ---------------------------------------------------------------------------


@st.composite
def settlement_row_st(
    draw: st.DrawFn,
    method: str | None = None,
    dispute_id: str | None = None,
    settlement_utr: str | None = st.just("UTR_DEFAULT"),  # type: ignore[assignment]
    on_hold: bool = False,
    created_at: datetime | None = None,
) -> SettlementRow:
    """Generate a SettlementRow with controllable key fields."""
    eid = draw(entity_id_st)
    m = method if method is not None else draw(method_st)
    amt = draw(paise_st)
    fee = draw(st.integers(min_value=0, max_value=amt // 10))
    tax = draw(st.integers(min_value=0, max_value=fee // 2 + 1))
    utr_val: str | None
    if isinstance(settlement_utr, str):
        utr_val = settlement_utr
    elif settlement_utr is None:
        utr_val = None
    else:
        utr_val = draw(settlement_utr)  # type: ignore[arg-type]
    ca = created_at if created_at is not None else _OLD_DATE
    return SettlementRow(
        entity_id=eid,
        type="payment",
        order_id="ord_" + eid,
        order_receipt="rcpt_" + eid,
        method=m,
        amount=amt,
        fee=fee,
        tax=tax,
        credit_type="normal",
        settlement_id="setl_" + eid,
        settlement_utr=utr_val,
        on_hold=on_hold,
        settled=False,
        dispute_id=dispute_id,
        created_at=ca,
        settled_at=None,
        description="generated row",
    )


def _run_single(row: SettlementRow, holidays: set[date] | None = None) -> tuple[list[ClassifiedRow], list[str]]:
    """Run the classifier on a single row, constructing a minimal batch."""
    hols = holidays or set()
    rows_by_entity = {row.entity_id: row}
    batches = {row.settlement_id: [row]}
    return run_state_classifier([row.entity_id], rows_by_entity, batches, hols)


# ===========================================================================
# Property 9: State Classifier Triage Rules
# Feature: reconloop, Property 9: State classifier triage rules
# Validates: Requirements 4.1, 4.2, 4.3
# ===========================================================================


@given(method=st.sampled_from(["upi", "card", "netbanking", "wallet"]))
@settings(max_examples=100)
def test_property9_pending_settlement(method: str) -> None:
    """Property 9 — PENDING_SETTLEMENT: row created today classifies as pending.

    # Feature: reconloop, Property 9: State classifier triage rules
    Validates: Requirements 4.1, 4.2, 4.3
    """
    # created_at = now → window is definitely not expired
    row = _make_row(
        entity_id="pay_p9pending",
        method=method,
        settlement_utr="UTR_HAS_UTR",  # non-null so DATA_INSUFFICIENT won't fire
        on_hold=False,
        dispute_id=None,
        created_at=datetime.now(tz=UTC),
    )
    classified, unresolved = _run_single(row)
    assert len(classified) == 1, "Expected row to be classified"
    assert classified[0].resolution == "pending"
    assert classified[0].category == "PENDING_SETTLEMENT"
    assert classified[0].entity_id == row.entity_id


@given(
    dispute_id=st.text(alphabet=string.ascii_letters + string.digits, min_size=3, max_size=15)
    .map(lambda s: "disp_" + s)
)
@settings(max_examples=100)
def test_property9_disputed(dispute_id: str) -> None:
    """Property 9 — DISPUTED: row with dispute_id and on_hold=True classifies as exception/DISPUTED.

    # Feature: reconloop, Property 9: State classifier triage rules
    Validates: Requirements 4.1, 4.2, 4.3
    """
    row = _make_row(
        entity_id="pay_p9disp",
        method="card",
        # old date → not within pending window
        created_at=_OLD_DATE,
        dispute_id=dispute_id,
        on_hold=True,
        settlement_utr="UTR_HAS_UTR",
    )
    classified, unresolved = _run_single(row)
    assert len(classified) == 1
    assert classified[0].resolution == "exception"
    assert classified[0].category == "DISPUTED"
    assert classified[0].entity_id == row.entity_id


@given(batch_size=st.integers(min_value=1, max_value=5))
@settings(max_examples=100)
def test_property9_data_insufficient(batch_size: int) -> None:
    """Property 9 — DATA_INSUFFICIENT: batch where all settlement_utr are None.

    # Feature: reconloop, Property 9: State classifier triage rules
    Validates: Requirements 4.1, 4.2, 4.3
    """
    batch_rows = [
        _make_row(
            entity_id=f"pay_p9di_{i}",
            settlement_id="setl_di_batch",
            settlement_utr=None,
            created_at=_OLD_DATE,
            on_hold=False,
            dispute_id=None,
        )
        for i in range(batch_size)
    ]
    target = batch_rows[0]
    rows_by_entity = {r.entity_id: r for r in batch_rows}
    batches = {"setl_di_batch": batch_rows}

    classified, unresolved = run_state_classifier(
        [target.entity_id], rows_by_entity, batches, set()
    )
    assert len(classified) == 1
    assert classified[0].resolution == "exception"
    assert classified[0].category == "DATA_INSUFFICIENT"
    assert classified[0].entity_id == target.entity_id


# ===========================================================================
# Property 10: State Classifier Rule Ordering
# Feature: reconloop, Property 10: State classifier rule ordering
# Validates: Requirements 4.4
# ===========================================================================


@given(
    dispute_id=st.text(
        alphabet=string.ascii_letters + string.digits, min_size=3, max_size=12
    ).map(lambda s: "disp_" + s)
)
@settings(max_examples=100)
def test_property10_pending_beats_disputed(dispute_id: str) -> None:
    """Property 10 — Rule ordering: PENDING_SETTLEMENT wins over DISPUTED.

    Row simultaneously satisfies pending (created today) AND disputed
    (dispute_id non-null, on_hold=True). Classifier must assign PENDING_SETTLEMENT.

    # Feature: reconloop, Property 10: State classifier rule ordering
    Validates: Requirements 4.4
    """
    row = _make_row(
        entity_id="pay_p10order",
        method="upi",
        created_at=datetime.now(tz=UTC),  # within window → PENDING candidate
        dispute_id=dispute_id,
        on_hold=True,               # DISPUTED candidate too
        settlement_utr="UTR_VALID",  # prevents DATA_INSUFFICIENT
    )
    classified, unresolved = _run_single(row)
    assert len(classified) == 1, "Row should be classified"
    assert classified[0].category == "PENDING_SETTLEMENT", (
        f"Expected PENDING_SETTLEMENT but got {classified[0].category}"
    )
    assert classified[0].resolution == "pending"


# ===========================================================================
# Property 11: State Classifier Output Schema
# Feature: reconloop, Property 11: State classifier output schema
# Validates: Requirements 4.5, 4.7
# ===========================================================================

_VALID_RESOLUTIONS = frozenset({"pending", "exception"})
_VALID_CLASSIFIER_CATEGORIES = frozenset({
    "PENDING_SETTLEMENT", "DISPUTED", "DATA_INSUFFICIENT"
})
_ALL_CATEGORY_CODES: frozenset[str] = frozenset({
    "FEE_DEDUCTION", "TAX_DEDUCTION", "ROUNDING", "PARTIAL_PAYMENT",
    "CROSS_PERIOD_REFUND", "PENDING_SETTLEMENT", "DISPUTED",
    "DATA_INSUFFICIENT", "UNEXPLAINED",
})


@given(
    scenario=st.sampled_from(["pending", "disputed", "data_insufficient"])
)
@settings(max_examples=100)
def test_property11_output_schema(scenario: str) -> None:
    """Property 11 — Output schema: every ClassifiedRow has correct field types.

    # Feature: reconloop, Property 11: State classifier output schema
    Validates: Requirements 4.5, 4.7
    """
    if scenario == "pending":
        row = _make_row(
            entity_id="pay_p11pend",
            method="upi",
            created_at=datetime.now(tz=UTC),
            settlement_utr="UTR_OK",
            on_hold=False,
            dispute_id=None,
        )
    elif scenario == "disputed":
        row = _make_row(
            entity_id="pay_p11disp",
            method="card",
            created_at=_OLD_DATE,
            settlement_utr="UTR_OK",
            on_hold=True,
            dispute_id="disp_SCHEMA001",
        )
    else:  # data_insufficient
        row = _make_row(
            entity_id="pay_p11di",
            method="card",
            created_at=_OLD_DATE,
            settlement_utr=None,
            on_hold=False,
            dispute_id=None,
        )

    classified, _ = _run_single(row)
    assert len(classified) == 1
    cr = classified[0]

    # entity_id must be a str
    assert isinstance(cr.entity_id, str), "entity_id must be str"
    assert cr.entity_id  # non-empty

    # resolution must be one of the two valid values
    assert cr.resolution in _VALID_RESOLUTIONS, (
        f"resolution {cr.resolution!r} not in {_VALID_RESOLUTIONS}"
    )

    # category must be a valid CategoryCode
    assert cr.category in _ALL_CATEGORY_CODES, (
        f"category {cr.category!r} not a valid CategoryCode"
    )

    # rationale must be a non-empty string containing the category name
    assert isinstance(cr.rationale, str)
    assert cr.rationale, "rationale must not be empty"
    assert cr.category in cr.rationale, (
        f"category name {cr.category!r} not found in rationale: {cr.rationale!r}"
    )


# ===========================================================================
# Unit Tests (sub-task 8.5)
# Validates: Requirements 9.3
# ===========================================================================


class TestPendingSettlement:
    """Unit tests for the PENDING_SETTLEMENT triage rule."""

    def test_upi_t1_within_window(self) -> None:
        """UPI row created today → PENDING_SETTLEMENT (T+1 window open)."""
        row = _make_row(
            entity_id="pay_upi_pending",
            method="upi",
            created_at=datetime.now(tz=UTC),
            settlement_utr="UTR_UPI",
            on_hold=False,
            dispute_id=None,
        )
        classified, unresolved = _run_single(row)
        assert len(classified) == 1
        assert classified[0].resolution == "pending"
        assert classified[0].category == "PENDING_SETTLEMENT"
        assert "upi" in classified[0].rationale

    def test_card_t2_within_window(self) -> None:
        """Card row created yesterday → still within T+2 window."""
        row = _make_row(
            entity_id="pay_card_pending",
            method="card",
            created_at=datetime.now(tz=UTC) - timedelta(days=1),
            settlement_utr="UTR_CARD",
            on_hold=False,
            dispute_id=None,
        )
        classified, unresolved = _run_single(row)
        assert len(classified) == 1
        assert classified[0].category == "PENDING_SETTLEMENT"

    def test_card_t2_with_weekend_extension(self) -> None:
        """Card row: if created on Friday, window extends over weekend."""
        # Find the most recent Monday so we can pin a Friday 3 days back
        today = date.today()
        # Move back to previous Friday deterministically
        days_since_monday = today.weekday()  # 0=Mon … 6=Sun
        # last Friday = today - (days_since_monday + 3) % 7, but simpler:
        # Just build a Friday date in 2024 and pin created_at relative to today
        # We'll pick a Friday that's recent enough that T+2 + weekend extension
        # is still >= today.
        # Use a fixed recent Friday scenario: created 3 days ago on a Friday.
        # Instead verify the helper directly.
        friday = date(2024, 11, 1)  # Friday
        created_dt = datetime(2024, 11, 1, 10, 0, 0, tzinfo=UTC)
        deadline = _compute_window_deadline(created_dt, "card", set())
        # T+0 = Fri Nov 1
        # T+1 = Sat Nov 2 — weekend, extend by 1 → base becomes Nov 3
        # T+2 = Sun Nov 3 — weekend, extend by 1 → base becomes Nov 4
        # Nov 4 = Mon — business day → deadline = Mon Nov 4
        assert deadline >= friday + timedelta(days=2), (
            "Deadline should be extended past the weekend"
        )
        assert deadline.weekday() < 5, "Deadline should fall on a weekday"

    def test_window_extension_with_holiday(self) -> None:
        """Window extends by 1 for each holiday inside the window."""
        # UPI T+1: created on a Tuesday; add the Wednesday as holiday
        tuesday = datetime(2024, 6, 11, 9, 0, 0, tzinfo=UTC)  # Tuesday
        wednesday = date(2024, 6, 12)
        holidays = {wednesday}
        deadline = _compute_window_deadline(tuesday, "upi", holidays)
        # Without holiday: T+1 = Wed Jun 12
        # Wednesday is a holiday → extend by 1 → Thu Jun 13
        assert deadline >= date(2024, 6, 13)

    def test_old_row_not_pending(self) -> None:
        """Row created in 2020 is not within the settlement window."""
        row = _make_row(
            entity_id="pay_old_card",
            method="card",
            created_at=_OLD_DATE,
            settlement_utr="UTR_OLD",
            on_hold=False,
            dispute_id=None,
        )
        classified, unresolved = _run_single(row)
        # Should NOT be classified as PENDING_SETTLEMENT
        pending = [c for c in classified if c.category == "PENDING_SETTLEMENT"]
        assert len(pending) == 0


class TestDisputed:
    """Unit tests for the DISPUTED triage rule."""

    def test_dispute_with_on_hold_classifies_disputed(self) -> None:
        """dispute_id set + on_hold=True → DISPUTED exception."""
        row = _make_row(
            entity_id="pay_disp_001",
            method="card",
            created_at=_OLD_DATE,
            dispute_id="disp_XYZ",
            on_hold=True,
            settlement_utr="UTR_DISP",
        )
        classified, unresolved = _run_single(row)
        assert len(classified) == 1
        assert classified[0].resolution == "exception"
        assert classified[0].category == "DISPUTED"
        assert "disp_XYZ" in classified[0].rationale
        assert "on_hold" in classified[0].rationale.lower()

    def test_dispute_without_on_hold_does_not_classify_disputed(self) -> None:
        """dispute_id set but on_hold=False → NOT DISPUTED (proxy: closed dispute)."""
        row = _make_row(
            entity_id="pay_disp_closed",
            method="card",
            created_at=_OLD_DATE,
            dispute_id="disp_CLOSED",
            on_hold=False,
            settlement_utr="UTR_CLOSED",
        )
        classified, unresolved = _run_single(row)
        disputed = [c for c in classified if c.category == "DISPUTED"]
        assert len(disputed) == 0

    def test_no_dispute_id_not_disputed(self) -> None:
        """dispute_id=None → NOT DISPUTED."""
        row = _make_row(
            entity_id="pay_no_disp",
            method="card",
            created_at=_OLD_DATE,
            dispute_id=None,
            on_hold=True,  # on_hold alone shouldn't trigger
            settlement_utr="UTR_ND",
        )
        classified, unresolved = _run_single(row)
        disputed = [c for c in classified if c.category == "DISPUTED"]
        assert len(disputed) == 0


class TestDataInsufficient:
    """Unit tests for the DATA_INSUFFICIENT triage rule."""

    def test_all_null_utrs_in_batch(self) -> None:
        """All rows in batch have settlement_utr=None → DATA_INSUFFICIENT."""
        rows = [
            _make_row(
                entity_id=f"pay_di_{i}",
                settlement_id="setl_di",
                settlement_utr=None,
                created_at=_OLD_DATE,
                on_hold=False,
                dispute_id=None,
            )
            for i in range(3)
        ]
        rows_by_entity = {r.entity_id: r for r in rows}
        batches = {"setl_di": rows}
        classified, unresolved = run_state_classifier(
            [rows[0].entity_id], rows_by_entity, batches, set()
        )
        assert len(classified) == 1
        assert classified[0].category == "DATA_INSUFFICIENT"
        assert classified[0].resolution == "exception"
        assert "setl_di" in classified[0].rationale
        assert "no_utr_in_batch=True" in classified[0].rationale

    def test_batch_with_one_non_null_utr_not_data_insufficient(self) -> None:
        """Batch has at least one non-null UTR → NOT DATA_INSUFFICIENT."""
        row_no_utr = _make_row(
            entity_id="pay_di_no",
            settlement_id="setl_mixed",
            settlement_utr=None,
            created_at=_OLD_DATE,
            on_hold=False,
            dispute_id=None,
        )
        row_has_utr = _make_row(
            entity_id="pay_di_yes",
            settlement_id="setl_mixed",
            settlement_utr="UTR_EXISTS",
            created_at=_OLD_DATE,
            on_hold=False,
            dispute_id=None,
        )
        rows_by_entity = {
            row_no_utr.entity_id: row_no_utr,
            row_has_utr.entity_id: row_has_utr,
        }
        batches = {"setl_mixed": [row_no_utr, row_has_utr]}
        classified, unresolved = run_state_classifier(
            [row_no_utr.entity_id], rows_by_entity, batches, set()
        )
        di_cases = [c for c in classified if c.category == "DATA_INSUFFICIENT"]
        assert len(di_cases) == 0


class TestRuleOrdering:
    """Unit tests confirming first-match-wins ordering."""

    def test_pending_beats_disputed(self) -> None:
        """Row qualifies for both PENDING and DISPUTED → PENDING_SETTLEMENT wins."""
        row = _make_row(
            entity_id="pay_order_test",
            method="upi",
            created_at=datetime.now(tz=UTC),
            dispute_id="disp_ACTIVE",
            on_hold=True,
            settlement_utr="UTR_VALID",
        )
        classified, _ = _run_single(row)
        assert len(classified) == 1
        assert classified[0].category == "PENDING_SETTLEMENT"

    def test_pending_beats_data_insufficient(self) -> None:
        """Row qualifies for PENDING (created today) even when all batch UTRs are null."""
        row = _make_row(
            entity_id="pay_pend_di",
            method="upi",
            created_at=datetime.now(tz=UTC),
            settlement_utr=None,
            on_hold=False,
            dispute_id=None,
        )
        classified, _ = _run_single(row)
        assert len(classified) == 1
        assert classified[0].category == "PENDING_SETTLEMENT"

    def test_disputed_beats_data_insufficient(self) -> None:
        """Row with old date, active dispute, and null UTR → DISPUTED wins over DATA_INSUFFICIENT."""
        row = _make_row(
            entity_id="pay_disp_di",
            method="card",
            created_at=_OLD_DATE,
            settlement_utr=None,
            dispute_id="disp_BEATS_DI",
            on_hold=True,
        )
        classified, _ = _run_single(row)
        assert len(classified) == 1
        assert classified[0].category == "DISPUTED"


class TestUnresolved:
    """Unit tests confirming rows that match no rule become unresolved."""

    def test_no_rule_matches_goes_to_unresolved(self) -> None:
        """Old row, no dispute, valid UTR in batch → still_unresolved."""
        row = _make_row(
            entity_id="pay_unresolv",
            method="card",
            created_at=_OLD_DATE,
            settlement_utr="UTR_SOME",
            on_hold=False,
            dispute_id=None,
        )
        classified, unresolved = _run_single(row)
        assert row.entity_id in unresolved
        assert len(classified) == 0

    def test_unresolved_entity_ids_returned_correctly(self) -> None:
        """Multiple rows: one classified, two unresolved."""
        disp_row = _make_row(
            entity_id="pay_classified",
            method="card",
            created_at=_OLD_DATE,
            dispute_id="disp_ACT",
            on_hold=True,
            settlement_utr="UTR_C",
        )
        old_row1 = _make_row(
            entity_id="pay_unres1",
            method="card",
            created_at=_OLD_DATE,
            settlement_utr="UTR_1",
            on_hold=False,
            dispute_id=None,
        )
        old_row2 = _make_row(
            entity_id="pay_unres2",
            method="netbanking",
            created_at=_OLD_DATE,
            settlement_utr="UTR_2",
            on_hold=False,
            dispute_id=None,
        )
        all_rows = [disp_row, old_row1, old_row2]
        rows_by_entity = {r.entity_id: r for r in all_rows}
        batches = {r.settlement_id: [r] for r in all_rows}

        classified, unresolved = run_state_classifier(
            [r.entity_id for r in all_rows], rows_by_entity, batches, set()
        )
        assert len(classified) == 1
        assert classified[0].entity_id == "pay_classified"
        assert "pay_unres1" in unresolved
        assert "pay_unres2" in unresolved


class TestRationaleFormat:
    """Unit tests verifying rationale strings meet the spec requirements."""

    def test_pending_rationale_contains_method_and_deadline(self) -> None:
        """PENDING_SETTLEMENT rationale contains method and window_deadline."""
        row = _make_row(
            entity_id="pay_rat_pend",
            method="upi",
            created_at=datetime.now(tz=UTC),
            settlement_utr="UTR_RAT",
        )
        classified, _ = _run_single(row)
        rationale = classified[0].rationale
        assert "PENDING_SETTLEMENT" in rationale
        assert "upi" in rationale
        assert "window_deadline" in rationale

    def test_disputed_rationale_contains_dispute_id_and_on_hold(self) -> None:
        """DISPUTED rationale contains dispute_id and on_hold field."""
        row = _make_row(
            entity_id="pay_rat_disp",
            method="card",
            created_at=_OLD_DATE,
            dispute_id="disp_RAT",
            on_hold=True,
            settlement_utr="UTR_RAT2",
        )
        classified, _ = _run_single(row)
        rationale = classified[0].rationale
        assert "DISPUTED" in rationale
        assert "disp_RAT" in rationale
        assert "on_hold" in rationale

    def test_data_insufficient_rationale_contains_settlement_id(self) -> None:
        """DATA_INSUFFICIENT rationale contains settlement_id."""
        row = _make_row(
            entity_id="pay_rat_di",
            settlement_id="setl_RAT_DI",
            settlement_utr=None,
            created_at=_OLD_DATE,
            on_hold=False,
            dispute_id=None,
        )
        classified, _ = _run_single(row)
        rationale = classified[0].rationale
        assert "DATA_INSUFFICIENT" in rationale
        assert "setl_RAT_DI" in rationale

    def test_rationale_never_empty(self) -> None:
        """Every classified row has a non-empty rationale."""
        scenarios = [
            _make_row(
                entity_id="pay_rat_s1", method="upi",
                created_at=datetime.now(tz=UTC), settlement_utr="UTR_S1",
            ),
            _make_row(
                entity_id="pay_rat_s2", method="card", created_at=_OLD_DATE,
                dispute_id="disp_S2", on_hold=True, settlement_utr="UTR_S2",
            ),
            _make_row(
                entity_id="pay_rat_s3", method="card", created_at=_OLD_DATE,
                settlement_utr=None,
            ),
        ]
        for row in scenarios:
            classified, _ = _run_single(row)
            if classified:
                assert classified[0].rationale, f"Empty rationale for {classified[0].category}"


class TestMultipleEntitiesInBatch:
    """Unit tests for batch-level logic with multiple entity IDs."""

    def test_all_entities_in_batch_evaluated_independently(self) -> None:
        """Each entity in a batch is evaluated and classified independently."""
        rows = [
            _make_row(
                entity_id=f"pay_batch_{i}",
                settlement_id="setl_MULTI",
                settlement_utr=None,
                created_at=_OLD_DATE,
                on_hold=False,
                dispute_id=None,
            )
            for i in range(3)
        ]
        rows_by_entity = {r.entity_id: r for r in rows}
        batches = {"setl_MULTI": rows}
        entity_ids = [r.entity_id for r in rows]

        classified, unresolved = run_state_classifier(
            entity_ids, rows_by_entity, batches, set()
        )
        # All 3 rows should be classified DATA_INSUFFICIENT
        assert len(classified) == 3
        assert all(c.category == "DATA_INSUFFICIENT" for c in classified)
        assert len(unresolved) == 0


# ===========================================================================
# Unit tests for load_holidays_from_env (CLI helper) — coverage for lines 357-382
# ===========================================================================


class TestLoadHolidaysFromEnv:
    """Unit tests for the load_holidays_from_env helper."""

    def test_empty_env_returns_empty_set(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """HOLIDAYS_JSON not set → empty set returned."""
        from reconloop.matcher.state_classifier import load_holidays_from_env
        monkeypatch.delenv("HOLIDAYS_JSON", raising=False)
        result = load_holidays_from_env()
        assert result == set()

    def test_valid_json_array(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Valid JSON array of ISO date strings → set of date objects."""
        from reconloop.matcher.state_classifier import load_holidays_from_env
        monkeypatch.setenv("HOLIDAYS_JSON", '["2024-01-26", "2024-08-15"]')
        result = load_holidays_from_env()
        assert date(2024, 1, 26) in result
        assert date(2024, 8, 15) in result
        assert len(result) == 2

    def test_invalid_json_raises_value_error(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Invalid JSON → ValueError."""
        from reconloop.matcher.state_classifier import load_holidays_from_env
        monkeypatch.setenv("HOLIDAYS_JSON", "not valid json {")
        with pytest.raises(ValueError, match="not valid JSON"):
            load_holidays_from_env()

    def test_json_not_a_list_raises_value_error(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """JSON object (not array) → ValueError."""
        from reconloop.matcher.state_classifier import load_holidays_from_env
        monkeypatch.setenv("HOLIDAYS_JSON", '{"date": "2024-01-01"}')
        with pytest.raises(ValueError, match="must be a JSON array"):
            load_holidays_from_env()

    def test_non_string_entry_raises_value_error(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """JSON array with a non-string entry → ValueError."""
        from reconloop.matcher.state_classifier import load_holidays_from_env
        monkeypatch.setenv("HOLIDAYS_JSON", '[123, "2024-01-01"]')
        with pytest.raises(ValueError, match="must be ISO date strings"):
            load_holidays_from_env()

    def test_bad_date_string_raises_value_error(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Array entry that is a string but not a valid date → ValueError."""
        from reconloop.matcher.state_classifier import load_holidays_from_env
        monkeypatch.setenv("HOLIDAYS_JSON", '["not-a-date"]')
        with pytest.raises(ValueError, match="not a valid ISO date"):
            load_holidays_from_env()


class TestMissingEntityId:
    """Test that a missing entity_id in rows_by_entity is handled gracefully."""

    def test_missing_entity_goes_to_still_unresolved(self) -> None:
        """entity_id not in rows_by_entity → added to still_unresolved."""
        classified, unresolved = run_state_classifier(
            ["pay_GHOST"],
            {},   # empty — entity not found
            {},
            set(),
        )
        assert "pay_GHOST" in unresolved
        assert len(classified) == 0


class TestAsOfAndTruncatedUtr:
    """Reconciliation-date (as_of) pending rule and truncated-UTR detection."""

    def _classify(self, row: SettlementRow, **kwargs: Any) -> tuple[list[ClassifiedRow], list[str]]:
        return run_state_classifier(
            [row.entity_id], {row.entity_id: row}, {row.settlement_id: [row]}, set(), **kwargs
        )

    def test_pending_uses_as_of_date(self) -> None:
        row = _make_row(method="upi", created_at=datetime(2024, 1, 22, 10, tzinfo=UTC))
        classified, _ = self._classify(row, as_of=date(2024, 1, 23))
        assert classified[0].category == "PENDING_SETTLEMENT"
        assert "as_of=2024-01-23" in classified[0].rationale

    def test_not_pending_after_window_as_of(self) -> None:
        row = _make_row(method="upi", created_at=datetime(2024, 1, 22, 10, tzinfo=UTC))
        classified, unresolved = self._classify(row, as_of=date(2024, 2, 1))
        assert classified == [] and unresolved == [row.entity_id]

    def test_settled_row_is_never_pending(self) -> None:
        created = datetime(2024, 1, 22, 10, tzinfo=UTC)
        row = _make_row(method="upi", created_at=created, settled_at=created + timedelta(days=1))
        classified, unresolved = self._classify(row, as_of=date(2024, 1, 22))
        assert classified == [] and unresolved == [row.entity_id]

    def test_truncated_utr_is_data_insufficient(self) -> None:
        row = _make_row(settlement_utr="UTRAB12")
        classified, _ = self._classify(
            row, as_of=date(2024, 2, 1), bank_utrs={"UTRAB12XXXXXXXX", "UTRAB12YYYYYYYY", "UTRZZ"}
        )
        assert classified[0].category == "DATA_INSUFFICIENT"
        assert "truncated" in classified[0].rationale
        assert "UTRAB12XXXXXXXX" in classified[0].rationale

    def test_unknown_non_prefix_utr_goes_to_agent(self) -> None:
        row = _make_row(settlement_utr="UTRNOPE")
        classified, unresolved = self._classify(
            row, as_of=date(2024, 2, 1), bank_utrs={"UTRAB12XXXXXXXX"}
        )
        assert classified == [] and unresolved == [row.entity_id]
