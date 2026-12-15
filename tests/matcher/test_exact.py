"""Tests for matcher/exact.py — exact match pass.

Covers:
- Property 4: Exact Match Correctness (P4)
- Property 6: Duplicate UTR Guard (P6)
- Unit tests for run_exact_pass, build_bank_index, BatchResolution
"""

from __future__ import annotations

from collections import defaultdict
from datetime import date, datetime, timezone, timedelta

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.strategies import composite

from reconloop.data.loader import BankRow, SettlementRow
from reconloop.matcher.exact import BatchResolution, build_bank_index, run_exact_pass


# ---------------------------------------------------------------------------
# Helpers / Factories
# ---------------------------------------------------------------------------

_IST = timezone(timedelta(hours=5, minutes=30))
_CREATED_AT = datetime(2024, 1, 2, 10, 0, 0, tzinfo=_IST)
_SETTLED_AT = datetime(2024, 1, 3, 12, 0, 0, tzinfo=_IST)
_VALUE_DATE = date(2024, 1, 3)


def _make_settlement_row(
    entity_id: str = "pay_001",
    amount: int = 100000,
    fee: int = 2000,
    tax: int = 360,
    settlement_id: str = "setl_001",
    settlement_utr: str | None = "UTR123456",
    type_: str = "payment",
) -> SettlementRow:
    return SettlementRow(
        entity_id=entity_id,
        type=type_,
        order_id="order_001",
        order_receipt="rcpt_001",
        method="upi",
        amount=amount,
        fee=fee,
        tax=tax,
        credit_type="default",
        settlement_id=settlement_id,
        settlement_utr=settlement_utr,
        on_hold=False,
        settled=True,
        dispute_id=None,
        created_at=_CREATED_AT,
        settled_at=_SETTLED_AT,
        description="test",
    )


def _make_bank_row(
    utr: str = "UTR123456",
    credit_amount: int = 97640,
) -> BankRow:
    return BankRow(
        value_date=_VALUE_DATE,
        narration="NEFT CREDIT",
        utr=utr,
        credit_amount=credit_amount,
    )


def _net(rows: list[SettlementRow]) -> int:
    """Compute net credit total for a batch."""
    return sum(r.amount - r.fee - r.tax for r in rows)


# ---------------------------------------------------------------------------
# Hypothesis strategies
# ---------------------------------------------------------------------------

_safe_text = st.text(
    alphabet=st.characters(
        whitelist_categories=("Lu", "Ll", "Nd"),
        whitelist_characters="_-",
    ),
    min_size=1,
    max_size=20,
)

_paise_amount = st.integers(min_value=1, max_value=9_999_999)


@composite
def SettlementRowStrategy(draw: st.DrawFn) -> SettlementRow:
    """Generate an arbitrary SettlementRow with valid field types."""
    amount = draw(_paise_amount)
    # Ensure fee+tax < amount so net is positive
    fee = draw(st.integers(min_value=0, max_value=amount // 2))
    tax = draw(st.integers(min_value=0, max_value=fee // 2 if fee > 0 else 0))
    return SettlementRow(
        entity_id=draw(_safe_text),
        type="payment",  # settled payments only; exclusions tested separately
        order_id=draw(_safe_text),
        order_receipt=draw(_safe_text),
        method=draw(st.sampled_from(["upi", "card", "netbanking"])),
        amount=amount,
        fee=fee,
        tax=tax,
        credit_type=draw(_safe_text),
        settlement_id=draw(_safe_text),
        settlement_utr=draw(st.one_of(st.none(), _safe_text)),
        on_hold=False,
        settled=draw(st.booleans()),
        dispute_id=draw(st.one_of(st.none(), _safe_text)),
        created_at=_CREATED_AT,
        settled_at=_SETTLED_AT,
        description=draw(_safe_text),
    )


@composite
def BankRowStrategy(draw: st.DrawFn) -> BankRow:
    """Generate an arbitrary BankRow with valid field types."""
    return BankRow(
        value_date=_VALUE_DATE,
        narration=draw(_safe_text),
        utr=draw(_safe_text),
        credit_amount=draw(_paise_amount),
    )


# ---------------------------------------------------------------------------
# Property 4: Exact Match Correctness
# # Feature: reconloop, Property 4: Exact match correctness
# ---------------------------------------------------------------------------


class TestProperty4ExactMatchCorrectness:
    """Property 4: Exact Match Correctness

    **Validates: Requirements 2.1, 2.2, 6.4**
    """

    @settings(max_examples=100)
    @given(rows=st.lists(SettlementRowStrategy(), min_size=1, max_size=5))
    def test_batch_with_matching_utr_and_amount_is_resolved(
        self, rows: list[SettlementRow]
    ) -> None:
        """Every batch whose settlement_utr maps to a bank row with credit_amount == net
        must be in resolved with pass_name='exact'."""
        # Assign all rows to one batch with a fixed UTR
        utr = "EXACT_UTR_001"
        batch_rows = [
            SettlementRow(
                entity_id=r.entity_id,
                type=r.type,
                order_id=r.order_id,
                order_receipt=r.order_receipt,
                method=r.method,
                amount=r.amount,
                fee=r.fee,
                tax=r.tax,
                credit_type=r.credit_type,
                settlement_id="batch_001",
                settlement_utr=utr,
                on_hold=r.on_hold,
                settled=r.settled,
                dispute_id=r.dispute_id,
                created_at=r.created_at,
                settled_at=r.settled_at,
                description=r.description,
            )
            for r in rows
        ]

        net = _net(batch_rows)
        batches = {"batch_001": batch_rows}

        bank_index = {utr: BankRow(value_date=_VALUE_DATE, narration="X", utr=utr, credit_amount=net)}
        duplicate_utrs: set[str] = set()

        resolved, residual, _ = run_exact_pass(batches, bank_index, duplicate_utrs)

        assert len(resolved) == 1
        assert resolved[0].settlement_id == "batch_001"
        assert resolved[0].pass_name == "exact"
        assert resolved[0].bank_utr == utr
        assert set(resolved[0].rows) == {r.entity_id for r in batch_rows}
        assert "batch_001" not in residual

    @settings(max_examples=100)
    @given(rows=st.lists(SettlementRowStrategy(), min_size=1, max_size=5))
    def test_batch_with_missing_utr_stays_in_residual(
        self, rows: list[SettlementRow]
    ) -> None:
        """Any batch whose settlement_utr is absent from bank_index must remain unresolved."""
        batch_rows = [
            SettlementRow(
                entity_id=r.entity_id,
                type=r.type,
                order_id=r.order_id,
                order_receipt=r.order_receipt,
                method=r.method,
                amount=r.amount,
                fee=r.fee,
                tax=r.tax,
                credit_type=r.credit_type,
                settlement_id="batch_miss",
                settlement_utr="MISSING_UTR",
                on_hold=r.on_hold,
                settled=r.settled,
                dispute_id=r.dispute_id,
                created_at=r.created_at,
                settled_at=r.settled_at,
                description=r.description,
            )
            for r in rows
        ]

        batches = {"batch_miss": batch_rows}
        # bank_index has no entry for MISSING_UTR
        bank_index: dict[str, BankRow] = {}
        duplicate_utrs: set[str] = set()

        resolved, residual, _ = run_exact_pass(batches, bank_index, duplicate_utrs)

        assert len(resolved) == 0
        assert "batch_miss" in residual

    @settings(max_examples=100)
    @given(
        matching_rows=st.lists(SettlementRowStrategy(), min_size=1, max_size=3),
        missing_rows=st.lists(SettlementRowStrategy(), min_size=1, max_size=3),
    )
    def test_mixed_batches_correct_resolution(
        self,
        matching_rows: list[SettlementRow],
        missing_rows: list[SettlementRow],
    ) -> None:
        """Matching batches appear in resolved; missing-UTR batches appear in residual."""
        match_utr = "MATCH_UTR"
        match_batch = [
            SettlementRow(
                entity_id=r.entity_id,
                type=r.type,
                order_id=r.order_id,
                order_receipt=r.order_receipt,
                method=r.method,
                amount=r.amount,
                fee=r.fee,
                tax=r.tax,
                credit_type=r.credit_type,
                settlement_id="match_batch",
                settlement_utr=match_utr,
                on_hold=r.on_hold,
                settled=r.settled,
                dispute_id=r.dispute_id,
                created_at=r.created_at,
                settled_at=r.settled_at,
                description=r.description,
            )
            for r in matching_rows
        ]
        miss_batch = [
            SettlementRow(
                entity_id=r.entity_id,
                type=r.type,
                order_id=r.order_id,
                order_receipt=r.order_receipt,
                method=r.method,
                amount=r.amount,
                fee=r.fee,
                tax=r.tax,
                credit_type=r.credit_type,
                settlement_id="miss_batch",
                settlement_utr="ABSENT_UTR",
                on_hold=r.on_hold,
                settled=r.settled,
                dispute_id=r.dispute_id,
                created_at=r.created_at,
                settled_at=r.settled_at,
                description=r.description,
            )
            for r in missing_rows
        ]

        net_match = _net(match_batch)
        batches = {"match_batch": match_batch, "miss_batch": miss_batch}
        bank_index = {match_utr: BankRow(value_date=_VALUE_DATE, narration="X", utr=match_utr, credit_amount=net_match)}
        duplicate_utrs: set[str] = set()

        resolved, residual, _ = run_exact_pass(batches, bank_index, duplicate_utrs)

        resolved_ids = {r.settlement_id for r in resolved}
        assert "match_batch" in resolved_ids
        assert "miss_batch" in residual


# ---------------------------------------------------------------------------
# Property 6: Duplicate UTR Guard
# # Feature: reconloop, Property 6: Duplicate UTR guard
# ---------------------------------------------------------------------------


class TestProperty6DuplicateUtrGuard:
    """Property 6: Duplicate UTR Guard

    **Validates: Requirements 2.6**
    """

    @settings(max_examples=100)
    @given(bank_rows=st.lists(BankRowStrategy(), min_size=2, max_size=10))
    def test_duplicate_utr_excluded_from_bank_index(
        self, bank_rows: list[BankRow]
    ) -> None:
        """When two or more bank rows share the same UTR, that UTR must be absent
        from bank_index and present in duplicate_utrs."""
        # Force all rows to share the same UTR
        shared_utr = "SHARED_UTR_001"
        dup_rows = [
            BankRow(
                value_date=r.value_date,
                narration=r.narration,
                utr=shared_utr,
                credit_amount=r.credit_amount,
            )
            for r in bank_rows
        ]

        bank_index, duplicate_utrs = build_bank_index(dup_rows)

        # Shared UTR must NOT be in bank_index
        assert shared_utr not in bank_index
        # Shared UTR must be in duplicate_utrs
        assert shared_utr in duplicate_utrs

    @settings(max_examples=100)
    @given(bank_rows=st.lists(BankRowStrategy(), min_size=2, max_size=10))
    def test_duplicate_utr_does_not_produce_matched_resolution(
        self, bank_rows: list[BankRow]
    ) -> None:
        """No batch referencing a duplicate UTR may produce a matched resolution."""
        shared_utr = "DUP_UTR_002"
        dup_rows = [
            BankRow(
                value_date=r.value_date,
                narration=r.narration,
                utr=shared_utr,
                credit_amount=r.credit_amount,
            )
            for r in bank_rows
        ]

        bank_index, duplicate_utrs = build_bank_index(dup_rows)

        # Build a batch whose settlement_utr points at the duplicate UTR
        net = 50000  # arbitrary; won't matter because UTR is a duplicate
        batch_row = _make_settlement_row(
            entity_id="pay_dup",
            settlement_id="batch_dup",
            settlement_utr=shared_utr,
            amount=51000,
            fee=800,
            tax=200,
        )
        batches = {"batch_dup": [batch_row]}

        resolved, residual, data_insufficient = run_exact_pass(
            batches, bank_index, duplicate_utrs
        )

        # The batch must NOT appear in resolved
        resolved_settlement_ids = {r.settlement_id for r in resolved}
        assert "batch_dup" not in resolved_settlement_ids
        # entity_id must be in data_insufficient (not residual)
        assert "pay_dup" in data_insufficient

    @settings(max_examples=100)
    @given(bank_rows=st.lists(BankRowStrategy(), min_size=1, max_size=5))
    def test_unique_utrs_are_included_in_bank_index(
        self, bank_rows: list[BankRow]
    ) -> None:
        """UTRs that appear exactly once must be present in bank_index and absent
        from duplicate_utrs."""
        # Make every UTR unique by appending index
        unique_rows = [
            BankRow(
                value_date=r.value_date,
                narration=r.narration,
                utr=f"UNIQUE_{i}",
                credit_amount=r.credit_amount,
            )
            for i, r in enumerate(bank_rows)
        ]

        bank_index, duplicate_utrs = build_bank_index(unique_rows)

        for i, row in enumerate(unique_rows):
            assert row.utr in bank_index
            assert row.utr not in duplicate_utrs


# ---------------------------------------------------------------------------
# Unit Tests for matcher/exact.py (Sub-task 4.4)
# ---------------------------------------------------------------------------


class TestBuildBankIndex:
    """Unit tests for build_bank_index helper."""

    def test_single_row_included(self) -> None:
        bank_row = _make_bank_row(utr="UTR001", credit_amount=97640)
        bank_index, duplicate_utrs = build_bank_index([bank_row])
        assert "UTR001" in bank_index
        assert bank_index["UTR001"] is bank_row
        assert duplicate_utrs == set()

    def test_duplicate_utr_excluded_from_index(self) -> None:
        row1 = _make_bank_row(utr="UTR_DUP", credit_amount=100)
        row2 = _make_bank_row(utr="UTR_DUP", credit_amount=200)
        bank_index, duplicate_utrs = build_bank_index([row1, row2])
        assert "UTR_DUP" not in bank_index
        assert "UTR_DUP" in duplicate_utrs

    def test_duplicate_utr_returned_in_set(self) -> None:
        rows = [_make_bank_row(utr="DUP") for _ in range(3)]
        _, duplicate_utrs = build_bank_index(rows)
        assert "DUP" in duplicate_utrs

    def test_mixed_unique_and_duplicate(self) -> None:
        unique = _make_bank_row(utr="UTR_UNIQUE", credit_amount=500)
        dup1 = _make_bank_row(utr="UTR_DUP2", credit_amount=100)
        dup2 = _make_bank_row(utr="UTR_DUP2", credit_amount=200)
        bank_index, duplicate_utrs = build_bank_index([unique, dup1, dup2])
        assert "UTR_UNIQUE" in bank_index
        assert "UTR_DUP2" not in bank_index
        assert "UTR_DUP2" in duplicate_utrs
        assert "UTR_UNIQUE" not in duplicate_utrs

    def test_empty_input_returns_empty(self) -> None:
        bank_index, duplicate_utrs = build_bank_index([])
        assert bank_index == {}
        assert duplicate_utrs == set()


class TestRunExactPass:
    """Unit tests for run_exact_pass."""

    def test_exact_match_resolves_correctly(self) -> None:
        """Batch with UTR in bank_index and credit_amount == net → resolved."""
        row = _make_settlement_row(
            entity_id="pay_001",
            amount=100000,
            fee=2000,
            tax=360,
            settlement_id="setl_001",
            settlement_utr="UTR001",
        )
        net = 100000 - 2000 - 360  # 97640
        batches = {"setl_001": [row]}
        bank_index = {"UTR001": _make_bank_row(utr="UTR001", credit_amount=net)}
        duplicate_utrs: set[str] = set()

        resolved, residual, data_insufficient = run_exact_pass(batches, bank_index, duplicate_utrs)

        assert len(resolved) == 1
        res = resolved[0]
        assert res.settlement_id == "setl_001"
        assert res.bank_utr == "UTR001"
        assert res.pass_name == "exact"
        assert res.rows == ["pay_001"]
        assert residual == []
        assert data_insufficient == []

    def test_pass_name_is_always_exact(self) -> None:
        """Resolved batches from run_exact_pass always have pass_name='exact'."""
        row = _make_settlement_row(amount=50000, fee=1000, tax=180, settlement_utr="UTR_X")
        net = 50000 - 1000 - 180
        batches = {"setl_x": [row]}
        bank_index = {"UTR_X": _make_bank_row(utr="UTR_X", credit_amount=net)}
        duplicate_utrs: set[str] = set()

        resolved, _, _ = run_exact_pass(batches, bank_index, duplicate_utrs)

        for r in resolved:
            assert r.pass_name == "exact"

    def test_batch_stays_residual_when_utr_absent(self) -> None:
        """Batch with UTR not in bank_index stays in residual."""
        row = _make_settlement_row(settlement_utr="MISSING_UTR")
        batches = {"setl_001": [row]}
        bank_index: dict[str, BankRow] = {}
        duplicate_utrs: set[str] = set()

        resolved, residual, data_insufficient = run_exact_pass(batches, bank_index, duplicate_utrs)

        assert resolved == []
        assert "setl_001" in residual
        assert data_insufficient == []

    def test_batch_stays_residual_when_settlement_utr_is_none(self) -> None:
        """Batch with settlement_utr=None stays in residual (no lookup attempted)."""
        row = _make_settlement_row(settlement_utr=None)
        batches = {"setl_null": [row]}
        bank_index = {"UTR001": _make_bank_row()}
        duplicate_utrs: set[str] = set()

        resolved, residual, data_insufficient = run_exact_pass(batches, bank_index, duplicate_utrs)

        assert resolved == []
        assert "setl_null" in residual
        assert data_insufficient == []

    def test_batch_stays_residual_when_amount_mismatch(self) -> None:
        """Batch with matching UTR but wrong credit_amount stays in residual."""
        row = _make_settlement_row(
            amount=100000, fee=2000, tax=360, settlement_utr="UTR002"
        )
        net = 100000 - 2000 - 360  # 97640
        wrong_amount = net + 100  # 97740 — intentionally wrong
        batches = {"setl_002": [row]}
        bank_index = {"UTR002": _make_bank_row(utr="UTR002", credit_amount=wrong_amount)}
        duplicate_utrs: set[str] = set()

        resolved, residual, _ = run_exact_pass(batches, bank_index, duplicate_utrs)

        assert resolved == []
        assert "setl_002" in residual

    def test_duplicate_utr_flags_data_insufficient(self) -> None:
        """Batch whose settlement_utr is a duplicate UTR produces entity_ids in
        data_insufficient_entity_ids, not in resolved or residual."""
        dup_utr = "DUP_UTR"
        row1 = _make_settlement_row(entity_id="pay_a", settlement_id="setl_d", settlement_utr=dup_utr)
        row2 = _make_settlement_row(entity_id="pay_b", settlement_id="setl_d", settlement_utr=dup_utr)
        batches = {"setl_d": [row1, row2]}
        # bank_index does NOT contain dup_utr (excluded by build_bank_index)
        bank_index: dict[str, BankRow] = {}
        duplicate_utrs: set[str] = {dup_utr}

        resolved, residual, data_insufficient = run_exact_pass(batches, bank_index, duplicate_utrs)

        assert resolved == []
        assert "setl_d" not in residual
        assert "pay_a" in data_insufficient
        assert "pay_b" in data_insufficient

    def test_multi_row_batch_all_entity_ids_in_resolved(self) -> None:
        """All entity_ids in a matching batch appear in BatchResolution.rows."""
        rows = [
            _make_settlement_row(entity_id=f"pay_{i}", amount=10000, fee=200, tax=36,
                                 settlement_id="setl_multi", settlement_utr="UTR_MULTI")
            for i in range(4)
        ]
        net = _net(rows)
        batches = {"setl_multi": rows}
        bank_index = {"UTR_MULTI": _make_bank_row(utr="UTR_MULTI", credit_amount=net)}
        duplicate_utrs: set[str] = set()

        resolved, residual, _ = run_exact_pass(batches, bank_index, duplicate_utrs)

        assert len(resolved) == 1
        assert set(resolved[0].rows) == {f"pay_{i}" for i in range(4)}

    def test_build_bank_index_excludes_duplicates_end_to_end(self) -> None:
        """Full pipeline: build_bank_index + run_exact_pass with a duplicate UTR."""
        dup_utr = "DUP_E2E"
        bank_rows = [
            _make_bank_row(utr=dup_utr, credit_amount=50000),
            _make_bank_row(utr=dup_utr, credit_amount=50000),
        ]
        bank_index, duplicate_utrs = build_bank_index(bank_rows)

        row = _make_settlement_row(
            entity_id="pay_e2e",
            settlement_id="setl_e2e",
            settlement_utr=dup_utr,
            amount=51000,
            fee=800,
            tax=200,
        )
        batches = {"setl_e2e": [row]}

        resolved, residual, data_insufficient = run_exact_pass(batches, bank_index, duplicate_utrs)

        assert resolved == []
        assert "setl_e2e" not in residual
        assert "pay_e2e" in data_insufficient

    def test_empty_batches_returns_empty(self) -> None:
        """Empty batches dict produces empty results."""
        resolved, residual, data_insufficient = run_exact_pass({}, {}, set())
        assert resolved == []
        assert residual == []
        assert data_insufficient == []

    def test_net_computed_correctly_for_multiple_rows(self) -> None:
        """Net = Σ(amount - fee - tax) across all rows in batch."""
        rows = [
            _make_settlement_row(entity_id="pay_1", amount=30000, fee=600, tax=108,
                                 settlement_id="setl_net", settlement_utr="UTR_NET"),
            _make_settlement_row(entity_id="pay_2", amount=20000, fee=400, tax=72,
                                 settlement_id="setl_net", settlement_utr="UTR_NET"),
        ]
        # net = (30000-600-108) + (20000-400-72) = 29292 + 19528 = 48820
        expected_net = 48820
        batches = {"setl_net": rows}
        bank_index = {"UTR_NET": _make_bank_row(utr="UTR_NET", credit_amount=expected_net)}
        duplicate_utrs: set[str] = set()

        resolved, residual, _ = run_exact_pass(batches, bank_index, duplicate_utrs)

        assert len(resolved) == 1
        assert resolved[0].settlement_id == "setl_net"

    def test_batch_resolution_dataclass_fields(self) -> None:
        """BatchResolution must have settlement_id, bank_utr, pass_name, rows fields."""
        br = BatchResolution(
            settlement_id="setl_x",
            bank_utr="UTR_Y",
            pass_name="exact",
            rows=["pay_1", "pay_2"],
        )
        assert br.settlement_id == "setl_x"
        assert br.bank_utr == "UTR_Y"
        assert br.pass_name == "exact"
        assert br.rows == ["pay_1", "pay_2"]


class TestSettledPaymentExclusion:
    """Refund and on-hold rows do not contribute to a batch's bank credit."""

    def test_refund_and_on_hold_rows_excluded_from_net_and_resolution(self) -> None:
        from dataclasses import replace

        pay = _make_settlement_row(entity_id="pay_1", amount=100_000, fee=2_000, tax=360)
        held = replace(
            _make_settlement_row(entity_id="pay_2", amount=50_000, fee=1_000, tax=180),
            on_hold=True, dispute_id="disp_1", settled=False, settled_at=None,
        )
        refund = _make_settlement_row(entity_id="rfnd_1", amount=7_000, fee=0, tax=0, type_="refund")
        rows = [pay, held, refund]
        bank = _make_bank_row(credit_amount=100_000 - 2_000 - 360)
        index, dups = build_bank_index([bank])

        resolved, residual, di = run_exact_pass({"batch_001": rows}, index, dups)

        assert residual == [] and di == []
        assert len(resolved) == 1
        assert resolved[0].rows == ["pay_1"]

    def test_batch_with_no_settled_payments_stays_residual(self) -> None:
        refund = _make_settlement_row(entity_id="rfnd_1", amount=0, fee=0, tax=0, type_="refund")
        index, dups = build_bank_index([_make_bank_row(credit_amount=0)])

        resolved, residual, _ = run_exact_pass({"batch_001": [refund]}, index, dups)

        assert resolved == []
        assert residual == ["batch_001"]
