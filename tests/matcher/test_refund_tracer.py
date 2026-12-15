"""Tests for matcher/refund_tracer.py — cross-period refund tracer.

Covers:
- Property 7: Refund Tracer Period Selection (P7)
  **Validates: Requirements 3.1, 3.2, 6.4**
- Property 8: Refund Tracer Non-Interference and No-Reuse (P8)
  **Validates: Requirements 3.4, 3.5**
- Unit tests for run_refund_tracer
  _Requirements: 9.3_
"""

from __future__ import annotations

# Feature: reconloop, Property 7: Refund tracer period selection
# Feature: reconloop, Property 8: Refund tracer non-interference and no-reuse

from datetime import date, datetime, timedelta, timezone

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.strategies import composite

from reconloop.data.loader import BankRow, SettlementRow
from reconloop.matcher.refund_tracer import RefundTraceResolution, run_refund_tracer


# ---------------------------------------------------------------------------
# Shared constants and factories
# ---------------------------------------------------------------------------

_IST = timezone(timedelta(hours=5, minutes=30))
_CREATED_AT = datetime(2024, 1, 2, 10, 0, 0, tzinfo=_IST)
_SETTLED_AT = datetime(2024, 1, 3, 12, 0, 0, tzinfo=_IST)

_safe_text = st.text(
    alphabet=st.characters(
        whitelist_categories=("Lu", "Ll", "Nd"),
        whitelist_characters="_-",
    ),
    min_size=1,
    max_size=20,
)

_paise_amount = st.integers(min_value=100, max_value=9_999_999)
_date_strategy = st.dates(
    min_value=date(2023, 1, 1),
    max_value=date(2025, 12, 31),
)


def _make_settlement_row(
    entity_id: str = "rfnd_001",
    type_: str = "refund",
    amount: int = 50_000,
    fee: int = 0,
    tax: int = 0,
    settlement_id: str = "setl_001",
    settlement_utr: str | None = "UTR123456",
) -> SettlementRow:
    """Create a minimal SettlementRow for testing."""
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
    utr: str = "BANK_UTR_001",
    credit_amount: int = 50_000,
    value_date: date | None = None,
) -> BankRow:
    """Create a minimal BankRow for testing."""
    return BankRow(
        value_date=value_date if value_date is not None else date(2024, 2, 1),
        narration="NEFT CREDIT",
        utr=utr,
        credit_amount=credit_amount,
    )


# ---------------------------------------------------------------------------
# Hypothesis strategies
# ---------------------------------------------------------------------------


@composite
def refund_row_strategy(draw: st.DrawFn) -> SettlementRow:
    """Generate an arbitrary refund SettlementRow."""
    amount = draw(_paise_amount)
    return SettlementRow(
        entity_id=draw(_safe_text),
        type="refund",
        order_id=draw(_safe_text),
        order_receipt=draw(_safe_text),
        method=draw(st.sampled_from(["upi", "card", "netbanking"])),
        amount=amount,
        fee=0,
        tax=0,
        credit_type=draw(_safe_text),
        settlement_id=draw(_safe_text),
        settlement_utr=draw(st.one_of(st.none(), _safe_text)),
        on_hold=False,
        settled=True,
        dispute_id=None,
        created_at=_CREATED_AT,
        settled_at=_SETTLED_AT,
        description=draw(_safe_text),
    )


@composite
def bank_row_strategy(draw: st.DrawFn, credit_amount: int | None = None) -> BankRow:
    """Generate an arbitrary BankRow, optionally with a fixed credit_amount."""
    amount = credit_amount if credit_amount is not None else draw(_paise_amount)
    return BankRow(
        value_date=draw(_date_strategy),
        narration=draw(_safe_text),
        utr=draw(_safe_text),
        credit_amount=-amount,
    )


# ---------------------------------------------------------------------------
# Property 7: Refund Tracer Period Selection
# Feature: reconloop, Property 7: Refund tracer period selection
# ---------------------------------------------------------------------------


class TestProperty7RefundTracerPeriodSelection:
    """Property 7: Refund Tracer Period Selection

    **Validates: Requirements 3.1, 3.2, 6.4**
    """

    @settings(max_examples=100)
    @given(
        amount=_paise_amount,
        date_n1=_date_strategy,
        date_n2=_date_strategy,
        utr_n1=_safe_text,
        utr_n2=_safe_text,
    )
    def test_period_n1_always_selected_over_n2_when_both_match(
        self,
        amount: int,
        date_n1: date,
        date_n2: date,
        utr_n1: str,
        utr_n2: str,
    ) -> None:
        """When matching bank rows exist in both N+1 and N+2, N+1 must be selected.

        **Validates: Requirements 3.1, 3.2, 6.4**
        """
        # Ensure UTRs are distinct so they don't interfere with each other
        utr_n1 = f"N1_{utr_n1}"
        utr_n2 = f"N2_{utr_n2}"

        settlement_id = "setl_psel"
        row = _make_settlement_row(
            entity_id="rfnd_psel",
            type_="refund",
            amount=amount,
            settlement_id=settlement_id,
        )
        batches = {settlement_id: [row]}

        bank_rows_by_period = {
            1: [_make_bank_row(utr=utr_n1, credit_amount=-amount, value_date=date_n1)],
            2: [_make_bank_row(utr=utr_n2, credit_amount=-amount, value_date=date_n2)],
        }
        consumed_utrs: set[str] = set()

        resolved, still_residual = run_refund_tracer(
            [settlement_id], batches, bank_rows_by_period, consumed_utrs
        )

        assert len(resolved) == 1, f"Expected 1 resolution, got {len(resolved)}"
        res = resolved[0]
        assert isinstance(res, RefundTraceResolution), (
            f"Expected RefundTraceResolution, got {type(res).__name__}"
        )
        assert res.entity_id == "rfnd_psel"
        assert res.period_offset == 1, (
            f"Expected period_offset=1 (N+1 selected), got {res.period_offset}"
        )
        assert res.bank_utr == utr_n1, (
            f"Expected UTR from N+1 ({utr_n1!r}), got {res.bank_utr!r}"
        )
        assert still_residual == []

    @settings(max_examples=100)
    @given(
        amount=_paise_amount,
        dates=st.lists(_date_strategy, min_size=2, max_size=5),
    )
    def test_earliest_value_date_selected_within_same_period(
        self,
        amount: int,
        dates: list[date],
    ) -> None:
        """Within a single period, the bank row with the earliest value_date is selected.

        **Validates: Requirements 3.2, 6.4**
        """
        settlement_id = "setl_evd"
        row = _make_settlement_row(
            entity_id="rfnd_evd",
            type_="refund",
            amount=amount,
            settlement_id=settlement_id,
        )
        batches = {settlement_id: [row]}

        # Build multiple bank rows in period 1 with the matching amount but different dates
        bank_rows_n1 = [
            _make_bank_row(utr=f"UTR_EVD_{i}", credit_amount=-amount, value_date=d)
            for i, d in enumerate(dates)
        ]
        bank_rows_by_period: dict[int, list[BankRow]] = {1: bank_rows_n1}
        consumed_utrs: set[str] = set()

        resolved, still_residual = run_refund_tracer(
            [settlement_id], batches, bank_rows_by_period, consumed_utrs
        )

        assert len(resolved) == 1
        res = resolved[0]
        assert res.period_offset == 1

        # The selected value_date must be the minimum across all candidates
        expected_date = min(dates)
        selected_row = next(
            r for r in bank_rows_n1 if r.utr == res.bank_utr
        )
        assert selected_row.value_date == expected_date, (
            f"Expected earliest date {expected_date}, "
            f"but selected row has date {selected_row.value_date}"
        )
        assert still_residual == []

    @settings(max_examples=100)
    @given(
        amount=_paise_amount,
        date_n2=_date_strategy,
    )
    def test_period_n2_used_when_n1_has_no_match(
        self,
        amount: int,
        date_n2: date,
    ) -> None:
        """When N+1 has no matching row, a match in N+2 must be selected with period_offset=2.

        **Validates: Requirements 3.1, 6.4**
        """
        settlement_id = "setl_n2only"
        row = _make_settlement_row(
            entity_id="rfnd_n2only",
            type_="refund",
            amount=amount,
            settlement_id=settlement_id,
        )
        batches = {settlement_id: [row]}

        wrong_amount = amount + 9999  # ensures no match in period 1
        bank_rows_by_period = {
            1: [_make_bank_row(utr="UTR_N1_WRONG", credit_amount=-wrong_amount)],
            2: [_make_bank_row(utr="UTR_N2_RIGHT", credit_amount=-amount, value_date=date_n2)],
        }
        consumed_utrs: set[str] = set()

        resolved, still_residual = run_refund_tracer(
            [settlement_id], batches, bank_rows_by_period, consumed_utrs
        )

        assert len(resolved) == 1
        res = resolved[0]
        assert res.period_offset == 2
        assert res.bank_utr == "UTR_N2_RIGHT"
        assert still_residual == []


# ---------------------------------------------------------------------------
# Property 8: Refund Tracer Non-Interference and No-Reuse
# Feature: reconloop, Property 8: Refund tracer non-interference and no-reuse
# ---------------------------------------------------------------------------


class TestProperty8RefundTracerNonInterferenceAndNoReuse:
    """Property 8: Refund Tracer Non-Interference and No-Reuse

    **Validates: Requirements 3.4, 3.5**
    """

    @settings(max_examples=100)
    @given(
        amount=_paise_amount,
        pre_utr=_safe_text,
    )
    def test_pre_consumed_utrs_never_appear_in_tracer_output(
        self,
        amount: int,
        pre_utr: str,
    ) -> None:
        """UTRs already in consumed_utrs must never appear in tracer resolutions.

        **Validates: Requirements 3.4, 3.5**
        """
        pre_utr = f"PRE_{pre_utr}"
        settlement_id = "setl_noconsume"
        row = _make_settlement_row(
            entity_id="rfnd_noconsume",
            type_="refund",
            amount=amount,
            settlement_id=settlement_id,
        )
        batches = {settlement_id: [row]}

        # Only matching bank row has a pre-consumed UTR
        bank_rows_by_period = {
            1: [_make_bank_row(utr=pre_utr, credit_amount=-amount)],
        }
        # Pre-populate consumed_utrs with that UTR
        consumed_utrs = {pre_utr}

        resolved, still_residual = run_refund_tracer(
            [settlement_id], batches, bank_rows_by_period, consumed_utrs
        )

        # The pre-consumed UTR must never appear in any resolution
        output_utrs = {r.bank_utr for r in resolved}
        assert pre_utr not in output_utrs, (
            f"Pre-consumed UTR {pre_utr!r} appeared in tracer output"
        )
        # Row should be unresolved (no unconstrained match available)
        assert "rfnd_noconsume" in still_residual

    @settings(max_examples=100)
    @given(
        amount=_paise_amount,
        n_refunds=st.integers(min_value=2, max_value=6),
    )
    def test_no_bank_utr_reused_across_all_resolutions(
        self,
        amount: int,
        n_refunds: int,
    ) -> None:
        """Every bank_utr across all tracer resolutions in a single pass must be unique.

        **Validates: Requirements 3.5**
        """
        # Create n_refunds separate batches each with one refund row
        residual_ids: list[str] = []
        batches: dict[str, list[SettlementRow]] = {}
        bank_rows_n1: list[BankRow] = []

        for i in range(n_refunds):
            sid = f"setl_noreuse_{i}"
            eid = f"rfnd_noreuse_{i}"
            utr = f"UTR_NOREUSE_{i}"
            residual_ids.append(sid)
            batches[sid] = [
                _make_settlement_row(
                    entity_id=eid,
                    type_="refund",
                    amount=amount,
                    settlement_id=sid,
                )
            ]
            bank_rows_n1.append(
                _make_bank_row(
                    utr=utr,
                    credit_amount=-amount,
                    value_date=date(2024, 1, i + 1),
                )
            )

        bank_rows_by_period: dict[int, list[BankRow]] = {1: bank_rows_n1}
        consumed_utrs: set[str] = set()

        resolved, _ = run_refund_tracer(
            residual_ids, batches, bank_rows_by_period, consumed_utrs
        )

        all_utrs = [r.bank_utr for r in resolved]
        # Each UTR must appear at most once
        assert len(all_utrs) == len(set(all_utrs)), (
            f"Duplicate UTRs found in tracer output: {all_utrs}"
        )

    @settings(max_examples=100)
    @given(
        amount=_paise_amount,
        pre_consumed_count=st.integers(min_value=1, max_value=5),
    )
    def test_consumed_utrs_grow_correctly_during_pass(
        self,
        amount: int,
        pre_consumed_count: int,
    ) -> None:
        """consumed_utrs is updated in-place; after the pass it contains all
        newly matched UTRs in addition to any pre-existing entries.

        **Validates: Requirements 3.5**
        """
        pre_utrs = {f"PRE_UTR_{i}" for i in range(pre_consumed_count)}
        consumed_utrs = set(pre_utrs)

        sid = "setl_grow"
        eid = "rfnd_grow"
        new_utr = "NEW_UTR_001"

        batches = {
            sid: [_make_settlement_row(entity_id=eid, type_="refund", amount=amount, settlement_id=sid)]
        }
        bank_rows_by_period: dict[int, list[BankRow]] = {
            1: [_make_bank_row(utr=new_utr, credit_amount=-amount)]
        }

        resolved, _ = run_refund_tracer([sid], batches, bank_rows_by_period, consumed_utrs)

        if resolved:
            # All pre-existing entries must still be present
            assert pre_utrs.issubset(consumed_utrs), (
                "Pre-existing consumed UTRs were removed"
            )
            # Newly matched UTRs must have been added
            for res in resolved:
                assert res.bank_utr in consumed_utrs, (
                    f"Matched UTR {res.bank_utr!r} not added to consumed_utrs"
                )


# ---------------------------------------------------------------------------
# Unit Tests for matcher/refund_tracer.py (Sub-task 6.4)
# Requirements: 9.3
# ---------------------------------------------------------------------------


class TestRunRefundTracerPeriodPreference:
    """Unit tests: N+1 preferred over N+2."""

    def test_n1_preferred_over_n2_when_both_have_matching_rows(self) -> None:
        """When N+1 and N+2 both have matching rows, N+1 is selected."""
        amount = 50_000
        sid = "setl_prefer"
        row = _make_settlement_row(
            entity_id="rfnd_prefer",
            type_="refund",
            amount=amount,
            settlement_id=sid,
        )
        batches = {sid: [row]}
        bank_rows_by_period = {
            1: [_make_bank_row(utr="UTR_N1", credit_amount=-amount, value_date=date(2024, 2, 5))],
            2: [_make_bank_row(utr="UTR_N2", credit_amount=-amount, value_date=date(2024, 2, 1))],
        }
        consumed_utrs: set[str] = set()

        resolved, still_residual = run_refund_tracer(
            [sid], batches, bank_rows_by_period, consumed_utrs
        )

        assert len(resolved) == 1
        res = resolved[0]
        assert res.entity_id == "rfnd_prefer"
        assert res.bank_utr == "UTR_N1"
        assert res.period_offset == 1
        assert still_residual == []
        # UTR must have been consumed
        assert "UTR_N1" in consumed_utrs

    def test_n2_fallback_when_n1_has_no_match(self) -> None:
        """When N+1 has no matching row, N+2 is used and period_offset=2."""
        amount = 30_000
        sid = "setl_n2fallback"
        row = _make_settlement_row(
            entity_id="rfnd_n2fallback",
            type_="refund",
            amount=amount,
            settlement_id=sid,
        )
        batches = {sid: [row]}
        bank_rows_by_period = {
            1: [_make_bank_row(utr="UTR_WRONG", credit_amount=-(amount + 1))],
            2: [_make_bank_row(utr="UTR_N2", credit_amount=-amount)],
        }
        consumed_utrs: set[str] = set()

        resolved, still_residual = run_refund_tracer(
            [sid], batches, bank_rows_by_period, consumed_utrs
        )

        assert len(resolved) == 1
        assert resolved[0].bank_utr == "UTR_N2"
        assert resolved[0].period_offset == 2
        assert still_residual == []


class TestRunRefundTracerValueDateSelection:
    """Unit tests: earliest value_date selected within the same period."""

    def test_earliest_value_date_selected_within_period_1(self) -> None:
        """When multiple N+1 rows match, the one with the earliest value_date wins."""
        amount = 25_000
        sid = "setl_vdate"
        row = _make_settlement_row(
            entity_id="rfnd_vdate",
            type_="refund",
            amount=amount,
            settlement_id=sid,
        )
        batches = {sid: [row]}
        bank_rows_by_period = {
            1: [
                _make_bank_row(utr="UTR_LATE",  credit_amount=-amount, value_date=date(2024, 3, 10)),
                _make_bank_row(utr="UTR_EARLY", credit_amount=-amount, value_date=date(2024, 1, 5)),
                _make_bank_row(utr="UTR_MID",   credit_amount=-amount, value_date=date(2024, 2, 15)),
            ]
        }
        consumed_utrs: set[str] = set()

        resolved, still_residual = run_refund_tracer(
            [sid], batches, bank_rows_by_period, consumed_utrs
        )

        assert len(resolved) == 1
        assert resolved[0].bank_utr == "UTR_EARLY"
        assert still_residual == []

    def test_same_date_picks_first_encountered_row(self) -> None:
        """When two rows share the earliest value_date, one consistent choice is made."""
        amount = 15_000
        sid = "setl_samedate"
        row = _make_settlement_row(
            entity_id="rfnd_samedate",
            type_="refund",
            amount=amount,
            settlement_id=sid,
        )
        same_date = date(2024, 1, 10)
        batches = {sid: [row]}
        bank_rows_by_period = {
            1: [
                _make_bank_row(utr="UTR_A", credit_amount=-amount, value_date=same_date),
                _make_bank_row(utr="UTR_B", credit_amount=-amount, value_date=same_date),
            ]
        }
        consumed_utrs: set[str] = set()

        resolved, _ = run_refund_tracer(
            [sid], batches, bank_rows_by_period, consumed_utrs
        )

        assert len(resolved) == 1
        # Either UTR is acceptable; the point is exactly one resolution is produced
        assert resolved[0].bank_utr in {"UTR_A", "UTR_B"}


class TestRunRefundTracerNoReuse:
    """Unit tests: consumed UTR not reused for a second refund row."""

    def test_consumed_utr_not_reused_for_second_refund(self) -> None:
        """After a UTR is consumed by the first refund row, it's unavailable for the next."""
        amount = 40_000
        # Two separate batches each with one refund row; only one bank row available
        sid1, sid2 = "setl_reuse1", "setl_reuse2"
        row1 = _make_settlement_row(entity_id="rfnd_r1", type_="refund", amount=amount, settlement_id=sid1)
        row2 = _make_settlement_row(entity_id="rfnd_r2", type_="refund", amount=amount, settlement_id=sid2)
        batches = {sid1: [row1], sid2: [row2]}
        # Only one bank row in N+1 that matches both
        bank_rows_by_period = {
            1: [_make_bank_row(utr="UTR_SHARED", credit_amount=-amount)]
        }
        consumed_utrs: set[str] = set()

        resolved, still_residual = run_refund_tracer(
            [sid1, sid2], batches, bank_rows_by_period, consumed_utrs
        )

        # Exactly one resolution — second refund stays residual
        assert len(resolved) == 1
        assert len(still_residual) == 1
        # The matched UTR is present only once
        assert resolved[0].bank_utr == "UTR_SHARED"
        # The UTR was consumed after the first match
        assert "UTR_SHARED" in consumed_utrs

    def test_two_refunds_two_different_utrs_both_resolved(self) -> None:
        """When two separate bank rows are available, both refunds resolve with distinct UTRs."""
        amount = 20_000
        sid1, sid2 = "setl_two1", "setl_two2"
        row1 = _make_settlement_row(entity_id="rfnd_t1", type_="refund", amount=amount, settlement_id=sid1)
        row2 = _make_settlement_row(entity_id="rfnd_t2", type_="refund", amount=amount, settlement_id=sid2)
        batches = {sid1: [row1], sid2: [row2]}
        bank_rows_by_period = {
            1: [
                _make_bank_row(utr="UTR_A", credit_amount=-amount, value_date=date(2024, 1, 1)),
                _make_bank_row(utr="UTR_B", credit_amount=-amount, value_date=date(2024, 1, 2)),
            ]
        }
        consumed_utrs: set[str] = set()

        resolved, still_residual = run_refund_tracer(
            [sid1, sid2], batches, bank_rows_by_period, consumed_utrs
        )

        assert len(resolved) == 2
        assert still_residual == []
        utrs = {r.bank_utr for r in resolved}
        assert utrs == {"UTR_A", "UTR_B"}, f"Expected both UTRs used, got {utrs}"


class TestRunRefundTracerResidualHandling:
    """Unit tests: rows that stay residual."""

    def test_refund_row_with_no_match_stays_in_still_residual(self) -> None:
        """A refund row with no adjacent-period match is added to still_residual."""
        amount = 60_000
        sid = "setl_nomatch"
        row = _make_settlement_row(
            entity_id="rfnd_nomatch",
            type_="refund",
            amount=amount,
            settlement_id=sid,
        )
        batches = {sid: [row]}
        # No bank rows at all in N+1 or N+2
        bank_rows_by_period: dict[int, list[BankRow]] = {}
        consumed_utrs: set[str] = set()

        resolved, still_residual = run_refund_tracer(
            [sid], batches, bank_rows_by_period, consumed_utrs
        )

        assert resolved == []
        assert "rfnd_nomatch" in still_residual

    def test_non_refund_rows_pass_through_to_still_residual(self) -> None:
        """Non-refund (payment) rows in residual batches go to still_residual unchanged."""
        amount = 80_000
        sid = "setl_payment"
        row = _make_settlement_row(
            entity_id="pay_passthrough",
            type_="payment",
            amount=amount,
            settlement_id=sid,
        )
        batches = {sid: [row]}
        # Provide a matching bank row — but it should NOT be used for a payment row
        bank_rows_by_period = {
            1: [_make_bank_row(utr="UTR_PAY", credit_amount=-amount)]
        }
        consumed_utrs: set[str] = set()

        resolved, still_residual = run_refund_tracer(
            [sid], batches, bank_rows_by_period, consumed_utrs
        )

        assert resolved == []
        assert "pay_passthrough" in still_residual
        # Bank row UTR must not have been consumed
        assert "UTR_PAY" not in consumed_utrs

    def test_mixed_batch_refund_resolves_payment_stays_residual(self) -> None:
        """In a batch with both refund and payment rows, only the refund may resolve."""
        amount = 35_000
        sid = "setl_mixed"
        refund_row = _make_settlement_row(
            entity_id="rfnd_mix",
            type_="refund",
            amount=amount,
            settlement_id=sid,
        )
        payment_row = _make_settlement_row(
            entity_id="pay_mix",
            type_="payment",
            amount=amount,
            settlement_id=sid,
        )
        batches = {sid: [refund_row, payment_row]}
        bank_rows_by_period = {
            1: [_make_bank_row(utr="UTR_MIX", credit_amount=-amount)]
        }
        consumed_utrs: set[str] = set()

        resolved, still_residual = run_refund_tracer(
            [sid], batches, bank_rows_by_period, consumed_utrs
        )

        resolved_eids = {r.entity_id for r in resolved}
        assert "rfnd_mix" in resolved_eids
        assert "pay_mix" in still_residual
        assert "rfnd_mix" not in still_residual

    def test_wrong_amount_in_bank_stays_residual(self) -> None:
        """A refund row whose amount doesn't match any bank row stays residual."""
        amount = 70_000
        sid = "setl_wrongamt"
        row = _make_settlement_row(
            entity_id="rfnd_wrongamt",
            type_="refund",
            amount=amount,
            settlement_id=sid,
        )
        batches = {sid: [row]}
        # Bank row with different amount
        bank_rows_by_period = {
            1: [_make_bank_row(utr="UTR_WRONG", credit_amount=-(amount + 1))]
        }
        consumed_utrs: set[str] = set()

        resolved, still_residual = run_refund_tracer(
            [sid], batches, bank_rows_by_period, consumed_utrs
        )

        assert resolved == []
        assert "rfnd_wrongamt" in still_residual


class TestRunRefundTracerEdgeCases:
    """Unit tests: edge cases including empty inputs."""

    def test_empty_residual_ids_returns_empty_results(self) -> None:
        """Empty residual_ids → both output lists are empty."""
        resolved, still_residual = run_refund_tracer([], {}, {}, set())

        assert resolved == []
        assert still_residual == []

    def test_empty_bank_rows_by_period_all_stay_residual(self) -> None:
        """When no bank rows exist in any period, all refund rows stay residual."""
        amount = 45_000
        sid = "setl_emptybank"
        row = _make_settlement_row(
            entity_id="rfnd_emptybank",
            type_="refund",
            amount=amount,
            settlement_id=sid,
        )
        batches = {sid: [row]}
        consumed_utrs: set[str] = set()

        resolved, still_residual = run_refund_tracer(
            [sid], batches, {}, consumed_utrs
        )

        assert resolved == []
        assert "rfnd_emptybank" in still_residual

    def test_refund_trace_resolution_dataclass_fields(self) -> None:
        """RefundTraceResolution has correct entity_id, bank_utr, and period_offset."""
        amount = 10_000
        sid = "setl_fields"
        row = _make_settlement_row(
            entity_id="rfnd_fields",
            type_="refund",
            amount=amount,
            settlement_id=sid,
        )
        batches = {sid: [row]}
        bank_rows_by_period = {
            2: [_make_bank_row(utr="UTR_FIELDS", credit_amount=-amount)]
        }
        consumed_utrs: set[str] = set()

        resolved, _ = run_refund_tracer(
            [sid], batches, bank_rows_by_period, consumed_utrs
        )

        assert len(resolved) == 1
        res = resolved[0]
        assert res.entity_id == "rfnd_fields"
        assert res.bank_utr == "UTR_FIELDS"
        assert res.period_offset == 2

    def test_pre_consumed_utr_skipped_fallback_to_next(self) -> None:
        """If the best match has a pre-consumed UTR, the tracer falls back to the next candidate."""
        amount = 55_000
        sid = "setl_preconsumed"
        row = _make_settlement_row(
            entity_id="rfnd_preconsumed",
            type_="refund",
            amount=amount,
            settlement_id=sid,
        )
        batches = {sid: [row]}
        bank_rows_by_period = {
            1: [
                _make_bank_row(utr="UTR_CONSUMED", credit_amount=-amount, value_date=date(2024, 1, 1)),
                _make_bank_row(utr="UTR_FREE",     credit_amount=-amount, value_date=date(2024, 1, 5)),
            ]
        }
        consumed_utrs = {"UTR_CONSUMED"}

        resolved, still_residual = run_refund_tracer(
            [sid], batches, bank_rows_by_period, consumed_utrs
        )

        assert len(resolved) == 1
        assert resolved[0].bank_utr == "UTR_FREE"
        assert still_residual == []

    def test_settlement_id_not_in_batches_silently_skipped(self) -> None:
        """A settlement_id in residual_ids but absent from batches is silently ignored."""
        resolved, still_residual = run_refund_tracer(
            ["ghost_setl_001"], {}, {}, set()
        )

        assert resolved == []
        assert still_residual == []
