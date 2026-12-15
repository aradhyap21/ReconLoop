"""Tests for reconloop.matching.deduction (duplicated fee / GST deductions)."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime

from hypothesis import given, settings
from hypothesis import strategies as st

from reconloop.io.loader import BankRow, SettlementRow
from reconloop.matching.deduction import run_deduction_pass
from reconloop.matching.exact import build_bank_index

_CREATED = datetime(2024, 1, 2, 10, tzinfo=UTC)
UTR = "UTR000000000001"


def _row(
    entity_id: str = "pay_1", amount: int = 100_000, fee: int = 2_000, tax: int = 360, **kw: object
) -> SettlementRow:
    row = SettlementRow(
        entity_id=entity_id,
        type="payment",
        order_id="o",
        order_receipt="r",
        method="upi",
        amount=amount,
        fee=fee,
        tax=tax,
        credit_type="default",
        settlement_id="s1",
        settlement_utr=UTR,
        on_hold=False,
        settled=True,
        dispute_id=None,
        created_at=_CREATED,
        settled_at=_CREATED,
        description="",
    )
    return replace(row, **kw)  # type: ignore[arg-type]


def _run(rows: list[SettlementRow], credit: int) -> tuple[list, list[str]]:  # type: ignore[type-arg]
    index, _ = build_bank_index([BankRow(_CREATED.date(), "NEFT", UTR, credit)])
    return run_deduction_pass(["s1"], {"s1": rows}, index)


def _net(rows: list[SettlementRow]) -> int:
    return sum(r.amount - r.fee - r.tax for r in rows)


def test_single_row_tax_deducted_twice() -> None:
    rows = [_row()]
    resolved, residual = _run(rows, _net(rows) - 360)
    assert residual == []
    [res] = resolved
    assert (res.pass_name, res.category, res.bank_utr, res.rows) == (
        "deduction",
        "TAX_DEDUCTION",
        UTR,
        ["pay_1"],
    )
    assert "GST of pay_1 (360 paise)" in (res.note or "")


def test_single_row_fee_deducted_twice() -> None:
    rows = [_row()]
    [res], _ = _run(rows, _net(rows) - 2_000)
    assert res.category == "FEE_DEDUCTION"


def test_one_row_in_multi_row_batch() -> None:
    rows = [_row("pay_1"), _row("pay_2", amount=50_000, fee=1_000, tax=180)]
    [res], _ = _run(rows, _net(rows) - 180)
    assert res.category == "TAX_DEDUCTION" and res.rows == ["pay_1", "pay_2"]
    assert "pay_2" in (res.note or "")


def test_batch_total_gst_deducted_twice() -> None:
    rows = [_row("pay_1"), _row("pay_2", amount=50_000, fee=1_000, tax=180)]
    [res], _ = _run(rows, _net(rows) - 540)
    assert res.category == "TAX_DEDUCTION" and "batch GST (540 paise)" in (res.note or "")


def test_ambiguous_shortfall_stays_residual() -> None:
    """Fee of one row equals tax of another: no single explanation → not matched."""
    rows = [_row("pay_1", fee=2_000, tax=360), _row("pay_2", amount=50_000, fee=1_000, tax=2_000)]
    resolved, residual = _run(rows, _net(rows) - 2_000)
    assert resolved == [] and residual == ["s1"]


def test_unexplained_shortfall_or_overpayment_stays_residual() -> None:
    rows = [_row()]
    assert _run(rows, _net(rows) - 999)[0] == []
    assert _run(rows, _net(rows) + 360)[0] == []  # bank paid more: never a deduction
    assert _run(rows, _net(rows))[0] == []  # exact (exact pass's job)


def test_missing_utr_refund_only_and_held_rows() -> None:
    assert _run([_row(settlement_utr=None)], 0)[1] == ["s1"]
    assert _run([_row(type="refund", fee=0, tax=0)], 0)[1] == ["s1"]
    held = _row("pay_2", on_hold=True, dispute_id="d", settled=False, settled_at=None)
    rows = [_row(), held]
    [res], _ = _run(rows, _net([rows[0]]) - 360)
    assert res.rows == ["pay_1"]  # on-hold row is neither counted nor matched


@settings(max_examples=100)
@given(
    amount=st.integers(min_value=10_000, max_value=1_000_000),
    gap=st.integers(min_value=1, max_value=50_000),
)
def test_property_match_only_when_gap_is_exactly_one_deduction(amount: int, gap: int) -> None:
    """Feature: reconloop, Property: deduction pass matches only exact fee/GST shortfalls."""
    fee = int(amount * 0.02)
    tax = int(fee * 0.18)
    rows = [_row(amount=amount, fee=fee, tax=tax)]
    resolved, _ = _run(rows, _net(rows) - gap)
    expected = {fee: "FEE_DEDUCTION", tax: "TAX_DEDUCTION"}.get(gap)
    if fee == tax:
        expected = None
    assert [r.category for r in resolved] == ([expected] if expected else [])
