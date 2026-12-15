"""Tests for matcher/tolerance.py — tolerance match pass.

Covers:
- Property 5: Tolerance Match Correctness (P5)  **Validates: Requirements 2.3, 2.4, 6.4**
- Unit tests for run_tolerance_pass              _Requirements: 9.3_
"""

from __future__ import annotations

# Feature: reconloop, Property 5: Tolerance match correctness

from datetime import date, datetime, timedelta, timezone

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.strategies import composite

from reconloop.data.loader import BankRow, SettlementRow
from reconloop.matcher.exact import BatchResolution, build_bank_index, run_exact_pass
from reconloop.matcher.tolerance import run_tolerance_pass


# ---------------------------------------------------------------------------
# Shared constants and factories (mirrors test_exact.py conventions)
# ---------------------------------------------------------------------------

_IST = timezone(timedelta(hours=5, minutes=30))
_CREATED_AT = datetime(2024, 1, 2, 10, 0, 0, tzinfo=_IST)
_SETTLED_AT = datetime(2024, 1, 3, 12, 0, 0, tzinfo=_IST)
_VALUE_DATE = date(2024, 1, 3)

_safe_text = st.text(
    alphabet=st.characters(
        whitelist_categories=("Lu", "Ll", "Nd"),
        whitelist_characters="_-",
    ),
    min_size=1,
    max_size=20,
)

_paise_amount = st.integers(min_value=10, max_value=9_999_999)


def _make_settlement_row(
    entity_id: str = "pay_001",
    amount: int = 100_000,
    fee: int = 2_000,
    tax: int = 360,
    settlement_id: str = "setl_001",
    settlement_utr: str | None = "UTR123456",
    type_: str = "payment",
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
    utr: str = "UTR123456",
    credit_amount: int = 97_640,
) -> BankRow:
    """Create a minimal BankRow for testing."""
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


@composite
def SettlementRowStrategy(draw: st.DrawFn) -> SettlementRow:
    """Generate an arbitrary SettlementRow with valid field types."""
    amount = draw(_paise_amount)
    # Ensure fee+tax < amount so net is always positive
    fee = draw(st.integers(min_value=0, max_value=max(0, amount // 2)))
    tax = draw(st.integers(min_value=0, max_value=max(0, fee // 2)))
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


# ---------------------------------------------------------------------------
# Property 5: Tolerance Match Correctness
# Feature: reconloop, Property 5: Tolerance match correctness
# ---------------------------------------------------------------------------


class TestProperty5ToleranceMatchCorrectness:
    """Property 5: Tolerance Match Correctness

    **Validates: Requirements 2.3, 2.4, 6.4**
    """

    @settings(max_examples=100)
    @given(
        rows=st.lists(SettlementRowStrategy(), min_size=1, max_size=5),
        drift=st.integers(min_value=1, max_value=2),
    )
    def test_drift_1_or_2_resolves_as_tolerance_rounding(
        self,
        rows: list[SettlementRow],
        drift: int,
    ) -> None:
        """Any residual batch with |net - credit_amount| ∈ {1, 2} must be resolved
        with pass_name='tolerance' and category='ROUNDING'."""
        utr = "TOL_UTR_001"
        # Assign all rows to a single batch with a fixed UTR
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
                settlement_id="tol_batch",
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
        # Inject drift: bank credit_amount differs from net by exactly `drift` paise
        bank_credit = net + drift
        batches = {"tol_batch": batch_rows}
        bank_index = {utr: _make_bank_row(utr=utr, credit_amount=bank_credit)}

        residual_ids = ["tol_batch"]
        resolved, still_residual = run_tolerance_pass(residual_ids, batches, bank_index)

        assert len(resolved) == 1, (
            f"Expected 1 resolved batch, got {len(resolved)} "
            f"(net={net}, credit={bank_credit}, drift={drift})"
        )
        res = resolved[0]
        assert res.settlement_id == "tol_batch"
        assert res.pass_name == "tolerance", f"Expected pass_name='tolerance', got {res.pass_name!r}"
        assert res.category == "ROUNDING", f"Expected category='ROUNDING', got {res.category!r}"
        assert res.bank_utr == utr
        assert set(res.rows) == {r.entity_id for r in batch_rows}
        assert "tol_batch" not in still_residual

    @settings(max_examples=100)
    @given(
        exact_rows=st.lists(SettlementRowStrategy(), min_size=1, max_size=3),
        tol_rows=st.lists(SettlementRowStrategy(), min_size=1, max_size=3),
        drift=st.integers(min_value=1, max_value=2),
    )
    def test_exact_pass_batch_never_appears_in_tolerance_output(
        self,
        exact_rows: list[SettlementRow],
        tol_rows: list[SettlementRow],
        drift: int,
    ) -> None:
        """No batch already resolved by the exact pass may appear in tolerance output."""
        exact_utr = "EXACT_UTR"
        tol_utr = "TOL_UTR"

        exact_batch = [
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
                settlement_id="exact_batch",
                settlement_utr=exact_utr,
                on_hold=r.on_hold,
                settled=r.settled,
                dispute_id=r.dispute_id,
                created_at=r.created_at,
                settled_at=r.settled_at,
                description=r.description,
            )
            for r in exact_rows
        ]
        tol_batch = [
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
                settlement_id="tol_batch",
                settlement_utr=tol_utr,
                on_hold=r.on_hold,
                settled=r.settled,
                dispute_id=r.dispute_id,
                created_at=r.created_at,
                settled_at=r.settled_at,
                description=r.description,
            )
            for r in tol_rows
        ]

        exact_net = _net(exact_batch)
        tol_net = _net(tol_batch)

        batches = {"exact_batch": exact_batch, "tol_batch": tol_batch}
        bank_index = {
            exact_utr: _make_bank_row(utr=exact_utr, credit_amount=exact_net),
            tol_utr: _make_bank_row(utr=tol_utr, credit_amount=tol_net + drift),
        }
        duplicate_utrs: set[str] = set()

        # Run exact pass first — exact_batch resolves; tol_batch goes to residual
        exact_resolved, residual_ids, _ = run_exact_pass(batches, bank_index, duplicate_utrs)
        exact_settled_ids = {r.settlement_id for r in exact_resolved}

        # Tolerance pass only receives the residual list (NOT exact-resolved ids)
        tol_resolved, _ = run_tolerance_pass(residual_ids, batches, bank_index)
        tol_settled_ids = {r.settlement_id for r in tol_resolved}

        # Exact-resolved batch must NOT appear in tolerance output
        overlap = exact_settled_ids & tol_settled_ids
        assert overlap == set(), (
            f"Exact-pass batches appeared in tolerance output: {overlap}"
        )

        # The tolerance batch should be resolved
        assert "tol_batch" in tol_settled_ids


# ---------------------------------------------------------------------------
# Unit Tests for matcher/tolerance.py (Sub-task 5.3)
# ---------------------------------------------------------------------------


class TestRunTolerancePassDrift:
    """Unit tests: drift values and resolution correctness."""

    def test_drift_1_resolves_correctly(self) -> None:
        """Drift of exactly 1 paise resolves with pass_name='tolerance', category='ROUNDING'."""
        utr = "UTR_D1"
        row = _make_settlement_row(
            entity_id="pay_d1",
            amount=100_000,
            fee=2_000,
            tax=360,
            settlement_id="setl_d1",
            settlement_utr=utr,
        )
        net = 100_000 - 2_000 - 360  # 97_640
        bank_index = {utr: _make_bank_row(utr=utr, credit_amount=net + 1)}
        batches = {"setl_d1": [row]}

        resolved, still_residual = run_tolerance_pass(["setl_d1"], batches, bank_index)

        assert len(resolved) == 1
        res = resolved[0]
        assert res.settlement_id == "setl_d1"
        assert res.pass_name == "tolerance"
        assert res.category == "ROUNDING"
        assert res.bank_utr == utr
        assert res.rows == ["pay_d1"]
        assert still_residual == []

    def test_drift_2_resolves_correctly(self) -> None:
        """Drift of exactly 2 paise resolves with pass_name='tolerance', category='ROUNDING'."""
        utr = "UTR_D2"
        row = _make_settlement_row(
            entity_id="pay_d2",
            amount=50_000,
            fee=1_000,
            tax=180,
            settlement_id="setl_d2",
            settlement_utr=utr,
        )
        net = 50_000 - 1_000 - 180  # 48_820
        bank_index = {utr: _make_bank_row(utr=utr, credit_amount=net - 2)}
        batches = {"setl_d2": [row]}

        resolved, still_residual = run_tolerance_pass(["setl_d2"], batches, bank_index)

        assert len(resolved) == 1
        assert resolved[0].pass_name == "tolerance"
        assert resolved[0].category == "ROUNDING"
        assert still_residual == []

    def test_drift_3_stays_residual(self) -> None:
        """Drift of 3 paise is NOT accepted — batch stays residual."""
        utr = "UTR_D3"
        row = _make_settlement_row(
            entity_id="pay_d3",
            amount=100_000,
            fee=2_000,
            tax=360,
            settlement_id="setl_d3",
            settlement_utr=utr,
        )
        net = 100_000 - 2_000 - 360
        bank_index = {utr: _make_bank_row(utr=utr, credit_amount=net + 3)}
        batches = {"setl_d3": [row]}

        resolved, still_residual = run_tolerance_pass(["setl_d3"], batches, bank_index)

        assert resolved == []
        assert "setl_d3" in still_residual

    def test_drift_0_stays_residual(self) -> None:
        """Drift of 0 paise is NOT accepted by tolerance pass — that is exact pass's job."""
        utr = "UTR_D0"
        row = _make_settlement_row(
            entity_id="pay_d0",
            amount=100_000,
            fee=2_000,
            tax=360,
            settlement_id="setl_d0",
            settlement_utr=utr,
        )
        net = 100_000 - 2_000 - 360
        bank_index = {utr: _make_bank_row(utr=utr, credit_amount=net)}  # exact match
        batches = {"setl_d0": [row]}

        resolved, still_residual = run_tolerance_pass(["setl_d0"], batches, bank_index)

        assert resolved == []
        assert "setl_d0" in still_residual

    def test_drift_large_stays_residual(self) -> None:
        """Drift of 100 paise stays residual (not a rounding error)."""
        utr = "UTR_D100"
        row = _make_settlement_row(
            entity_id="pay_d100",
            settlement_id="setl_d100",
            settlement_utr=utr,
            amount=100_000,
            fee=2_000,
            tax=360,
        )
        net = 100_000 - 2_000 - 360
        bank_index = {utr: _make_bank_row(utr=utr, credit_amount=net + 100)}
        batches = {"setl_d100": [row]}

        resolved, still_residual = run_tolerance_pass(["setl_d100"], batches, bank_index)

        assert resolved == []
        assert "setl_d100" in still_residual


class TestRunTolerancePassExclusion:
    """Unit tests: exact-pass exclusion and residual filtering."""

    def test_batch_not_in_residual_ids_never_processed(self) -> None:
        """A batch absent from residual_ids is never evaluated, even if it would match."""
        utr = "UTR_EXCL"
        row = _make_settlement_row(
            entity_id="pay_excl",
            settlement_id="setl_excl",
            settlement_utr=utr,
            amount=100_000,
            fee=2_000,
            tax=360,
        )
        net = 100_000 - 2_000 - 360
        bank_index = {utr: _make_bank_row(utr=utr, credit_amount=net + 1)}
        batches = {"setl_excl": [row]}

        # Pass an empty residual_ids list — tolerance pass must not touch setl_excl
        resolved, still_residual = run_tolerance_pass([], batches, bank_index)

        assert resolved == []
        assert still_residual == []

    def test_exact_pass_batch_excluded_from_tolerance(self) -> None:
        """Batch resolved by exact pass should NOT be passed to tolerance (pipeline contract)."""
        exact_utr = "UTR_EXACT"
        tol_utr = "UTR_TOL"

        exact_row = _make_settlement_row(
            entity_id="pay_exact",
            settlement_id="setl_exact",
            settlement_utr=exact_utr,
            amount=100_000,
            fee=2_000,
            tax=360,
        )
        tol_row = _make_settlement_row(
            entity_id="pay_tol",
            settlement_id="setl_tol",
            settlement_utr=tol_utr,
            amount=80_000,
            fee=1_600,
            tax=288,
        )

        exact_net = 100_000 - 2_000 - 360
        tol_net = 80_000 - 1_600 - 288

        batches = {
            "setl_exact": [exact_row],
            "setl_tol": [tol_row],
        }
        bank_index = {
            exact_utr: _make_bank_row(utr=exact_utr, credit_amount=exact_net),
            tol_utr: _make_bank_row(utr=tol_utr, credit_amount=tol_net + 2),
        }
        duplicate_utrs: set[str] = set()

        # Exact pass resolves setl_exact; produces residual [setl_tol]
        exact_resolved, residual_ids, _ = run_exact_pass(batches, bank_index, duplicate_utrs)
        assert any(r.settlement_id == "setl_exact" for r in exact_resolved)
        assert "setl_tol" in residual_ids
        assert "setl_exact" not in residual_ids

        # Tolerance pass only sees residual_ids — setl_exact is never passed in
        tol_resolved, _ = run_tolerance_pass(residual_ids, batches, bank_index)
        tol_ids = {r.settlement_id for r in tol_resolved}

        assert "setl_exact" not in tol_ids
        assert "setl_tol" in tol_ids


class TestRunTolerancePassEdgeCases:
    """Unit tests: UTR=None, UTR absent, and multi-row batch."""

    def test_settlement_utr_none_stays_residual(self) -> None:
        """Batch with settlement_utr=None stays residual — no bank lookup attempted."""
        row = _make_settlement_row(
            entity_id="pay_null",
            settlement_id="setl_null",
            settlement_utr=None,
            amount=50_000,
            fee=1_000,
            tax=180,
        )
        bank_index = {"SOME_UTR": _make_bank_row(utr="SOME_UTR", credit_amount=48_820)}
        batches = {"setl_null": [row]}

        resolved, still_residual = run_tolerance_pass(["setl_null"], batches, bank_index)

        assert resolved == []
        assert "setl_null" in still_residual

    def test_utr_absent_from_bank_index_stays_residual(self) -> None:
        """Batch whose UTR is not in bank_index stays residual."""
        utr = "UTR_ABSENT"
        row = _make_settlement_row(
            entity_id="pay_abs",
            settlement_id="setl_abs",
            settlement_utr=utr,
            amount=60_000,
            fee=1_200,
            tax=216,
        )
        # bank_index is empty — UTR absent
        bank_index: dict[str, BankRow] = {}
        batches = {"setl_abs": [row]}

        resolved, still_residual = run_tolerance_pass(["setl_abs"], batches, bank_index)

        assert resolved == []
        assert "setl_abs" in still_residual

    def test_multi_row_batch_all_entity_ids_in_resolved(self) -> None:
        """All entity_ids in a matched multi-row batch appear in BatchResolution.rows."""
        utr = "UTR_MULTI"
        rows = [
            _make_settlement_row(
                entity_id=f"pay_{i}",
                amount=20_000,
                fee=400,
                tax=72,
                settlement_id="setl_multi",
                settlement_utr=utr,
            )
            for i in range(3)
        ]
        net = _net(rows)  # 3 * (20_000 - 400 - 72) = 57_984
        bank_index = {utr: _make_bank_row(utr=utr, credit_amount=net + 1)}
        batches = {"setl_multi": rows}

        resolved, still_residual = run_tolerance_pass(["setl_multi"], batches, bank_index)

        assert len(resolved) == 1
        assert set(resolved[0].rows) == {f"pay_{i}" for i in range(3)}
        assert still_residual == []

    def test_empty_residual_ids_returns_empty(self) -> None:
        """Empty residual_ids → no work done, both outputs empty."""
        resolved, still_residual = run_tolerance_pass([], {}, {})
        assert resolved == []
        assert still_residual == []

    def test_mixed_drift_batches(self) -> None:
        """Batches with acceptable drift resolve; those outside range stay residual."""
        utr_ok = "UTR_OK"
        utr_bad = "UTR_BAD"

        row_ok = _make_settlement_row(
            entity_id="pay_ok",
            settlement_id="setl_ok",
            settlement_utr=utr_ok,
            amount=100_000,
            fee=2_000,
            tax=360,
        )
        row_bad = _make_settlement_row(
            entity_id="pay_bad",
            settlement_id="setl_bad",
            settlement_utr=utr_bad,
            amount=100_000,
            fee=2_000,
            tax=360,
        )
        net_ok = _net([row_ok])
        net_bad = _net([row_bad])

        bank_index = {
            utr_ok: _make_bank_row(utr=utr_ok, credit_amount=net_ok + 2),   # drift=2 ✓
            utr_bad: _make_bank_row(utr=utr_bad, credit_amount=net_bad + 5), # drift=5 ✗
        }
        batches = {"setl_ok": [row_ok], "setl_bad": [row_bad]}

        resolved, still_residual = run_tolerance_pass(
            ["setl_ok", "setl_bad"], batches, bank_index
        )

        resolved_ids = {r.settlement_id for r in resolved}
        assert "setl_ok" in resolved_ids
        assert "setl_bad" not in resolved_ids
        assert "setl_bad" in still_residual

    def test_batch_resolution_category_is_rounding(self) -> None:
        """Tolerance-pass BatchResolution always has category='ROUNDING'."""
        utr = "UTR_CAT"
        row = _make_settlement_row(
            entity_id="pay_cat",
            settlement_id="setl_cat",
            settlement_utr=utr,
            amount=100_000,
            fee=2_000,
            tax=360,
        )
        net = _net([row])
        bank_index = {utr: _make_bank_row(utr=utr, credit_amount=net + 1)}
        batches = {"setl_cat": [row]}

        resolved, _ = run_tolerance_pass(["setl_cat"], batches, bank_index)

        assert len(resolved) == 1
        assert resolved[0].category == "ROUNDING"

    def test_batch_resolution_pass_name_is_tolerance(self) -> None:
        """Tolerance-pass BatchResolution always has pass_name='tolerance'."""
        utr = "UTR_PN"
        row = _make_settlement_row(
            entity_id="pay_pn",
            settlement_id="setl_pn",
            settlement_utr=utr,
            amount=100_000,
            fee=2_000,
            tax=360,
        )
        net = _net([row])
        bank_index = {utr: _make_bank_row(utr=utr, credit_amount=net - 1)}
        batches = {"setl_pn": [row]}

        resolved, _ = run_tolerance_pass(["setl_pn"], batches, bank_index)

        assert len(resolved) == 1
        assert resolved[0].pass_name == "tolerance"


class TestToleranceSettledPaymentExclusion:
    """The tolerance pass nets only settled payment rows."""

    def test_refund_row_excluded_from_net(self) -> None:
        pay = _make_settlement_row(entity_id="pay_1", settlement_id="s1")
        refund = _make_settlement_row(
            entity_id="rfnd_1", amount=9_000, fee=0, tax=0, settlement_id="s1", type_="refund"
        )
        bank = _make_bank_row(credit_amount=_net([pay]) + 2)
        index, _ = build_bank_index([bank])

        resolved, residual = run_tolerance_pass(["s1"], {"s1": [pay, refund]}, index)

        assert residual == []
        assert resolved[0].rows == ["pay_1"]
        assert resolved[0].category == "ROUNDING"

    def test_batch_without_settled_payments_stays_residual(self) -> None:
        refund = _make_settlement_row(entity_id="rfnd_1", amount=1, fee=0, tax=0,
                                      settlement_id="s1", type_="refund")
        index, _ = build_bank_index([_make_bank_row(credit_amount=2)])

        resolved, residual = run_tolerance_pass(["s1"], {"s1": [refund]}, index)

        assert resolved == [] and residual == ["s1"]
