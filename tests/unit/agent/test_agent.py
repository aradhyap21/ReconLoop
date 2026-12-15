"""Tests for reconloop.agent.runner and reconloop.agent.tools.

Covers:
- Agent Candidate Filtering
- Agent Resolution Schema
- Agent Confidence Threshold
- Agent Error Handling
- Agent Tool Budget
- Unit tests for agent.py and tools.py             (10.7)
"""

from __future__ import annotations

import json
from datetime import UTC, date, datetime, timedelta
from typing import Any
from unittest.mock import MagicMock

import anthropic
import httpx2
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from reconloop.agent.runner import (
    AgentResolution,
    _build_candidates,
    _parse_agent_response,
    run_agent_layer,
)
from reconloop.agent.tools import compute_variance, lookup_dispute, lookup_order
from reconloop.io.loader import BankRow, SettlementRow

_REQUEST = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")


def _TIMEOUT_EXC(message: str = "timed out") -> anthropic.APITimeoutError:
    """The SDK raises APITimeoutError when a request exceeds its timeout."""
    return anthropic.APITimeoutError(request=_REQUEST)


def _make_connection_error() -> anthropic.APIConnectionError:
    """The SDK raises APIConnectionError on network failures."""
    return anthropic.APIConnectionError(message="Connection error.", request=_REQUEST)


def _make_api_status_error(status_code: int = 503) -> anthropic.APIStatusError:
    """Build an anthropic.APIStatusError for the given HTTP status."""
    response = httpx2.Response(status_code, request=_REQUEST)
    return anthropic.APIStatusError(
        message="Service unavailable",
        response=response,
        body={},
    )


# ---------------------------------------------------------------------------
# Helpers / Strategies
# ---------------------------------------------------------------------------

_UTC = UTC
_BASE_DATE = date(2024, 6, 15)
_BASE_DT = datetime(2024, 6, 15, 12, 0, 0, tzinfo=_UTC)


def _make_settlement_row(
    *,
    entity_id: str = "pay_TEST01",
    amount: int = 100_000,
    fee: int = 2_000,
    tax: int = 360,
    created_at: datetime | None = None,
    order_id: str = "order_XYZ",
    dispute_id: str | None = None,
    settlement_utr: str | None = "UTR12345",
    method: str = "upi",
) -> SettlementRow:
    """Build a SettlementRow for testing with sensible defaults."""
    return SettlementRow(
        entity_id=entity_id,
        type="payment",
        order_id=order_id,
        order_receipt="rcpt_001",
        method=method,
        amount=amount,
        fee=fee,
        tax=tax,
        credit_type="settlement",
        settlement_id="setl_001",
        settlement_utr=settlement_utr,
        on_hold=False,
        settled=True,
        dispute_id=dispute_id,
        created_at=created_at or _BASE_DT,
        settled_at=None,
        description="test payment",
    )


def _make_bank_row(
    *,
    utr: str = "UTR12345",
    credit_amount: int = 97_640,
    value_date: date | None = None,
) -> BankRow:
    """Build a BankRow for testing with sensible defaults."""
    return BankRow(
        value_date=value_date or _BASE_DATE,
        narration="NEFT/UTR12345",
        utr=utr,
        credit_amount=credit_amount,
    )


def _make_mock_text_response(json_payload: dict[str, Any]) -> MagicMock:
    """Build a mock anthropic messages.create response that contains a text block."""
    text_block = MagicMock()
    text_block.type = "text"
    text_block.text = json.dumps(json_payload)

    response = MagicMock()
    response.content = [text_block]
    return response


def _make_mock_tool_response(tool_name: str = "lookup_order", tool_id: str = "call_1") -> MagicMock:
    """Build a mock response that contains only a tool_use block (forces looping)."""
    tool_block = MagicMock()
    tool_block.type = "tool_use"
    tool_block.name = tool_name
    tool_block.id = tool_id
    tool_block.input = {"order_id": "order_XYZ"}

    response = MagicMock()
    response.content = [tool_block]
    return response


# ---------------------------------------------------------------------------
# Hypothesis strategies
# ---------------------------------------------------------------------------

settlement_row_strategy = st.builds(
    _make_settlement_row,
    amount=st.integers(min_value=10_000, max_value=1_000_000),
    fee=st.integers(min_value=0, max_value=5_000),
    tax=st.integers(min_value=0, max_value=1_000),
    created_at=st.datetimes(
        min_value=datetime(2024, 1, 1),
        max_value=datetime(2024, 12, 31),
        timezones=st.just(_UTC),
    ),
)

bank_row_strategy = st.builds(
    _make_bank_row,
    credit_amount=st.integers(min_value=1_000, max_value=1_000_000),
    value_date=st.dates(min_value=date(2024, 1, 1), max_value=date(2024, 12, 31)),
)


# ===========================================================================
# Agent Candidate Filtering
# ===========================================================================
@given(
    row=settlement_row_strategy,
    bank_rows=st.lists(bank_row_strategy, min_size=0, max_size=20),
)
@settings(max_examples=100)
def test_p12_candidate_filtering(row: SettlementRow, bank_rows: list[BankRow]) -> None:
    """_build_candidates returns only rows satisfying both date and amount filters."""
    candidates = _build_candidates(row, bank_rows)
    net = row.amount - row.fee - row.tax
    created_date = row.created_at.date()

    for bank_row in candidates:
        # Date condition
        date_delta = abs((bank_row.value_date - created_date).days)
        assert date_delta <= 3, (
            f"Candidate has date delta {date_delta} > 3: "
            f"value_date={bank_row.value_date}, created_date={created_date}"
        )

        # Amount condition (only checked when net > 0)
        if net > 0:
            amount_ratio = abs(bank_row.credit_amount - net) / net
            assert amount_ratio <= 0.02, (
                f"Candidate has amount ratio {amount_ratio:.4f} > 0.02: "
                f"credit_amount={bank_row.credit_amount}, net={net}"
            )

    # Also verify that any non-candidate correctly fails at least one filter
    for bank_row in bank_rows:
        if bank_row in candidates:
            continue
        date_delta = abs((bank_row.value_date - created_date).days)
        passes_date = date_delta <= 3
        passes_amount = True
        if net > 0:
            amount_ratio = abs(bank_row.credit_amount - net) / net
            passes_amount = amount_ratio <= 0.02
        assert not (passes_date and passes_amount), (
            f"Row passes both filters but was excluded from candidates: "
            f"date_delta={date_delta}, credit={bank_row.credit_amount}, net={net}"
        )


# ===========================================================================
# Agent Resolution Schema
# ===========================================================================

_VALID_CATEGORIES = [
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

_resolution_json_strategy = st.fixed_dictionaries(
    {
        "resolution": st.sampled_from(["matched", "exception"]),
        "matched_bank_row": st.one_of(st.none(), st.text(min_size=3, max_size=20)),
        "confidence": st.floats(min_value=0.0, max_value=1.0, allow_nan=False),
        "category": st.sampled_from(_VALID_CATEGORIES),
        "rationale": st.text(min_size=5, max_size=100),
    }
)


@given(payload=_resolution_json_strategy)
@settings(max_examples=100)
def test_p13_agent_resolution_schema(payload: dict[str, Any]) -> None:
    """Every AgentResolution from _parse_agent_response has all 6 required fields
    with correct types and confidence in [0.0, 1.0].
    """
    entity_id = "pay_SCHEMA01"
    result = _parse_agent_response(entity_id, json.dumps(payload))

    assert isinstance(result, AgentResolution)
    assert isinstance(result.entity_id, str)
    assert result.entity_id == entity_id
    assert result.resolution in ("matched", "exception")
    assert result.matched_bank_row is None or isinstance(result.matched_bank_row, str)
    assert isinstance(result.confidence, float)
    assert 0.0 <= result.confidence <= 1.0
    assert isinstance(result.category, str)
    assert isinstance(result.rationale, str)

    # matched_bank_row must be None when resolution is "exception"
    if result.resolution == "exception":
        assert result.matched_bank_row is None


# ===========================================================================
# Agent Confidence Threshold
# ===========================================================================
@given(raw_confidence=st.floats(min_value=0.0, max_value=0.6999, allow_nan=False))
@settings(max_examples=100)
def test_p14_confidence_threshold(raw_confidence: float) -> None:
    """When raw confidence < 0.7, final resolution is always 'exception'."""
    entity_id = "pay_CONF01"
    payload = {
        "resolution": "matched",  # model proposes matched
        "matched_bank_row": "UTR99999",
        "confidence": raw_confidence,
        "category": "FEE_DEDUCTION",
        "rationale": "Fee explains gap",
    }
    result = _parse_agent_response(entity_id, json.dumps(payload))

    assert result.resolution == "exception", (
        f"Expected resolution='exception' for confidence={raw_confidence}, "
        f"got resolution='{result.resolution}'"
    )


# ===========================================================================
# Agent Error Handling
# ===========================================================================
@given(dummy=st.integers(min_value=0, max_value=2))
@settings(max_examples=100)
def test_p15_api_error_handling(dummy: int) -> None:
    """API errors and timeouts always produce UNEXPLAINED fallback.

    Parametrises over a non-2xx status error, a timeout and a network error.
    """
    row = _make_settlement_row()
    bank_rows = [_make_bank_row()]

    # Choose which exception to raise based on dummy
    mock_client = MagicMock(spec=anthropic.Anthropic)
    if dummy == 0:
        mock_client.beta.messages.create.side_effect = _make_api_status_error(503)
    elif dummy == 1:
        mock_client.beta.messages.create.side_effect = _TIMEOUT_EXC("timed out")
    else:
        mock_client.beta.messages.create.side_effect = _make_connection_error()

    results = run_agent_layer([row], bank_rows, mock_client, {})

    assert len(results) == 1
    result = results[0]
    assert result.resolution == "exception"
    assert result.category == "UNEXPLAINED"
    assert result.confidence == 0.0
    assert result.rationale == "Agent API unavailable"


# ===========================================================================
# Agent Tool Budget
# ===========================================================================
@given(dummy=st.integers(min_value=0, max_value=0))  # single value, drives 100 examples
@settings(max_examples=100)
def test_p16_tool_budget_exhaustion(dummy: int) -> None:
    """Loop terminates after exactly 10 tool calls and returns UNEXPLAINED."""
    call_count = 0

    def _always_tool(*args: Any, **kwargs: Any) -> MagicMock:
        nonlocal call_count
        call_count += 1
        return _make_mock_tool_response(tool_id=f"call_{call_count}")

    row = _make_settlement_row()
    bank_rows: list[BankRow] = []

    mock_client = MagicMock(spec=anthropic.Anthropic)
    mock_client.beta.messages.create.side_effect = _always_tool

    # Provide a no-op tool registry so dispatches succeed silently
    tool_registry = {"lookup_order": lambda **kw: {"order_id": "x"}}

    call_count = 0
    results = run_agent_layer([row], bank_rows, mock_client, tool_registry)

    assert len(results) == 1
    result = results[0]
    assert result.resolution == "exception"
    assert result.category == "UNEXPLAINED"
    assert result.confidence == 0.0
    # The loop must have stopped at or before 10 tool calls
    assert call_count <= 10


# ===========================================================================
# Unit tests — reconloop.agent.runner
# ===========================================================================


class TestBuildCandidates:
    """Unit tests for _build_candidates()."""

    def test_exact_match_included(self) -> None:
        """A bank row with same date and exact amount is included."""
        row = _make_settlement_row(amount=100_000, fee=2_000, tax=360)
        net = 100_000 - 2_000 - 360  # 97_640
        bank_row = _make_bank_row(credit_amount=net, value_date=_BASE_DATE)
        result = _build_candidates(row, [bank_row])
        assert bank_row in result

    def test_date_too_far_excluded(self) -> None:
        """A bank row 4 days away is excluded."""
        row = _make_settlement_row()
        far_date = _BASE_DATE + timedelta(days=4)
        bank_row = _make_bank_row(value_date=far_date)
        result = _build_candidates(row, [bank_row])
        assert bank_row not in result

    def test_date_exactly_3_days_included(self) -> None:
        """A bank row exactly 3 days away is included."""
        row = _make_settlement_row(amount=100_000, fee=2_000, tax=360)
        net = 100_000 - 2_000 - 360
        three_days = _BASE_DATE + timedelta(days=3)
        bank_row = _make_bank_row(credit_amount=net, value_date=three_days)
        result = _build_candidates(row, [bank_row])
        assert bank_row in result

    def test_amount_too_far_excluded(self) -> None:
        """A bank row with amount > 2% off is excluded."""
        row = _make_settlement_row(amount=100_000, fee=2_000, tax=360)
        net = 100_000 - 2_000 - 360  # 97_640
        # 5% off
        bad_amount = int(net * 1.05)
        bank_row = _make_bank_row(credit_amount=bad_amount, value_date=_BASE_DATE)
        result = _build_candidates(row, [bank_row])
        assert bank_row not in result

    def test_amount_within_2pct_included(self) -> None:
        """A bank row within 2% of net is included."""
        row = _make_settlement_row(amount=100_000, fee=2_000, tax=360)
        net = 100_000 - 2_000 - 360  # 97_640
        close_amount = int(net * 1.019)  # ~1.9% off
        bank_row = _make_bank_row(credit_amount=close_amount, value_date=_BASE_DATE)
        result = _build_candidates(row, [bank_row])
        assert bank_row in result

    def test_empty_bank_rows(self) -> None:
        """Empty bank rows list returns empty candidates."""
        row = _make_settlement_row()
        result = _build_candidates(row, [])
        assert result == []

    def test_multiple_rows_filtered_correctly(self) -> None:
        """Only rows satisfying both conditions are returned."""
        row = _make_settlement_row(amount=100_000, fee=2_000, tax=360)
        net = 97_640
        good = _make_bank_row(credit_amount=net, value_date=_BASE_DATE, utr="UTR_GOOD")
        bad_date = _make_bank_row(
            credit_amount=net,
            value_date=_BASE_DATE + timedelta(days=5),
            utr="UTR_BADDATE",
        )
        bad_amount = _make_bank_row(
            credit_amount=int(net * 1.10),
            value_date=_BASE_DATE,
            utr="UTR_BADAMT",
        )
        result = _build_candidates(row, [good, bad_date, bad_amount])
        assert good in result
        assert bad_date not in result
        assert bad_amount not in result


class TestHappyPath:
    """Happy-path resolution tests using a mocked Anthropic client."""

    def test_high_confidence_matched_response(self) -> None:
        """A high-confidence matched JSON response produces resolution='matched'."""
        row = _make_settlement_row()
        bank_rows = [_make_bank_row()]

        payload = {
            "resolution": "matched",
            "matched_bank_row": "UTR12345",
            "confidence": 0.95,
            "category": "ROUNDING",
            "rationale": "Bank row matches within rounding tolerance.",
        }
        mock_client = MagicMock(spec=anthropic.Anthropic)
        mock_client.beta.messages.create.return_value = _make_mock_text_response(payload)

        results = run_agent_layer([row], bank_rows, mock_client, {})

        assert len(results) == 1
        r = results[0]
        assert r.resolution == "matched"
        assert r.matched_bank_row == "UTR12345"
        assert r.confidence == 0.95
        assert r.category == "ROUNDING"
        assert r.entity_id == row.entity_id

    def test_result_count_matches_input(self) -> None:
        """run_agent_layer returns one AgentResolution per input row."""
        rows = [_make_settlement_row(entity_id=f"pay_{i:03d}") for i in range(5)]
        bank_rows: list[BankRow] = []

        payload = {
            "resolution": "exception",
            "matched_bank_row": None,
            "confidence": 0.8,
            "category": "UNEXPLAINED",
            "rationale": "No candidate found.",
        }
        mock_client = MagicMock(spec=anthropic.Anthropic)
        mock_client.beta.messages.create.return_value = _make_mock_text_response(payload)

        results = run_agent_layer(rows, bank_rows, mock_client, {})
        assert len(results) == 5


class TestConfidenceThreshold:
    """Tests for the 0.7 confidence threshold enforcement."""

    def test_confidence_below_threshold_forces_exception(self) -> None:
        """confidence=0.65 forces resolution='exception' even if model says 'matched'."""
        row = _make_settlement_row()
        payload = {
            "resolution": "matched",
            "matched_bank_row": "UTR12345",
            "confidence": 0.65,
            "category": "FEE_DEDUCTION",
            "rationale": "Low confidence match.",
        }
        mock_client = MagicMock(spec=anthropic.Anthropic)
        mock_client.beta.messages.create.return_value = _make_mock_text_response(payload)

        results = run_agent_layer([row], [], mock_client, {})
        assert results[0].resolution == "exception"

    def test_confidence_exactly_07_allows_matched(self) -> None:
        """confidence=0.70 is NOT below threshold; resolution is preserved."""
        row = _make_settlement_row()
        payload = {
            "resolution": "matched",
            "matched_bank_row": "UTR12345",
            "confidence": 0.70,
            "category": "FEE_DEDUCTION",
            "rationale": "Exactly at threshold.",
        }
        mock_client = MagicMock(spec=anthropic.Anthropic)
        mock_client.beta.messages.create.return_value = _make_mock_text_response(payload)

        results = run_agent_layer([row], [], mock_client, {})
        assert results[0].resolution == "matched"

    def test_confidence_above_threshold_preserves_resolution(self) -> None:
        """confidence=0.90 preserves the model's matched resolution."""
        row = _make_settlement_row()
        payload = {
            "resolution": "matched",
            "matched_bank_row": "UTR99999",
            "confidence": 0.90,
            "category": "ROUNDING",
            "rationale": "High confidence match.",
        }
        mock_client = MagicMock(spec=anthropic.Anthropic)
        mock_client.beta.messages.create.return_value = _make_mock_text_response(payload)

        results = run_agent_layer([row], [], mock_client, {})
        assert results[0].resolution == "matched"


class TestAPITimeoutFallback:
    """Tests for timeout and API error fallback behaviour."""

    def test_httpx_timeout_returns_unexplained(self) -> None:
        """anthropic.APITimeoutError → UNEXPLAINED fallback."""
        row = _make_settlement_row()
        mock_client = MagicMock(spec=anthropic.Anthropic)
        mock_client.beta.messages.create.side_effect = _TIMEOUT_EXC("read timeout")

        results = run_agent_layer([row], [], mock_client, {})
        r = results[0]
        assert r.resolution == "exception"
        assert r.category == "UNEXPLAINED"
        assert r.confidence == 0.0
        assert r.rationale == "Agent API unavailable"

    def test_anthropic_api_error_returns_unexplained(self) -> None:
        """anthropic.APIError → UNEXPLAINED fallback."""
        row = _make_settlement_row()
        mock_client = MagicMock(spec=anthropic.Anthropic)
        mock_client.beta.messages.create.side_effect = _make_api_status_error(429)

        results = run_agent_layer([row], [], mock_client, {})
        r = results[0]
        assert r.resolution == "exception"
        assert r.category == "UNEXPLAINED"
        assert r.confidence == 0.0
        assert r.rationale == "Agent API unavailable"


class TestToolBudgetExhaustion:
    """Tests for the 10 tool-call budget limit."""

    def test_tool_budget_returns_unexplained_at_10(self) -> None:
        """Loop terminates and returns UNEXPLAINED after 10 tool calls."""
        call_count = 0

        def always_tool(*args: Any, **kwargs: Any) -> MagicMock:
            nonlocal call_count
            call_count += 1
            return _make_mock_tool_response(tool_id=f"call_{call_count}")

        row = _make_settlement_row()
        mock_client = MagicMock(spec=anthropic.Anthropic)
        mock_client.beta.messages.create.side_effect = always_tool

        tool_registry = {"lookup_order": lambda **kw: {"order_id": "x"}}

        call_count = 0
        results = run_agent_layer([row], [], mock_client, tool_registry)

        r = results[0]
        assert r.resolution == "exception"
        assert r.category == "UNEXPLAINED"
        assert r.confidence == 0.0
        assert call_count <= 10


class TestParseAgentResponse:
    """Unit tests for _parse_agent_response."""

    def test_valid_json_parsed_correctly(self) -> None:
        """Valid JSON is parsed into an AgentResolution."""
        payload = {
            "resolution": "exception",
            "matched_bank_row": None,
            "confidence": 0.85,
            "category": "DISPUTED",
            "rationale": "Active dispute found.",
        }
        result = _parse_agent_response("pay_001", json.dumps(payload))
        assert result.resolution == "exception"
        assert result.confidence == 0.85
        assert result.category == "DISPUTED"

    def test_no_json_returns_unexplained(self) -> None:
        """Text with no JSON returns UNEXPLAINED fallback."""
        result = _parse_agent_response("pay_001", "I cannot determine the resolution.")
        assert result.resolution == "exception"
        assert result.category == "UNEXPLAINED"
        assert result.confidence == 0.0

    def test_malformed_json_returns_unexplained(self) -> None:
        """Malformed JSON returns UNEXPLAINED fallback."""
        result = _parse_agent_response("pay_001", "{bad json here")
        assert result.resolution == "exception"
        assert result.category == "UNEXPLAINED"

    def test_json_in_prose_is_extracted(self) -> None:
        """JSON embedded in surrounding prose is extracted correctly."""
        payload = {
            "resolution": "matched",
            "matched_bank_row": "UTR11111",
            "confidence": 0.92,
            "category": "ROUNDING",
            "rationale": "Drift within tolerance.",
        }
        prose = f"Based on my analysis: {json.dumps(payload)}. Hope this helps!"
        result = _parse_agent_response("pay_002", prose)
        assert result.resolution == "matched"
        assert result.confidence == 0.92

    def test_unknown_resolution_becomes_exception(self) -> None:
        """Unknown resolution value is normalised to 'exception'."""
        payload = {
            "resolution": "unknown_value",
            "matched_bank_row": None,
            "confidence": 0.80,
            "category": "UNEXPLAINED",
            "rationale": "Fallback.",
        }
        result = _parse_agent_response("pay_003", json.dumps(payload))
        assert result.resolution == "exception"


# ===========================================================================
# Unit tests — reconloop.agent.tools
# ===========================================================================


class TestLookupOrder:
    """Unit tests for lookup_order()."""

    def test_returns_required_fields(self) -> None:
        """lookup_order returns all required keys."""
        result = lookup_order("order_ABC123")
        assert "order_id" in result
        assert "amount" in result
        assert "currency" in result
        assert "status" in result
        assert "created_at" in result
        assert "customer_email" in result

    def test_order_id_echoed(self) -> None:
        """The order_id in the result matches the input."""
        result = lookup_order("order_TEST99")
        assert result["order_id"] == "order_TEST99"

    def test_currency_is_inr(self) -> None:
        """Currency is always INR."""
        result = lookup_order("order_ABC")
        assert result["currency"] == "INR"

    def test_status_is_valid(self) -> None:
        """Status is one of the expected values."""
        result = lookup_order("order_XYZ")
        assert result["status"] in ("created", "attempted", "paid")

    def test_amount_is_integer(self) -> None:
        """Amount is an integer in the valid range."""
        result = lookup_order("order_AMT1")
        assert isinstance(result["amount"], int)
        assert 50_000 <= result["amount"] <= 500_000

    def test_deterministic_for_same_id(self) -> None:
        """Same order_id always returns the same result."""
        r1 = lookup_order("order_SAME")
        r2 = lookup_order("order_SAME")
        assert r1 == r2


class TestLookupDispute:
    """Unit tests for lookup_dispute()."""

    def test_returns_required_fields(self) -> None:
        """lookup_dispute returns all required keys."""
        result = lookup_dispute("disp_XYZ789")
        assert "dispute_id" in result
        assert "status" in result
        assert "opened_at" in result
        assert "closed_at" in result
        assert "reason" in result
        assert "amount" in result

    def test_dispute_id_echoed(self) -> None:
        """The dispute_id in the result matches the input."""
        result = lookup_dispute("disp_ECHO01")
        assert result["dispute_id"] == "disp_ECHO01"

    def test_closed_at_none_for_open_disputes(self) -> None:
        """For an open/under_review dispute, closed_at must be None."""
        # Iterate over multiple IDs to find one with open/under_review status
        found_open = False
        for i in range(200):
            result = lookup_dispute(f"disp_OPEN_{i:04d}")
            if result["status"] in ("open", "under_review"):
                assert result["closed_at"] is None, (
                    f"Expected closed_at=None for status={result['status']!r}"
                )
                found_open = True
                break
        assert found_open, "no open/under_review dispute among 200 deterministic ids"

    def test_closed_at_set_for_closed_disputes(self) -> None:
        """For a closed dispute, closed_at must be a string."""
        for i in range(50):
            result = lookup_dispute(f"disp_CLOSED_{i:04d}")
            if result["status"] in ("won", "lost", "closed"):
                assert isinstance(result["closed_at"], str), (
                    f"Expected closed_at string for status={result['status']!r}"
                )
                break

    def test_status_is_valid(self) -> None:
        """Status is one of the expected values."""
        result = lookup_dispute("disp_STATUS01")
        assert result["status"] in ("open", "under_review", "won", "lost", "closed")

    def test_deterministic_for_same_id(self) -> None:
        """Same dispute_id always returns the same result."""
        r1 = lookup_dispute("disp_SAME")
        r2 = lookup_dispute("disp_SAME")
        assert r1 == r2


class TestComputeVariance:
    """Unit tests for compute_variance()."""

    def test_zero_gap(self) -> None:
        """Exact match → gap=0, category=ROUNDING."""
        pair = {
            "settlement_row": {"amount": 100_000, "fee": 2_000, "tax": 360},
            "bank_row": {"credit_amount": 97_640},
        }
        result = compute_variance(pair)
        assert result["gap_paise"] == 0
        assert result["likely_category"] == "ROUNDING"

    def test_fee_deduction_detected(self) -> None:
        """Gap equal to fee → FEE_DEDUCTION."""
        fee = 2_000
        pair = {
            "settlement_row": {"amount": 100_000, "fee": fee, "tax": 360},
            "bank_row": {"credit_amount": 100_000 - 360},  # fee not deducted in bank
        }
        result = compute_variance(pair)
        # gap = bank - net = (100000-360) - (100000-2000-360) = 2000
        assert result["gap_paise"] == fee
        assert result["likely_category"] == "FEE_DEDUCTION"

    def test_rounding_small_gap(self) -> None:
        """Gap of 1 or 2 paise → ROUNDING."""
        pair = {
            "settlement_row": {"amount": 100_000, "fee": 2_000, "tax": 360},
            "bank_row": {"credit_amount": 97_641},  # 1 paise over net
        }
        result = compute_variance(pair)
        assert result["gap_paise"] == 1
        assert result["likely_category"] == "ROUNDING"

    def test_partial_payment(self) -> None:
        """Bank credited less than net with a large gap → PARTIAL_PAYMENT."""
        pair = {
            "settlement_row": {"amount": 100_000, "fee": 0, "tax": 0},
            "bank_row": {"credit_amount": 50_000},  # only half credited
        }
        result = compute_variance(pair)
        assert result["gap_paise"] < 0
        assert result["likely_category"] == "PARTIAL_PAYMENT"

    def test_missing_key_raises(self) -> None:
        """Missing 'bank_row' key raises KeyError."""
        with pytest.raises(KeyError):
            compute_variance({"settlement_row": {"amount": 1000, "fee": 10, "tax": 2}})


# ---------------------------------------------------------------------------
# SDK 2.x behaviour: model selection, refusals, stats, traces
# ---------------------------------------------------------------------------


class TestAgentRuntimeBehaviour:
    """Model selection, refusal handling, usage stats and per-case traces."""

    def _text_response(
        self, payload: dict[str, Any], tokens: tuple[int, int] = (100, 20)
    ) -> MagicMock:
        response = _make_mock_text_response(payload)
        response.stop_reason = "end_turn"
        response.usage.input_tokens, response.usage.output_tokens = tokens
        response.model = "claude-sonnet-5-5"
        return response

    def test_model_from_env_and_default(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from reconloop.agent.runner import DEFAULT_MODEL, agent_effort, agent_model

        monkeypatch.delenv("RECONLOOP_MODEL", raising=False)
        monkeypatch.delenv("RECONLOOP_EFFORT", raising=False)
        assert agent_model() == DEFAULT_MODEL == "claude-sonnet-5-5"
        assert agent_effort() == "medium"
        monkeypatch.setenv("RECONLOOP_MODEL", "claude-opus-5-5")
        monkeypatch.setenv("RECONLOOP_EFFORT", "high")
        assert agent_model() == "claude-opus-5-5"
        assert agent_effort() == "high"

    def test_request_uses_model_fallbacks_and_effort(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("RECONLOOP_MODEL", "claude-opus-5-5")
        client = MagicMock(spec=anthropic.Anthropic)
        client.beta.messages.create.return_value = self._text_response(
            {
                "resolution": "exception",
                "matched_bank_row": None,
                "confidence": 0.9,
                "category": "UNEXPLAINED",
                "rationale": "No candidate explains it.",
            }
        )
        run_agent_layer([_make_settlement_row()], [_make_bank_row()], client, {})
        kwargs = client.beta.messages.create.call_args.kwargs
        assert kwargs["model"] == "claude-opus-5-5"
        assert kwargs["fallbacks"] == "default"
        assert kwargs["betas"] == ["server-side-fallback-2026-07-01"]
        assert kwargs["output_config"] == {"effort": "medium"}
        assert "temperature" not in kwargs and "tool_choice" not in kwargs

    def test_refusal_returns_unexplained(self) -> None:
        client = MagicMock(spec=anthropic.Anthropic)
        response = self._text_response({})
        response.stop_reason = "refusal"
        client.beta.messages.create.return_value = response
        [result] = run_agent_layer([_make_settlement_row()], [_make_bank_row()], client, {})
        assert result.category == "UNEXPLAINED"
        assert result.rationale == "Agent declined to answer"

    def test_stats_and_trace_written(self, tmp_path: Any) -> None:
        from reconloop.agent.runner import AgentRunStats

        client = MagicMock(spec=anthropic.Anthropic)
        tool_response = _make_mock_tool_response()
        tool_response.stop_reason = "tool_use"
        tool_response.usage.input_tokens, tool_response.usage.output_tokens = (50, 10)
        tool_response.model = "claude-sonnet-5-5"
        final = self._text_response(
            {
                "resolution": "matched",
                "matched_bank_row": "UTR12345",
                "confidence": 0.95,
                "category": "TAX_DEDUCTION",
                "rationale": "Gap equals the GST.",
            }
        )
        client.beta.messages.create.side_effect = [tool_response, final]
        stats = AgentRunStats()

        [result] = run_agent_layer(
            [_make_settlement_row()],
            [_make_bank_row()],
            client,
            {"lookup_order": lookup_order},
            stats=stats,
            trace_dir=tmp_path,
        )

        assert result.resolution == "matched" and result.matched_bank_row == "UTR12345"
        assert (stats.cases, stats.api_calls, stats.tool_calls) == (1, 2, 1)
        assert (stats.input_tokens, stats.output_tokens) == (150, 30)
        assert stats.models == ["claude-sonnet-5-5"] and stats.fallbacks == 0
        trace = json.loads((tmp_path / "pay_TEST01.json").read_text())
        assert trace["resolution"]["category"] == "TAX_DEDUCTION"
        assert len(trace["turns"]) == 3  # assistant, tool results, assistant

    def test_empty_response_falls_back(self) -> None:
        client = MagicMock(spec=anthropic.Anthropic)
        response = MagicMock()
        response.content = []
        response.stop_reason = "end_turn"
        client.beta.messages.create.return_value = response
        [result] = run_agent_layer([_make_settlement_row()], [_make_bank_row()], client, {})
        assert result.category == "UNEXPLAINED" and result.confidence == 0.0


class TestParseValidation:
    """The parser rejects invalid categories and matches without a bank row."""

    def test_unknown_category_becomes_unexplained(self) -> None:
        r = _parse_agent_response(
            "e1",
            json.dumps(
                {
                    "resolution": "exception",
                    "matched_bank_row": None,
                    "confidence": 0.9,
                    "category": "MADE_UP",
                    "rationale": "x",
                }
            ),
        )
        assert r.category == "UNEXPLAINED"

    def test_matched_without_bank_row_is_exception(self) -> None:
        r = _parse_agent_response(
            "e1",
            json.dumps(
                {
                    "resolution": "matched",
                    "matched_bank_row": None,
                    "confidence": 0.99,
                    "category": "TAX_DEDUCTION",
                    "rationale": "x",
                }
            ),
        )
        assert r.resolution == "exception" and r.matched_bank_row is None

    def test_make_client_uses_30s_timeout(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from reconloop.agent.runner import TIMEOUT_SECONDS, make_client

        monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
        client = make_client()
        assert TIMEOUT_SECONDS == 30.0
        assert client.timeout == 30.0


class TestBatchContextAndMatchGuard:
    """Batch-level candidates, narration in the prompt, and the match guard."""

    def test_batch_net_admits_batch_credit_as_candidate(self) -> None:
        row = _make_settlement_row(amount=100_000, fee=2_000, tax=360)  # net 97,640
        batch_credit = _make_bank_row(utr="UTR_BATCH", credit_amount=300_000)
        assert _build_candidates(row, [batch_credit]) == []
        assert _build_candidates(row, [batch_credit], batch_net=300_500) == [batch_credit]

    def test_user_message_includes_batch_totals_and_narration(self) -> None:
        from dataclasses import replace

        from reconloop.agent.runner import _build_user_message

        row = _make_settlement_row(entity_id="pay_A")
        other = replace(row, entity_id="pay_B", amount=50_000, fee=1_000, tax=180)
        held = replace(row, entity_id="pay_C", on_hold=True, dispute_id="d1")
        bank = BankRow(
            value_date=_BASE_DATE,
            narration="NEFT CR REF UTR12345",
            utr="BNKREF1",
            credit_amount=146_460,
        )
        text = _build_user_message(row, [bank], [row, other, held])
        assert "rows:           3 (2 settled payments counted in the bank credit)" in text
        assert "batch_net:      146460 paise" in text
        assert "gap_vs_batch_net: 0 paise, narration: NEFT CR REF UTR12345" in text

    def test_reference_mismatch_is_a_valid_match(self) -> None:
        r = _parse_agent_response(
            "e1",
            json.dumps(
                {
                    "resolution": "matched",
                    "matched_bank_row": "BNKREF1",
                    "confidence": 0.9,
                    "category": "REFERENCE_MISMATCH",
                    "rationale": "UTR in narration.",
                }
            ),
        )
        assert r.resolution == "matched" and r.matched_bank_row == "BNKREF1"

    @pytest.mark.parametrize(
        "category",
        ["PARTIAL_PAYMENT", "UNEXPLAINED", "DISPUTED", "DATA_INSUFFICIENT", "PENDING_SETTLEMENT"],
    )
    def test_unexplained_categories_cannot_match(self, category: str) -> None:
        r = _parse_agent_response(
            "e1",
            json.dumps(
                {
                    "resolution": "matched",
                    "matched_bank_row": "UTR1",
                    "confidence": 0.99,
                    "category": category,
                    "rationale": "x",
                }
            ),
        )
        assert r.resolution == "exception" and r.matched_bank_row is None
        assert r.category == category

    def test_run_agent_layer_passes_batch_context(self) -> None:
        client = MagicMock(spec=anthropic.Anthropic)
        client.beta.messages.create.return_value = _make_mock_text_response(
            {
                "resolution": "exception",
                "matched_bank_row": None,
                "confidence": 0.9,
                "category": "UNEXPLAINED",
                "rationale": "x",
            }
        )
        row = _make_settlement_row()
        run_agent_layer([row], [], client, {}, batches={row.settlement_id: [row]})
        content = client.beta.messages.create.call_args.kwargs["messages"][0]["content"]
        assert f"Settlement batch {row.settlement_id}" in content
