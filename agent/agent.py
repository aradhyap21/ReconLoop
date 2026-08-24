"""Agent reasoning layer for ReconLoop.

This module implements the Claude-powered agentic reasoning loop that processes
settlement rows that remain unresolved after all deterministic passes.  The agent
is given full transaction context, a filtered set of candidate bank rows, and
three callable tools (``lookup_order``, ``lookup_dispute``, ``compute_variance``)
it can invoke to gather additional evidence before proposing a resolution.

Public API
----------
- :class:`AgentResolution` – structured result produced for each processed case.
- :func:`run_agent_layer`  – entry-point that processes a list of unresolved rows.
- :func:`_build_candidates` – helper that filters bank rows for a given settlement row
  (exposed at module level so property tests can exercise it directly).
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from datetime import timedelta
from typing import Any, Literal

import anthropic
import httpx

# The Anthropic SDK v1.x uses httpx2 internally for transport; import it if available
# so we can catch its timeout exception too.
try:
    import httpx2 as _httpx2
    _HTTPX2_TIMEOUT: type[BaseException] = _httpx2.TimeoutException
except ImportError:
    _HTTPX2_TIMEOUT = httpx.TimeoutException  # fallback when httpx2 is absent

from dotenv import load_dotenv

from agent.tools import TOOL_SCHEMAS, ToolRegistry
from data.loader import BankRow, SettlementRow

# ---------------------------------------------------------------------------
# Environment / configuration
# ---------------------------------------------------------------------------

load_dotenv()

logger = logging.getLogger(__name__)

_MODEL: str = "claude-sonnet-4-5"
_MAX_TOOL_CALLS: int = 10
_TIMEOUT_SECONDS: float = 30.0
_CONFIDENCE_THRESHOLD: float = 0.7

_DATE_WINDOW_DAYS: int = 3
_AMOUNT_TOLERANCE_PCT: float = 0.02  # ±2 %


# ---------------------------------------------------------------------------
# Public dataclass
# ---------------------------------------------------------------------------


@dataclass
class AgentResolution:
    """Structured resolution produced by the agent for one unresolved transaction.

    Attributes:
        entity_id:        The unique identifier of the settlement row.
        resolution:       ``"matched"`` if the agent found a bank row, otherwise
                          ``"exception"``.
        matched_bank_row: The UTR string of the matched bank row, or ``None`` when
                          no match was found or resolution is ``"exception"``.
        confidence:       Agent-reported confidence in ``[0.0, 1.0]``.
        category:         One of the recognised :data:`CategoryCode` literals (e.g.
                          ``"FEE_DEDUCTION"``, ``"UNEXPLAINED"``).
        rationale:        One plain-language sentence explaining the decision.
    """

    entity_id: str
    resolution: Literal["matched", "exception"]
    matched_bank_row: str | None
    confidence: float
    category: str
    rationale: str


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


def _build_candidates(row: SettlementRow, bank_rows: list[BankRow]) -> list[BankRow]:
    """Return bank rows that are plausible candidates for *row*.

    A bank row is a candidate when **both** of the following conditions hold:

    1. ``|value_date − created_at.date()| ≤ 3`` calendar days.
    2. ``|credit_amount − net| / net ≤ 0.02`` (±2 %), where
       ``net = row.amount − row.fee − row.tax``.

    When ``net`` is zero or negative the amount filter is skipped and all bank
    rows within the date window are returned.

    Args:
        row:       The unresolved :class:`~data.loader.SettlementRow`.
        bank_rows: The full list of :class:`~data.loader.BankRow` objects.

    Returns:
        A (possibly empty) list of candidate :class:`~data.loader.BankRow` objects.
    """
    net: int = row.amount - row.fee - row.tax
    created_date = row.created_at.date()
    candidates: list[BankRow] = []

    for bank_row in bank_rows:
        # --- date filter -------------------------------------------------------
        date_delta = abs((bank_row.value_date - created_date).days)
        if date_delta > _DATE_WINDOW_DAYS:
            continue

        # --- amount filter -----------------------------------------------------
        if net > 0:
            amount_ratio = abs(bank_row.credit_amount - net) / net
            if amount_ratio > _AMOUNT_TOLERANCE_PCT:
                continue

        candidates.append(bank_row)

    return candidates


def _unexplained_fallback(entity_id: str) -> AgentResolution:
    """Return a standard UNEXPLAINED fallback :class:`AgentResolution`.

    Used when the API is unavailable or the tool budget is exhausted.

    Args:
        entity_id: The entity identifier to embed in the fallback record.

    Returns:
        An :class:`AgentResolution` with ``resolution="exception"``,
        ``category="UNEXPLAINED"``, ``confidence=0.0``, and a fixed rationale.
    """
    return AgentResolution(
        entity_id=entity_id,
        resolution="exception",
        matched_bank_row=None,
        confidence=0.0,
        category="UNEXPLAINED",
        rationale="Agent API unavailable",
    )


def _parse_agent_response(entity_id: str, text: str) -> AgentResolution:
    """Parse the agent's final text response into an :class:`AgentResolution`.

    Extracts the first JSON object found in *text*.  The JSON is expected to
    contain the keys: ``resolution``, ``matched_bank_row``, ``confidence``,
    ``category``, ``rationale``.  On any parse failure the function returns an
    UNEXPLAINED fallback rather than raising.

    Args:
        entity_id: The entity identifier for which the response was generated.
        text:      The raw text content of the final assistant message.

    Returns:
        A fully populated :class:`AgentResolution`.
    """
    # Attempt to locate a JSON block in the response (the model may wrap it in
    # markdown code fences or include surrounding prose).
    start = text.find("{")
    end = text.rfind("}") + 1

    if start == -1 or end <= start:
        logger.warning(
            "agent: no JSON found in response for entity_id=%s; using UNEXPLAINED fallback",
            entity_id,
        )
        return _unexplained_fallback(entity_id)

    try:
        data: dict[str, Any] = json.loads(text[start:end])
    except json.JSONDecodeError as exc:
        logger.warning(
            "agent: JSON decode error for entity_id=%s: %s; using UNEXPLAINED fallback",
            entity_id,
            exc,
        )
        return _unexplained_fallback(entity_id)

    # Extract fields with safe defaults
    resolution_raw: str = str(data.get("resolution", "exception"))
    if resolution_raw not in ("matched", "exception"):
        resolution_raw = "exception"
    resolution: Literal["matched", "exception"] = resolution_raw  # type: ignore[assignment]

    matched_bank_row: str | None = data.get("matched_bank_row") or None
    confidence_raw: Any = data.get("confidence", 0.0)
    try:
        confidence = float(confidence_raw)
        # Clamp to [0.0, 1.0]
        confidence = max(0.0, min(1.0, confidence))
    except (ValueError, TypeError):
        confidence = 0.0

    category: str = str(data.get("category", "UNEXPLAINED"))
    rationale: str = str(data.get("rationale", "No rationale provided"))

    # Enforce confidence threshold (Requirement 5.6)
    if confidence < _CONFIDENCE_THRESHOLD:
        resolution = "exception"

    return AgentResolution(
        entity_id=entity_id,
        resolution=resolution,
        matched_bank_row=matched_bank_row if resolution == "matched" else None,
        confidence=confidence,
        category=category,
        rationale=rationale,
    )


def _build_system_prompt() -> str:
    """Return the system prompt given to the Claude model for each case.

    Returns:
        A multi-line string describing the agent's role and output format.
    """
    return (
        "You are a settlement reconciliation expert for a payment processing company. "
        "Your task is to analyse an unresolved payment transaction and determine why "
        "it did not match any bank statement entry through the deterministic rules. "
        "\n\n"
        "You have access to three tools:\n"
        "- lookup_order(order_id): retrieves order metadata\n"
        "- lookup_dispute(dispute_id): retrieves dispute status and timeline\n"
        "- compute_variance(candidate_pair): computes the numeric gap between a "
        "settlement row and a bank row\n"
        "\n"
        "After investigating, respond with a JSON object containing exactly these fields:\n"
        '{"resolution": "matched" or "exception", '
        '"matched_bank_row": "<UTR string or null>", '
        '"confidence": <float 0.0–1.0>, '
        '"category": "<one of: FEE_DEDUCTION, TAX_DEDUCTION, ROUNDING, PARTIAL_PAYMENT, '
        "CROSS_PERIOD_REFUND, PENDING_SETTLEMENT, DISPUTED, DATA_INSUFFICIENT, UNEXPLAINED>\", "
        '"rationale": "<one plain-language sentence>"}'
    )


def _build_user_message(row: SettlementRow, candidates: list[BankRow]) -> str:
    """Build the user-turn message for a specific unresolved transaction.

    Args:
        row:        The :class:`~data.loader.SettlementRow` to investigate.
        candidates: Candidate :class:`~data.loader.BankRow` objects within the
                    date/amount window.

    Returns:
        A formatted string describing the transaction and candidate bank rows.
    """
    net = row.amount - row.fee - row.tax
    candidates_text = (
        "\n".join(
            f"  - UTR: {b.utr}, date: {b.value_date}, credit: {b.credit_amount} paise"
            for b in candidates
        )
        if candidates
        else "  (none)"
    )

    return (
        f"Unresolved transaction:\n"
        f"  entity_id:      {row.entity_id}\n"
        f"  type:           {row.type}\n"
        f"  order_id:       {row.order_id}\n"
        f"  method:         {row.method}\n"
        f"  amount:         {row.amount} paise\n"
        f"  fee:            {row.fee} paise\n"
        f"  tax:            {row.tax} paise\n"
        f"  net:            {net} paise\n"
        f"  settlement_utr: {row.settlement_utr}\n"
        f"  dispute_id:     {row.dispute_id}\n"
        f"  created_at:     {row.created_at.isoformat()}\n"
        f"  settled_at:     {row.settled_at.isoformat() if row.settled_at else 'null'}\n"
        f"\n"
        f"Candidate bank rows (within ±3 days and ±2% amount):\n"
        f"{candidates_text}\n"
        f"\n"
        f"Please investigate and respond with a JSON resolution object."
    )


def _dispatch_tool_call(
    tool_name: str,
    tool_input: dict[str, Any],
    tool_registry: ToolRegistry,
) -> str:
    """Dispatch a single tool call through the tool registry.

    Args:
        tool_name:     Name of the tool to invoke.
        tool_input:    Input dict to pass to the tool function.
        tool_registry: Registry mapping tool names to callables.

    Returns:
        JSON-serialised result of the tool call, or an error message string.
    """
    if tool_name not in tool_registry:
        return json.dumps({"error": f"Unknown tool: {tool_name}"})
    try:
        result = tool_registry[tool_name](**tool_input)
        return json.dumps(result, default=str)
    except (KeyError, TypeError, ValueError) as exc:
        return json.dumps({"error": str(exc)})


def _process_single_case(
    row: SettlementRow,
    bank_rows: list[BankRow],
    anthropic_client: anthropic.Anthropic,
    tool_registry: ToolRegistry,
) -> AgentResolution:
    """Run the agentic loop for a single unresolved transaction.

    The loop drives the model until it emits a final text response or the
    tool-call budget (10 calls) is exhausted.  Any API error or timeout returns
    the UNEXPLAINED fallback.

    Args:
        row:              The unresolved :class:`~data.loader.SettlementRow`.
        bank_rows:        Full list of bank rows (used to build candidates).
        anthropic_client: Injected Anthropic client instance.
        tool_registry:    Mapping of tool names to callable functions.

    Returns:
        An :class:`AgentResolution` for *row*.
    """
    candidates = _build_candidates(row, bank_rows)
    system_prompt = _build_system_prompt()
    user_message = _build_user_message(row, candidates)

    messages: list[dict[str, Any]] = [{"role": "user", "content": user_message}]
    tool_calls_used = 0

    try:
        while tool_calls_used <= _MAX_TOOL_CALLS:
            # Check budget *before* making the call
            if tool_calls_used >= _MAX_TOOL_CALLS:
                logger.warning(
                    "agent: tool budget exhausted for entity_id=%s", row.entity_id
                )
                return _unexplained_fallback(row.entity_id)

            response = anthropic_client.messages.create(
                model=_MODEL,
                max_tokens=1024,
                system=system_prompt,
                messages=messages,
                tools=TOOL_SCHEMAS,  # type: ignore[arg-type]
            )

            # Collect tool use blocks and the final text block (if any)
            tool_use_blocks = [
                block for block in response.content if block.type == "tool_use"
            ]
            text_blocks = [
                block for block in response.content if block.type == "text"
            ]

            if not tool_use_blocks:
                # Model issued a final text response
                if text_blocks:
                    final_text = " ".join(b.text for b in text_blocks)
                    return _parse_agent_response(row.entity_id, final_text)
                # No text either — treat as UNEXPLAINED
                logger.warning(
                    "agent: empty response for entity_id=%s", row.entity_id
                )
                return _unexplained_fallback(row.entity_id)

            # Process tool calls
            # Append the full assistant message to the conversation
            messages.append({"role": "assistant", "content": response.content})

            tool_results: list[dict[str, Any]] = []
            for tool_block in tool_use_blocks:
                tool_calls_used += 1
                if tool_calls_used > _MAX_TOOL_CALLS:
                    logger.warning(
                        "agent: tool budget exhausted for entity_id=%s", row.entity_id
                    )
                    return _unexplained_fallback(row.entity_id)

                tool_result_content = _dispatch_tool_call(
                    tool_block.name,
                    tool_block.input,  # type: ignore[arg-type]
                    tool_registry,
                )
                tool_results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": tool_block.id,
                        "content": tool_result_content,
                    }
                )

            messages.append({"role": "user", "content": tool_results})

    except anthropic.APIError as exc:
        logger.warning(
            "agent: API error for entity_id=%s: %s", row.entity_id, exc
        )
        return _unexplained_fallback(row.entity_id)
    except (httpx.TimeoutException, _HTTPX2_TIMEOUT) as exc:  # type: ignore[misc]
        logger.warning(
            "agent: timeout for entity_id=%s: %s", row.entity_id, exc
        )
        return _unexplained_fallback(row.entity_id)
    except Exception as exc:  # noqa: BLE001  # broad catch for unexpected transport errors
        # Guard against third-party transport exceptions (e.g. httpx2.TimeoutException
        # from anthropic SDK internals) that are not subclasses of the above.
        logger.warning(
            "agent: unexpected error for entity_id=%s: %s", row.entity_id, exc
        )
        return _unexplained_fallback(row.entity_id)

    # Should not be reachable but guards against loop exit without a return
    return _unexplained_fallback(row.entity_id)


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def run_agent_layer(
    unresolved: list[SettlementRow],
    bank_rows: list[BankRow],
    anthropic_client: anthropic.Anthropic,
    tool_registry: ToolRegistry,
) -> list[AgentResolution]:
    """Process unresolved transactions through the Claude AI reasoning loop.

    For each :class:`~data.loader.SettlementRow` in *unresolved*, the function:

    1. Builds candidate bank rows using the ±3-day / ±2% amount window.
    2. Composes a system prompt and user message containing full row context.
    3. Runs an agentic loop with Claude (``claude-sonnet-4-5``), dispatching tool
       calls through *tool_registry*, up to a maximum of 10 tool calls per case.
    4. Parses the model's final text response into an :class:`AgentResolution`.
    5. Enforces ``confidence < 0.7 → resolution = "exception"``.
    6. Returns an UNEXPLAINED fallback on API errors, timeouts, or budget exhaustion.

    The Anthropic client is injected so that tests can supply a mock without
    patching module-level imports.  The HTTP client inside ``anthropic_client``
    should be configured with ``httpx.Timeout(30.0)`` at construction time.

    Args:
        unresolved:        List of settlement rows that remain unresolved after all
                           deterministic passes and the state classifier.
        bank_rows:         Complete list of bank statement rows used for candidate
                           filtering.
        anthropic_client:  An initialised :class:`anthropic.Anthropic` client.
        tool_registry:     Mapping of tool names to callable functions (see
                           :data:`~agent.tools.TOOL_REGISTRY`).

    Returns:
        A list of :class:`AgentResolution` objects, one per element of *unresolved*,
        in the same order.
    """
    resolutions: list[AgentResolution] = []

    for row in unresolved:
        logger.info("agent: processing entity_id=%s", row.entity_id)
        resolution = _process_single_case(row, bank_rows, anthropic_client, tool_registry)
        resolutions.append(resolution)

    return resolutions
