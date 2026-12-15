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
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal, cast

import anthropic
from anthropic.types.beta import (
    BetaMessageParam,
    BetaOutputConfigParam,
    BetaToolParam,
    BetaToolResultBlockParam,
)
from dotenv import load_dotenv

from reconloop.agent.tools import TOOL_SCHEMAS, ToolRegistry
from reconloop.io.loader import BankRow, SettlementRow
from reconloop.matching.exact import settled_payment_rows

# ---------------------------------------------------------------------------
# Environment / configuration
# ---------------------------------------------------------------------------

load_dotenv()

logger = logging.getLogger(__name__)

DEFAULT_MODEL: str = "claude-sonnet-5-5"
"""Model used when ``RECONLOOP_MODEL`` is not set."""

DEFAULT_EFFORT: str = "medium"
"""Effort used when ``RECONLOOP_EFFORT`` is not set."""

TIMEOUT_SECONDS: float = 30.0
"""Per-request timeout the client should be built with."""

_MAX_TOOL_CALLS: int = 10
_MAX_TOKENS: int = 16_000
_CONFIDENCE_THRESHOLD: float = 0.7
_FALLBACK_BETA: str = "server-side-fallback-2026-07-01"

_VALID_CATEGORIES: frozenset[str] = frozenset(
    {
        "FEE_DEDUCTION",
        "TAX_DEDUCTION",
        "ROUNDING",
        "PARTIAL_PAYMENT",
        "CROSS_PERIOD_REFUND",
        "REFERENCE_MISMATCH",
        "PENDING_SETTLEMENT",
        "DISPUTED",
        "DATA_INSUFFICIENT",
        "UNEXPLAINED",
    }
)

_MATCHABLE_CATEGORIES: frozenset[str] = frozenset(
    {
        "FEE_DEDUCTION",
        "TAX_DEDUCTION",
        "ROUNDING",
        "CROSS_PERIOD_REFUND",
        "REFERENCE_MISMATCH",
    }
)
"""Categories that explain a match.  Any other category forces ``exception``."""


def agent_model() -> str:
    """Return the Claude model id to use (``RECONLOOP_MODEL`` or the default)."""
    return os.environ.get("RECONLOOP_MODEL", "").strip() or DEFAULT_MODEL


def agent_effort() -> str:
    """Return the effort level to use (``RECONLOOP_EFFORT`` or the default)."""
    return os.environ.get("RECONLOOP_EFFORT", "").strip() or DEFAULT_EFFORT


def make_client() -> anthropic.Anthropic:
    """Build the Anthropic client used by the pipeline.

    Credentials are resolved by the SDK from the environment
    (``ANTHROPIC_API_KEY``, loaded from ``.env`` by python-dotenv, or another
    supported credential source).  Requests time out after
    :data:`TIMEOUT_SECONDS`.

    Returns:
        A configured :class:`anthropic.Anthropic` client.
    """
    return anthropic.Anthropic(timeout=TIMEOUT_SECONDS, max_retries=2)


_DATE_WINDOW_DAYS: int = 3
_AMOUNT_TOLERANCE_PCT: float = 0.02  # ±2 %


def client_has_credentials(client: anthropic.Anthropic) -> bool:
    """Return True if *client* resolved some credential (key, token or profile).

    Without credentials the SDK raises at request time, so the pipeline checks
    this first and skips the agent layer cleanly instead.

    Args:
        client: The client to inspect.

    Returns:
        Whether an API key, auth token or credential provider is configured.
    """
    return any(getattr(client, attr, None) for attr in ("api_key", "auth_token", "credentials"))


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


@dataclass
class AgentRunStats:
    """Usage counters accumulated across one agent-layer run.

    Attributes:
        cases:          Number of cases sent to the agent.
        api_calls:      Number of Messages API requests made.
        tool_calls:     Number of tool calls dispatched.
        input_tokens:   Total input tokens reported by the API.
        output_tokens:  Total output tokens reported by the API.
        fallbacks:      Cases that ended in the UNEXPLAINED fallback.
    """

    cases: int = 0
    api_calls: int = 0
    tool_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    fallbacks: int = 0
    models: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


def _build_candidates(
    row: SettlementRow, bank_rows: list[BankRow], batch_net: int | None = None
) -> list[BankRow]:
    """Return bank rows that are plausible candidates for *row*.

    A bank row is a candidate when **both** of the following conditions hold:

    1. ``|value_date − created_at.date()| ≤ 3`` calendar days.
    2. ``|credit_amount − net| / net ≤ 0.02`` (±2 %), where
       ``net = row.amount − row.fee − row.tax`` — or, when *batch_net* is
       given, the same test against the batch's net (a batch is credited as
       one bank row, so a multi-row batch's credit never matches one row).

    When ``net`` is zero or negative the amount filter is skipped and all bank
    rows within the date window are returned.

    Args:
        row:       The unresolved :class:`~reconloop.io.loader.SettlementRow`.
        bank_rows: The full list of :class:`~reconloop.io.loader.BankRow` objects.
        batch_net: Net of the row's batch (settled payment rows), if known.

    Returns:
        A (possibly empty) list of candidate :class:`~reconloop.io.loader.BankRow` objects.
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
            targets = [net] + ([batch_net] if batch_net and batch_net > 0 else [])
            if all(abs(bank_row.credit_amount - t) / t > _AMOUNT_TOLERANCE_PCT for t in targets):
                continue

        candidates.append(bank_row)

    return candidates


def _unexplained_fallback(
    entity_id: str, rationale: str = "Agent API unavailable"
) -> AgentResolution:
    """Return a standard UNEXPLAINED fallback :class:`AgentResolution`.

    Used when the API is unavailable, the tool budget is exhausted, or the
    model's answer cannot be used.

    Args:
        entity_id: The entity identifier to embed in the fallback record.
        rationale: Why the fallback was used.

    Returns:
        An :class:`AgentResolution` with ``resolution="exception"``,
        ``category="UNEXPLAINED"`` and ``confidence=0.0``.
    """
    return AgentResolution(
        entity_id=entity_id,
        resolution="exception",
        matched_bank_row=None,
        confidence=0.0,
        category="UNEXPLAINED",
        rationale=rationale,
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
        return _unexplained_fallback(entity_id, "Agent response contained no JSON resolution")

    try:
        data: dict[str, Any] = json.loads(text[start:end])
    except json.JSONDecodeError as exc:
        logger.warning(
            "agent: JSON decode error for entity_id=%s: %s; using UNEXPLAINED fallback",
            entity_id,
            exc,
        )
        return _unexplained_fallback(entity_id, "Agent response JSON could not be parsed")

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

    category: str = str(data.get("category", "UNEXPLAINED")).upper()
    if category not in _VALID_CATEGORIES:
        category = "UNEXPLAINED"
    rationale: str = str(data.get("rationale", "No rationale provided"))

    # A match must name the bank row it matched, with a category that explains it
    if resolution == "matched" and (
        matched_bank_row is None or category not in _MATCHABLE_CATEGORIES
    ):
        resolution = "exception"

    # Enforce confidence threshold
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
        A multi-line string describing the agent's role, rules and output format.
    """
    return (
        "You are a settlement reconciliation expert for a payment processing company. "
        "Deterministic rules could not match the transaction below to the bank "
        "statement; decide what happened.\n\n"
        "Facts:\n"
        "- Amounts are integers in paise (100 paise = 1 rupee). net = amount - fee - tax, "
        "where fee is the ~2% MDR and tax is 18% GST on the fee.\n"
        "- The bank credits a whole settlement batch as one row, so compare candidates "
        "with the batch net (given below), not only with this row's net.\n"
        "- The rules already tried: exact UTR + exact amount, a 1-2 paise rounding "
        "drift, and a shortfall equal to exactly one fee or GST amount.\n\n"
        'Answer "matched" only when ONE candidate is clearly this batch\'s credit:\n'
        "- its reference identifies the batch - the same UTR, a UTR that differs by a "
        "single mistyped character, or the batch's UTR quoted in the narration - AND\n"
        "- its amount equals the batch net, or differs only by a deduction you can name.\n"
        "Use category REFERENCE_MISMATCH when the amount is exact but the reference only "
        "matches by typo or narration; FEE_DEDUCTION / TAX_DEDUCTION / ROUNDING when an "
        "identifiable deduction explains the gap.\n\n"
        'Answer "exception" otherwise. In particular, if the UTR matches but the bank '
        "paid less and you cannot attribute the gap, use PARTIAL_PAYMENT or UNEXPLAINED "
        'with resolution "exception" - an unexplained shortfall must be investigated, '
        "never closed. Never guess a match.\n\n"
        "Tools:\n"
        "- lookup_order(order_id): order metadata\n"
        "- lookup_dispute(dispute_id): dispute status and timeline\n"
        "- compute_variance(candidate_pair): gap between a settlement and a bank row; pass "
        "the batch totals (amount, fee, tax) as settlement_row to compare a whole batch\n\n"
        "After investigating, reply with only a JSON object containing exactly these fields:\n"
        '{"resolution": "matched" or "exception", '
        '"matched_bank_row": "<the bank row\'s utr field, or null>", '
        '"confidence": <float 0.0-1.0>, '
        '"category": "<one of: FEE_DEDUCTION, TAX_DEDUCTION, ROUNDING, PARTIAL_PAYMENT, '
        "CROSS_PERIOD_REFUND, REFERENCE_MISMATCH, PENDING_SETTLEMENT, DISPUTED, "
        'DATA_INSUFFICIENT, UNEXPLAINED>", '
        '"rationale": "<one plain-language sentence>"}'
    )


def _build_user_message(
    row: SettlementRow,
    candidates: list[BankRow],
    batch_rows: list[SettlementRow] | None = None,
) -> str:
    """Build the user-turn message for a specific unresolved transaction.

    Args:
        row:        The :class:`~reconloop.io.loader.SettlementRow` to investigate.
        candidates: Candidate :class:`~reconloop.io.loader.BankRow` objects within the
                    date/amount window.
        batch_rows: All rows of the row's settlement batch, if known.

    Returns:
        A formatted string describing the transaction, its batch and the
        candidate bank rows.
    """
    net = row.amount - row.fee - row.tax
    paid = settled_payment_rows(batch_rows) if batch_rows else [row]
    batch_net = sum(r.amount - r.fee - r.tax for r in paid)
    candidates_text = (
        "\n".join(
            f"  - UTR: {b.utr}, date: {b.value_date}, credit: {b.credit_amount} paise, "
            f"gap_vs_batch_net: {b.credit_amount - batch_net} paise, "
            f"narration: {b.narration}"
            for b in candidates
        )
        if candidates
        else "  (none)"
    )
    batch_text = (
        f"Settlement batch {row.settlement_id}:\n"
        f"  rows:           {len(batch_rows or [row])} "
        f"({len(paid)} settled payments counted in the bank credit)\n"
        f"  batch_amount:   {sum(r.amount for r in paid)} paise\n"
        f"  batch_fee:      {sum(r.fee for r in paid)} paise\n"
        f"  batch_tax:      {sum(r.tax for r in paid)} paise\n"
        f"  batch_net:      {batch_net} paise\n"
        f"\n"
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
        f"{batch_text}"
        f"Candidate bank rows (within ±3 days and ±2% of the row or batch net):\n"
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


def _serialise_content(content: list[Any]) -> list[Any]:
    """Convert response content blocks to plain JSON-able dicts for traces."""
    out: list[Any] = []
    for block in content:
        to_dict = getattr(block, "to_dict", None)
        if callable(to_dict):
            try:
                out.append(to_dict())
                continue
            except (TypeError, ValueError):
                pass
        out.append(repr(block))
    return out


def _write_trace(trace_dir: Path | None, entity_id: str, trace: dict[str, Any]) -> None:
    """Write one case's trace to ``<trace_dir>/<entity_id>.json`` (if enabled)."""
    if trace_dir is None:
        return
    trace_dir.mkdir(parents=True, exist_ok=True)
    with (trace_dir / f"{entity_id}.json").open("w", encoding="utf-8") as fh:
        json.dump(trace, fh, indent=2, default=str)


def _process_single_case(
    row: SettlementRow,
    bank_rows: list[BankRow],
    anthropic_client: anthropic.Anthropic,
    tool_registry: ToolRegistry,
    stats: AgentRunStats | None = None,
    trace_dir: Path | None = None,
    batch_rows: list[SettlementRow] | None = None,
) -> AgentResolution:
    """Run the agentic loop for a single unresolved transaction.

    The loop drives the model until it emits a final text response or the
    tool-call budget (10 calls) is exhausted.  Any API error or timeout returns
    the UNEXPLAINED fallback.

    Args:
        row:              The unresolved :class:`~reconloop.io.loader.SettlementRow`.
        bank_rows:        Full list of bank rows (used to build candidates).
        anthropic_client: Injected Anthropic client instance.
        tool_registry:    Mapping of tool names to callable functions.
        stats:            Optional usage counters, updated in place.
        trace_dir:        Optional directory for a per-case JSON trace.
        batch_rows:       All rows of the row's settlement batch, if known.

    Returns:
        An :class:`AgentResolution` for *row*.
    """
    stats = stats if stats is not None else AgentRunStats()
    stats.cases += 1
    model = agent_model()
    batch_net = (
        sum(r.amount - r.fee - r.tax for r in settled_payment_rows(batch_rows))
        if batch_rows
        else None
    )
    candidates = _build_candidates(row, bank_rows, batch_net)
    system_prompt = _build_system_prompt()
    user_message = _build_user_message(row, candidates, batch_rows)

    messages: list[BetaMessageParam] = [{"role": "user", "content": user_message}]
    trace: dict[str, Any] = {
        "entity_id": row.entity_id,
        "model": model,
        "candidates": [asdict(b) for b in candidates],
        "turns": [],
    }
    tool_calls_used = 0

    def finish(resolution: AgentResolution) -> AgentResolution:
        if resolution.category == "UNEXPLAINED" and resolution.confidence == 0.0:
            stats.fallbacks += 1
        trace["resolution"] = asdict(resolution)
        _write_trace(trace_dir, row.entity_id, trace)
        return resolution

    try:
        while True:
            if tool_calls_used >= _MAX_TOOL_CALLS:
                logger.warning("agent: tool budget exhausted for entity_id=%s", row.entity_id)
                return finish(
                    _unexplained_fallback(row.entity_id, "Agent tool-call budget exhausted")
                )
            response = anthropic_client.beta.messages.create(
                model=model,
                max_tokens=_MAX_TOKENS,
                system=system_prompt,
                messages=messages,
                tools=cast(list[BetaToolParam], TOOL_SCHEMAS),
                output_config=cast(BetaOutputConfigParam, {"effort": agent_effort()}),
                betas=[_FALLBACK_BETA],
                fallbacks="default",
            )
            stats.api_calls += 1
            usage = getattr(response, "usage", None)
            stats.input_tokens += int(getattr(usage, "input_tokens", 0) or 0)
            stats.output_tokens += int(getattr(usage, "output_tokens", 0) or 0)
            served_by = getattr(response, "model", None)
            if isinstance(served_by, str) and served_by not in stats.models:
                stats.models.append(served_by)
            trace["turns"].append({"assistant": _serialise_content(list(response.content))})

            if getattr(response, "stop_reason", None) == "refusal":
                logger.warning("agent: model declined entity_id=%s", row.entity_id)
                return finish(_unexplained_fallback(row.entity_id, "Agent declined to answer"))

            tool_use_blocks = [b for b in response.content if b.type == "tool_use"]
            text_blocks = [b for b in response.content if b.type == "text"]

            if not tool_use_blocks:
                if text_blocks:
                    final_text = " ".join(b.text for b in text_blocks)
                    return finish(_parse_agent_response(row.entity_id, final_text))
                logger.warning("agent: empty response for entity_id=%s", row.entity_id)
                return finish(_unexplained_fallback(row.entity_id, "Agent returned no answer"))

            # Keep the full assistant turn (including thinking blocks) in history
            messages.append({"role": "assistant", "content": response.content})

            tool_results: list[BetaToolResultBlockParam] = []
            for tool_block in tool_use_blocks:
                tool_calls_used += 1
                if tool_calls_used > _MAX_TOOL_CALLS:
                    logger.warning("agent: tool budget exhausted for entity_id=%s", row.entity_id)
                    return finish(
                        _unexplained_fallback(row.entity_id, "Agent tool-call budget exhausted")
                    )
                stats.tool_calls += 1
                tool_result_content = _dispatch_tool_call(
                    tool_block.name,
                    dict(tool_block.input),
                    tool_registry,
                )
                tool_results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": tool_block.id,
                        "content": tool_result_content,
                    }
                )
            trace["turns"].append({"tool_results": tool_results})
            messages.append({"role": "user", "content": tool_results})

    except anthropic.APIError as exc:
        # Covers APIConnectionError, APITimeoutError and every APIStatusError
        logger.warning("agent: API error for entity_id=%s: %s", row.entity_id, exc)
        trace["error"] = f"{type(exc).__name__}: {exc}"
        return finish(_unexplained_fallback(row.entity_id))


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def run_agent_layer(
    unresolved: list[SettlementRow],
    bank_rows: list[BankRow],
    anthropic_client: anthropic.Anthropic,
    tool_registry: ToolRegistry,
    stats: AgentRunStats | None = None,
    trace_dir: Path | None = None,
    batches: dict[str, list[SettlementRow]] | None = None,
) -> list[AgentResolution]:
    """Process unresolved transactions through the Claude reasoning loop.

    For each :class:`~reconloop.io.loader.SettlementRow` in *unresolved*, the function:

    1. Builds candidate bank rows using the ±3-day / ±2% amount window.
    2. Composes a system prompt and user message containing full row context.
    3. Runs an agentic loop with Claude (model from ``RECONLOOP_MODEL``,
       default :data:`DEFAULT_MODEL`), dispatching tool calls through
       *tool_registry*, up to a maximum of 10 tool calls per case.
    4. Parses the model's final text response into an :class:`AgentResolution`.
    5. Enforces ``confidence < 0.7 → resolution = "exception"``.
    6. Returns an UNEXPLAINED fallback on API errors, timeouts, refusals or
       budget exhaustion.

    The Anthropic client is injected so that tests can supply a mock; build it
    with :func:`make_client` so requests time out after 30 seconds.

    Args:
        unresolved:        Rows still unresolved after all deterministic passes
                           and the state classifier.
        bank_rows:         Complete list of bank statement rows used for
                           candidate filtering.
        anthropic_client:  An initialised :class:`anthropic.Anthropic` client.
        tool_registry:     Mapping of tool names to callables (see
                           :data:`~reconloop.agent.tools.TOOL_REGISTRY`).
        stats:             Optional usage counters, updated in place.
        trace_dir:         Optional directory where one JSON trace per case is
                           written (``<entity_id>.json``).
        batches:           Rows grouped by ``settlement_id``; gives the agent
                           each row's batch context.

    Returns:
        One :class:`AgentResolution` per element of *unresolved*, in order.
    """
    resolutions: list[AgentResolution] = []
    for row in unresolved:
        logger.info("agent: processing entity_id=%s", row.entity_id)
        resolutions.append(
            _process_single_case(
                row,
                bank_rows,
                anthropic_client,
                tool_registry,
                stats,
                trace_dir,
                batches.get(row.settlement_id) if batches else None,
            )
        )
    return resolutions
