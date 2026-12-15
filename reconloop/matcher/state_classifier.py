"""State classifier (triage) pass for the ReconLoop pipeline.

After the deterministic exact/tolerance/refund passes, residual transaction
rows that still have no resolution are triaged by this module.  Rules are
applied in a fixed priority order — first match wins:

1. **PENDING_SETTLEMENT** — the row has not settled yet (``settled_at`` is
   null) and the reconciliation date (``as_of``) is still inside the
   method-specific settlement window (UPI T+1, card/netbanking/wallet T+2),
   extended by one business day for each weekend day or public holiday that
   falls inside the window.
2. **DISPUTED** — ``dispute_id`` is non-null and the dispute is not in a
   terminal state (``CLOSED`` / ``RESOLVED``); signalled by
   ``on_hold=True``.
3. **DATA_INSUFFICIENT** — no row in the same ``settlement_id`` batch has a
   non-null ``settlement_utr``, **or** the batch's UTR is truncated: it is
   absent from the bank statement but is a proper prefix of one or more bank
   UTRs, so the credit cannot be attributed safely.
4. **None matched** — the row is passed unchanged to the Agent Layer.
"""

from __future__ import annotations

import os
import json
import logging
from dataclasses import dataclass
from collections.abc import Collection
from datetime import date, datetime, timedelta
from typing import Literal

from reconloop.data.loader import SettlementRow

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Payment methods that use a T+1 settlement window
_UPI_METHODS: frozenset[str] = frozenset({"upi"})

# Payment methods that use a T+2 settlement window
_T2_METHODS: frozenset[str] = frozenset({"card", "netbanking", "wallet"})

# Dispute statuses considered terminal (no longer active)
_TERMINAL_DISPUTE_STATUSES: frozenset[str] = frozenset({"CLOSED", "RESOLVED"})

# ---------------------------------------------------------------------------
# Public dataclass
# ---------------------------------------------------------------------------


@dataclass
class ClassifiedRow:
    """The result of triaging a single residual transaction row.

    Attributes:
        entity_id:  The unique identifier of the transaction row.
        resolution: Top-level resolution — ``"pending"`` for within-window
                    cases, ``"exception"`` for disputed / data issues.
        category:   Granular reason code produced by the triage rule that
                    matched first.
        rationale:  Human-readable explanation identifying the rule name and
                    triggering field values.
    """

    entity_id: str
    resolution: Literal["pending", "exception"]
    category: Literal["PENDING_SETTLEMENT", "DISPUTED", "DATA_INSUFFICIENT"]
    rationale: str


# ---------------------------------------------------------------------------
# Business-day helpers
# ---------------------------------------------------------------------------


def _is_non_business_day(d: date, holidays: set[date]) -> bool:
    """Return ``True`` if *d* is a Saturday, Sunday, or a public holiday.

    Args:
        d:        The calendar date to test.
        holidays: Set of public holiday dates to treat as non-business days.

    Returns:
        ``True`` when *d* is a weekend day or in *holidays*; ``False``
        otherwise.
    """
    return d.weekday() >= 5 or d in holidays


def _compute_window_deadline(
    created_at: datetime,
    method: str,
    holidays: set[date],
) -> date:
    """Compute the inclusive deadline date for the settlement window.

    The base window is:

    - UPI: T+1 calendar day from ``created_at.date()`` (T+0).
    - All other methods (card, netbanking, wallet, …): T+2 calendar days.

    Each weekend day (Saturday or Sunday) **and** each public holiday from
    *holidays* that falls on a date within the window **[T+0, base_deadline]**
    inclusive extends the deadline by one additional business day.  Extension
    is applied iteratively until the deadline lands on a business day.

    Args:
        created_at: The transaction creation timestamp; ``created_at.date()``
                    is used as T+0.
        method:     Payment method string (case-insensitive comparison is
                    **not** applied — use lowercase values as stored in
                    :class:`~data.loader.SettlementRow`).
        holidays:   Set of public holiday :class:`~datetime.date` objects.

    Returns:
        The inclusive deadline :class:`~datetime.date` after all extensions.
    """
    t0: date = created_at.date()
    base_offset = 1 if method.lower() in _UPI_METHODS else 2
    deadline: date = t0 + timedelta(days=base_offset)

    # Count non-business days in the window [T+0, current_deadline] and
    # extend iteratively so that new deadline days that are also non-business
    # days are themselves extended.
    checked_up_to: date = t0  # we start scanning from T+0
    current: date = t0
    while current <= deadline:
        if _is_non_business_day(current, holidays):
            deadline += timedelta(days=1)
        current += timedelta(days=1)

    return deadline


# ---------------------------------------------------------------------------
# Individual triage rule helpers
# ---------------------------------------------------------------------------


def _check_pending_settlement(
    row: SettlementRow,
    holidays: set[date],
    as_of: date | None = None,
) -> ClassifiedRow | None:
    """Check whether the row is within its method-specific settlement window.

    A row qualifies as PENDING_SETTLEMENT when ``settled_at`` is ``None``
    (not yet settled) AND the reconciliation date *as_of* is on or before
    the window deadline.  A row that already settled is never pending.

    Args:
        row:      The :class:`~data.loader.SettlementRow` to evaluate.
        holidays: Set of public holiday dates to consider.
        as_of:    The reconciliation date (normally the bank statement's last
                  value date).  Defaults to today when ``None``.

    Returns:
        A :class:`ClassifiedRow` with ``category="PENDING_SETTLEMENT"`` when
        the condition is met, or ``None`` otherwise.
    """
    if row.settled_at is not None:
        return None
    deadline: date = _compute_window_deadline(row.created_at, row.method, holidays)
    reference: date = as_of if as_of is not None else date.today()

    # Pending while the reconciliation date is inside the window
    if reference <= deadline:
        rationale = (
            f"PENDING_SETTLEMENT: settled_at={row.settled_at}, "
            f"method={row.method}, "
            f"window_deadline={deadline}, as_of={reference}"
        )
        return ClassifiedRow(
            entity_id=row.entity_id,
            resolution="pending",
            category="PENDING_SETTLEMENT",
            rationale=rationale,
        )
    return None


def _check_disputed(row: SettlementRow) -> ClassifiedRow | None:
    """Check whether the row has an active dispute.

    A row is considered DISPUTED when:
    - ``dispute_id`` is non-null, AND
    - ``on_hold`` is ``True`` (proxy for a non-terminal dispute status since
      no live dispute lookup is available).

    Args:
        row: The :class:`~data.loader.SettlementRow` to evaluate.

    Returns:
        A :class:`ClassifiedRow` with ``category="DISPUTED"`` when the
        condition is met, or ``None`` otherwise.
    """
    if row.dispute_id is not None and row.on_hold:
        rationale = (
            f"DISPUTED: dispute_id={row.dispute_id}, on_hold={row.on_hold}"
        )
        return ClassifiedRow(
            entity_id=row.entity_id,
            resolution="exception",
            category="DISPUTED",
            rationale=rationale,
        )
    return None


def _check_data_insufficient(
    row: SettlementRow,
    batch_rows: list[SettlementRow],
    bank_utrs: Collection[str] | None = None,
) -> ClassifiedRow | None:
    """Check whether no row in the batch has a non-null settlement_utr.

    A row is classified as DATA_INSUFFICIENT when every row in the same
    ``settlement_id`` batch (including the row itself) has
    ``settlement_utr=None``.

    It is also classified as DATA_INSUFFICIENT when *bank_utrs* is given and
    the row's ``settlement_utr`` is truncated: not itself a bank UTR, but a
    proper prefix of at least one bank UTR.

    Args:
        row:        The :class:`~data.loader.SettlementRow` to evaluate.
        batch_rows: All rows sharing the same ``settlement_id`` as *row*,
                    including *row* itself.
        bank_utrs:  UTRs present in the bank statement (optional).

    Returns:
        A :class:`ClassifiedRow` with ``category="DATA_INSUFFICIENT"`` when
        the condition is met, or ``None`` otherwise.
    """
    utr = row.settlement_utr
    if bank_utrs is not None and utr is not None and utr not in bank_utrs:
        matches = sorted(b for b in bank_utrs if b.startswith(utr) and b != utr)
        if matches:
            return ClassifiedRow(
                entity_id=row.entity_id,
                resolution="exception",
                category="DATA_INSUFFICIENT",
                rationale=(
                    f"DATA_INSUFFICIENT: settlement_utr={utr} is truncated, "
                    f"prefix_of_bank_utrs={matches}"
                ),
            )
    has_utr = any(r.settlement_utr is not None for r in batch_rows)
    if not has_utr:
        rationale = (
            f"DATA_INSUFFICIENT: settlement_id={row.settlement_id}, "
            f"no_utr_in_batch=True"
        )
        return ClassifiedRow(
            entity_id=row.entity_id,
            resolution="exception",
            category="DATA_INSUFFICIENT",
            rationale=rationale,
        )
    return None


# ---------------------------------------------------------------------------
# Main public function
# ---------------------------------------------------------------------------


def run_state_classifier(
    residual_entity_ids: list[str],
    rows_by_entity: dict[str, SettlementRow],
    batches: dict[str, list[SettlementRow]],
    holidays: set[date],
    as_of: date | None = None,
    bank_utrs: Collection[str] | None = None,
) -> tuple[list[ClassifiedRow], list[str]]:
    """Apply triage rules in fixed order: pending → disputed → data_insufficient.

    Each residual entity is evaluated against three mutually-exclusive triage
    rules applied in strict priority order.  The **first** rule whose
    condition matches wins; no further rules are evaluated for that row.

    Rows that do not match any rule are collected in
    ``still_unresolved_entity_ids`` for downstream processing by the Agent
    Layer.

    **Triage rules (in order):**

    1. :func:`_check_pending_settlement` — not settled and
       ``as_of <= window_deadline``.
    2. :func:`_check_disputed` — ``dispute_id is not None`` and
       ``on_hold=True``.
    3. :func:`_check_data_insufficient` — no row in the same batch has a
       non-null ``settlement_utr``, or the UTR is a truncated bank UTR.

    Args:
        residual_entity_ids: ``entity_id`` strings for all rows that remain
            unresolved after the exact/tolerance/refund passes.
        rows_by_entity:      Mapping from ``entity_id`` to
            :class:`~data.loader.SettlementRow`.
        batches:             Mapping from ``settlement_id`` to the list of all
            :class:`~data.loader.SettlementRow` objects in that batch.
        holidays:            Set of public holiday :class:`~datetime.date`
            objects.  Dates in this set extend the settlement window by one
            business day each.
        as_of:               Reconciliation date used for the pending rule;
            defaults to today.
        bank_utrs:           UTRs present in the bank statement, used to detect
            truncated report UTRs.  When ``None`` that check is skipped.

    Returns:
        A 2-tuple ``(classified, still_unresolved_entity_ids)`` where:

        - ``classified`` — :class:`ClassifiedRow` objects for every entity
          that matched at least one triage rule.
        - ``still_unresolved_entity_ids`` — ``entity_id`` strings for rows
          that did not match any rule and must be forwarded to the Agent
          Layer.
    """
    classified: list[ClassifiedRow] = []
    still_unresolved: list[str] = []

    for entity_id in residual_entity_ids:
        row = rows_by_entity.get(entity_id)
        if row is None:
            logger.warning(
                "entity_id %r not found in rows_by_entity; skipping.", entity_id
            )
            still_unresolved.append(entity_id)
            continue

        batch_rows = batches.get(row.settlement_id, [row])

        # Rule 1: PENDING_SETTLEMENT
        result = _check_pending_settlement(row, holidays, as_of)
        if result is not None:
            classified.append(result)
            logger.debug(
                "entity_id %r → PENDING_SETTLEMENT (deadline=%s)",
                entity_id,
                result.rationale,
            )
            continue

        # Rule 2: DISPUTED
        result = _check_disputed(row)
        if result is not None:
            classified.append(result)
            logger.debug("entity_id %r → DISPUTED", entity_id)
            continue

        # Rule 3: DATA_INSUFFICIENT
        result = _check_data_insufficient(row, batch_rows, bank_utrs)
        if result is not None:
            classified.append(result)
            logger.debug("entity_id %r → DATA_INSUFFICIENT", entity_id)
            continue

        # No rule matched — forward to Agent Layer
        logger.debug("entity_id %r → unresolved (forwarded to agent)", entity_id)
        still_unresolved.append(entity_id)

    return classified, still_unresolved


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------


def load_holidays_from_env() -> set[date]:
    """Load the public holiday set from the ``HOLIDAYS_JSON`` environment variable.

    Expects a JSON array of ISO date strings (``"YYYY-MM-DD"``).  Returns an
    empty set if the variable is not set or is empty.

    Returns:
        A set of :class:`~datetime.date` objects.

    Raises:
        ValueError: if ``HOLIDAYS_JSON`` is set but cannot be parsed as a
            JSON array of date strings.
    """
    raw = os.environ.get("HOLIDAYS_JSON", "")
    if not raw:
        return set()
    try:
        items: object = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"HOLIDAYS_JSON is not valid JSON: {exc}"
        ) from exc
    if not isinstance(items, list):
        raise ValueError(
            f"HOLIDAYS_JSON must be a JSON array, got {type(items).__name__!r}"
        )
    holidays: set[date] = set()
    for item in items:
        if not isinstance(item, str):
            raise ValueError(
                f"HOLIDAYS_JSON entries must be ISO date strings, got {item!r}"
            )
        try:
            holidays.add(date.fromisoformat(item))
        except ValueError as exc:
            raise ValueError(
                f"HOLIDAYS_JSON entry {item!r} is not a valid ISO date: {exc}"
            ) from exc
    return holidays
