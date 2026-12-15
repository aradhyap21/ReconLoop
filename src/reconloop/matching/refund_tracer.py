"""Cross-period refund tracer for the ReconLoop deterministic matcher.

This module implements the third matching stage of the pipeline.  It operates
only on the residual settlement batches that were not resolved by the exact or
tolerance passes (see :mod:`reconloop.matching.exact` and :mod:`reconloop.matching.tolerance`).

For each residual batch the tracer searches adjacent settlement periods (N+1
then N+2) for a bank debit/credit row whose amount equals the outstanding
refund amount.  This handles the common pattern where a refund is *initiated*
in period N but the corresponding bank deduction lands in the next one or two
settlement periods.

Design rules:
- Only ``settlement_id`` values listed in *residual_ids* are evaluated.
- Only rows with ``type == "refund"`` are eligible for tracing; payment rows
  in a residual batch pass straight through to *still_residual*.
- Period N+1 is always searched before period N+2; within the same period
  the match with the earliest ``value_date`` is selected.
- Once a bank row's UTR is consumed by a match it is added to
  *consumed_utrs* and cannot be reused by any subsequent refund row in the
  same pass.
- Non-refund rows and unmatched refund rows are added to *still_residual*.
- This pass must NOT alter resolutions set by the exact or tolerance passes.
"""

from __future__ import annotations

from dataclasses import dataclass

from reconloop.io.loader import BankRow, SettlementRow

# ---------------------------------------------------------------------------
# Public dataclass
# ---------------------------------------------------------------------------


@dataclass
class RefundTraceResolution:
    """The result of resolving a single refund row via cross-period tracing.

    Attributes:
        entity_id:     The unique identifier of the matched refund row.
        bank_utr:      The UTR of the :class:`~reconloop.io.loader.BankRow` selected
                       as the match in period N+1 or N+2.
        period_offset: Which adjacent period supplied the match — ``1`` for
                       N+1 or ``2`` for N+2.
    """

    entity_id: str
    bank_utr: str
    period_offset: int  # 1 or 2


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def run_refund_tracer(
    residual_ids: list[str],
    batches: dict[str, list[SettlementRow]],
    bank_rows_by_period: dict[int, list[BankRow]],
    consumed_utrs: set[str],
) -> tuple[list[RefundTraceResolution], list[str]]:
    """Cross-period refund tracer.

    For each residual batch, identifies ``type == "refund"`` rows and attempts
    to match each one against bank rows in period N+1 (index ``1``) and then
    period N+2 (index ``2``) by comparing ``credit_amount`` to the negated
    refund ``amount`` (refund deductions appear as negative adjustment rows).

    **Algorithm:**

    1. For each ``settlement_id`` in *residual_ids*, look up its rows in
       *batches*.
    2. Separate rows into ``refund`` rows and non-refund rows.
    3. Non-refund rows have their ``entity_id`` added directly to
       *still_residual*.
    4. For each refund row compute ``expected_deduction = row.amount``.
    5. Search ``bank_rows_by_period[1]`` first, then ``bank_rows_by_period[2]``
       for a :class:`~reconloop.io.loader.BankRow` where:

       - ``credit_amount == -expected_deduction`` (the bank books a refund
         as a negative adjustment row)
       - ``utr not in consumed_utrs``

    6. Among all candidates across both periods, select the one in the
       **earliest period** (period 1 before period 2) and, within the same
       period, the one with the **earliest ``value_date``**.
    7. If a match is found, add a :class:`RefundTraceResolution` to
       *resolved*, and add the selected UTR to *consumed_utrs* so it cannot
       be reused.
    8. If no match is found, add the refund row's ``entity_id`` to
       *still_residual*.

    **Non-interference guarantee:** this function only processes
    ``settlement_id`` values that appear in *residual_ids*, and only touches
    bank rows whose UTR is not already in *consumed_utrs*.  Resolutions
    produced by prior passes (exact or tolerance) are never modified.

    Args:
        residual_ids:         Ordered list of ``settlement_id`` strings that
                              were *not* resolved by the exact or tolerance
                              passes.
        batches:              Mapping from ``settlement_id`` to the list of
                              :class:`~reconloop.io.loader.SettlementRow` objects in
                              that batch.
        bank_rows_by_period:  Mapping from integer period offset (``1`` or
                              ``2``) to the list of
                              :class:`~reconloop.io.loader.BankRow` objects in that
                              period.
        consumed_utrs:        **Mutable** set of UTR strings already consumed
                              by prior passes.  This function adds newly
                              matched UTRs to this set in-place so that the
                              caller's state is updated.

    Returns:
        A 2-tuple ``(resolved, still_residual_entity_ids)`` where:

        - ``resolved`` — :class:`RefundTraceResolution` objects for every
          refund row that was matched in an adjacent period.
        - ``still_residual_entity_ids`` — ``entity_id`` strings for:

          - non-refund rows in residual batches (passed through unchanged), and
          - refund rows for which no adjacent-period bank row was found.
    """
    resolved: list[RefundTraceResolution] = []
    still_residual: list[str] = []

    for settlement_id in residual_ids:
        rows = batches.get(settlement_id)
        if not rows:
            continue

        for row in rows:
            if row.type != "refund":
                # Non-refund rows pass straight through to still_residual
                still_residual.append(row.entity_id)
                continue

            # Attempt to match this refund row against adjacent-period bank rows
            match = _find_best_match(
                expected_deduction=row.amount,
                bank_rows_by_period=bank_rows_by_period,
                consumed_utrs=consumed_utrs,
            )

            if match is not None:
                period_offset, bank_row = match
                consumed_utrs.add(bank_row.utr)
                resolved.append(
                    RefundTraceResolution(
                        entity_id=row.entity_id,
                        bank_utr=bank_row.utr,
                        period_offset=period_offset,
                    )
                )
            else:
                still_residual.append(row.entity_id)

    return resolved, still_residual


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


def _find_best_match(
    expected_deduction: int,
    bank_rows_by_period: dict[int, list[BankRow]],
    consumed_utrs: set[str],
) -> tuple[int, BankRow] | None:
    """Find the best matching bank row across periods 1 and 2.

    Searches period 1 first, then period 2.  Within each period, collects all
    candidate rows where ``credit_amount == -expected_deduction`` (a negative
    adjustment row) and the UTR
    has not been consumed.  The overall best candidate is the one in the
    lowest period index; ties within the same period are broken by the
    earliest ``value_date``.

    Args:
        expected_deduction:   The refund amount (paise); the matching bank
                              row's ``credit_amount`` must equal its negation.
        bank_rows_by_period:  Mapping from period offset to bank rows.
        consumed_utrs:        Set of already-consumed UTR strings to exclude.

    Returns:
        A ``(period_offset, BankRow)`` tuple for the best match, or ``None``
        if no suitable row exists in either period.
    """
    for period in (1, 2):
        period_rows = bank_rows_by_period.get(period, [])
        candidates = [
            r
            for r in period_rows
            if r.credit_amount == -expected_deduction and r.utr not in consumed_utrs
        ]
        if candidates:
            # Within the same period pick the earliest value_date
            best = min(candidates, key=lambda r: r.value_date)
            return period, best

    return None
