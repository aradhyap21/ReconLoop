"""Tolerance-match pass for the ReconLoop deterministic matcher.

This module implements the second matching stage of the pipeline.  It
operates only on the residual settlement batches that were not resolved by
the exact pass (see :mod:`matcher.exact`).

A batch is resolved by this pass when the absolute difference between the
batch's net credit amount and the corresponding bank row's ``credit_amount``
is exactly **1 or 2 paise** — the ``ROUNDING`` category representing minor
fee/tax rounding drift present in the synthetic dataset.

Design rules:
- Only ``settlement_id`` values listed in *residual_ids* are evaluated; any
  batch already resolved by the exact pass is never touched.
- A batch with ``settlement_utr=None`` remains residual (no bank lookup).
- A batch whose UTR is absent from *bank_index* remains residual.
- Drift of 0 paise is **not** accepted here — that is the exact pass's job.
- Drift of 3 or more paise is **not** accepted — it is not a rounding error.
"""

from __future__ import annotations

from reconloop.io.loader import BankRow, SettlementRow
from reconloop.matching.exact import BatchResolution, settled_payment_rows

# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

_TOLERANCE_PAISE: frozenset[int] = frozenset({1, 2})
"""Accepted absolute drift values (paise) for the tolerance pass."""


def run_tolerance_pass(
    residual_ids: list[str],
    batches: dict[str, list[SettlementRow]],
    bank_index: dict[str, BankRow],
) -> tuple[list[BatchResolution], list[str]]:
    """±1–2 paise tolerance match applied only to residual batches.

    Iterates over every ``settlement_id`` in *residual_ids* and attempts to
    find a bank row whose UTR matches the batch's ``settlement_utr`` *and*
    whose ``credit_amount`` differs from the batch's net total by exactly
    1 or 2 paise.

    **Algorithm:**

    1. For each ``settlement_id`` in *residual_ids* look up its rows in
       *batches*.  Batches absent from *batches* are silently skipped.
    2. Compute ``net = Σ(amount − fee − tax)`` across all rows in the batch.
    3. Retrieve ``settlement_utr`` from the first row (all rows in a batch
       share the same UTR).  If ``None`` → stays residual.
    4. Look up ``bank_index[settlement_utr]``.  If absent → stays residual.
    5. Compute ``drift = |net − bank_row.credit_amount|``.
    6. If ``drift ∈ {1, 2}`` → create a :class:`~reconloop.matching.exact.BatchResolution`
       with ``pass_name="tolerance"`` and ``category="ROUNDING"``.
    7. Otherwise → stays residual (drift=0 belongs to exact pass; drift≥3
       is not a rounding error).

    Args:
        residual_ids: Ordered list of ``settlement_id`` strings that were
            *not* resolved by the exact pass.  Batches not listed here are
            never evaluated.
        batches:      Mapping from ``settlement_id`` to the list of
            :class:`~reconloop.io.loader.SettlementRow` objects in that batch.
        bank_index:   Mapping from UTR string to the unique
            :class:`~reconloop.io.loader.BankRow` for that UTR.  Duplicate UTRs must
            already have been excluded before this mapping is built (see
            :func:`matcher.exact.build_bank_index`).

    Returns:
        A 2-tuple ``(resolved, still_residual_settlement_ids)`` where:

        - ``resolved`` — :class:`~reconloop.matching.exact.BatchResolution` objects for
          every batch matched by the tolerance pass.  Each has
          ``pass_name="tolerance"`` and ``category="ROUNDING"``.
        - ``still_residual_settlement_ids`` — ``settlement_id`` strings for
          batches that could not be matched and should proceed to subsequent
          pipeline stages (refund tracer, state classifier, agent).
    """
    resolved: list[BatchResolution] = []
    still_residual: list[str] = []

    for settlement_id in residual_ids:
        rows = batches.get(settlement_id)
        if not rows:
            # No rows found for this id — keep it residual
            still_residual.append(settlement_id)
            continue

        # Step 2: net credit amount over the settled payment rows
        paid = settled_payment_rows(rows)
        net: int = sum(row.amount - row.fee - row.tax for row in paid)

        # Step 3: shared settlement_utr (all rows in a batch use the same value)
        settlement_utr: str | None = rows[0].settlement_utr
        if settlement_utr is None:
            still_residual.append(settlement_id)
            continue

        # Step 4: look up the bank row
        bank_row = bank_index.get(settlement_utr)
        if bank_row is None or not paid:
            still_residual.append(settlement_id)
            continue

        # Steps 5–7: check drift
        drift: int = abs(net - bank_row.credit_amount)
        if drift in _TOLERANCE_PAISE:
            resolved.append(
                BatchResolution(
                    settlement_id=settlement_id,
                    bank_utr=settlement_utr,
                    pass_name="tolerance",
                    rows=[row.entity_id for row in paid],
                    category="ROUNDING",
                )
            )
        else:
            still_residual.append(settlement_id)

    return resolved, still_residual
