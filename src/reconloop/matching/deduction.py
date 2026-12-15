"""Deduction pass for the ReconLoop deterministic matcher.

Runs after the exact and tolerance passes.  It closes batches whose bank
credit is short of the expected net by an amount that is exactly one
identifiable deduction: a fee (MDR) or tax (GST) charged a second time.

A shortfall is explained when it equals exactly one of:

- one settled payment row's ``fee``  → ``FEE_DEDUCTION``
- one settled payment row's ``tax``  → ``TAX_DEDUCTION``
- the batch's total ``fee``          → ``FEE_DEDUCTION``
- the batch's total ``tax``          → ``TAX_DEDUCTION``

Precision comes first: if the shortfall matches more than one distinct
explanation (for example a fee on one row and a tax on another), or none,
the batch stays residual for the downstream layers.  A bank credit *larger*
than the expected net is never explained here.
"""

from __future__ import annotations

from dataclasses import dataclass

from reconloop.io.loader import BankRow, SettlementRow
from reconloop.matching.exact import BatchResolution, settled_payment_rows


@dataclass(frozen=True)
class _Explanation:
    category: str
    note: str


def _explanations(paid: list[SettlementRow], shortfall: int) -> list[_Explanation]:
    """Every distinct deduction that equals *shortfall* exactly."""
    found: dict[tuple[str, str], _Explanation] = {}

    def add(category: str, key: str, note: str) -> None:
        found.setdefault((category, key), _Explanation(category, note))

    for row in paid:
        if row.fee == shortfall:
            add(
                "FEE_DEDUCTION",
                row.entity_id,
                f"fee of {row.entity_id} ({row.fee} paise) deducted twice",
            )
        if row.tax == shortfall:
            add(
                "TAX_DEDUCTION",
                row.entity_id,
                f"GST of {row.entity_id} ({row.tax} paise) deducted twice",
            )
    if len(paid) > 1:
        total_fee = sum(r.fee for r in paid)
        total_tax = sum(r.tax for r in paid)
        if total_fee == shortfall:
            add("FEE_DEDUCTION", "batch", f"batch fees ({total_fee} paise) deducted twice")
        if total_tax == shortfall:
            add("TAX_DEDUCTION", "batch", f"batch GST ({total_tax} paise) deducted twice")
    return list(found.values())


def run_deduction_pass(
    residual_ids: list[str],
    batches: dict[str, list[SettlementRow]],
    bank_index: dict[str, BankRow],
) -> tuple[list[BatchResolution], list[str]]:
    """Close residual batches whose shortfall is exactly one duplicated deduction.

    Args:
        residual_ids: ``settlement_id`` values left after the tolerance pass.
        batches:      Mapping from ``settlement_id`` to its rows.
        bank_index:   Unique-UTR index from :func:`~reconloop.matching.exact.build_bank_index`.

    Returns:
        ``(resolved, still_residual)``.  Each resolution has
        ``pass_name="deduction"``, ``category`` ``FEE_DEDUCTION`` or
        ``TAX_DEDUCTION``, and a ``note`` naming the duplicated deduction.
    """
    resolved: list[BatchResolution] = []
    still_residual: list[str] = []

    for settlement_id in residual_ids:
        rows = batches.get(settlement_id, [])
        paid = settled_payment_rows(rows)
        utr = rows[0].settlement_utr if rows else None
        bank_row = bank_index.get(utr) if utr is not None else None
        if bank_row is None or not paid:
            still_residual.append(settlement_id)
            continue

        shortfall = sum(r.amount - r.fee - r.tax for r in paid) - bank_row.credit_amount
        candidates = _explanations(paid, shortfall) if shortfall > 0 else []
        if len(candidates) != 1:
            still_residual.append(settlement_id)
            continue

        explanation = candidates[0]
        resolved.append(
            BatchResolution(
                settlement_id=settlement_id,
                bank_utr=bank_row.utr,
                pass_name="deduction",
                rows=[r.entity_id for r in paid],
                category=explanation.category,
                note=explanation.note,
            )
        )

    return resolved, still_residual
