"""Exact-match pass for the ReconLoop deterministic matcher.

This module implements the first matching stage of the pipeline:

1. A duplicate-UTR pre-pass scans all :class:`~reconloop.io.loader.BankRow` objects
   and flags any UTR that appears more than once.  Batches whose
   ``settlement_utr`` matches a duplicate UTR are immediately recorded as
   ``DATA_INSUFFICIENT`` and are excluded from the bank index.

2. :func:`build_bank_index` constructs a ``UTR → BankRow`` lookup dict from
   the subset of bank rows whose UTR appeared exactly once.

3. :func:`run_exact_pass` iterates over every settlement batch, computes the
   net credit amount (``Σ amount − fee − tax``), and checks whether the
   corresponding bank row has an identical ``credit_amount``.  Matching
   batches produce a :class:`BatchResolution`; all others fall through to the
   residual list for subsequent passes.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Literal

from reconloop.io.loader import BankRow, SettlementRow

# ---------------------------------------------------------------------------
# Public dataclasses
# ---------------------------------------------------------------------------


@dataclass
class BatchResolution:
    """The result of resolving a single settlement batch.

    Attributes:
        settlement_id: The batch identifier shared by all rows in the batch.
        bank_utr:      The UTR of the matched :class:`~reconloop.io.loader.BankRow`.
        pass_name:     Which pass produced the resolution — ``"exact"``,
                       ``"tolerance"`` or ``"deduction"``.
        rows:          Ordered list of ``entity_id`` strings belonging to
                       this batch.
        category:      Optional resolution category code, e.g. ``"ROUNDING"``
                       for the tolerance pass.  Defaults to ``None`` for the
                       exact pass (no special category needed).
        note:          Optional detail for the rationale (the deduction pass
                       names the duplicated fee or tax here).
    """

    settlement_id: str
    bank_utr: str
    pass_name: Literal["exact", "tolerance", "deduction"]
    rows: list[str] = field(default_factory=list)
    category: str | None = None
    note: str | None = None


# ---------------------------------------------------------------------------
# Helper: build bank index
# ---------------------------------------------------------------------------


def settled_payment_rows(rows: list[SettlementRow]) -> list[SettlementRow]:
    """Return the rows of a batch that contribute to its bank credit.

    A batch's bank credit covers only *settled payments*: rows with
    ``type == "payment"`` that are not ``on_hold``.  On-hold rows (open
    disputes) are not paid out, and refunds are deducted by the bank through
    separate adjustment rows that the refund tracer handles.

    Args:
        rows: All rows of one settlement batch.

    Returns:
        The subset of *rows* that make up the batch's net credit.
    """
    return [row for row in rows if row.type != "refund" and not row.on_hold]


def build_bank_index(
    bank_rows: list[BankRow],
) -> tuple[dict[str, BankRow], set[str]]:
    """Build a UTR→BankRow index, excluding duplicate UTRs.

    Scans *bank_rows* for duplicate ``utr`` values.  Any UTR that appears
    more than once is added to *duplicate_utrs* and **excluded** from the
    returned index.  This ensures that ambiguous bank entries cannot silently
    produce incorrect matches.

    Args:
        bank_rows: All rows loaded from ``bank_statement.csv``.

    Returns:
        A 2-tuple ``(bank_index, duplicate_utrs)`` where:

        - ``bank_index`` maps each unique UTR string to its single
          :class:`~reconloop.io.loader.BankRow`.
        - ``duplicate_utrs`` is the set of UTR strings that appeared more
          than once and were therefore excluded from the index.
    """
    utr_counts: Counter[str] = Counter(row.utr for row in bank_rows)

    duplicate_utrs: set[str] = {utr for utr, count in utr_counts.items() if count > 1}

    bank_index: dict[str, BankRow] = {
        row.utr: row for row in bank_rows if row.utr not in duplicate_utrs
    }

    return bank_index, duplicate_utrs


# ---------------------------------------------------------------------------
# Main exact-pass function
# ---------------------------------------------------------------------------


def run_exact_pass(
    batches: dict[str, list[SettlementRow]],
    bank_index: dict[str, BankRow],
    duplicate_utrs: set[str],
) -> tuple[list[BatchResolution], list[str], list[str]]:
    """Exact UTR + exact amount match.

    Iterates over every settlement batch and attempts to find a bank row whose
    UTR matches the batch's ``settlement_utr`` *and* whose ``credit_amount``
    equals the batch's net total exactly.

    **Algorithm:**

    1. For each batch compute ``net = Σ(amount − fee − tax)`` across its
       settled payment rows (see :func:`settled_payment_rows`).  Batches with
       no settled payment rows go to residual.
    2. Retrieve ``settlement_utr`` from any row in the batch (all rows in a
       batch share the same UTR).
    3. If ``settlement_utr`` is ``None`` → add *settlement_id* to residual.
    4. If ``settlement_utr`` is in *duplicate_utrs* → add all ``entity_id``
       values for the batch to *data_insufficient_entity_ids*.
    5. Look up ``bank_index[settlement_utr]``; if absent → add to residual.
    6. If ``bank_row.credit_amount == net`` → create a
       :class:`BatchResolution` with ``pass_name="exact"`` and add to
       *resolved*.
    7. Otherwise → add to residual.

    Args:
        batches:       Mapping from ``settlement_id`` to the list of
                       :class:`~reconloop.io.loader.SettlementRow` objects in that
                       batch.
        bank_index:    Mapping from UTR string to the unique
                       :class:`~reconloop.io.loader.BankRow` for that UTR.  Duplicate
                       UTRs must already have been excluded (see
                       :func:`build_bank_index`).
        duplicate_utrs: Set of UTR strings that appeared more than once in the
                        bank statement.  Any batch whose ``settlement_utr``
                        matches an entry here is flagged as
                        ``DATA_INSUFFICIENT`` rather than placed in residual.

    Returns:
        A 3-tuple ``(resolved, residual_settlement_ids,
        data_insufficient_entity_ids)`` where:

        - ``resolved`` — :class:`BatchResolution` objects for every batch
          matched by the exact pass.
        - ``residual_settlement_ids`` — ``settlement_id`` strings for batches
          that could not be matched and should proceed to the next pass.
        - ``data_insufficient_entity_ids`` — ``entity_id`` strings for every
          row belonging to a batch that references a duplicate UTR.
    """
    resolved: list[BatchResolution] = []
    residual_settlement_ids: list[str] = []
    data_insufficient_entity_ids: list[str] = []

    for settlement_id, rows in batches.items():
        # Step 1: compute net credit amount over the settled payment rows
        paid = settled_payment_rows(rows)
        net: int = sum(row.amount - row.fee - row.tax for row in paid)

        # Step 2: retrieve the shared settlement_utr (all rows share the same one)
        settlement_utr: str | None = rows[0].settlement_utr if rows else None

        # Step 3: null UTR → residual
        if settlement_utr is None:
            residual_settlement_ids.append(settlement_id)
            continue

        # Step 4: duplicate UTR → DATA_INSUFFICIENT
        if settlement_utr in duplicate_utrs:
            data_insufficient_entity_ids.extend(row.entity_id for row in rows)
            continue

        # Step 5: UTR absent from bank index (or nothing paid out) → residual
        bank_row = bank_index.get(settlement_utr)
        if bank_row is None or not paid:
            residual_settlement_ids.append(settlement_id)
            continue

        # Step 6: exact amount match → resolved
        if bank_row.credit_amount == net:
            resolved.append(
                BatchResolution(
                    settlement_id=settlement_id,
                    bank_utr=settlement_utr,
                    pass_name="exact",
                    rows=[row.entity_id for row in paid],
                )
            )
            continue

        # Step 7: amount mismatch → residual for tolerance pass
        residual_settlement_ids.append(settlement_id)

    return resolved, residual_settlement_ids, data_insufficient_entity_ids
