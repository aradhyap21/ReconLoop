"""Synthetic data generator for ReconLoop.

Produces ``settlement_report.csv``, ``bank_statement.csv``, ``route_payouts.csv``
and ``ground_truth.json`` from a fixed random seed for reproducible testing.

Data model
----------
* Settlement periods are calendar weeks starting on Monday.  Period ``p`` covers
  ``BASE_DT + 7p`` … ``BASE_DT + 7p + 6`` days (``BASE_DT`` is a Monday).
* A settlement batch's bank credit is
  ``Σ(amount − fee − tax)`` over its **settled payment rows** only.  Rows that
  are on hold (open disputes) are not paid out, and refunds are never netted
  into the batch credit (see below).
* **Rounding drift** — three batches carry a ±1–2 paise discrepancy on the
  *bank* side, so the tolerance pass (not the exact pass) must close them.
* **Cross-period refunds** — each refund row (``type == "refund"``) is
  deducted by the bank in a later period via a separate adjustment row whose
  ``credit_amount`` is the negative refund amount.  One lands in period N+1,
  one in period N+2.
* **Disputed rows** — 3–5 % of rows have ``dispute_id`` set, ``on_hold=True``
  and no ``settled_at``; they are excluded from their batch's bank credit.
* **Null UTR** — one batch settles at the bank, but the report carries no UTR.
* **Truncated UTR** — one batch's report UTR is a 7-character prefix shared by
  two different bank UTRs (its own and another batch's), so it cannot be
  attributed safely.
* **Pending** — one batch created on the statement's last value date is not
  settled yet and has no bank credit.
* **Duplicated deduction** — one single-row batch whose bank credit is short
  by exactly its GST amount (tax deducted twice).  The deduction pass closes
  it as ``TAX_DEDUCTION``.

Cases only the agent layer can resolve (rules leave them unresolved):

* **UTR typo** — a two-row batch whose report UTR differs from the bank's UTR
  by one character; the amount is exact.  Ground truth: ``matched``.
* **UTR only in narration** — a two-row batch whose bank row carries the
  bank's own reference in ``utr``; the Razorpay UTR appears only in the
  narration.  Ground truth: ``matched``.
* **Short credit (decoy)** — a two-row batch with the right UTR, but the bank
  paid 0.3–1.5 % less and the gap is no fee or GST.  Ground truth:
  ``unexplained`` — the agent must not force a match.
* **Unexplained** — exactly one row with a non-null UTR that matches nothing.

Every ``ground_truth.json`` entry also carries a ``case`` tag naming its
scenario, so results can be broken down per scenario.

CLI usage::

    python -m reconloop.synthetic.generator --seed 42 --output-dir data/generated
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import string
import sys
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

IST = timezone(timedelta(hours=5, minutes=30))
"""India Standard Time (UTC+05:30)."""

METHODS = ["upi", "card", "netbanking", "wallet"]
METHOD_SETTLEMENT_DAYS = {"upi": 1, "card": 2, "netbanking": 2, "wallet": 1}

BASE_DT = datetime(2024, 1, 1, 0, 0, 0, tzinfo=IST)
"""Start of period 0 (2024-01-01 is a Monday)."""

PERIOD_DAYS = 7
"""Length of one settlement period in days (one calendar week)."""

UTR_LENGTH = 15
TRUNCATED_UTR_LENGTH = 7

_CASE_BY_KIND: dict[str, str] = {
    "regular": "exact",
    "null_utr": "null_utr",
    "truncated": "truncated_utr",
    "duplicate_gst": "duplicate_gst",
    "utr_typo": "utr_typo",
    "utr_in_narration": "utr_in_narration",
    "short_credit": "short_credit",
    "unexplained": "no_bank_match",
    "pending": "pending",
}
"""Ground-truth ``case`` tag for each batch kind (row-level tags override)."""


# ---------------------------------------------------------------------------
# Internal structures
# ---------------------------------------------------------------------------


@dataclass
class _Batch:
    """A settlement batch under construction."""

    settlement_id: str
    utr: str | None  # UTR shown in the settlement report
    period: int
    kind: str = "regular"  # see _CASE_BY_KIND
    bank_utr: str | None = None  # UTR the bank actually used (None → no bank credit)
    drift: int = 0
    rows: list[dict[str, Any]] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Helper utilities
# ---------------------------------------------------------------------------


def _rand_str(prefix: str, length: int = 8) -> str:
    """Generate a random upper-case alphanumeric string with a given prefix."""
    chars = string.ascii_uppercase + string.digits
    return prefix + "".join(random.choices(chars, k=length))


def _format_dt(dt: datetime) -> str:
    """Format a datetime as ``YYYY-MM-DDTHH:MM:SS+05:30`` (IST)."""
    return dt.astimezone(IST).strftime("%Y-%m-%dT%H:%M:%S+05:30")


def _random_amount_paise() -> int:
    """Return a random transaction amount in paise (₹100–₹10,000)."""
    return random.randint(10_000, 1_000_000)


def _compute_fee_tax(amount: int) -> tuple[int, int]:
    """Compute the MDR fee (2 %) and GST (18 % of fee) in paise."""
    fee = int(amount * 0.02)
    tax = int(fee * 0.18)
    return fee, tax


def _random_time_in_period(period: int) -> datetime:
    """Return a random timestamp inside settlement period *period*."""
    return BASE_DT + timedelta(
        days=period * PERIOD_DAYS + random.randint(0, PERIOD_DAYS - 1),
        hours=random.randint(0, 23),
        minutes=random.randint(0, 59),
        seconds=random.randint(0, 59),
    )


def _payment_row(batch: _Batch, created_at: datetime | None = None) -> dict[str, Any]:
    """Create a settled payment row belonging to *batch*."""
    amount = _random_amount_paise()
    fee, tax = _compute_fee_tax(amount)
    method = random.choice(METHODS)
    created = created_at if created_at is not None else _random_time_in_period(batch.period)
    settled_at = created + timedelta(days=METHOD_SETTLEMENT_DAYS[method])
    return {
        "entity_id": _rand_str("pay_", 14),
        "type": "payment",
        "order_id": _rand_str("order_", 12),
        "order_receipt": _rand_str("rcpt_", 10),
        "method": method,
        "amount": amount,
        "fee": fee,
        "tax": tax,
        "credit_type": "default",
        "settlement_id": batch.settlement_id,
        "settlement_utr": batch.utr,
        "on_hold": False,
        "settled": True,
        "dispute_id": None,
        "created_at": created,
        "settled_at": settled_at,
        "description": "",
        "_gt": None,
    }


def _net(row: dict[str, Any]) -> int:
    """Net settlement value of a row in paise."""
    return int(row["amount"]) - int(row["fee"]) - int(row["tax"])


def _is_settled_payment(row: dict[str, Any]) -> bool:
    """True if the row is a payment that was actually paid out."""
    return row["type"] == "payment" and not row["on_hold"]


# ---------------------------------------------------------------------------
# Core generation logic
# ---------------------------------------------------------------------------


def generate(seed: int, output_dir: Path) -> None:
    """Generate synthetic reconciliation data files into *output_dir*.

    Produces ``settlement_report.csv`` (150–300 rows, all 17 fields),
    ``bank_statement.csv``, ``route_payouts.csv`` and ``ground_truth.json``.
    The same seed always yields byte-identical files.

    Args:
        seed: Integer seed in ``[0, 2^32-1]``.
        output_dir: Directory to write all output files (created if absent).

    Raises:
        ValueError: If *seed* is outside ``[0, 2^32-1]``.
    """
    if not (0 <= seed <= 2**32 - 1):
        raise ValueError(f"Seed must be in [0, 2^32-1], got {seed}")

    output_dir.mkdir(parents=True, exist_ok=True)
    random.seed(seed)
    np.random.seed(seed)

    used_ids: set[str] = set()

    def unique(prefix: str, length: int) -> str:
        while True:
            value = _rand_str(prefix, length)
            if value not in used_ids:
                used_ids.add(value)
                return value

    # -----------------------------------------------------------------
    # Phase 1 — regular batches (periods 0, 1, 2)
    # -----------------------------------------------------------------
    num_regular_rows = random.randint(136, 279)
    batches: list[_Batch] = []
    remaining = num_regular_rows
    while remaining > 0:
        size = min(remaining, random.randint(3, 8))
        if remaining - size in (1, 2):  # avoid a tiny trailing batch
            size = remaining
        utr = unique("UTR", UTR_LENGTH - 3)
        batch = _Batch(
            settlement_id=unique("batch_", 10),
            utr=utr,
            bank_utr=utr,
            period=len(batches) % 3,
        )
        batch.rows = [_payment_row(batch) for _ in range(size)]
        batches.append(batch)
        remaining -= size

    # -----------------------------------------------------------------
    # Phase 2 — special batches
    # -----------------------------------------------------------------
    null_batch = _Batch(unique("batch_null_", 8), None, random.randint(0, 2), "null_utr")
    null_batch.bank_utr = unique("UTR", UTR_LENGTH - 3)
    null_batch.rows = [_payment_row(null_batch) for _ in range(random.randint(1, 2))]

    prefix = batches[0].utr[:TRUNCATED_UTR_LENGTH]  # type: ignore[index]
    trunc_full_utr = prefix + _rand_str("", UTR_LENGTH - TRUNCATED_UTR_LENGTH)
    while trunc_full_utr in used_ids:
        trunc_full_utr = prefix + _rand_str("", UTR_LENGTH - TRUNCATED_UTR_LENGTH)
    used_ids.add(trunc_full_utr)
    trunc_batch = _Batch(unique("batch_trunc_", 8), prefix, random.randint(0, 2), "truncated")
    trunc_batch.bank_utr = trunc_full_utr
    trunc_batch.rows = [_payment_row(trunc_batch)]

    gst_utr = unique("UTR", UTR_LENGTH - 3)
    gst_batch = _Batch(unique("batch_", 10), gst_utr, random.randint(0, 2), "duplicate_gst")
    gst_batch.bank_utr = gst_utr
    gst_batch.rows = [_payment_row(gst_batch)]

    def same_day_batch(kind: str, report_utr: str, bank_utr: str) -> _Batch:
        """A two-row batch created on one day, so its credit is within ±3 days."""
        batch = _Batch(unique("batch_", 10), report_utr, random.randint(0, 2), kind)
        batch.bank_utr = bank_utr
        day = _random_time_in_period(batch.period)
        batch.rows = [
            _payment_row(
                batch,
                created_at=day.replace(hour=random.randint(0, 23), minute=random.randint(0, 59)),
            )
            for _ in range(2)
        ]
        return batch

    # UTR typo: one character of the bank UTR is mistyped in the report
    typo_bank_utr = unique("UTR", UTR_LENGTH - 3)
    pos = random.randint(3, UTR_LENGTH - 1)
    chars = string.ascii_uppercase + string.digits
    typo_utr = typo_bank_utr
    while typo_utr == typo_bank_utr or typo_utr in used_ids:
        typo_utr = typo_bank_utr[:pos] + random.choice(chars) + typo_bank_utr[pos + 1 :]
    used_ids.add(typo_utr)
    typo_batch = same_day_batch("utr_typo", typo_utr, typo_bank_utr)

    # UTR only in narration: the bank's utr column holds its own reference
    narration_batch = same_day_batch(
        "utr_in_narration", unique("UTR", UTR_LENGTH - 3), unique("BNKREF", UTR_LENGTH - 6)
    )

    # Short credit decoy: right UTR, unexplained shortfall
    short_utr = unique("UTR", UTR_LENGTH - 3)
    short_batch = same_day_batch("short_credit", short_utr, short_utr)

    unexp_batch = _Batch(
        unique("batch_unexp_", 8),
        unique("UTR", UTR_LENGTH - 3),
        random.randint(0, 1),
        "unexplained",
    )
    unexp_batch.rows = [_payment_row(unexp_batch)]

    # -----------------------------------------------------------------
    # Phase 3 — rounding drift (bank side, 3 batches)
    # -----------------------------------------------------------------
    order = list(range(len(batches)))
    random.shuffle(order)
    for idx in order[:3]:
        batches[idx].drift = random.choice([-2, -1, 1, 2])

    # -----------------------------------------------------------------
    # Phase 4 — cross-period refunds and disputes (one special row per batch)
    # -----------------------------------------------------------------
    eligible = [b for b in batches if len(b.rows) >= 3]
    random.shuffle(eligible)
    p0 = [b for b in eligible if b.period == 0]
    p1 = [b for b in eligible if b.period == 1]
    refund_plan = [(p0.pop(0), 1), (p1.pop(0), 2)]  # (batch, period offset)
    refund_batches = {b.settlement_id for b, _ in refund_plan}

    refund_adjustments: list[dict[str, Any]] = []
    used_refund_amounts: set[int] = set()
    for batch, offset in refund_plan:
        amount = random.randint(5_000, 200_000)
        while amount in used_refund_amounts:
            amount = random.randint(5_000, 200_000)
        used_refund_amounts.add(amount)
        row = _payment_row(batch)
        adj_utr = unique("RFND", UTR_LENGTH - 4)
        value_day = (
            BASE_DT
            + timedelta(
                days=(batch.period + offset) * PERIOD_DAYS + random.randint(0, PERIOD_DAYS - 1)
            )
        ).date()
        row.update(
            {
                "entity_id": unique("rfnd_", 14),
                "type": "refund",
                "amount": amount,
                "fee": 0,
                "tax": 0,
                "settled_at": datetime(
                    value_day.year, value_day.month, value_day.day, 10, 0, 0, tzinfo=IST
                ),
                "_gt": ("matched", adj_utr),
                "_case": "cross_period_refund",
            }
        )
        batch.rows.append(row)
        refund_adjustments.append(
            {
                "value_date": value_day,
                "narration": "RAZORPAY REFUND ADJ",
                "utr": adj_utr,
                "credit_amount": -amount,
            }
        )

    agent_batches = [typo_batch, narration_batch, short_batch]
    total_rows = (
        sum(len(b.rows) for b in batches)
        + len(null_batch.rows)
        + 1
        + 1
        + 1  # truncated, duplicate GST, unexplained
        + sum(len(b.rows) for b in agent_batches)
    )
    pending_size = random.randint(2, 3)
    total_rows += pending_size
    disputed_count = min(
        max(math.ceil(total_rows * 0.03), round(total_rows * 0.04)),
        math.floor(total_rows * 0.05),
    )
    dispute_pool = [
        b for b in eligible if b.period in (0, 1) and b.settlement_id not in refund_batches
    ]
    for batch in dispute_pool[:disputed_count]:
        row = random.choice([r for r in batch.rows if r["type"] == "payment"])
        row.update(
            {
                "on_hold": True,
                "settled": False,
                "settled_at": None,
                "dispute_id": unique("disp_", 10),
                "_gt": ("disputed", None),
                "_case": "disputed",
            }
        )

    # -----------------------------------------------------------------
    # Phase 5 — bank credits
    # -----------------------------------------------------------------
    bank_rows: list[dict[str, Any]] = []
    credit_batches = [*batches, null_batch, trunc_batch, gst_batch, *agent_batches]
    for batch in credit_batches:
        paid = [r for r in batch.rows if _is_settled_payment(r)]
        net = sum(_net(r) for r in paid)
        credit = net + batch.drift
        narration = f"NEFT CR {batch.bank_utr} RAZORPAY SETTLEMENT"
        if batch.kind == "duplicate_gst":
            credit -= int(paid[0]["tax"])  # GST deducted a second time
        elif batch.kind == "utr_in_narration":
            narration = f"NEFT CR BNK INWARD RAZORPAY SETTLEMENT REF {batch.utr}"
        elif batch.kind == "short_credit":
            explained = {int(r["fee"]) for r in paid} | {int(r["tax"]) for r in paid}
            explained |= {sum(int(r["fee"]) for r in paid), sum(int(r["tax"]) for r in paid)}
            gap = 0
            while gap <= 2 or gap in explained:
                gap = random.randint(int(net * 0.003), int(net * 0.015))
            credit -= gap
        value_day = max(r["settled_at"] for r in paid).date()
        bank_rows.append(
            {
                "value_date": value_day,
                "narration": narration,
                "utr": batch.bank_utr,
                "credit_amount": credit,
            }
        )
    bank_rows.extend(refund_adjustments)

    # The unexplained row must not resemble any bank credit (±5 %, ±4 days).
    unexp_row = unexp_batch.rows[0]
    while any(
        abs(br["credit_amount"] - _net(unexp_row)) <= 0.05 * _net(unexp_row)
        and abs((br["value_date"] - unexp_row["created_at"].date()).days) <= 4
        for br in bank_rows
    ):
        amount = _random_amount_paise()
        unexp_row["amount"] = amount
        unexp_row["fee"], unexp_row["tax"] = _compute_fee_tax(amount)

    statement_end: date = max(br["value_date"] for br in bank_rows)

    # -----------------------------------------------------------------
    # Phase 6 — pending batch (created on the statement's last day)
    # -----------------------------------------------------------------
    pending_period = (statement_end - BASE_DT.date()).days // PERIOD_DAYS
    pending_batch = _Batch(unique("batch_pend_", 8), None, pending_period, "pending")
    for _ in range(pending_size):
        created = datetime(
            statement_end.year,
            statement_end.month,
            statement_end.day,
            random.randint(0, 22),
            random.randint(0, 59),
            0,
            tzinfo=IST,
        )
        row = _payment_row(pending_batch, created_at=created)
        row.update({"settled": False, "settled_at": None, "_gt": ("pending", None)})
        pending_batch.rows.append(row)

    # -----------------------------------------------------------------
    # Phase 7 — ground truth
    # -----------------------------------------------------------------
    special_gt: dict[str, tuple[str, str | None]] = {
        "null_utr": ("data_insufficient", None),
        "truncated": ("data_insufficient", None),
        "unexplained": ("unexplained", None),
        "short_credit": ("unexplained", None),
        "pending": ("pending", None),
    }
    drift_ids = {b.settlement_id for b in batches if b.drift}
    all_batches = [
        *batches,
        null_batch,
        trunc_batch,
        gst_batch,
        *agent_batches,
        unexp_batch,
        pending_batch,
    ]
    all_rows: list[dict[str, Any]] = []
    ground_truth: dict[str, dict[str, Any]] = {}
    for batch in all_batches:
        for row in batch.rows:
            outcome: tuple[str, str | None]
            if row["_gt"] is not None:
                outcome = row["_gt"]
            elif batch.kind in special_gt:
                outcome = special_gt[batch.kind]
            else:
                outcome = ("matched", batch.bank_utr)
            case = row.get("_case") or (
                "rounding" if batch.settlement_id in drift_ids else _CASE_BY_KIND[batch.kind]
            )
            ground_truth[row["entity_id"]] = {
                "resolution": outcome[0],
                "bank_utr": outcome[1],
                "case": case,
            }
            row["description"] = f"{row['type'].capitalize()} {row['order_id']}"
            all_rows.append(row)

    # -----------------------------------------------------------------
    # Phase 8 — write files
    # -----------------------------------------------------------------
    settlement_fieldnames = [
        "entity_id",
        "type",
        "order_id",
        "order_receipt",
        "method",
        "amount",
        "fee",
        "tax",
        "credit_type",
        "settlement_id",
        "settlement_utr",
        "on_hold",
        "settled",
        "dispute_id",
        "created_at",
        "settled_at",
        "description",
    ]
    with open(output_dir / "settlement_report.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=settlement_fieldnames)
        writer.writeheader()
        for row in all_rows:
            writer.writerow(
                {
                    **{k: row[k] for k in settlement_fieldnames},
                    "settlement_utr": row["settlement_utr"] or "",
                    "on_hold": str(row["on_hold"]).lower(),
                    "settled": str(row["settled"]).lower(),
                    "dispute_id": row["dispute_id"] or "",
                    "created_at": _format_dt(row["created_at"]),
                    "settled_at": _format_dt(row["settled_at"]) if row["settled_at"] else "",
                }
            )

    bank_rows.sort(key=lambda br: (br["value_date"], br["utr"]))
    with open(output_dir / "bank_statement.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["value_date", "narration", "utr", "credit_amount"])
        writer.writeheader()
        for br in bank_rows:
            writer.writerow({**br, "value_date": br["value_date"].isoformat()})

    route_fieldnames = [
        "payout_id",
        "settlement_id",
        "linked_account_id",
        "amount",
        "status",
        "created_at",
    ]
    with open(output_dir / "route_payouts.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=route_fieldnames)
        writer.writeheader()
        for batch in batches[:10]:
            writer.writerow(
                {
                    "payout_id": unique("pout_", 12),
                    "settlement_id": batch.settlement_id,
                    "linked_account_id": unique("acc_", 10),
                    "amount": sum(r["amount"] for r in batch.rows if r["type"] == "payment"),
                    "status": "processed",
                    "created_at": _format_dt(batch.rows[0]["created_at"]),
                }
            )

    with open(output_dir / "ground_truth.json", "w", encoding="utf-8") as f:
        json.dump(ground_truth, f, indent=2, ensure_ascii=False)


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the data generator."""
    parser = argparse.ArgumentParser(
        description="Generate synthetic settlement data for ReconLoop."
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed N in [0, 2^32-1] for reproducible generation.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/generated"),
        help="Directory to write output files into.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for the data generator.

    Returns:
        Exit code (0 on success, 1 on error).
    """
    args = _parse_args(argv)
    try:
        generate(seed=args.seed, output_dir=args.output_dir)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    print(f"Generated data in {args.output_dir} (seed={args.seed})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
