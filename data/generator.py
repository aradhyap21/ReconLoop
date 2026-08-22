"""Synthetic data generator for ReconLoop.

Produces settlement_report.csv, bank_statement.csv, route_payouts.csv,
and ground_truth.json from a fixed random seed for reproducible testing.

CLI usage:
    python -m data.generator --seed 42 --output-dir data/generated
"""

import argparse
import csv
import json
import random
import string
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# India Standard Time offset: UTC+05:30
IST = timezone(timedelta(hours=5, minutes=30))

# Settlement methods and their T+ settlement windows (in days)
METHODS = ["upi", "card", "netbanking", "wallet"]
METHOD_SETTLEMENT_DAYS = {"upi": 1, "card": 2, "netbanking": 2, "wallet": 1}

# Credit types
CREDIT_TYPES = ["default"]

# Dispute reasons
DISPUTE_REASONS = ["chargeback", "fraud", "customer_dispute"]

# Base datetime for generated data (2024-01-01 00:00:00 IST)
BASE_DT = datetime(2024, 1, 1, 0, 0, 0, tzinfo=IST)

# Settlement periods (each ~7 days apart for cross-period refund testing)
PERIOD_DAYS = 7


# ---------------------------------------------------------------------------
# Helper utilities
# ---------------------------------------------------------------------------


def _rand_str(prefix: str, length: int = 8) -> str:
    """Generate a random alphanumeric string with a given prefix."""
    chars = string.ascii_uppercase + string.digits
    suffix = "".join(random.choices(chars, k=length))
    return f"{prefix}{suffix}"


def _format_dt(dt: datetime) -> str:
    """Format a datetime as YYYY-MM-DDTHH:MM:SS+HH:MM (IST)."""
    # Ensure timezone-aware in IST
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=IST)
    elif dt.tzinfo != IST:
        dt = dt.astimezone(IST)
    # Python isoformat produces +05:30 correctly for IST offset
    return dt.strftime("%Y-%m-%dT%H:%M:%S+05:30")


def _random_amount_paise() -> int:
    """Return a random transaction amount in paise (₹100–₹10000)."""
    return random.randint(10_000, 1_000_000)


def _compute_fee_tax(amount: int) -> tuple[int, int]:
    """Compute MDR fee (~2%) and GST (18% of fee) in paise, exact."""
    fee = int(amount * 0.02)
    tax = int(fee * 0.18)
    return fee, tax


def _apply_rounding_drift(fee: int, tax: int) -> tuple[int, int]:
    """Apply ±1–2 paise rounding drift to fee or tax."""
    drift = random.choice([-2, -1, 1, 2])
    # Randomly drift either fee or tax
    if random.random() < 0.5:
        fee = max(0, fee + drift)
    else:
        tax = max(0, tax + drift)
    return fee, tax


def _settlement_window_deadline(created_at: datetime, method: str) -> datetime:
    """Compute the settlement deadline for a method (T+N business days).

    Weekend days extend the window by one business day each.
    For simplicity: add settlement_days calendar days, then push past any
    weekend days encountered (Saturday/Sunday add +1 each).
    """
    days = METHOD_SETTLEMENT_DAYS.get(method, 1)
    deadline = created_at + timedelta(days=days)
    # Extend for weekends in the window
    current = created_at
    extra = 0
    for _ in range(days):
        current += timedelta(days=1)
        if current.weekday() >= 5:  # Saturday=5, Sunday=6
            extra += 1
    deadline += timedelta(days=extra)
    return deadline


# ---------------------------------------------------------------------------
# Core generation logic
# ---------------------------------------------------------------------------


def generate(seed: int, output_dir: Path) -> None:
    """Generate synthetic reconciliation data files into output_dir.

    Produces:
    - settlement_report.csv  (150–300 rows, all 17 fields)
    - bank_statement.csv     (one row per settlement batch)
    - route_payouts.csv      (linked-account payout stubs)
    - ground_truth.json      (resolution keyed by entity_id)

    Args:
        seed: Integer seed in [0, 2^32-1] for reproducible generation.
        output_dir: Directory to write all output files (created if absent).

    Raises:
        ValueError: If seed is outside [0, 2^32-1].
    """
    if not (0 <= seed <= 2**32 - 1):
        raise ValueError(f"Seed must be in [0, 2^32-1], got {seed}")

    output_dir.mkdir(parents=True, exist_ok=True)

    # Seed both RNGs for full reproducibility
    random.seed(seed)
    np.random.seed(seed)

    # -----------------------------------------------------------------
    # Phase 1 — decide row count and settlement batches
    # -----------------------------------------------------------------
    # Three special singleton rows are appended at the end:
    #   - null_utr_batch (1 row)
    #   - truncated_collision_batch (1 row)
    #   - unexplained_batch (1 row)
    # So the regular row count must be in [147, 297] to keep the total
    # in the [150, 300] window required by the spec.
    num_rows = random.randint(147, 297)

    # We'll group rows into settlement batches of 3–8 rows each.
    # Reserve slots for mandatory special rows (see below).
    # Special rows: ≥3 rounding drift, ≥2 cross-period refund,
    #   3–5% disputed, ≥1 null UTR, 1 truncated-UTR collision, 1 unexplained

    # Compute disputed count: 3–5% of total rows
    disputed_count = max(1, random.randint(
        int(num_rows * 0.03), int(num_rows * 0.05)
    ))

    # Assign row indices to special categories
    all_indices = list(range(num_rows))
    random.shuffle(all_indices)

    rounding_drift_indices = set(all_indices[:3])           # ≥3
    cross_period_indices = set(all_indices[3:5])            # ≥2
    disputed_indices = set(all_indices[5: 5 + disputed_count])
    null_utr_index = all_indices[5 + disputed_count]        # ≥1 null UTR

    # The truncated-UTR collision row will be a separate batch entirely.
    # The unexplained variance row will also be a separate batch.
    # These don't overlap with the indices above (they're appended at the end).
    truncated_collision_idx = num_rows       # appended
    unexplained_idx = num_rows + 1           # appended
    total_rows = num_rows + 2                # including special rows

    # -----------------------------------------------------------------
    # Phase 2 — generate settlement IDs and periods
    # -----------------------------------------------------------------
    # Assign rows to batches; each batch gets a unique settlement_id and a UTR.
    # Batches have 3–8 rows each (except special singleton batches).

    batches: list[dict[str, Any]] = []
    regular_batch_size = []
    remaining = num_rows

    while remaining > 0:
        size = min(remaining, random.randint(3, 8))
        regular_batch_size.append(size)
        remaining -= size

    # Assign period offset (0, 1, 2) — cross-period refunds land in N+1 or N+2
    num_batches = len(regular_batch_size)
    for i, size in enumerate(regular_batch_size):
        period = i % 3  # cycle through 3 periods
        sid = _rand_str("batch_", 10)
        utr = _rand_str("UTR", 12)
        batches.append({
            "settlement_id": sid,
            "utr": utr,
            "period": period,
            "size": size,
        })

    # Special batch: null UTR (≥1 batch where all UTRs are null)
    null_utr_batch = {
        "settlement_id": _rand_str("batch_null_", 8),
        "utr": None,
        "period": 0,
        "size": 1,  # the single null_utr_index row
    }

    # Special batch: truncated-UTR collision
    # UTR is a proper prefix of another batch's UTR, ≥8 chars shorter
    source_utr = batches[0]["utr"]  # borrow from first batch for collision
    # Make truncated = first 4 chars of source_utr (ensures it's ≥8 chars shorter for long UTRs)
    truncated_utr = source_utr[:4]
    truncated_collision_batch = {
        "settlement_id": _rand_str("batch_trunc_", 8),
        "utr": truncated_utr,
        "period": 0,
        "size": 1,
    }

    # Special batch: genuinely unexplained variance
    # Has a valid non-null UTR but intentionally won't appear in bank statement
    unexplained_utr = _rand_str("UTR_unexp_", 10)
    unexplained_batch = {
        "settlement_id": _rand_str("batch_unexp_", 8),
        "utr": unexplained_utr,
        "period": 0,
        "size": 1,
    }

    all_batches = batches + [null_utr_batch, truncated_collision_batch, unexplained_batch]

    # -----------------------------------------------------------------
    # Phase 3 — generate individual rows
    # -----------------------------------------------------------------
    rows: list[dict[str, Any]] = []
    row_index = 0

    # Flatten batches into row assignments
    row_batch_map: list[dict[str, Any]] = []
    for b in all_batches:
        for _ in range(b["size"]):
            row_batch_map.append(b)

    # Also add the three special single-row batches
    row_batch_map.append(null_utr_batch)    # the null_utr_index row
    row_batch_map.append(truncated_collision_batch)
    row_batch_map.append(unexplained_batch)

    # Rebuild: iterate all_batches properly with correct indices
    # Reset and rebuild row list from scratch
    rows = []
    entity_rows: list[dict[str, Any]] = []

    row_cursor = 0
    batch_row_indices: dict[str, list[int]] = {}  # settlement_id → list of row indices

    for b in all_batches:
        sid = b["settlement_id"]
        batch_row_indices[sid] = []
        for _ in range(b["size"]):
            batch_row_indices[sid].append(row_cursor)
            row_cursor += 1

    # Now generate actual row data
    total_rows_actual = row_cursor

    # Re-randomize special index assignments to fit actual total
    all_idx = list(range(total_rows_actual))
    random.shuffle(all_idx)

    # Re-assign special categories using first available normal-batch rows
    # (excluding indices from special batches)
    special_batch_sids = {
        null_utr_batch["settlement_id"],
        truncated_collision_batch["settlement_id"],
        unexplained_batch["settlement_id"],
    }

    normal_indices = []
    for b in batches:  # only regular batches
        normal_indices.extend(batch_row_indices[b["settlement_id"]])

    random.shuffle(normal_indices)
    rounding_drift_set = set(normal_indices[:3])
    cross_period_set = set(normal_indices[3:5])

    disputed_count_actual = max(1, int(len(normal_indices) * 0.04))
    disputed_set = set(normal_indices[5: 5 + disputed_count_actual])

    # Build index → batch lookup
    index_to_batch: dict[int, dict[str, Any]] = {}
    for b in all_batches:
        for idx in batch_row_indices[b["settlement_id"]]:
            index_to_batch[idx] = b

    # Generate each row
    for i in range(total_rows_actual):
        b = index_to_batch[i]
        sid = b["settlement_id"]
        period = b["period"]

        entity_id: str
        row_type: str

        # Determine if cross-period refund row
        if i in cross_period_set:
            entity_id = _rand_str("rfnd_", 14)
            row_type = "refund"
        else:
            entity_id = _rand_str("pay_", 14)
            row_type = "payment"

        method = random.choice(METHODS)
        order_id = _rand_str("order_", 12)
        order_receipt = _rand_str("rcpt_", 10)

        amount = _random_amount_paise()
        fee, tax = _compute_fee_tax(amount)

        # Apply rounding drift if this row is in the drift set
        if i in rounding_drift_set:
            fee, tax = _apply_rounding_drift(fee, tax)

        credit_type = "default"

        # settlement_utr: None for null_utr_batch rows
        if sid == null_utr_batch["settlement_id"]:
            settlement_utr = None
        elif sid == truncated_collision_batch["settlement_id"]:
            settlement_utr = b["utr"]  # truncated UTR
        else:
            settlement_utr = b["utr"]

        on_hold = False
        settled = True
        dispute_id = None

        # Disputed rows
        if i in disputed_set:
            on_hold = True
            settled = False
            dispute_id = _rand_str("disp_", 10)

        # Timestamps
        # created_at: within the settlement period
        period_offset_days = period * PERIOD_DAYS
        created_at = BASE_DT + timedelta(
            days=period_offset_days + random.randint(0, PERIOD_DAYS - 1),
            hours=random.randint(0, 23),
            minutes=random.randint(0, 59),
            seconds=random.randint(0, 59),
        )

        # settled_at: T+settlement_days after created_at (or None if on_hold)
        if on_hold or not settled:
            settled_at = None
        else:
            settlement_days = METHOD_SETTLEMENT_DAYS.get(method, 1)
            settled_at = created_at + timedelta(days=settlement_days)

        description = f"Settlement for {entity_id}"

        row: dict[str, Any] = {
            "entity_id": entity_id,
            "type": row_type,
            "order_id": order_id,
            "order_receipt": order_receipt,
            "method": method,
            "amount": amount,
            "fee": fee,
            "tax": tax,
            "credit_type": credit_type,
            "settlement_id": sid,
            "settlement_utr": settlement_utr,
            "on_hold": on_hold,
            "settled": settled,
            "dispute_id": dispute_id,
            "created_at": created_at,
            "settled_at": settled_at,
            "description": description,
            # Internal metadata (not written to CSV)
            "_period": period,
            "_is_rounding_drift": i in rounding_drift_set,
            "_is_cross_period": i in cross_period_set,
            "_is_disputed": i in disputed_set,
            "_batch": b,
        }
        rows.append(row)

    # -----------------------------------------------------------------
    # Phase 4 — compute bank statement credit amounts
    # -----------------------------------------------------------------
    # credit_amount = Σ(amount) − Σ(fee+tax) − Σ(refund amounts) per batch

    batch_rows: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        sid = row["settlement_id"]
        if sid not in batch_rows:
            batch_rows[sid] = []
        batch_rows[sid].append(row)

    bank_rows: list[dict[str, Any]] = []

    for b in all_batches:
        sid = b["settlement_id"]
        utr = b["utr"]
        period = b["period"]

        # Skip unexplained batch — intentionally no bank entry
        if sid == unexplained_batch["settlement_id"]:
            continue

        # Skip null UTR batch — no UTR to match
        if sid == null_utr_batch["settlement_id"]:
            continue

        batch = batch_rows.get(sid, [])
        if not batch:
            continue

        sum_amount = sum(r["amount"] for r in batch)
        sum_fee_tax = sum(r["fee"] + r["tax"] for r in batch)
        sum_refund = sum(r["amount"] for r in batch if r["type"] == "refund")

        credit_amount = sum_amount - sum_fee_tax - sum_refund

        # value_date: settled_at date of the latest row in the batch, or a computed date
        latest_settled = max(
            (r["settled_at"] for r in batch if r["settled_at"] is not None),
            default=None,
        )
        if latest_settled is not None:
            value_date = latest_settled.date()
        else:
            # Fallback: use created_at + settlement window for method
            method = batch[0]["method"]
            value_date = (
                batch[0]["created_at"] + timedelta(days=METHOD_SETTLEMENT_DAYS.get(method, 1))
            ).date()

        # narration: standard bank narration format
        narration = f"NEFT/IMPS CR {utr} RAZORPAY"

        bank_rows.append({
            "value_date": value_date,
            "narration": narration,
            "utr": utr,
            "credit_amount": credit_amount,
            "_period": period,
            "_settlement_id": sid,
        })

    # -----------------------------------------------------------------
    # Phase 5 — build ground_truth.json
    # -----------------------------------------------------------------
    # Determine resolution for each entity_id at generation time.

    # Build bank UTR → bank row lookup
    bank_utr_map: dict[str, dict[str, Any]] = {
        br["utr"]: br for br in bank_rows if br["utr"] is not None
    }

    ground_truth: dict[str, dict[str, Any]] = {}

    for row in rows:
        entity_id = row["entity_id"]
        sid = row["settlement_id"]
        b = row["_batch"]

        # Genuinely unexplained: the unexplained_batch row
        if sid == unexplained_batch["settlement_id"]:
            ground_truth[entity_id] = {
                "resolution": "unexplained",
                "bank_utr": None,
            }
            continue

        # Null UTR batch → data_insufficient
        if sid == null_utr_batch["settlement_id"]:
            ground_truth[entity_id] = {
                "resolution": "data_insufficient",
                "bank_utr": None,
            }
            continue

        # Disputed rows → disputed
        if row["_is_disputed"]:
            ground_truth[entity_id] = {
                "resolution": "disputed",
                "bank_utr": None,
            }
            continue

        # Cross-period refunds: matched via cross-period refund tracer
        if row["_is_cross_period"]:
            utr = b.get("utr")
            # Find the bank row for a later period
            # The cross-period refund's bank entry is in period N+1
            later_period = row["_period"] + 1
            matching_bank = next(
                (br for br in bank_rows if br["_period"] == later_period and br["_settlement_id"] == sid),
                None,
            )
            if matching_bank:
                ground_truth[entity_id] = {
                    "resolution": "matched",
                    "bank_utr": matching_bank["utr"],
                }
            else:
                # Still matched via the same-batch bank row
                bank_row = bank_utr_map.get(b["utr"]) if b.get("utr") else None
                if bank_row:
                    ground_truth[entity_id] = {
                        "resolution": "matched",
                        "bank_utr": bank_row["utr"],
                    }
                else:
                    ground_truth[entity_id] = {
                        "resolution": "unexplained",
                        "bank_utr": None,
                    }
            continue

        # Truncated-UTR collision batch
        if sid == truncated_collision_batch["settlement_id"]:
            # The truncated UTR won't match any bank row exactly (it's a prefix, not the full UTR)
            # so this becomes data_insufficient or pending based on the state classifier
            ground_truth[entity_id] = {
                "resolution": "data_insufficient",
                "bank_utr": None,
            }
            continue

        # Normal matched rows: UTR in bank statement
        utr = b.get("utr")
        if utr and utr in bank_utr_map:
            bank_row = bank_utr_map[utr]
            # Check if rounding drift applies
            batch = batch_rows[sid]
            sum_amount = sum(r["amount"] for r in batch)
            sum_fee_tax = sum(r["fee"] + r["tax"] for r in batch)
            sum_refund = sum(r["amount"] for r in batch if r["type"] == "refund")
            net = sum_amount - sum_fee_tax - sum_refund
            diff = abs(net - bank_row["credit_amount"])

            if diff == 0 or diff <= 2:
                ground_truth[entity_id] = {
                    "resolution": "matched",
                    "bank_utr": utr,
                }
            else:
                ground_truth[entity_id] = {
                    "resolution": "unexplained",
                    "bank_utr": None,
                }
        else:
            # No UTR or no bank row → pending or data_insufficient
            if row["settled_at"] is None:
                ground_truth[entity_id] = {
                    "resolution": "pending",
                    "bank_utr": None,
                }
            else:
                ground_truth[entity_id] = {
                    "resolution": "data_insufficient",
                    "bank_utr": None,
                }

    # -----------------------------------------------------------------
    # Phase 6 — write settlement_report.csv
    # -----------------------------------------------------------------
    settlement_fieldnames = [
        "entity_id", "type", "order_id", "order_receipt", "method",
        "amount", "fee", "tax", "credit_type", "settlement_id",
        "settlement_utr", "on_hold", "settled", "dispute_id",
        "created_at", "settled_at", "description",
    ]

    settlement_path = output_dir / "settlement_report.csv"
    with open(settlement_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=settlement_fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({
                "entity_id": row["entity_id"],
                "type": row["type"],
                "order_id": row["order_id"],
                "order_receipt": row["order_receipt"],
                "method": row["method"],
                "amount": row["amount"],
                "fee": row["fee"],
                "tax": row["tax"],
                "credit_type": row["credit_type"],
                "settlement_id": row["settlement_id"],
                "settlement_utr": row["settlement_utr"] if row["settlement_utr"] is not None else "",
                "on_hold": str(row["on_hold"]).lower(),
                "settled": str(row["settled"]).lower(),
                "dispute_id": row["dispute_id"] if row["dispute_id"] is not None else "",
                "created_at": _format_dt(row["created_at"]),
                "settled_at": _format_dt(row["settled_at"]) if row["settled_at"] is not None else "",
                "description": row["description"],
            })

    # -----------------------------------------------------------------
    # Phase 7 — write bank_statement.csv
    # -----------------------------------------------------------------
    bank_fieldnames = ["value_date", "narration", "utr", "credit_amount"]

    bank_path = output_dir / "bank_statement.csv"
    with open(bank_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=bank_fieldnames)
        writer.writeheader()
        for br in bank_rows:
            writer.writerow({
                "value_date": br["value_date"].strftime("%Y-%m-%d"),
                "narration": br["narration"],
                "utr": br["utr"],
                "credit_amount": br["credit_amount"],
            })

    # -----------------------------------------------------------------
    # Phase 8 — write route_payouts.csv
    # -----------------------------------------------------------------
    # Stub linked-account payout records (one per regular batch)
    route_fieldnames = ["payout_id", "settlement_id", "linked_account_id", "amount", "status", "created_at"]

    route_path = output_dir / "route_payouts.csv"
    with open(route_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=route_fieldnames)
        writer.writeheader()
        for b in batches[:10]:  # limit to 10 stubs
            batch = batch_rows.get(b["settlement_id"], [])
            if not batch:
                continue
            payout_amount = sum(r["amount"] for r in batch)
            created_at = batch[0]["created_at"]
            writer.writerow({
                "payout_id": _rand_str("pout_", 12),
                "settlement_id": b["settlement_id"],
                "linked_account_id": _rand_str("acc_", 10),
                "amount": payout_amount,
                "status": "processed",
                "created_at": _format_dt(created_at),
            })

    # -----------------------------------------------------------------
    # Phase 9 — write ground_truth.json
    # -----------------------------------------------------------------
    gt_path = output_dir / "ground_truth.json"
    # Convert to the required format: only include resolution and bank_utr
    gt_output: dict[str, dict[str, Any]] = {}
    for entity_id, entry in ground_truth.items():
        gt_entry: dict[str, Any] = {"resolution": entry["resolution"]}
        if entry.get("bank_utr") is not None:
            gt_entry["bank_utr"] = entry["bank_utr"]
        else:
            gt_entry["bank_utr"] = None
        gt_output[entity_id] = gt_entry

    with open(gt_path, "w", encoding="utf-8") as f:
        json.dump(gt_output, f, indent=2, ensure_ascii=False)


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the data generator.

    Args:
        argv: Argument list (defaults to sys.argv[1:]).

    Returns:
        Parsed namespace with ``seed`` and ``output_dir`` attributes.
    """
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

    Args:
        argv: Argument list (defaults to sys.argv[1:]).

    Returns:
        Exit code (0 on success, 1 on error).
    """
    args = _parse_args(argv)

    seed: int = args.seed
    if not (0 <= seed <= 2**32 - 1):
        print(
            f"Error: --seed must be an integer in [0, 2^32-1], got {seed}",
            file=sys.stderr,
        )
        return 1

    output_dir: Path = args.output_dir

    try:
        generate(seed=seed, output_dir=output_dir)
        print(f"Generated data in {output_dir} (seed={seed})")
        return 0
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
