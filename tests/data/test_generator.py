"""Property-based tests for data/generator.py.

Tests:
- Property 1: Seed Reproducibility
- Property 2: Generator Output Structural Invariants
- Property 3: Bank Statement Amount Invariant
"""

# Feature: reconloop, Property 1: Seed reproducibility
# Feature: reconloop, Property 2: Generator structural invariants
# Feature: reconloop, Property 3: Bank statement amount invariant

import csv
import json
import tempfile
from pathlib import Path

from hypothesis import given, settings
from hypothesis import strategies as st

from reconloop.data.generator import generate

# ---------------------------------------------------------------------------
# Required column names for settlement_report.csv
# ---------------------------------------------------------------------------

REQUIRED_SETTLEMENT_COLUMNS = [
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


# ---------------------------------------------------------------------------
# Property 1: Seed Reproducibility
# Validates: Requirements 1.1
# ---------------------------------------------------------------------------


class TestProperty1SeedReproducibility:
    """Property 1: Seed Reproducibility.

    For any integer seed in [0, 2^32-1], calling generate(seed, dir_a) and
    generate(seed, dir_b) in two separate temp dirs must produce byte-identical
    output files across all three output files.

    Validates: Requirements 1.1
    """

    @settings(max_examples=100)
    @given(seed=st.integers(min_value=0, max_value=2**32 - 1))
    def test_same_seed_produces_identical_files(self, seed: int) -> None:
        """generate() called twice with the same seed must produce byte-identical files."""
        with tempfile.TemporaryDirectory() as tmp_a, tempfile.TemporaryDirectory() as tmp_b:
            dir_a = Path(tmp_a)
            dir_b = Path(tmp_b)

            generate(seed, dir_a)
            generate(seed, dir_b)

            for filename in (
                "settlement_report.csv",
                "bank_statement.csv",
                "ground_truth.json",
            ):
                bytes_a = (dir_a / filename).read_bytes()
                bytes_b = (dir_b / filename).read_bytes()
                assert bytes_a == bytes_b, (
                    f"File '{filename}' differs for seed={seed}: "
                    f"first run has {len(bytes_a)} bytes, second has {len(bytes_b)} bytes."
                )


# ---------------------------------------------------------------------------
# Property 2: Generator Output Structural Invariants
# Validates: Requirements 1.2, 1.5, 1.6
# ---------------------------------------------------------------------------


class TestProperty2GeneratorStructuralInvariants:
    """Property 2: Generator Output Structural Invariants.

    For any seed, the generator must:
    - Produce a settlement_report.csv with between 150 and 300 rows.
    - Include all 17 required column names.
    - Contain at least 3 rows with rounding drift (bank credit differs from
      expected net by 1-2 paise).
    - Contain at least 2 cross-period refund rows (type == "refund").
    - Contain at least 1 row with null settlement_utr (empty string in CSV).
    - Contain exactly 1 "unexplained" entry in ground_truth.json.

    Validates: Requirements 1.2, 1.5, 1.6
    """

    @settings(max_examples=100)
    @given(seed=st.integers(min_value=0, max_value=2**32 - 1))
    def test_structural_invariants(self, seed: int) -> None:
        """All structural requirements hold for every seed."""
        with tempfile.TemporaryDirectory() as tmp:
            output_dir = Path(tmp)
            generate(seed, output_dir)

            settlement_path = output_dir / "settlement_report.csv"
            bank_path = output_dir / "bank_statement.csv"
            gt_path = output_dir / "ground_truth.json"

            # --- Load settlement rows ---
            with settlement_path.open(encoding="utf-8", newline="") as fh:
                reader = csv.DictReader(fh)
                settlement_rows = list(reader)

            # --- Load bank rows as a dict keyed by UTR ---
            with bank_path.open(encoding="utf-8", newline="") as fh:
                reader_b = csv.DictReader(fh)
                bank_rows = list(reader_b)
            bank_by_utr: dict[str, int] = {
                br["utr"]: int(br["credit_amount"]) for br in bank_rows
            }

            # --- Load ground truth ---
            with gt_path.open(encoding="utf-8") as fh:
                gt: dict = json.load(fh)

            # 1. Row count in [150, 300]
            row_count = len(settlement_rows)
            assert 150 <= row_count <= 300, (
                f"seed={seed}: settlement_report.csv has {row_count} rows, "
                f"expected between 150 and 300."
            )

            # 2. All 17 column names present
            actual_columns = settlement_rows[0].keys() if settlement_rows else []
            for col in REQUIRED_SETTLEMENT_COLUMNS:
                assert col in actual_columns, (
                    f"seed={seed}: column '{col}' missing from settlement_report.csv. "
                    f"Present columns: {list(actual_columns)}"
                )

            # 3. At least 3 rounding-drift batches.  Drift is injected on the
            #    bank side: credit_amount differs from the batch's settled
            #    payment net by 1 or 2 paise.
            with (output_dir / "bank_statement.csv").open(encoding="utf-8", newline="") as fh:
                bank_by_utr = {b["utr"]: int(b["credit_amount"]) for b in csv.DictReader(fh)}
            nets: dict[str, int] = {}
            utr_of: dict[str, str] = {}
            for row in settlement_rows:
                if row["type"] == "payment" and row["on_hold"] == "false":
                    nets[row["settlement_id"]] = nets.get(row["settlement_id"], 0) + (
                        int(row["amount"]) - int(row["fee"]) - int(row["tax"])
                    )
                utr_of[row["settlement_id"]] = row["settlement_utr"]
            rounding_drift_batches = sum(
                1 for sid, net in nets.items()
                if utr_of[sid] in bank_by_utr and abs(bank_by_utr[utr_of[sid]] - net) in (1, 2)
            )
            assert rounding_drift_batches >= 3, (
                f"seed={seed}: expected at least 3 rounding-drift batches, "
                f"found {rounding_drift_batches}."
            )

            # 4. At least 2 cross-period refund rows (type == "refund")
            refund_rows = [r for r in settlement_rows if r["type"] == "refund"]
            assert len(refund_rows) >= 2, (
                f"seed={seed}: expected at least 2 refund rows, found {len(refund_rows)}."
            )

            # 5. At least 1 row with null settlement_utr (empty string in CSV)
            null_utr_rows = [r for r in settlement_rows if r["settlement_utr"] == ""]
            assert len(null_utr_rows) >= 1, (
                f"seed={seed}: expected at least 1 row with null settlement_utr, "
                f"found {len(null_utr_rows)}."
            )

            # 6. Exactly 1 genuinely unexplained row (no bank match at all);
            #    the short-credit decoy rows are also "unexplained" but tagged
            #    separately.
            cases = [entry["case"] for entry in gt.values()]
            assert cases.count("no_bank_match") == 1, f"seed={seed}: {cases.count('no_bank_match')}"
            no_match = [e for e in gt.values() if e["case"] == "no_bank_match"]
            assert no_match[0]["resolution"] == "unexplained"

            # 7. Agent-only scenarios: two rows each, with the right ground truth
            for case, resolution in (("utr_typo", "matched"),
                                     ("utr_in_narration", "matched"),
                                     ("short_credit", "unexplained")):
                tagged = [e for e in gt.values() if e["case"] == case]
                assert len(tagged) == 2, f"seed={seed}: {case} has {len(tagged)} rows"
                assert all(e["resolution"] == resolution for e in tagged), (seed, case)
                if resolution == "matched":
                    assert all(e["bank_utr"] for e in tagged)


# ---------------------------------------------------------------------------
# Property 3: Bank Statement Amount Invariant
# Validates: Requirements 1.3
# ---------------------------------------------------------------------------


class TestProperty3BankStatementAmountInvariant:
    """Property 3: Bank Statement Amount Invariant.

    For every settlement_id batch in settlement_report.csv, the corresponding
    bank_statement.csv credit_amount must equal Σ(amount − fee − tax) over the
    batch's settled payment rows (on-hold rows are not paid out; refunds are
    deducted by separate negative adjustment rows in period N+1 / N+2).

    Exceptions: rounding-drift batches differ by exactly 1–2 paise, and the
    single duplicated-deduction batch is short by exactly its GST amount.

    Validates: Requirements 1.3
    """

    @settings(max_examples=100)
    @given(seed=st.integers(min_value=0, max_value=2**32 - 1))
    def test_bank_credit_amount_formula(self, seed: int) -> None:
        """For every batch with a bank entry, credit_amount == expected formula value
        (or differs by at most 2 paise for rounding-drift batches)."""
        with tempfile.TemporaryDirectory() as tmp:
            output_dir = Path(tmp)
            generate(seed, output_dir)

            settlement_path = output_dir / "settlement_report.csv"
            bank_path = output_dir / "bank_statement.csv"

            # Load settlement rows grouped by settlement_id
            with settlement_path.open(encoding="utf-8", newline="") as fh:
                settlement_rows = list(csv.DictReader(fh))

            # Load bank rows indexed by UTR
            with bank_path.open(encoding="utf-8", newline="") as fh:
                bank_rows = list(csv.DictReader(fh))
            bank_by_utr: dict[str, int] = {
                br["utr"]: int(br["credit_amount"]) for br in bank_rows
            }
            gt = json.loads((output_dir / "ground_truth.json").read_text(encoding="utf-8"))

            # Group settlement rows by settlement_id
            batch_data: dict[str, list[dict]] = {}
            for row in settlement_rows:
                sid = row["settlement_id"]
                if sid not in batch_data:
                    batch_data[sid] = []
                batch_data[sid].append(row)

            for sid, batch in batch_data.items():
                # Determine the settlement_utr for this batch (all rows in a
                # batch share the same UTR or all have empty UTR)
                utrs = {r["settlement_utr"] for r in batch}
                # If all UTRs are empty, there's no bank entry — skip
                if utrs == {""}:
                    continue

                # Use the non-empty UTR (there should be exactly one)
                non_empty_utrs = {u for u in utrs if u}
                if not non_empty_utrs:
                    continue

                utr = next(iter(non_empty_utrs))

                # If no bank entry exists for this UTR, skip
                # (unexplained batch intentionally has no bank entry)
                if utr not in bank_by_utr:
                    continue

                # Expected credit = settled payment net (refunds are deducted by
                # separate adjustment rows; on-hold rows are not paid out).
                expected = sum(
                    int(r["amount"]) - int(r["fee"]) - int(r["tax"])
                    for r in batch
                    if r["type"] == "payment" and r["on_hold"] == "false"
                )
                actual = bank_by_utr[utr]
                # The short-credit decoy is short by an amount that no fee,
                # GST or rounding explains.
                if gt[batch[0]["entity_id"]]["case"] == "short_credit":
                    gap = expected - actual
                    fees = {int(r["fee"]) for r in batch} | {sum(int(r["fee"]) for r in batch)}
                    taxes = {int(r["tax"]) for r in batch} | {sum(int(r["tax"]) for r in batch)}
                    assert gap > 2 and gap not in fees | taxes, (seed, sid, gap)
                    continue
                # Rounding-drift batches differ by exactly 1–2 paise, and the
                # single duplicated-deduction batch is short by its GST amount.
                if actual != expected:
                    gst = sum(int(r["tax"]) for r in batch)
                    assert abs(actual - expected) in (1, 2) or (
                        len(batch) == 1 and expected - actual == gst
                    ), (
                        f"seed={seed}, settlement_id={sid!r}: credit {actual} vs net {expected}"
                    )
                    continue
                assert actual == expected, (
                    f"seed={seed}, settlement_id={sid!r}, utr={utr!r}: "
                    f"bank credit_amount={actual} but "
                    f"settled payment net={expected}."
                )
