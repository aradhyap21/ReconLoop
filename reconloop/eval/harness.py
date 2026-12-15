"""Evaluation harness for ReconLoop reconciliation output.

Compares ``reconciliation_output.json`` against ``ground_truth.json`` and
produces ``metrics.json`` with precision, recall, match rate, per-category
breakdowns, and confusion cases.

Label normalisation
-------------------
Pipeline output uses ``resolution`` (``matched`` / ``pending`` / ``exception`` /
``unresolved``) plus a ``category`` code, while ground truth uses the five
business outcomes ``matched``, ``pending``, ``disputed``, ``data_insufficient``
and ``unexplained``.  :func:`canonical_label` maps each output record onto the
ground-truth vocabulary before comparing.  A ``matched`` prediction is only
correct when its ``matched_bank_row`` equals the ground-truth ``bank_utr``.

Metric formulae (from design §2.10):
- TP  = |{e : predicted[e]=="matched" AND correct[e]}|
- FP  = |{e : predicted[e]=="matched" AND NOT correct[e]}|
- FN  = |{e : truth[e]=="matched"  AND predicted[e]!="matched"}|
- precision  = TP / (TP + FP)  if (TP + FP) > 0  else 0.0
- recall     = TP / (TP + FN)  if (TP + FN) > 0  else 0.0
- match_rate = correct_count / total_count

Special behaviours
------------------
- 100% match rate → ``logging.warning("100% match rate detected — likely a bug")``.
- Extra entity_id in output (not in ground truth) → log warning + exclude from metrics.
- Missing entity_id in output (in ground truth but not in output) → count as incorrect;
  add to ``confusion_cases`` with ``predicted="missing"``.
"""

import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path

logger = logging.getLogger(__name__)

_EXCEPTION_CATEGORY_LABELS: dict[str, str] = {
    "DISPUTED": "disputed",
    "DATA_INSUFFICIENT": "data_insufficient",
    "PENDING_SETTLEMENT": "pending",
}


def canonical_label(resolution: str, category: str | None = None) -> str:
    """Map a pipeline ``(resolution, category)`` pair to a ground-truth label.

    Mapping:

    - ``matched`` → ``matched``; ``pending`` → ``pending``.
    - ``exception`` → by category: ``DISPUTED`` → ``disputed``,
      ``DATA_INSUFFICIENT`` → ``data_insufficient``, ``PENDING_SETTLEMENT`` →
      ``pending``, anything else → ``unexplained``.
    - ``unresolved`` stays ``unresolved`` (never correct).
    - Any other string is returned unchanged, so outputs that already use the
      ground-truth vocabulary compare directly.

    Args:
        resolution: The output record's ``resolution`` field.
        category:   The output record's ``category`` field, if any.

    Returns:
        The label to compare against ``ground_truth.json``.
    """
    if resolution == "exception":
        return _EXCEPTION_CATEGORY_LABELS.get(category or "", "unexplained")
    return resolution


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------


@dataclass
class MetricsReport:
    """Aggregated evaluation metrics comparing ReconLoop output to ground truth.

    Attributes:
        match_rate: Fraction of all ground-truth transactions whose predicted
            resolution matches the ground-truth resolution.  Range ``[0.0, 1.0]``.
        precision: Precision on the ``matched`` class.
            ``TP / (TP + FP)`` when ``(TP + FP) > 0``, else ``0.0``.
        recall: Recall on the ``matched`` class.
            ``TP / (TP + FN)`` when ``(TP + FN) > 0``, else ``0.0``.
        per_category: Per ground-truth category breakdown.
            Keys are category/resolution strings (e.g. ``"matched"``,
            ``"pending"``); values are dicts with ``"correct"`` and
            ``"incorrect"`` integer counts.
        per_case: Correct / incorrect counts per scenario, keyed by the
            optional ``case`` tag in ground truth (empty when untagged).
        confusion_cases: Every disagreement between predicted and ground-truth
            resolution.  Each entry is a dict with keys ``"entity_id"``,
            ``"predicted"``, and ``"actual"``.
    """

    match_rate: float
    precision: float
    recall: float
    per_category: dict[str, dict[str, int]]
    confusion_cases: list[dict[str, str]]
    per_case: dict[str, dict[str, int]] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def evaluate(
    ground_truth_path: Path,
    output_path: Path,
    metrics_path: Path,
) -> MetricsReport:
    """Compare ``reconciliation_output.json`` against ``ground_truth.json``.

    Reads both files, computes evaluation metrics, writes ``metrics.json``,
    and prints a human-readable summary to stdout.

    Args:
        ground_truth_path: Path to ``ground_truth.json``.
        output_path: Path to ``reconciliation_output.json``.
        metrics_path: Path where ``metrics.json`` should be written.

    Returns:
        A :class:`MetricsReport` with all computed metrics.

    Raises:
        FileNotFoundError: if either input file does not exist.
        ValueError: if either file contains invalid JSON or an unexpected schema.
    """
    # --- Load ground truth --------------------------------------------------
    ground_truth = _load_ground_truth(ground_truth_path)

    # --- Load reconciliation output -----------------------------------------
    predicted_map = _load_output(output_path)

    # --- Identify extra entity_ids in output (not in ground truth) ----------
    extra_ids = set(predicted_map) - set(ground_truth)
    for eid in sorted(extra_ids):
        logger.warning(
            "entity_id %r is present in output but not in ground_truth; skipping.", eid
        )

    # --- Compute metrics over ground-truth entity_ids only ------------------
    tp = 0
    fp = 0
    fn = 0
    correct_count = 0
    total_count = len(ground_truth)
    confusion_cases: list[dict[str, str]] = []
    per_category: dict[str, dict[str, int]] = {}
    per_case: dict[str, dict[str, int]] = {}

    for entity_id, gt_entry in ground_truth.items():
        actual_resolution: str = gt_entry["resolution"] or ""

        if entity_id not in predicted_map:
            # Missing prediction → incorrect; confusion case with predicted="missing"
            predicted_resolution = "missing"
            is_correct = False
        else:
            predicted = predicted_map[entity_id]
            predicted_resolution = canonical_label(
                predicted["resolution"] or "", predicted["category"]
            )
            is_correct = predicted_resolution == actual_resolution
            expected_utr = gt_entry["bank_utr"]
            if (
                is_correct
                and actual_resolution == "matched"
                and expected_utr is not None
                and predicted["matched_bank_row"] != expected_utr
            ):
                is_correct = False
                predicted_resolution = "matched (wrong UTR)"

        # Per-category bookkeeping (keyed on ground-truth resolution)
        cat = actual_resolution
        if cat not in per_category:
            per_category[cat] = {"correct": 0, "incorrect": 0}
        case = gt_entry.get("case")
        if case:
            bucket = per_case.setdefault(case, {"correct": 0, "incorrect": 0})
            bucket["correct" if is_correct else "incorrect"] += 1
        if is_correct:
            per_category[cat]["correct"] += 1
            correct_count += 1
        else:
            per_category[cat]["incorrect"] += 1
            confusion_cases.append(
                {
                    "entity_id": entity_id,
                    "predicted": predicted_resolution,
                    "actual": actual_resolution,
                }
            )

        # TP / FP / FN
        predicted_matched = predicted_resolution.startswith("matched")
        if predicted_matched and is_correct:
            tp += 1
        elif predicted_matched:
            fp += 1
        elif actual_resolution == "matched":
            fn += 1

    # --- Derived metrics ----------------------------------------------------
    match_rate = correct_count / total_count if total_count > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0

    # 100% match rate warning
    if match_rate == 1.0:
        logger.warning("100% match rate detected — likely a bug")

    report = MetricsReport(
        match_rate=match_rate,
        precision=precision,
        recall=recall,
        per_category=per_category,
        per_case=dict(sorted(per_case.items())),
        confusion_cases=confusion_cases,
    )

    # --- Write metrics.json -------------------------------------------------
    _write_metrics(report, metrics_path)

    # --- Print human-readable summary ---------------------------------------
    _print_summary(report)

    return report


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


def _load_ground_truth(path: Path) -> dict[str, dict[str, str | None]]:
    """Load ground_truth.json into a flat dict keyed by entity_id.

    Args:
        path: Path to ``ground_truth.json``.

    Returns:
        Dict mapping entity_id → ``{"resolution": str, "bank_utr": str | None}``.

    Raises:
        FileNotFoundError: if the file does not exist.
        ValueError: if the file is not valid JSON or has an unexpected schema.
    """
    with path.open(encoding="utf-8") as fh:
        try:
            raw: object = json.load(fh)
        except json.JSONDecodeError as exc:
            raise ValueError(f"File '{path}': invalid JSON — {exc}") from exc

    if not isinstance(raw, dict):
        raise ValueError(
            f"File '{path}': expected a JSON object at top level, "
            f"got {type(raw).__name__!r}"
        )

    result: dict[str, dict[str, str | None]] = {}
    for entity_id, entry in raw.items():
        if not isinstance(entry, dict):
            raise ValueError(
                f"File '{path}': entry for '{entity_id}' must be a JSON object"
            )
        if "resolution" not in entry:
            raise ValueError(
                f"File '{path}': field 'resolution' missing for entity_id '{entity_id}'"
            )
        resolution = entry["resolution"]
        if not isinstance(resolution, str):
            raise ValueError(
                f"File '{path}': 'resolution' for '{entity_id}' must be a string"
            )
        bank_utr_raw = entry.get("bank_utr")
        bank_utr: str | None = bank_utr_raw if isinstance(bank_utr_raw, str) else None
        case_raw = entry.get("case")
        result[entity_id] = {
            "resolution": resolution,
            "bank_utr": bank_utr,
            "case": case_raw if isinstance(case_raw, str) else None,
        }

    return result


def _load_output(path: Path) -> dict[str, dict[str, str | None]]:
    """Load reconciliation_output.json keyed by entity_id.

    Args:
        path: Path to ``reconciliation_output.json``.

    Returns:
        Dict mapping entity_id → ``{"resolution", "category",
        "matched_bank_row"}`` (the last two may be ``None``).

    Raises:
        FileNotFoundError: if the file does not exist.
        ValueError: if the file is not valid JSON or has an unexpected schema.
    """
    with path.open(encoding="utf-8") as fh:
        try:
            raw: object = json.load(fh)
        except json.JSONDecodeError as exc:
            raise ValueError(f"File '{path}': invalid JSON — {exc}") from exc

    if not isinstance(raw, list):
        raise ValueError(
            f"File '{path}': expected a JSON array at top level, "
            f"got {type(raw).__name__!r}"
        )

    result: dict[str, dict[str, str | None]] = {}
    for i, record in enumerate(raw):
        if not isinstance(record, dict):
            raise ValueError(
                f"File '{path}': record at index {i} must be a JSON object"
            )
        entity_id = record.get("entity_id")
        resolution = record.get("resolution")
        if not isinstance(entity_id, str) or not isinstance(resolution, str):
            raise ValueError(
                f"File '{path}': record at index {i} must have string fields "
                f"'entity_id' and 'resolution'"
            )
        category = record.get("category")
        bank_row = record.get("matched_bank_row")
        result[entity_id] = {
            "resolution": resolution,
            "category": category if isinstance(category, str) else None,
            "matched_bank_row": bank_row if isinstance(bank_row, str) else None,
        }

    return result


def _write_metrics(report: MetricsReport, path: Path) -> None:
    """Serialise a :class:`MetricsReport` to ``metrics.json``.

    Args:
        report: The :class:`MetricsReport` to write.
        path: Destination file path.

    Raises:
        OSError: if the file cannot be written.
    """
    payload = asdict(report)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)


def _print_summary(report: MetricsReport) -> None:
    """Print a human-readable evaluation summary to stdout.

    Args:
        report: The :class:`MetricsReport` to summarise.
    """
    print("=" * 60)
    print("ReconLoop — Evaluation Summary")
    print("=" * 60)
    print(f"  Match Rate : {report.match_rate:.2%}")
    print(f"  Precision  : {report.precision:.2%}")
    print(f"  Recall     : {report.recall:.2%}")

    print("\nPer-Category Breakdown:")
    if report.per_category:
        for category, counts in sorted(report.per_category.items()):
            correct = counts["correct"]
            incorrect = counts["incorrect"]
            total = correct + incorrect
            pct = correct / total * 100 if total > 0 else 0.0
            print(
                f"  {category:<30} correct={correct:>4}  incorrect={incorrect:>4}"
                f"  ({pct:.1f}%)"
            )
    else:
        print("  (no categories)")

    if report.per_case:
        print("\nPer-Scenario Breakdown:")
        for name, counts in report.per_case.items():
            total = counts["correct"] + counts["incorrect"]
            print(f"  {name:<30} correct={counts['correct']:>4}  incorrect={counts['incorrect']:>4}"
                  f"  ({counts['correct'] / total:.1%})")

    print(f"\nConfusion Cases ({len(report.confusion_cases)} total):")
    if report.confusion_cases:
        for case in report.confusion_cases:
            print(
                f"  {case['entity_id']:<20}  predicted={case['predicted']:<18}"
                f"  actual={case['actual']}"
            )
    else:
        print("  (none — all predictions match ground truth)")

    print("=" * 60)
