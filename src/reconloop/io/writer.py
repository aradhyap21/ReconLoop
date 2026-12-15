"""Output writer for ReconLoop reconciliation results.

This module serialises a list of :class:`OutputRecord` objects to
``reconciliation_output.json`` — a UTF-8 encoded JSON array with
``indent=2``.

Key responsibilities
---------------------
- Assign ``confidence=1.0`` for deterministic layers (``exact``,
  ``tolerance``, ``deduction``, ``refund_tracer``, ``state_classifier``).
- Preserve the agent-returned confidence for ``resolved_by="agent"``.
- Apply the *unresolved fallback*: any record with
  ``resolution="unresolved"`` is written with ``confidence=0.0``,
  ``matched_bank_row=null``, and ``category="UNEXPLAINED"``.
- Enforce the *matched_bank_row invariant*: ``matched_bank_row`` must be
  non-null if and only if ``resolution=="matched"``; if
  ``resolution != "matched"``, the field is set to ``None`` before writing.
"""

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------

_DETERMINISTIC_LAYERS: frozenset[str] = frozenset(
    {"exact", "tolerance", "deduction", "refund_tracer", "state_classifier"}
)


@dataclass
class OutputRecord:
    """A single resolved transaction record written to ``reconciliation_output.json``.

    Attributes:
        entity_id: Unique identifier for the transaction (e.g. ``pay_ABC123``).
        resolution: Top-level resolution status — one of ``"matched"``,
            ``"pending"``, ``"exception"``, or ``"unresolved"``.
        matched_bank_row: The bank UTR string if ``resolution=="matched"``,
            otherwise ``None``.
        confidence: Certainty score in ``[0.0, 1.0]``.  Always ``1.0`` for
            deterministic layers; agent-returned value for
            ``resolved_by="agent"``; ``0.0`` for unresolved fallback records.
        category: Granular reason code (e.g. ``"ROUNDING"``,
            ``"CROSS_PERIOD_REFUND"``, ``"UNEXPLAINED"``).
        rationale: Human-readable sentence explaining the resolution.
        resolved_by: Pipeline layer that produced this resolution.
    """

    entity_id: str
    resolution: str
    matched_bank_row: str | None
    confidence: float
    category: str
    rationale: str
    resolved_by: Literal[
        "exact", "tolerance", "deduction", "refund_tracer", "state_classifier", "agent"
    ]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def write_output(records: list[OutputRecord], path: Path) -> None:
    """Write a list of :class:`OutputRecord` objects to *path* as JSON.

    The output file is a UTF-8 encoded JSON array with ``indent=2``.  Before
    serialisation each record is normalised:

    1. **Unresolved fallback** — if ``resolution=="unresolved"``, the record
       is rewritten with ``confidence=0.0``, ``matched_bank_row=None``, and
       ``category="UNEXPLAINED"``.
    2. **Confidence assignment** — if ``resolved_by`` is one of the
       deterministic layers (``exact``, ``tolerance``, ``deduction``, ``refund_tracer``,
       ``state_classifier``), ``confidence`` is set to ``1.0`` (except for
       unresolved records, which keep ``0.0``).  For
       ``resolved_by="agent"`` the record's own confidence value is kept.
    3. **matched_bank_row invariant** — ``matched_bank_row`` must be non-null
       if and only if ``resolution=="matched"``.  If ``resolution != "matched"``
       the field is forced to ``None``.

    Args:
        records: List of :class:`OutputRecord` objects to write.  May be empty,
            in which case an empty JSON array ``[]`` is written.
        path: Destination file path.  Parent directories must already exist.

    Raises:
        OSError: if the file cannot be written (permissions, disk full, etc.).
    """
    normalised: list[dict[str, object]] = []

    for record in records:
        # Work on a mutable copy of the dataclass fields.
        rec_dict = asdict(record)

        resolution: str = str(rec_dict["resolution"])
        resolved_by: str = str(rec_dict["resolved_by"])

        # 1. Unresolved fallback
        if resolution == "unresolved":
            rec_dict["confidence"] = 0.0
            rec_dict["matched_bank_row"] = None
            rec_dict["category"] = "UNEXPLAINED"

        # 2. Confidence assignment for deterministic layers (never overrides
        #    the unresolved fallback's 0.0)
        if resolved_by in _DETERMINISTIC_LAYERS and resolution != "unresolved":
            rec_dict["confidence"] = 1.0
        # For "agent", keep the record's own confidence value (already in rec_dict).

        # 3. matched_bank_row invariant
        if rec_dict["resolution"] != "matched":
            rec_dict["matched_bank_row"] = None

        normalised.append(rec_dict)

    with path.open("w", encoding="utf-8") as fh:
        json.dump(normalised, fh, indent=2, ensure_ascii=False)
