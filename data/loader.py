"""Typed CSV/JSON loaders for ReconLoop input files.

Every loader raises ``ValueError`` on the first field that cannot be coerced
to its expected Python type, and never partially loads a file.
"""

import csv
import json
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class SettlementRow:
    """A single row from ``settlement_report.csv``.

    Monetary fields (``amount``, ``fee``, ``tax``) are stored as integer
    paise values (100 paise = ₹1).  Null fields are represented as ``None``.
    """

    entity_id: str
    type: str           # "payment" | "refund"
    order_id: str
    order_receipt: str
    method: str         # "upi" | "card" | "netbanking" | ...
    amount: int         # paise
    fee: int            # paise
    tax: int            # paise
    credit_type: str
    settlement_id: str
    settlement_utr: str | None
    on_hold: bool
    settled: bool
    dispute_id: str | None
    created_at: datetime
    settled_at: datetime | None
    description: str


@dataclass
class BankRow:
    """A single row from ``bank_statement.csv``.

    ``credit_amount`` is stored as integer paise.
    """

    value_date: date
    narration: str
    utr: str
    credit_amount: int  # paise


@dataclass
class GroundTruthEntry:
    """One entry from ``ground_truth.json``, keyed by ``entity_id``.

    ``bank_utr`` is ``None`` for non-matched resolutions.
    """

    resolution: str
    bank_utr: str | None


# ---------------------------------------------------------------------------
# Private parsing helpers
# ---------------------------------------------------------------------------


def _parse_paise(raw: str, path: Path, field: str) -> int:
    """Parse a paise amount from a raw string using ``int(Decimal(raw))``.

    Raises:
        ValueError: if ``raw`` cannot be interpreted as a whole-number decimal.
    """
    try:
        return int(Decimal(raw))
    except (InvalidOperation, ValueError) as exc:
        raise ValueError(
            f"File '{path}': field '{field}' cannot be parsed as a paise amount: {raw!r}"
        ) from exc


def _parse_datetime(raw: str, path: Path, field: str) -> datetime:
    """Parse a timezone-aware ISO-8601 datetime string.

    Expected format: ``YYYY-MM-DDTHH:MM:SS+HH:MM``.

    Raises:
        ValueError: if ``raw`` is not a valid ISO-8601 datetime string.
    """
    try:
        return datetime.fromisoformat(raw)
    except ValueError as exc:
        raise ValueError(
            f"File '{path}': field '{field}' cannot be parsed as a datetime: {raw!r}"
        ) from exc


def _parse_date(raw: str, path: Path, field: str) -> date:
    """Parse an ISO-8601 date string (``YYYY-MM-DD``).

    Raises:
        ValueError: if ``raw`` is not a valid ISO date string.
    """
    try:
        return date.fromisoformat(raw)
    except ValueError as exc:
        raise ValueError(
            f"File '{path}': field '{field}' cannot be parsed as a date: {raw!r}"
        ) from exc


def _parse_bool(raw: str, path: Path, field: str) -> bool:
    """Parse a boolean from the literal strings ``"true"`` or ``"false"``.

    Raises:
        ValueError: for any other value.
    """
    if raw == "true":
        return True
    if raw == "false":
        return False
    raise ValueError(
        f"File '{path}': field '{field}' must be 'true' or 'false', got {raw!r}"
    )


def _nullable_str(raw: str) -> str | None:
    """Return ``None`` for an empty CSV string, otherwise return the value."""
    return None if raw == "" else raw


def _nullable_datetime(raw: str, path: Path, field: str) -> datetime | None:
    """Return ``None`` for an empty CSV string, otherwise parse as datetime."""
    if raw == "":
        return None
    return _parse_datetime(raw, path, field)


# ---------------------------------------------------------------------------
# Public loader functions
# ---------------------------------------------------------------------------


def load_settlement_report(path: Path) -> list[SettlementRow]:
    """Load and strictly parse ``settlement_report.csv`` into a list of :class:`SettlementRow`.

    The file must be UTF-8 encoded.  Every row is validated before any row is
    returned — on the first field that fails to coerce to its expected type,
    a ``ValueError`` is raised containing the file path and field name and no
    partial result is returned.

    Args:
        path: Filesystem path to the CSV file.

    Returns:
        A list of :class:`SettlementRow` objects, one per data row.

    Raises:
        ValueError: if any field cannot be coerced to its expected Python type.
        FileNotFoundError: if ``path`` does not exist.
    """
    rows: list[SettlementRow] = []

    with path.open(encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for raw in reader:
            rows.append(
                SettlementRow(
                    entity_id=raw["entity_id"],
                    type=raw["type"],
                    order_id=raw["order_id"],
                    order_receipt=raw["order_receipt"],
                    method=raw["method"],
                    amount=_parse_paise(raw["amount"], path, "amount"),
                    fee=_parse_paise(raw["fee"], path, "fee"),
                    tax=_parse_paise(raw["tax"], path, "tax"),
                    credit_type=raw["credit_type"],
                    settlement_id=raw["settlement_id"],
                    settlement_utr=_nullable_str(raw["settlement_utr"]),
                    on_hold=_parse_bool(raw["on_hold"], path, "on_hold"),
                    settled=_parse_bool(raw["settled"], path, "settled"),
                    dispute_id=_nullable_str(raw["dispute_id"]),
                    created_at=_parse_datetime(raw["created_at"], path, "created_at"),
                    settled_at=_nullable_datetime(raw["settled_at"], path, "settled_at"),
                    description=raw["description"],
                )
            )

    return rows


def load_bank_statement(path: Path) -> list[BankRow]:
    """Load and strictly parse ``bank_statement.csv`` into a list of :class:`BankRow`.

    The file must be UTF-8 encoded.  Parsing is atomic — a ``ValueError`` on
    any field aborts the entire load.

    Args:
        path: Filesystem path to the CSV file.

    Returns:
        A list of :class:`BankRow` objects, one per data row.

    Raises:
        ValueError: if any field cannot be coerced to its expected Python type.
        FileNotFoundError: if ``path`` does not exist.
    """
    rows: list[BankRow] = []

    with path.open(encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for raw in reader:
            rows.append(
                BankRow(
                    value_date=_parse_date(raw["value_date"], path, "value_date"),
                    narration=raw["narration"],
                    utr=raw["utr"],
                    credit_amount=_parse_paise(raw["credit_amount"], path, "credit_amount"),
                )
            )

    return rows


def load_ground_truth(path: Path) -> dict[str, GroundTruthEntry]:
    """Load and strictly parse ``ground_truth.json`` into a mapping of
    ``entity_id`` → :class:`GroundTruthEntry`.

    JSON ``null`` values are mapped to ``None``.  Parsing is atomic — a
    ``ValueError`` on any entry aborts the entire load.

    Args:
        path: Filesystem path to the JSON file.

    Returns:
        A dict mapping each ``entity_id`` string to its :class:`GroundTruthEntry`.

    Raises:
        ValueError: if any entry is missing required fields or contains an
            unexpected type.
        FileNotFoundError: if ``path`` does not exist.
    """
    with path.open(encoding="utf-8") as fh:
        try:
            raw_data: object = json.load(fh)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"File '{path}': invalid JSON — {exc}"
            ) from exc

    if not isinstance(raw_data, dict):
        raise ValueError(
            f"File '{path}': expected a JSON object at top level, "
            f"got {type(raw_data).__name__!r}"
        )

    result: dict[str, GroundTruthEntry] = {}
    for entity_id, entry in raw_data.items():
        if not isinstance(entry, dict):
            raise ValueError(
                f"File '{path}': entry for entity_id {entity_id!r} must be a "
                f"JSON object, got {type(entry).__name__!r}"
            )

        # resolution — required string
        if "resolution" not in entry:
            raise ValueError(
                f"File '{path}': field 'resolution' missing for entity_id {entity_id!r}"
            )
        resolution = entry["resolution"]
        if not isinstance(resolution, str):
            raise ValueError(
                f"File '{path}': field 'resolution' for entity_id {entity_id!r} "
                f"must be a string, got {type(resolution).__name__!r}"
            )

        # bank_utr — optional string (JSON null → None)
        if "bank_utr" not in entry:
            raise ValueError(
                f"File '{path}': field 'bank_utr' missing for entity_id {entity_id!r}"
            )
        bank_utr_raw = entry["bank_utr"]
        if bank_utr_raw is not None and not isinstance(bank_utr_raw, str):
            raise ValueError(
                f"File '{path}': field 'bank_utr' for entity_id {entity_id!r} "
                f"must be a string or null, got {type(bank_utr_raw).__name__!r}"
            )
        bank_utr: str | None = bank_utr_raw  # already None or str

        result[entity_id] = GroundTruthEntry(resolution=resolution, bank_utr=bank_utr)

    return result
