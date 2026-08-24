"""Callable tool definitions for the ReconLoop agent layer.

Three tools are exposed to the Claude model as Anthropic tool definitions:

- ``lookup_order``    – returns order metadata derived deterministically from the order_id.
- ``lookup_dispute``  – returns dispute status derived deterministically from the dispute_id.
- ``compute_variance`` – given a settlement row and a bank row, computes the numeric gap
  and decomposes it into fee / tax / rounding / unexplained components.

All three are registered in :data:`TOOL_REGISTRY` so the agent loop can dispatch
tool calls by name without reflection, and their Anthropic JSON schemas are collected
in :data:`TOOL_SCHEMAS`.
"""

from __future__ import annotations

import hashlib
from typing import Any, Callable

# ---------------------------------------------------------------------------
# Type aliases
# ---------------------------------------------------------------------------

ToolRegistry = dict[str, Callable[..., dict[str, Any]]]


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


def _stable_int(seed_str: str, low: int, high: int) -> int:
    """Return a deterministic integer in ``[low, high)`` derived from *seed_str*.

    Uses the first 8 bytes of the SHA-256 digest of the UTF-8 encoded string as
    the source of randomness so the result is stable across Python versions and
    platforms.

    Args:
        seed_str: Arbitrary string used as the hash seed.
        low:      Inclusive lower bound.
        high:     Exclusive upper bound.

    Returns:
        An integer in ``[low, high)``.
    """
    digest = hashlib.sha256(seed_str.encode("utf-8")).digest()
    raw = int.from_bytes(digest[:8], "big")
    return low + (raw % (high - low))


def _stable_choice(seed_str: str, choices: list[str]) -> str:
    """Return a deterministic element from *choices* derived from *seed_str*.

    Args:
        seed_str: Arbitrary string used as the hash seed.
        choices:  Non-empty list of candidate values.

    Returns:
        One element of *choices*.
    """
    idx = _stable_int(seed_str, 0, len(choices))
    return choices[idx]


def _iso_datetime(seed_str: str, suffix: str = "") -> str:
    """Return a deterministic ISO-8601 datetime string in 2024.

    Args:
        seed_str: Arbitrary string used as the hash seed.
        suffix:   Optional extra salt to differentiate multiple datetimes for
                  the same seed.

    Returns:
        A string of the form ``"2024-MM-DDTHH:MM:SS+00:00"``.
    """
    month = _stable_int(seed_str + suffix + "M", 1, 13)
    day = _stable_int(seed_str + suffix + "D", 1, 29)   # cap at 28 for safety
    hour = _stable_int(seed_str + suffix + "H", 0, 24)
    minute = _stable_int(seed_str + suffix + "m", 0, 60)
    second = _stable_int(seed_str + suffix + "s", 0, 60)
    return f"2024-{month:02d}-{day:02d}T{hour:02d}:{minute:02d}:{second:02d}+00:00"


# ---------------------------------------------------------------------------
# Tool functions
# ---------------------------------------------------------------------------


def lookup_order(order_id: str) -> dict[str, Any]:
    """Return realistic synthetic order metadata derived deterministically from *order_id*.

    Because ReconLoop operates on synthetic data and has no live order database,
    all metadata is generated via a stable hash of the order ID so that the same
    order ID always returns the same data within a session and across runs.

    Args:
        order_id: The Razorpay-style order identifier (e.g. ``"order_ABC123"``).

    Returns:
        A dict with the following keys:

        - ``order_id``        (str)  – echoed back for easy cross-referencing.
        - ``amount``          (int)  – order amount in paise (50000–500000).
        - ``currency``        (str)  – always ``"INR"``.
        - ``status``          (str)  – one of ``"created"``, ``"attempted"``, ``"paid"``.
        - ``created_at``      (str)  – ISO-8601 datetime string.
        - ``customer_email``  (str)  – synthetic email address.
    """
    amount: int = _stable_int(order_id + "amt", 50_000, 500_001)
    status: str = _stable_choice(order_id + "st", ["created", "attempted", "paid"])
    created_at: str = _iso_datetime(order_id, suffix="created")

    # Build a plausible-looking customer email from the order_id hash
    domains = ["example.com", "testmail.in", "demo.co.in", "sample.org"]
    domain: str = _stable_choice(order_id + "dom", domains)
    name_part: str = hashlib.md5(order_id.encode("utf-8")).hexdigest()[:8]
    customer_email: str = f"customer_{name_part}@{domain}"

    return {
        "order_id": order_id,
        "amount": amount,
        "currency": "INR",
        "status": status,
        "created_at": created_at,
        "customer_email": customer_email,
    }


def lookup_dispute(dispute_id: str) -> dict[str, Any]:
    """Return realistic synthetic dispute metadata derived deterministically from *dispute_id*.

    Because ReconLoop operates on synthetic data and has no live dispute database,
    all metadata is generated via a stable hash of the dispute ID.

    Args:
        dispute_id: The Razorpay-style dispute identifier (e.g. ``"disp_XYZ789"``).

    Returns:
        A dict with the following keys:

        - ``dispute_id``  (str)       – echoed back for easy cross-referencing.
        - ``status``      (str)       – one of ``"open"``, ``"under_review"``, ``"won"``,
          ``"lost"``, ``"closed"``.
        - ``opened_at``   (str)       – ISO-8601 datetime string.
        - ``closed_at``   (str|None)  – ISO-8601 datetime string, or ``None`` if the
          dispute is still open or under review.
        - ``reason``      (str)       – one of several standard dispute reason codes.
        - ``amount``      (int)       – disputed amount in paise (10000–200000).
    """
    statuses = ["open", "under_review", "won", "lost", "closed"]
    status: str = _stable_choice(dispute_id + "st", statuses)

    reasons = [
        "fraudulent",
        "product_not_received",
        "product_unacceptable",
        "duplicate",
        "subscription_canceled",
        "unrecognized",
        "credit_not_processed",
        "general",
    ]
    reason: str = _stable_choice(dispute_id + "rsn", reasons)
    amount: int = _stable_int(dispute_id + "amt", 10_000, 200_001)
    opened_at: str = _iso_datetime(dispute_id, suffix="opened")

    # closed_at is only meaningful once the dispute is resolved
    closed_statuses = {"won", "lost", "closed"}
    closed_at: str | None = (
        _iso_datetime(dispute_id, suffix="closed") if status in closed_statuses else None
    )

    return {
        "dispute_id": dispute_id,
        "status": status,
        "opened_at": opened_at,
        "closed_at": closed_at,
        "reason": reason,
        "amount": amount,
    }


def compute_variance(candidate_pair: dict[str, Any]) -> dict[str, Any]:
    """Compute the numeric variance between a settlement row and a candidate bank row.

    Decomposes the gap between what the bank credited and what the settlement net
    amount predicts into fee deduction, tax deduction, residual rounding, and an
    overall likely category.

    Args:
        candidate_pair: A dict with two keys:

            - ``"settlement_row"`` (dict) – fields from a :class:`~data.loader.SettlementRow`
              including at minimum ``"amount"`` (int), ``"fee"`` (int), ``"tax"`` (int).
            - ``"bank_row"``       (dict) – fields from a :class:`~data.loader.BankRow`
              including at minimum ``"credit_amount"`` (int).

    Returns:
        A dict with the following keys:

        - ``gap_paise``       (int) – signed difference ``bank_credit_amount − net_settlement_amount``.
          Negative means the bank credited less than expected.
        - ``fee_deduction``   (int) – portion of the gap explained by the fee field.
        - ``tax_deduction``   (int) – portion of the gap explained by the tax field.
        - ``rounding``        (int) – residual after subtracting fee and tax from the gap.
        - ``likely_category`` (str) – one of ``"FEE_DEDUCTION"``, ``"TAX_DEDUCTION"``,
          ``"ROUNDING"``, ``"PARTIAL_PAYMENT"``, ``"UNEXPLAINED"``.

    Raises:
        KeyError: if ``candidate_pair`` is missing ``"settlement_row"`` or ``"bank_row"``.
        KeyError: if ``settlement_row`` is missing ``"amount"``, ``"fee"``, or ``"tax"``.
        KeyError: if ``bank_row`` is missing ``"credit_amount"``.
    """
    settlement_row: dict[str, Any] = candidate_pair["settlement_row"]
    bank_row: dict[str, Any] = candidate_pair["bank_row"]

    amount: int = int(settlement_row["amount"])
    fee: int = int(settlement_row["fee"])
    tax: int = int(settlement_row["tax"])
    bank_credit_amount: int = int(bank_row["credit_amount"])

    net_settlement_amount: int = amount - fee - tax

    # Signed gap: positive means bank credited *more* than expected,
    # negative means bank credited *less* than expected.
    gap_paise: int = bank_credit_amount - net_settlement_amount

    # Decompose the gap
    fee_deduction: int = fee if abs(gap_paise) == fee else 0
    tax_deduction: int = tax if abs(gap_paise) == tax else 0

    if fee_deduction == 0 and tax_deduction == 0:
        # Neither fee nor tax fully explains the gap; treat the whole gap as rounding
        # residual if small, otherwise unexplained.
        rounding: int = gap_paise
    else:
        # Subtract whichever component matched; rounding is whatever is left over.
        explained = fee_deduction + tax_deduction
        rounding = abs(gap_paise) - explained

    # Categorise
    likely_category: str
    if gap_paise == 0:
        likely_category = "ROUNDING"          # zero gap — effectively exact
    elif fee_deduction != 0:
        likely_category = "FEE_DEDUCTION"
    elif tax_deduction != 0:
        likely_category = "TAX_DEDUCTION"
    elif abs(gap_paise) <= 2:
        likely_category = "ROUNDING"
    elif bank_credit_amount > 0 and bank_credit_amount < net_settlement_amount:
        likely_category = "PARTIAL_PAYMENT"
    else:
        likely_category = "UNEXPLAINED"

    return {
        "gap_paise": gap_paise,
        "fee_deduction": fee_deduction,
        "tax_deduction": tax_deduction,
        "rounding": rounding,
        "likely_category": likely_category,
    }


# ---------------------------------------------------------------------------
# Registry and Anthropic tool schemas
# ---------------------------------------------------------------------------

TOOL_REGISTRY: ToolRegistry = {
    "lookup_order": lookup_order,
    "lookup_dispute": lookup_dispute,
    "compute_variance": compute_variance,
}

TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "name": "lookup_order",
        "description": (
            "Return metadata for a Razorpay order given its order_id. "
            "Returns amount (int paise), currency, status (created/attempted/paid), "
            "created_at (ISO datetime), and customer_email."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "order_id": {
                    "type": "string",
                    "description": (
                        "The Razorpay order identifier to look up "
                        "(e.g. 'order_ABC123')."
                    ),
                }
            },
            "required": ["order_id"],
        },
    },
    {
        "name": "lookup_dispute",
        "description": (
            "Return the status and timeline of a payment dispute given its dispute_id. "
            "Returns status (open/under_review/won/lost/closed), opened_at, closed_at "
            "(null if not yet resolved), reason, and amount (int paise)."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "dispute_id": {
                    "type": "string",
                    "description": (
                        "The Razorpay dispute identifier to look up "
                        "(e.g. 'disp_XYZ789')."
                    ),
                }
            },
            "required": ["dispute_id"],
        },
    },
    {
        "name": "compute_variance",
        "description": (
            "Given a settlement row and a candidate bank row, compute the signed numeric "
            "gap (bank_credit_amount − net_settlement_amount) and decompose it into "
            "fee_deduction, tax_deduction, rounding, and a likely_category "
            "(FEE_DEDUCTION / TAX_DEDUCTION / ROUNDING / PARTIAL_PAYMENT / UNEXPLAINED)."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "candidate_pair": {
                    "type": "object",
                    "description": (
                        "An object containing 'settlement_row' (with at minimum 'amount', "
                        "'fee', 'tax' fields in integer paise) and 'bank_row' (with at "
                        "minimum 'credit_amount' in integer paise)."
                    ),
                    "properties": {
                        "settlement_row": {
                            "type": "object",
                            "description": "Settlement report row fields.",
                            "properties": {
                                "amount": {
                                    "type": "integer",
                                    "description": "Transaction amount in paise.",
                                },
                                "fee": {
                                    "type": "integer",
                                    "description": "MDR fee in paise.",
                                },
                                "tax": {
                                    "type": "integer",
                                    "description": "GST on fee in paise.",
                                },
                            },
                            "required": ["amount", "fee", "tax"],
                        },
                        "bank_row": {
                            "type": "object",
                            "description": "Bank statement row fields.",
                            "properties": {
                                "credit_amount": {
                                    "type": "integer",
                                    "description": "Bank credit amount in paise.",
                                }
                            },
                            "required": ["credit_amount"],
                        },
                    },
                    "required": ["settlement_row", "bank_row"],
                }
            },
            "required": ["candidate_pair"],
        },
    },
]
