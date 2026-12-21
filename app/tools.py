# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Local mock ledger and alert tools for the ambient expense validation agent.

All tools return structured dictionaries for every failure condition (bad input,
missing data, duplicate claims, no matches, or unavailable storage) rather than
raising unhandled exceptions.
"""

from __future__ import annotations

import datetime
import json
import math
import threading
from typing import Any

_LEDGER_LOCK = threading.Lock()
_EXPENSE_LEDGER: dict[str, dict[str, Any]] = {}
_STORE_UNAVAILABLE: bool = False

_VALID_STATUSES = {"APPROVED", "REJECTED"}
_VALID_ROUTES = {"auto_approve", "review_agent", "reject_invalid"}


def reset_ledger() -> None:
    """Clear the in-memory ledger and restore availability (for tests)."""
    global _STORE_UNAVAILABLE
    with _LEDGER_LOCK:
        _EXPENSE_LEDGER.clear()
        _STORE_UNAVAILABLE = False


def set_store_unavailable(unavailable: bool) -> None:
    """Toggle simulated ledger unavailability (for error-handling tests)."""
    global _STORE_UNAVAILABLE
    with _LEDGER_LOCK:
        _STORE_UNAVAILABLE = unavailable


def get_ledger_snapshot() -> dict[str, dict[str, Any]]:
    """Return a shallow copy of the current in-memory ledger (for tests)."""
    with _LEDGER_LOCK:
        return {k: dict(v) for k, v in _EXPENSE_LEDGER.items()}


def record_expense_decision(
    claim_id: str,
    employee_id: str,
    amount: float,
    category: str,
    status: str,
    route: str,
    rationale: str,
    reviewer_notes: str = "",
) -> dict[str, Any]:
    """Record a finalized expense decision in the local in-memory ledger.

    Args:
        claim_id: Unique identifier of the expense claim.
        employee_id: Employee ID or email of the submitter.
        amount: Expense amount in USD.
        category: Expense category (e.g., meals, travel, software).
        status: Final decision status ("APPROVED" or "REJECTED").
        route: Workflow path ("auto_approve", "review_agent", or "reject_invalid").
        rationale: Explanation for the decision.
        reviewer_notes: Optional notes provided by a human reviewer.

    Returns:
        A dictionary containing the recorded ledger entry or a structured error.
    """
    with _LEDGER_LOCK:
        if _STORE_UNAVAILABLE:
            return {
                "status": "error",
                "error_code": "STORE_UNAVAILABLE",
                "message": "The local expense ledger is temporarily unavailable.",
            }

        if not isinstance(claim_id, str) or not claim_id.strip():
            return {
                "status": "error",
                "error_code": "INVALID_INPUT",
                "message": "claim_id must be a non-empty string.",
            }

        if not isinstance(employee_id, str) or not employee_id.strip():
            return {
                "status": "error",
                "error_code": "MISSING_DATA",
                "message": "employee_id is required to record an expense decision.",
            }

        if not isinstance(rationale, str) or not rationale.strip():
            return {
                "status": "error",
                "error_code": "MISSING_DATA",
                "message": "rationale is required to record an expense decision.",
            }

        normalized_status = status.strip().upper() if isinstance(status, str) else ""
        if normalized_status not in _VALID_STATUSES:
            return {
                "status": "error",
                "error_code": "INVALID_INPUT",
                "message": f"Invalid status '{status}'. Expected one of {sorted(_VALID_STATUSES)}.",
            }

        if route not in _VALID_ROUTES:
            return {
                "status": "error",
                "error_code": "INVALID_INPUT",
                "message": f"Invalid route '{route}'. Expected one of {sorted(_VALID_ROUTES)}.",
            }

        try:
            numeric_amount = float(amount)
        except (TypeError, ValueError):
            return {
                "status": "error",
                "error_code": "INVALID_INPUT",
                "message": "amount must be a valid number.",
            }

        if math.isnan(numeric_amount) or math.isinf(numeric_amount):
            return {
                "status": "error",
                "error_code": "INVALID_INPUT",
                "message": "amount must be a finite number.",
            }

        if normalized_status == "APPROVED" and numeric_amount <= 0:
            return {
                "status": "error",
                "error_code": "INVALID_INPUT",
                "message": "Approved expenses must have a positive amount.",
            }

        clean_claim_id = claim_id.strip()
        if clean_claim_id in _EXPENSE_LEDGER:
            return {
                "status": "error",
                "error_code": "DUPLICATE_CLAIM",
                "message": f"Claim '{clean_claim_id}' has already been finalized.",
                "existing_record": dict(_EXPENSE_LEDGER[clean_claim_id]),
            }

        record = {
            "claim_id": clean_claim_id,
            "employee_id": employee_id.strip(),
            "amount": round(numeric_amount, 2),
            "category": (category or "uncategorized").strip(),
            "status": normalized_status,
            "route": route,
            "rationale": rationale.strip(),
            "reviewer_notes": (reviewer_notes or "").strip(),
            "recorded_at": datetime.datetime.now(datetime.UTC).isoformat(),
        }
        _EXPENSE_LEDGER[clean_claim_id] = record
        return {"status": "recorded", "record": dict(record)}


def lookup_employee_expenses(
    employee_id: str,
    claim_id: str = "",
) -> dict[str, Any]:
    """Look up recent expense records for an employee or check for duplicate claim IDs.

    Args:
        employee_id: Employee ID or email to look up in the ledger.
        claim_id: Optional claim ID to check specifically for duplicates.

    Returns:
        A dictionary containing matching ledger records, a not_found status,
        or a structured error dictionary.
    """
    with _LEDGER_LOCK:
        if _STORE_UNAVAILABLE:
            return {
                "status": "error",
                "error_code": "STORE_UNAVAILABLE",
                "message": "The local expense ledger is temporarily unavailable.",
            }

        if not isinstance(employee_id, str) or not employee_id.strip():
            return {
                "status": "error",
                "error_code": "INVALID_INPUT",
                "message": "Provide a non-empty employee_id to look up prior expenses.",
            }

        clean_emp = employee_id.strip().lower()
        clean_claim = claim_id.strip() if isinstance(claim_id, str) else ""

        matches = [
            dict(rec)
            for rec in _EXPENSE_LEDGER.values()
            if rec["employee_id"].lower() == clean_emp
            or (clean_claim and rec["claim_id"] == clean_claim)
        ]

        if not matches:
            return {
                "status": "not_found",
                "employee_id": employee_id.strip(),
                "records": [],
                "message": "No prior expense records found for this employee.",
            }

        return {
            "status": "success",
            "employee_id": employee_id.strip(),
            "count": len(matches),
            "records": matches,
        }


def emit_expense_alert(
    claim_id: str,
    employee_id: str,
    amount: float,
    category: str,
    risk_level: str,
    risk_summary: str,
) -> dict[str, Any]:
    """Emit a structured operational alert for a high-value expense awaiting human review.

    Logs metadata only (omitting raw free-text descriptions) so alerts can be
    routed via Cloud Logging without leaking raw employee claim text.

    Args:
        claim_id: Unique claim identifier.
        employee_id: Submitter identifier.
        amount: Expense amount in USD.
        category: Expense category.
        risk_level: Assessed risk level ("low", "medium", or "high").
        risk_summary: Concise summary of why review is required.

    Returns:
        Confirmation dictionary or structured error on invalid input.
    """
    if not isinstance(claim_id, str) or not claim_id.strip():
        return {
            "status": "error",
            "error_code": "INVALID_INPUT",
            "message": "claim_id must be a non-empty string.",
        }

    try:
        numeric_amount = float(amount)
    except (TypeError, ValueError):
        return {
            "status": "error",
            "error_code": "INVALID_INPUT",
            "message": "amount must be a valid number.",
        }

    normalized_risk = (
        risk_level.strip().lower()
        if isinstance(risk_level, str)
        and risk_level.strip().lower() in {"low", "medium", "high"}
        else "medium"
    )

    log_entry = {
        "severity": "WARNING",
        "alert_type": "expense_review",
        "claim_id": claim_id.strip(),
        "amount": round(numeric_amount, 2),
        "category": (category or "uncategorized").strip(),
        "risk_level": normalized_risk,
        "status": "PENDING_REVIEW",
        "route": "review_agent",
    }
    print(json.dumps(log_entry), flush=True)
    return {
        "status": "alert_emitted",
        "claim_id": claim_id.strip(),
        "employee_id": (employee_id or "unknown").strip(),
        "amount": round(numeric_amount, 2),
        "risk_level": normalized_risk,
        "risk_summary": (risk_summary or "").strip(),
    }
