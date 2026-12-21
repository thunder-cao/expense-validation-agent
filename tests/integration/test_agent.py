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

"""Integration tests covering ADK streaming, Pub/Sub triggers, and HITL resume."""

from __future__ import annotations

import base64
import json
from typing import Any

import httpx
import pytest
import pytest_asyncio
from google.adk.agents.run_config import RunConfig, StreamingMode
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

from app.agent import app as adk_app
from app.fast_api_app import app as fastapi_app
from app.tools import get_ledger_snapshot, reset_ledger


@pytest.fixture(autouse=True)
def _clean_ledger():
    reset_ledger()
    yield
    reset_ledger()


@pytest_asyncio.fixture
async def client():
    transport = httpx.ASGITransport(app=fastapi_app)
    async with httpx.AsyncClient(
        transport=transport, base_url="http://testserver"
    ) as c:
        yield c


def _make_pubsub_payload(
    expense: dict[str, Any], subscription: str = "expense-sub"
) -> dict[str, Any]:
    encoded = base64.b64encode(json.dumps(expense).encode()).decode()
    return {
        "message": {
            "data": encoded,
            "attributes": {"source": "integration-test"},
        },
        "subscription": subscription,
    }


def _find_pending_interrupt(
    sessions: list[dict[str, Any]], claim_id: str
) -> tuple[str, str]:
    """Scan ADK session events for an unanswered adk_request_input for claim_id."""
    target_id = f"approve_{claim_id}"
    for session in sessions:
        events = session.get("events") or []
        answered_ids: set[str] = set()
        pending_calls: list[str] = []
        for event in events:
            content = event.get("content") or {}
            for part in content.get("parts") or []:
                fc = part.get("functionCall") or part.get("function_call")
                fr = part.get("functionResponse") or part.get("function_response")
                if fc and fc.get("name") == "adk_request_input":
                    pending_calls.append(fc.get("id", ""))
                if fr and fr.get("name") == "adk_request_input":
                    answered_ids.add(fr.get("id", ""))
        for cid in pending_calls:
            if cid == target_id and cid not in answered_ids:
                return session["id"], cid
    raise AssertionError(f"No pending adk_request_input found for {claim_id}")


def test_agent_stream() -> None:
    """Integration test verifying streaming output for a standard expense claim."""
    session_service = InMemorySessionService()
    session = session_service.create_session_sync(
        user_id="test_user", app_name=adk_app.name
    )
    runner = Runner(app=adk_app, session_service=session_service)

    payload = json.dumps(
        {
            "claim_id": "EXP-STREAM-1",
            "employee_id": "emp-1",
            "amount": 35.00,
            "category": "meals",
            "description": "Coffee with client",
        }
    )
    message = types.Content(role="user", parts=[types.Part.from_text(text=payload)])

    events = list(
        runner.run(
            new_message=message,
            user_id="test_user",
            session_id=session.id,
            run_config=RunConfig(streaming_mode=StreamingMode.SSE),
        )
    )
    assert len(events) > 0, "Expected at least one event"
    assert any(
        event.content
        and event.content.parts
        and any(part.text for part in event.content.parts)
        for event in events
    ), "Expected at least one event with text content"
    assert get_ledger_snapshot()["EXP-STREAM-1"]["status"] == "APPROVED"


@pytest.mark.asyncio
async def test_pubsub_trigger_auto_approve_and_subscription_normalization(
    client: httpx.AsyncClient,
) -> None:
    """Pub/Sub trigger auto-approves claims < $100 and normalizes full subscription paths."""
    payload = _make_pubsub_payload(
        {
            "claim_id": "EXP-PS-45",
            "employee_id": "bob@company.com",
            "amount": 45.00,
            "category": "meals",
            "description": "Team lunch",
            "date": "2026-12-21",
        },
        subscription="projects/finops-assessment-tooling/subscriptions/expense-sub",
    )
    resp = await client.post("/apps/app/trigger/pubsub", json=payload)
    assert resp.status_code == 200
    assert resp.json()["status"] == "success"
    assert get_ledger_snapshot()["EXP-PS-45"]["status"] == "APPROVED"

    # Normalized short subscription name is used as session user_id
    sessions_resp = await client.get("/apps/app/users/expense-sub/sessions")
    assert sessions_resp.status_code == 200
    assert len(sessions_resp.json()) >= 1


@pytest.mark.asyncio
async def test_pubsub_trigger_review_agent_pause_and_hitl_resume(
    client: httpx.AsyncClient,
) -> None:
    """Claims >= $100 trigger review_agent, pause with RequestInput, and resume via POST /run."""
    claim_id = "EXP-PS-250"
    payload = _make_pubsub_payload(
        {
            "claim_id": claim_id,
            "employee_id": "alice@company.com",
            "amount": 250.00,
            "category": "travel",
            "description": "Flight to NYC for FinOps summit",
            "date": "2026-12-21",
        },
        subscription="expense-hitl-sub",
    )
    resp = await client.post("/apps/app/trigger/pubsub", json=payload)
    assert resp.status_code == 200
    assert resp.json()["status"] == "success"
    assert claim_id not in get_ledger_snapshot()

    # Discover pending RequestInput in ADK session events
    list_resp = await client.get("/apps/app/users/expense-hitl-sub/sessions")
    assert list_resp.status_code == 200
    detailed_sessions = []
    for summary in list_resp.json():
        s_resp = await client.get(
            f"/apps/app/users/expense-hitl-sub/sessions/{summary['id']}"
        )
        assert s_resp.status_code == 200
        detailed_sessions.append(s_resp.json())

    session_id, interrupt_id = _find_pending_interrupt(detailed_sessions, claim_id)

    # Resume workflow with explicit manager approval
    resume_body = {
        "appName": "app",
        "userId": "expense-hitl-sub",
        "sessionId": session_id,
        "newMessage": {
            "role": "user",
            "parts": [
                {
                    "functionResponse": {
                        "id": interrupt_id,
                        "name": "adk_request_input",
                        "response": {
                            "result": json.dumps(
                                {
                                    "decision": "approve",
                                    "reviewer_notes": "Approved for Q4 summit travel",
                                }
                            )
                        },
                    }
                }
            ],
        },
    }
    resume_resp = await client.post("/run", json=resume_body)
    assert resume_resp.status_code == 200
    events = resume_resp.json()
    dict_outputs = [e["output"] for e in events if isinstance(e.get("output"), dict)]
    assert dict_outputs
    assert dict_outputs[-1]["status"] == "APPROVED"
    assert dict_outputs[-1]["route"] == "review_agent"
    assert get_ledger_snapshot()[claim_id]["status"] == "APPROVED"
