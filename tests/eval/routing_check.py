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

"""Deterministic code metric verifying workflow routing and RequestInput HITL pauses."""

from __future__ import annotations

from typing import Any


def _extract_trace_signals(instance: dict[str, Any]) -> tuple[set[str], str]:
    """Collect tool/function call names and combined model text from an eval trace."""
    function_calls: set[str] = set()
    texts: list[str] = []

    resp = instance.get("response")
    if isinstance(resp, dict):
        for part in resp.get("parts") or []:
            if isinstance(part, dict) and part.get("text"):
                texts.append(str(part["text"]))
    elif isinstance(resp, str):
        texts.append(resp)

    agent_data = instance.get("agent_data") or {}
    for turn in agent_data.get("turns") or []:
        for event in turn.get("events") or []:
            content = event.get("content") or {}
            for part in content.get("parts") or []:
                if not isinstance(part, dict):
                    continue
                fc = part.get("function_call") or part.get("functionCall")
                if isinstance(fc, dict) and fc.get("name"):
                    function_calls.add(str(fc["name"]))
                if part.get("text") and event.get("author") != "user":
                    texts.append(str(part["text"]))

    return function_calls, "\n".join(texts)


def evaluate(instance: dict[str, Any]) -> dict[str, Any]:
    """Verify expected_route and expect_request_input deterministically on the trace."""
    expected_route = instance.get("expected_route")
    expect_hitl = instance.get("expect_request_input")
    function_calls, model_text = _extract_trace_signals(instance)

    failures: list[str] = []

    has_request_input = (
        "adk_request_input" in function_calls or "RequestInput" in model_text
    )
    if expect_hitl is True and not has_request_input:
        failures.append(
            f"Expected adk_request_input HITL pause, but saw function_calls={sorted(function_calls)}."
        )
    if expect_hitl is False and "adk_request_input" in function_calls:
        failures.append("Did not expect adk_request_input HITL pause on this route.")

    if (
        expected_route
        and f"`{expected_route}`" not in model_text
        and expected_route not in model_text
    ):
        failures.append(
            f"Expected route '{expected_route}' to be reported in model output."
        )

    if expected_route == "review_agent":
        if "emit_expense_alert" not in function_calls:
            failures.append("Expected review_agent to invoke emit_expense_alert.")
        if "lookup_employee_expenses" not in function_calls:
            failures.append("Expected review_agent to invoke lookup_employee_expenses.")

    if failures:
        return {"score": 0.0, "explanation": " | ".join(failures)}
    return {
        "score": 1.0,
        "explanation": (
            f"Verified route={expected_route}, hitl_pause={has_request_input}, "
            f"calls={sorted(function_calls)}."
        ),
    }
