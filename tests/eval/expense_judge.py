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

"""Local claim-based LLM judge for expense policy compliance (0.0 to 1.0)."""

from __future__ import annotations

import json
import threading
from typing import Any

from google import genai
from google.genai import types
from pydantic import BaseModel

_local = threading.local()


class _ClaimVerdict(BaseModel):
    rubric_id: str
    passed: bool
    reason: str


class _JudgeOutput(BaseModel):
    verdicts: list[_ClaimVerdict]
    explanation: str


def _client() -> genai.Client:
    """One client per grading thread."""
    client = getattr(_local, "client", None)
    if client is None:
        client = _local.client = genai.Client()
    return client


def evaluate(instance: dict[str, Any]) -> dict[str, Any]:
    """Grade per-case rubric claims against the agent response and trace."""
    rubrics = [
        {
            "rubric_id": r.get("rubric_id", f"r{idx}"),
            "description": r["content"]["property"]["description"],
        }
        for g in (instance.get("rubric_groups") or {}).values()
        for idx, r in enumerate(g.get("rubrics") or [])
    ]
    if not rubrics:
        return {"score": 1.0, "explanation": "No rubrics specified for this case."}

    prompt = (
        "You are a strict FinOps QA evaluator. Check each rubric claim independently "
        "(pass=true only if clearly satisfied by the response and/or trace).\n\n"
        f"User Prompt: {json.dumps(instance.get('prompt', ''))}\n"
        f"Final Response: {json.dumps(instance.get('response', ''))}\n"
        f"Full Agent Trace: {json.dumps(instance.get('agent_data', ''))}\n"
        f"Rubric Claims to Verify: {json.dumps(rubrics)}\n"
    )

    response = _client().models.generate_content(
        model="gemini-4-hydrogen",
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=_JudgeOutput,
        ),
    )
    parsed = response.parsed
    if parsed is None or not parsed.verdicts:
        return {
            "score": 0.0,
            "explanation": f"Judge returned no verdicts: {response.text}",
        }

    passed_count = sum(1 for v in parsed.verdicts if v.passed)
    score = round(passed_count / len(parsed.verdicts), 4)
    failed_notes = [
        f"{v.rubric_id}: {v.reason}" for v in parsed.verdicts if not v.passed
    ]
    explanation = (
        "; ".join(failed_notes)
        if failed_notes
        else parsed.explanation or "All rubric claims passed."
    )
    return {"score": score, "explanation": explanation}
