# expense-validation-agent

Ambient employee expense validation agent built with **ADK 2.0 graph `Workflow`** and `agents-cli` (`v1.18.1`).

- **Standard claims (`< $100.00`):** Deterministically routed to `auto_approve` (zero LLM calls on structured JSON / Pub/Sub payloads).
- **Large claims (`>= $100.00`):** Deterministically routed to `review_agent` (LLM risk assessment + operational alert + human-in-the-loop pause via ADK 2.0 `RequestInput` + resume finalization).
- **Ambient trigger:** Exposes `/apps/app/trigger/pubsub` (`trigger_sources=["pubsub"]`) alongside native ADK `/run_sse`, A2A JSON-RPC, and Agent Runtime `:streamQuery` endpoints.

## Project Structure

```
expense-validation-agent/
├── app/                       # Core agent code
│   ├── agent.py               # ADK 2.0 Workflow (intake_claim, extract_claim, route_expense, auto_approve, review_agent)
│   ├── schemas.py             # Pydantic models (ExpenseClaim, ExtractedClaim, ReviewBrief, ExpenseDecision)
│   ├── tools.py               # Local mock ledger and alert tools (record_expense_decision, lookup_employee_expenses, emit_expense_alert)
│   ├── fast_api_app.py        # FastAPI server with Pub/Sub trigger, A2A, and Agent Runtime routes
│   └── app_utils/             # App utilities and helpers
├── tests/                     # Unit, integration, E2E, and behavioral eval tests
├── .agents-cli-spec.md        # Approved agent specification
├── GEMINI.md                  # AI-assisted development guide
└── pyproject.toml             # Project dependencies
```

> 💡 **Tip:** Use [Antigravity CLI](https://antigravity.google/) for AI-assisted development - project context is pre-configured in `GEMINI.md`.

## Requirements

Before you begin, ensure you have:
- **uv**: Python package manager (used for all dependency management in this project) - [Install](https://docs.astral.sh/uv/getting-started/installation/) ([add packages](https://docs.astral.sh/uv/concepts/dependencies/) with `uv add <package>`)
- **agents-cli**: Agents CLI - Install with `uv tool install google-agents-cli`
- **Google Cloud SDK**: For GCP services - [Install](https://cloud.google.com/sdk/docs/install)


## Quick Start

Install `agents-cli` and its skills if not already installed:

```bash
uvx google-agents-cli setup
```

Install required packages:

```bash
agents-cli install
```

Test the agent with a local web server:

```bash
agents-cli playground
```

You can also use features from the [ADK](https://adk.dev/) CLI with `uv run adk`.

## Commands

| Command              | Description                                                                                 |
| -------------------- | ------------------------------------------------------------------------------------------- |
| `agents-cli install` | Install dependencies using uv                                                         |
| `agents-cli playground` | Launch local development environment                                                  |
| `agents-cli lint`    | Run code quality checks                                                               |
| `agents-cli eval`    | Evaluate agent behavior (generate, grade, analyze, and more — see `agents-cli eval --help`) |
| `uv run pytest tests/unit tests/integration` | Run unit and integration tests                                                        |
| `agents-cli deploy`  | Deploy agent to Agent Runtime                                                                |
| `agents-cli publish gemini` | Register deployed agent with Gemini                                    || [A2A Inspector](https://github.com/a2aproject/a2a-inspector) | Launch A2A Protocol Inspector                                                        |

## 🛠️ Project Management

| Command | What It Does |
|---------|--------------|
| `agents-cli scaffold enhance` | Add CI/CD pipelines and Terraform infrastructure |
| `agents-cli infra cicd` | One-command setup of entire CI/CD pipeline + infrastructure |
| `agents-cli scaffold upgrade` | Auto-upgrade to latest version while preserving customizations |

---

## Development

Edit your agent logic in `app/agent.py` and test with `agents-cli playground` - it auto-reloads on save.

## Deployment

```bash
gcloud config set project <your-project-id>
agents-cli deploy
```

To add CI/CD and Terraform, run `agents-cli scaffold enhance`.
To set up your production infrastructure, run `agents-cli infra cicd`.

## Observability

Built-in telemetry exports to Cloud Trace, BigQuery, and Cloud Logging.

## A2A Inspector

This agent supports the [A2A Protocol](https://a2a-protocol.org/). Use the [A2A Inspector](https://github.com/a2aproject/a2a-inspector) to test interoperability.
See the [A2A Inspector docs](https://github.com/a2aproject/a2a-inspector) for details.
