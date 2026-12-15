---
title: Jobs AI Agent
emoji: 🎯
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
pinned: false
---

# Jobs AI Agent

An agentic system for job search: it discovers listings across multiple job boards, scores
them against a real candidate profile, tailors a resume and cover letter per job description,
and helps with recruiter outreach — all through a Streamlit dashboard.

The core design constraint driving most of the architecture: **an AI resume tool is only
useful if it never lies about your experience.** Every generation path here is built around
that — grounding agent output in a single verified source of truth, validating it in code
(not just prompting for it), and keeping a human in the loop before anything is sent.

## Architecture

```mermaid
flowchart TD
    subgraph Ingestion
        GH[Greenhouse API]
        LV[Lever API]
        RM[Remotive API]
        JB[Jobicy API]
    end

    GH --> MATCH
    LV --> MATCH
    RM --> MATCH
    JB --> MATCH

    subgraph GRAPH["LangGraph application_graph — one thread per job"]
        MATCH[match<br/>sentence-transformers embeddings] -->|below threshold| DISCARD[discard]
        MATCH -->|matched| PAUSE1(("⏸ wait in<br/>Review Queue"))
        PAUSE1 -->|you open the job| KW

        subgraph TD_GRAPH["tailor_draft subgraph"]
            KW[keyword_tailor] --> SELECT[select_bullets<br/>Tailoring Agent: real bullets only]
            SELECT --> REWRITE[rewrite_bullets<br/>Rewrite Agent: wording only,<br/>guards against changed numbers]
            KW --> COVER[draft_cover_letter<br/>Draft Agent: flags ungrounded claims]
        end

        REWRITE --> REVIEW{"⏸ human_review<br/>edit in browser, then Approve"}
        COVER --> REVIEW
    end

    MATCH --> STORE[(SQLite job store)]

    subgraph MCP["MCP layer — the only path to real profile data"]
        PS[profile_server.py<br/>get_profile_summary / get_experiences /<br/>get_projects / get_work_auth_answer]
        GS[gmail_server.py<br/>send_email]
    end

    PD[(profile_data/*.yaml)] --> PS
    PS -.MCP tool calls.-> SELECT
    PS -.MCP tool calls.-> COVER

    REVIEW --> DOWNLOAD[Download resume/cover letter]
    REVIEW --> SEND[Send outreach via Gmail]
    SEND -.MCP tool call.-> GS
```

**Two tailoring modes**, chosen automatically based on whether `ANTHROPIC_API_KEY` is set:

- **Local mode** (no API key): `tailor/keyword_tailor.py` — deterministic keyword-overlap
  scoring between the job description and your real bullets. Zero cost, zero API calls, works
  offline.
- **AI mode** (API key present): `tailor/agent.py`'s `TailoringAgent` reads the full job
  description (including any "About the company" section) and selects/orders bullets by
  genuine relevance, `tailor/rewrite_agent.py` rephrases wording to echo the JD's own
  terminology, and `draft/agent.py`'s `DraftAgent` writes a cover letter and outreach emails
  that reference the company's actual stated mission and connect it to real projects.

## Orchestration (LangGraph)

The app runs every job through one LangGraph state machine, `application_graph` in
`orchestrator/graph.py`:

```
START → match ─┬─→ ⏸ tailor_draft → ⏸ human_review → END
               └─→ discard → END
```

Each job is its own graph thread (`thread_id` = the job's dedup key), saved by a checkpointer,
so a job's run can stop and pick up later. It pauses at two points, both human-in-the-loop:

1. **Before `tailor_draft`.** **Discover** runs every fetched job through `match`. Jobs below
   the threshold go to `discard`; matched jobs pause and wait in the **Review Queue**. Claude
   is only called when you open a job with **Tailor & Draft →**, which resumes that job's thread.
   Without this pause, one search would draft every matched job.
2. **Inside `human_review`.** The drafts wait for you to edit them. **✓ Approve** resumes the
   thread with your final text, the run ends, and the job leaves the Review Queue.
   **Regenerate** runs the job through the graph again for a new draft.

`tailor_draft` is a subgraph of its own:

```
keyword_tailor ─┬─ AI mode ────→ select_bullets → rewrite_bullets ─→ END
                │                draft_cover_letter ───────────────→ END   (runs in parallel)
                └─ local mode ─→ template_cover_letter ────────────→ END
```

The cover letter is drafted from the profile and the job description alone, so it runs at the
same time as bullet selection and rewriting. That saves one Claude call's worth of waiting per
job. Each node still reads profile data through MCP, the same as calling the agents directly.

Matching for a whole search is done in one vectorised embedding pass; each job's `match` node
then applies the threshold and routes it. Checkpoints are kept in memory: they survive
Streamlit reruns but not an app restart. After a restart, opening a job re-runs `match` (fast,
no Claude calls) before drafting.

## Why MCP

Every agent that touches profile data does it through `mcp_servers/profile_server.py` — a
[Model Context Protocol](https://modelcontextprotocol.io/) server that loads
`profile_data/*.yaml` once and exposes it as tools (`get_profile_summary`, `get_experiences`,
`get_projects`, `get_work_auth_answer`). Agents call these tools via `candidate/mcp_client.py`
instead of importing the YAML directly.

This isn't agent-to-agent communication — the servers are plain deterministic Python (read a
file, send an email), not autonomous agents. What MCP buys here is a **single, structured
access boundary**: because there's exactly one path real data can take into an agent's prompt,
the fabrication guardrails below only have to trust that one path, instead of every place in
the codebase that might read profile data.

Outbound Gmail sending goes through the same pattern (`mcp_servers/gmail_server.py`), so the
send action is a tool call an agent/UI invokes explicitly — not something baked into the
generation step.

## The fabrication guardrails (the part that actually enforces "no lying")

Prompts *ask* the model not to invent things. That's necessary but not sufficient — the real
guarantees are enforced in code:

| Task | Mechanism | Where |
|---|---|---|
| Bullet **selection** | Every bullet Claude returns is checked against the real bullet set fetched via MCP; any non-verbatim match raises an error and falls back to returning your real bullets directly | `tailor/agent.py::_validate_no_fabrication` |
| Bullet **rewriting** | Numbers/percentages are extracted from the original and the rewrite and compared; any mismatch discards the rewrite and keeps your original wording | `tailor/rewrite_agent.py::_numbers` |
| Free-text generation (cover letters, outreach emails) | Prompt requires an explicit `[NEEDS HUMAN REVIEW — not grounded in profile KB]` marker on any ungrounded claim; occurrences are logged | `draft/agent.py` |
| Work-authorization answers | Never generated — always echoed verbatim from `work_auth.yaml` via a locked lookup | `mcp_servers/profile_server.py::get_work_auth_answer` |
| CI gate | `eval/harness.py` re-checks faithfulness, tailoring relevance, and work-auth integrity; wired as a required step in `.github/workflows/ci.yml` | `eval/harness.py` |

Nothing is ever sent or downloaded without a human seeing it first — every generated
resume/cover letter/outreach email opens in an editable text box with an explicit
review-and-confirm step before the Send button is even clickable.

## Repository layout

```
app/            Streamlit dashboard — the only UI, 4 tabs (Discover, Review Queue,
                Tailor & Draft, My Profile)
core/           Pydantic schemas (Job, Profile) and storage (SQLite via SQLAlchemy)
ingestion/      Adapters for Greenhouse, Lever, Remotive, Jobicy job APIs
candidate/      Profile knowledge base loader + the MCP client agents use to read it
match/          Semantic match scoring (sentence-transformers embeddings, local, free)
tailor/         keyword_tailor.py (free/local) and agent.py + rewrite_agent.py (AI mode)
draft/          Cover letter and recruiter-outreach-email generation (grounded, flagged)
outreach/       Recruiter discovery helpers (LinkedIn search links, company-site lookup)
                and the Gmail MCP client
mcp_servers/    profile_server.py and gmail_server.py — the two MCP tool servers
orchestrator/   LangGraph pipeline the app runs (match → tailor_draft → human_review, with
                discard for low scores) — see "Orchestration (LangGraph)" above.
profile_data/   Your real profile as YAML (gitignored where sensitive — see below)
eval/           Faithfulness/relevance eval harness, run as a CI gate
fill/           Placeholder for future ATS auto-fill — not yet implemented
tests/          pytest suite (no live LLM calls)
```

## Setup

```bash
git clone <this repo>
cd Jobs_AI_Agent
python3.11 -m venv .venv
.venv/bin/pip install -e ".[dev]"
```

Copy the example config files and fill in your real values:

```bash
cp .env.example .env
cp profile_data/meta.example.yaml profile_data/meta.yaml
cp profile_data/work_auth.example.yaml profile_data/work_auth.yaml
```

Then edit `profile_data/*.yaml` with your real experience, projects, education, and skills —
these files are the only source of truth agents are allowed to draw from.

`.env` variables:

| Variable | Required? | Purpose |
|---|---|---|
| `ANTHROPIC_API_KEY` | No | Enables AI-mode tailoring, drafting, and rewriting. Without it, the app runs entirely in free local/keyword mode. |
| `GMAIL_ADDRESS` / `GMAIL_APP_PASSWORD` | No | Enables sending recruiter outreach emails from the app. Requires a Gmail [App Password](https://myaccount.google.com/apppasswords) (needs 2-Step Verification on), not your regular password. |
| `DATABASE_URL`, `CHROMA_PERSIST_DIR` | No | Default to local SQLite/Chroma — override for a different backend. |
| `USAJOBS_API_KEY`, `SLACK_WEBHOOK_URL` | No | Optional integrations, unused by default. |
| `PROFILE_META_YAML`, `PROFILE_WORK_AUTH_YAML` | Deploy only | Raw YAML text for the two gitignored profile files. On a host like Hugging Face Spaces where the real files aren't in the repo, set these as secrets and `candidate/kb.py` reads them instead. If unset, it falls back to the redacted `*.example.yaml` files so the app still boots. |

## Deploying to Hugging Face Spaces

The repo deploys as a **Docker Space** (HF no longer offers a native Streamlit SDK). The YAML
front-matter at the top of this README declares `sdk: docker` and the port; `Dockerfile` pins
Python 3.11, installs CPU-only torch plus `requirements.txt`, pre-downloads the embedding
model, and runs Streamlit on 7860 as the non-root user HF expects. Create a Space (SDK:
Docker), push this repo to it, then add these under **Settings → Variables and secrets**:

- `ANTHROPIC_API_KEY`, `GMAIL_ADDRESS`, `GMAIL_APP_PASSWORD` — same as `.env`
- `PROFILE_META_YAML`, `PROFILE_WORK_AUTH_YAML` — paste the full contents of your local
  `profile_data/meta.yaml` and `work_auth.yaml` (they're gitignored, so this is how the
  deployed app gets your real contact info and work-auth answers)

The MCP servers run as subprocesses inside the Space container; `candidate/mcp_client.py` and
`outreach/mcp_client.py` pass the full environment through to them so these secrets are visible
there too (the MCP SDK strips the environment by default).

Note `jobs.db` is gitignored and the Space's filesystem is ephemeral, so the job store starts
empty on each restart — fine for a demo, but swap `DATABASE_URL` to a hosted Postgres if you
need persistence.

## Running it

```bash
./run.sh
```

This is `.venv/bin/streamlit run app/main.py`. To try local mode without removing your key
from `.env`, run `ANTHROPIC_API_KEY= ./run.sh`. The empty value wins over `.env` for that run
only, and the sidebar shows "Local mode". First launch installs/imports
`sentence-transformers` (used for semantic match scoring) lazily on your first search — this
can take a while depending on your machine and network, but only happens once per process.

## Testing

```bash
.venv/bin/pytest tests/ -v
.venv/bin/python -m eval.harness
```

Both run in CI (`.github/workflows/ci.yml`) on every push/PR to `main`, alongside `ruff` for
linting and `mypy` (advisory) for type checking. Unit tests use a dummy API key and never make
live LLM calls.

## Tech stack

Python 3.11 · Streamlit · LangGraph · Anthropic Claude API · MCP · sentence-transformers ·
ChromaDB · SQLAlchemy/SQLite · httpx · Pydantic
