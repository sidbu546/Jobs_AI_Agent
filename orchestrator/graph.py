"""LangGraph orchestration for tailoring and drafting.

Two graphs:

``tailor_draft_graph`` — what the Streamlit "Tailor & Draft" tab runs::

    START → keyword_tailor ─┬─(LLM)──→ select_bullets → rewrite_bullets ─→ END
                            │          draft_cover_letter ───────────────→ END
                            └─(no LLM)→ template_cover_letter ───────────→ END

  With an API key, ``select_bullets`` and ``draft_cover_letter`` start in the
  same step and run in parallel: the cover letter is drafted from the profile
  and job description alone, so it doesn't wait for the bullet work.

``application_graph`` — the full per-job pipeline the app runs::

    START → match ─┬─→ ⏸ tailor_draft (the graph above) → ⏸ human_review → END
                   └─→ discard → END

  Each job is its own thread (thread_id = job.dedup_key) with a checkpointer,
  so a job's run can stop and be resumed later:

  ⏸ before tailor_draft — Discover runs every fetched job through ``match``;
     matched jobs pause here and wait in the Review Queue. Claude is only
     called when the user opens a job (``draft_for_job`` resumes the thread).
  ⏸ inside human_review — the drafts wait for the user to edit and approve
     (``approve_job`` resumes the thread with their final text).

All profile data still comes from the MCP profile server: the agents each node
calls (TailoringAgent, DraftAgent) read it through candidate.mcp_client.
"""

from __future__ import annotations

import copy
import hashlib
import logging
import threading
from typing import TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from core.config import settings
from core.schemas import Job, Profile
from tailor.keyword_tailor import build_cover_letter, keyword_tailor

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------


class TailorDraftState(TypedDict, total=False):
    job: Job
    profile: Profile
    use_llm: bool
    kw_tailored: dict
    tailored: dict
    cover_letter: str


class ApplicationState(TailorDraftState, total=False):
    threshold: float
    prescored: bool  # job.match_score already computed in a batch — match only applies threshold
    match_score: float
    skip_reason: str
    human_approved: bool
    final_resume: str
    answers: dict[str, str]
    prefill_data: dict


# ---------------------------------------------------------------------------
# Tailor & draft nodes — each returns only the keys it writes, so the two
# parallel branches never write the same key.
# ---------------------------------------------------------------------------


def node_keyword_tailor(state: TailorDraftState) -> dict:
    """Cheap local pass. Its matched keywords are shown in either mode."""
    return {"kw_tailored": keyword_tailor(state["job"], state["profile"])}


def node_select_bullets(state: TailorDraftState) -> dict:
    """Claude picks and orders real bullets (verbatim) from the MCP inventory."""
    from tailor.agent import TailoringAgent

    tailored = TailoringAgent().tailor(state["job"])
    tailored["matched_keywords"] = state["kw_tailored"]["matched_keywords"]
    logger.info("Selected bullets for %s @ %s", state["job"].title, state["job"].company)
    return {"tailored": tailored}


def node_rewrite_bullets(state: TailorDraftState) -> dict:
    """Claude rephrases the selected bullets in the job's language (facts guarded)."""
    from tailor.rewrite_agent import RewriteAgent

    tailored = copy.deepcopy(state["tailored"])
    slots: list[tuple[list[str], int]] = []
    for section in (*tailored.get("experiences", []), *tailored.get("projects", [])):
        bullets = section.get("selected_bullets", [])
        slots.extend((bullets, i) for i in range(len(bullets)))

    if slots:
        originals = [bullets[i] for bullets, i in slots]
        rewritten = RewriteAgent().rewrite_bullets(originals, state["job"])
        for (bullets, i), new_bullet in zip(slots, rewritten):
            bullets[i] = new_bullet

    tailored["method"] = "Claude-select + Claude-rewrite"
    logger.info("Rewrote %d bullets for %s", len(slots), state["job"].title)
    return {"tailored": tailored}


def node_draft_cover_letter(state: TailorDraftState) -> dict:
    """Claude drafts the cover letter from the MCP profile summary + job description."""
    from draft.agent import DraftAgent

    cover = DraftAgent().draft_cover_letter(state["job"])
    logger.info("Cover letter drafted for %s @ %s", state["job"].title, state["job"].company)
    return {"cover_letter": cover}


def node_template_cover_letter(state: TailorDraftState) -> dict:
    """No API key: keyword selection + template cover letter, no LLM calls."""
    tailored = state["kw_tailored"]
    return {
        "tailored": tailored,
        "cover_letter": build_cover_letter(state["job"], state["profile"], tailored),
    }


def route_after_keyword(state: TailorDraftState) -> list[str] | str:
    if state.get("use_llm"):
        return ["select_bullets", "draft_cover_letter"]  # fan out: run in parallel
    return "template_cover_letter"


def build_tailor_draft_graph():
    g = StateGraph(TailorDraftState)

    g.add_node("keyword_tailor", node_keyword_tailor)
    g.add_node("select_bullets", node_select_bullets)
    g.add_node("rewrite_bullets", node_rewrite_bullets)
    g.add_node("draft_cover_letter", node_draft_cover_letter)
    g.add_node("template_cover_letter", node_template_cover_letter)

    g.add_edge(START, "keyword_tailor")
    g.add_conditional_edges(
        "keyword_tailor",
        route_after_keyword,
        ["select_bullets", "draft_cover_letter", "template_cover_letter"],
    )
    g.add_edge("select_bullets", "rewrite_bullets")
    g.add_edge("rewrite_bullets", END)
    g.add_edge("draft_cover_letter", END)
    g.add_edge("template_cover_letter", END)

    return g.compile()


tailor_draft_graph = build_tailor_draft_graph()


# ---------------------------------------------------------------------------
# Full per-job pipeline
# ---------------------------------------------------------------------------

# Building a MatchAgent embeds the profile, so reuse one per (profile, threshold).
_match_agents: dict[tuple[str, float], object] = {}
_match_agents_lock = threading.Lock()


def _match_agent(profile: Profile, threshold: float):
    from match.agent import MatchAgent

    key = (hashlib.sha1(profile.model_dump_json().encode()).hexdigest(), threshold)
    with _match_agents_lock:
        if key not in _match_agents:
            _match_agents[key] = MatchAgent(profile, threshold=threshold)
        return _match_agents[key]


def node_match(state: ApplicationState) -> dict:
    threshold = state.get("threshold", settings.match_score_threshold)
    agent = _match_agent(state["profile"], threshold)
    job = state["job"] if state.get("prescored") else agent.score(state["job"].model_copy())
    skip_reason = (
        "" if agent.is_worth_applying(job)
        else f"Match score {job.match_score or 0:.2f} below threshold {threshold}"
    )
    logger.info("Match: %s @ %s → %.2f", job.title, job.company, job.match_score or 0)
    return {"job": job, "match_score": job.match_score or 0.0, "skip_reason": skip_reason}


def node_human_review(state: ApplicationState) -> dict:
    """Pause until the user approves; resumed by approve_job() with their final text."""
    decision = interrupt({"tailored": state["tailored"], "cover_letter": state["cover_letter"]})
    update: dict = {"human_approved": bool(decision.get("approved"))}
    if decision.get("cover_letter"):
        update["cover_letter"] = decision["cover_letter"]
    if decision.get("resume"):
        update["final_resume"] = decision["resume"]
    logger.info("Human review done for %s @ %s", state["job"].title, state["job"].company)
    return update


def node_discard(state: ApplicationState) -> dict:
    logger.info("Discarded: %s — %s", state["job"].title, state.get("skip_reason", ""))
    return {}


def route_after_match(state: ApplicationState) -> str:
    return "discard" if state.get("skip_reason") else "tailor_draft"


def build_graph(checkpointer=None):
    g = StateGraph(ApplicationState)

    g.add_node("match", node_match)
    g.add_node("tailor_draft", tailor_draft_graph)  # subgraph
    g.add_node("human_review", node_human_review)
    g.add_node("discard", node_discard)

    g.add_edge(START, "match")
    g.add_conditional_edges("match", route_after_match, ["tailor_draft", "discard"])
    g.add_edge("tailor_draft", "human_review")
    g.add_edge("human_review", END)
    g.add_edge("discard", END)

    # Matched jobs stop before any Claude call; the user decides which to draft.
    return g.compile(checkpointer=checkpointer, interrupt_before=["tailor_draft"])


# In-memory checkpoints: threads survive Streamlit reruns but not an app restart.
# draft_for_job() re-runs match for a job whose thread is gone, so that's safe.
_SERDE = JsonPlusSerializer(
    allowed_msgpack_modules=[
        ("core.schemas", name)
        for name in ("Job", "Profile", "JobSource", "EmploymentType")
    ]
)
application_graph = build_graph(checkpointer=InMemorySaver(serde=_SERDE))


def _config(job: Job) -> dict:
    return {"configurable": {"thread_id": job.dedup_key}}


def _initial(
    job: Job, profile: Profile, threshold: float, use_llm: bool, prescored: bool = False
) -> ApplicationState:
    """Input for a fresh run from START; resets anything left from an earlier run."""
    return {
        "job": job,
        "profile": profile,
        "threshold": threshold,
        "prescored": prescored,
        "use_llm": use_llm,
        "skip_reason": "",
        "tailored": {},
        "cover_letter": "",
        "final_resume": "",
        "human_approved": False,
        "answers": {},
        "prefill_data": {},
    }


def match_jobs(
    jobs: list[Job], profile: Profile, threshold: float, use_llm: bool
) -> list[tuple[Job, bool]]:
    """Run each job through ``match``. Returns (scored job, matched) per job.

    Matched jobs stay paused before tailor_draft until draft_for_job() resumes them.
    """
    if not jobs:
        return []
    # One vectorised embedding pass (~6x faster than scoring inside each run);
    # each job's match node then only applies the threshold and routes.
    scored = _match_agent(profile, threshold).score_batch([j.model_copy() for j in jobs])
    results = application_graph.batch(
        [_initial(j, profile, threshold, use_llm, prescored=True) for j in scored],
        [_config(j) for j in scored],
    )
    return [(r["job"], not r.get("skip_reason")) for r in results]


def draft_for_job(
    job: Job, profile: Profile, threshold: float, use_llm: bool, regenerate: bool = False
) -> ApplicationState:
    """Resume a matched job's thread through tailor_draft; stops at human_review.

    Re-runs match first if the thread is gone (app restarted), was matched with
    a different LLM mode, or a fresh draft was asked for. Returns the state; if
    the job doesn't pass match, ``skip_reason`` is set and nothing is drafted.
    """
    config = _config(job)
    snapshot = application_graph.get_state(config)
    nxt = snapshot.next

    if not regenerate and (nxt == ("human_review",) or snapshot.values.get("human_approved")):
        return snapshot.values  # already drafted (or approved) — no new Claude calls

    # Start over unless the thread is paused before tailor_draft with the same LLM mode.
    if nxt != ("tailor_draft",) or regenerate or snapshot.values.get("use_llm") != use_llm:
        state = application_graph.invoke(_initial(job, profile, threshold, use_llm), config)
        if state.get("skip_reason"):
            return state

    application_graph.invoke(None, config)  # resume: tailor_draft → pause at human_review
    return application_graph.get_state(config).values


def approve_job(job: Job, resume: str, cover_letter: str) -> ApplicationState:
    """Finish human_review with the user's final text; the thread runs to END."""
    config = _config(job)
    if application_graph.get_state(config).next != ("human_review",):
        raise ValueError(f"{job.title} @ {job.company} is not waiting for review")
    application_graph.invoke(
        Command(resume={"approved": True, "resume": resume, "cover_letter": cover_letter}),
        config,
    )
    return application_graph.get_state(config).values
