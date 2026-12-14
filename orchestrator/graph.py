"""LangGraph orchestration for tailoring and drafting.

Two graphs:

``tailor_draft_graph`` — what the Streamlit "Tailor & Draft" tab runs::

    START → keyword_tailor ─┬─(LLM)──→ select_bullets → rewrite_bullets ─→ END
                            │          draft_cover_letter ───────────────→ END
                            └─(no LLM)→ template_cover_letter ───────────→ END

  With an API key, ``select_bullets`` and ``draft_cover_letter`` start in the
  same step and run in parallel: the cover letter is drafted from the profile
  and job description alone, so it doesn't wait for the bullet work.

``application_graph`` — the full per-job pipeline::

    START → match ─┬─→ tailor_draft (the graph above) → human_review → END
                   └─→ discard → END

All profile data still comes from the MCP profile server: the agents each node
calls (TailoringAgent, DraftAgent) read it through candidate.mcp_client.
"""

from __future__ import annotations

import copy
import logging
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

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
    match_score: float
    answers: dict[str, str]
    prefill_data: dict
    human_approved: bool
    skip_reason: str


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


def run_tailor_draft(job: Job, profile: Profile, use_llm: bool) -> tuple[dict, str]:
    """Run the tailor & draft graph for one job. Returns (tailored, cover_letter)."""
    result = tailor_draft_graph.invoke({"job": job, "profile": profile, "use_llm": use_llm})
    return result["tailored"], result["cover_letter"]


# ---------------------------------------------------------------------------
# Full per-job pipeline
# ---------------------------------------------------------------------------


def node_match(state: ApplicationState) -> dict:
    from match.agent import MatchAgent

    agent = MatchAgent(state["profile"], threshold=settings.match_score_threshold)
    job = agent.score(state["job"])
    update: dict = {"job": job, "match_score": job.match_score or 0.0}
    if not agent.is_worth_applying(job):
        update["skip_reason"] = (
            f"Match score {job.match_score:.2f} below threshold {settings.match_score_threshold}"
        )
    logger.info("Match: %s @ %s → %.2f", job.title, job.company, job.match_score or 0)
    return update


def node_human_review(state: ApplicationState) -> dict:
    # In the Streamlit UI the human reviews/edits in the Tailor & Draft tab.
    # Never auto-approve here.
    logger.info("Waiting for human review: %s @ %s", state["job"].title, state["job"].company)
    return {"human_approved": False}


def node_discard(state: ApplicationState) -> dict:
    logger.info("Discarded: %s — %s", state["job"].title, state.get("skip_reason", ""))
    return {}


def route_after_match(state: ApplicationState) -> str:
    return "discard" if state.get("skip_reason") else "tailor_draft"


def build_graph():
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

    return g.compile()


application_graph = build_graph()


async def run_pipeline(job: Job, use_llm: bool = True) -> ApplicationState:
    """Run a single job through match → tailor & draft → human review."""
    from candidate.kb import load_profile

    initial: ApplicationState = {
        "job": job,
        "profile": load_profile(),
        "use_llm": use_llm,
        "answers": {},
        "prefill_data": {},
        "human_approved": False,
        "skip_reason": "",
    }
    return await application_graph.ainvoke(initial)
