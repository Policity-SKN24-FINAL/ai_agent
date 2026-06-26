"""

"""
from __future__ import annotations

import asyncio
import logging
import os
import uuid
from typing import Any, Dict, Optional

from openai import OpenAI

from agents.bias_check import BiasClassifier, check_ai_bias, check_content_bias
from agents.hate_detection import run_hate_detection, llm_profanity_check

from .llm import (
    check_eligibility_info,
    check_message_card_consistency,
    classify_user_intent,
    compress_history,
    generate_answer_tool,
    generate_answer_tool_stream,
    generate_clarifying_question,
    generate_missing_info_question,
    generate_recommend_message,
    generate_recommend_reason,
    judge_source_relevance,
    llm_signals_recommendation,
    generate_web_search_answer,
)
from .qdrant import (
    _build_card_context,
    build_full_card_context,
    build_eligibility_card_context,
    build_recommend_reason_context,
    chat_card_recommendations,
    fetch_card_by_id,
    new_chat_card_recommendations,
    # recommend_cards_tool,
    search_policy_docs,
)
from .web_search import duckduckgo_search

logger = logging.getLogger(__name__)

OPENAI_MODEL     = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
MAX_BIAS_RETRIES = 2
RECENT_TURNS_KEEP = int(os.getenv("RECENT_TURNS_KEEP") or 4)

_RECOMMEND_KEYWORDS = {
    "추천", "추천해", "추천해줘", "추천해주세요", "추천받고",
    "알려줘", "알려주세요", "보여줘", "보여주세요",
    "비슷한", "관련된", "관련 카드", "다른 카드", "다른 정책",
    "어떤 게 있", "뭐가 있", "뭐 있어", "뭐 있나",
    "찾아줘", "찾아주세요", "검색해줘",
}

_RECOMMEND_REASON_KEYWORDS = {
    "왜 추천", "왜 보여", "왜 이 카드", "왜 이걸",
    "어떤 이유로", "무슨 이유로", "추천한 이유", "추천해준 이유",
    "추천 이유", "왜 나한테", "왜 내게",
}

_ELIGIBILITY_KEYWORDS = {
    "받을수있", "해당되는", "해당돼", "해당하나요", "해당되나요", "해당될까",
    "나도가능", "나도받을", "나도해당",
    "자격되", "자격이되", "자격있",
    "조건에맞", "조건맞아", "조건충족",
    "신청할수있", "신청가능", "대상이되",
}

def _query_signals_recommendation(query: str) -> bool:
    """Return True only if the query contains explicit recommendation-seeking language."""
    q = query.strip()
    return any(kw in q for kw in _RECOMMEND_KEYWORDS)

def _query_explicitly_requests_cards(query: str) -> bool:
    """Return True if the user is explicitly asking for policy *cards* to be
    recommended (e.g. "카드 추천", "다른 카드", "다른 카드 추천") rather than asking
    an open informational question about a topic. These should always go straight
    to card recommendation — skipping the policity_docs/DuckDuckGo gate — since the
    user isn't asking to be informed about something, they're asking for cards.
    """
    q = query.strip()
    return "카드" in q and _query_signals_recommendation(q)

def _query_signals_recommend_reason(query: str) -> bool:
    """Return True only if the query is asking WHY a card was recommended."""
    q = query.strip()
    return any(kw in q for kw in _RECOMMEND_REASON_KEYWORDS)

def _query_signals_eligibility_check(query: str) -> bool:
    """Return True if the query is asking whether the user personally qualifies/is eligible.

    Whitespace-insensitive: Korean spacing around words like "해당되는" / "해당 되는" /
    "해당이 되는" is inconsistent in casual typing, so spaces are stripped before matching.
    """
    q = "".join(query.split())
    return any(kw in q for kw in _ELIGIBILITY_KEYWORDS)


_PERSONAL_FACT_KEYWORDS = {
    "거주", "소득", "저소득", "차상위", "기초생활", "나이", "가구", "재학",
    "혼인", "결혼", "직업", "취업", "다문화", "한부모", "탈북",
}


def _prior_turn_was_eligibility_question(chat_history: Optional[list]) -> bool:
    """Return True if the immediately preceding ASSISTANT turn looks like it was asking
    the user for a personal fact (age/region/income/etc.) needed for an eligibility check.

    Used to catch follow-up replies like "나 저소득층인데" or "부산 살아요" that answer such a
    question as a plain statement — these carry no explicit eligibility keywords of their own,
    so _query_signals_eligibility_check alone would miss them.
    """
    for m in reversed(chat_history or []):
        if not isinstance(m, dict):
            continue
        if m.get("role") != "assistant":
            return False
        content = m.get("content") or ""
        return "?" in content and any(kw in content for kw in _PERSONAL_FACT_KEYWORDS)
    return False


def _prior_turn_was_clarifying_question(chat_history: Optional[list]) -> bool:
    """Return True if the immediately preceding ASSISTANT turn was the open-ended
    "no card context yet" clarifying question from generate_clarifying_question().

    Unlike _prior_turn_was_eligibility_question, this isn't about a specific personal
    fact — it's a generic "which topic/situation are you asking about?" question. A
    terse follow-up like "주거" is the user's answer to it, not a fresh standalone query,
    so it should be treated as recommendation-narrowing input rather than re-classified
    from scratch.
    """
    for m in reversed(chat_history or []):
        if not isinstance(m, dict):
            continue
        if m.get("role") != "assistant":
            return False
        content = m.get("content") or ""
        return content.strip().endswith("?")
    return False

_sync_openai_client = OpenAI()
classifier = BiasClassifier()


async def _generate_checked_web_search_answer(
    user_query: str,
    search_results: list,
    user_profile_text: str,
    chat_history: Optional[list],
) -> str:
    """Generate the DDG-grounded answer and run it through check_content_bias before
    returning it, retrying up to MAX_BIAS_RETRIES times — DuckDuckGo content is
    uncurated, unlike card/policity_docs content, so unlike the other answer
    paths in this file it isn't safe to stream straight to the user unchecked.

    Uses check_content_bias (the KR-ELECTRA classifier already used for card/news
    content) rather than check_ai_bias — check_ai_bias judges debate-speech
    neutrality against a political constitution and expects political content to
    evaluate; for an apolitical DDG answer (e.g. "다른 카드 추천" pulling up generic
    credit-card results) it fails with "정치적 내용이 없음" every time, exhausting
    retries on content that was never actually biased.
    """
    # Same concurrent-candidates pattern as _handle_card_inquiry's bias loop: generate
    # all candidates and run their bias checks concurrently rather than retrying
    # sequentially, so the worst case costs one round-trip instead of up to
    # MAX_BIAS_RETRIES + 1 in series.
    async def _generate_and_check(attempt_no: int):
        generation = await generate_web_search_answer(
            user_query=user_query,
            search_results=search_results,
            user_profile_text=user_profile_text,
            chat_history=chat_history,
        )
        candidate = generation["answer"]
        bias_result = await asyncio.to_thread(check_content_bias, candidate, classifier)
        return candidate, bias_result

    attempts = await asyncio.gather(*[_generate_and_check(i) for i in range(MAX_BIAS_RETRIES + 1)])

    answer = None
    for attempt_no, (candidate, bias_result) in enumerate(attempts):
        logger.info(
            "[web_search] content bias check (candidate %d/%d): passed=%s label=%s confidence=%s",
            attempt_no + 1, len(attempts), bias_result.get("passed"),
            bias_result.get("label"), bias_result.get("confidence"),
        )
        if bias_result.get("passed", True):
            answer = candidate
            break
    if answer is None:
        answer = "죄송합니다. 현재 해당 질문에 대한 답변을 제공하기 어렵습니다. 다른 방법으로 문의해 주세요."
        logger.error("All %d concurrent DDG-answer candidates were biased. Returning fallback.", len(attempts))
    return answer

# Re-export symbols the API layer imports directly.
__all__ = [
    "ChatBlockedError",
    # "handle_chat_request",
    "handle_chat_request_stream",
    "new_chat_card_recommendations",
    "generate_recommend_message",
]



class ChatBlockedError(Exception):
    """Raised when a request is blocked (profanity / bias). Carries the HTTP detail dict."""
    def __init__(self, status_code: int, detail: Dict[str, Any]):
        self.status_code = status_code
        self.detail      = detail
        super().__init__(str(detail))


async def _handle_daily_life(reply: str, **_) -> Dict[str, Any]:
    logger.info("[6/6][daily_life] Using classifier reply directly.")
    return {"routing": "daily_life", "answer": reply}


async def _handle_card_inquiry(
    user_query: str,
    card_context: str,
    card_title: str,
    category_id: Optional[int],
    user_profile_text: str,
    qdrant_client,
    chat_history: Optional[list] = None,
    **_,
) -> Dict[str, Any]:
    if not card_context:
        logger.info("[6/6][card_inquiry] No card context — generating clarifying question via LLM.")
        clarifying_q = await generate_clarifying_question(
            user_query=user_query,
            user_profile_text=user_profile_text,
            chat_history=chat_history,
        )
        logger.info("[6/6][card_inquiry] Clarifying question: '%s'", clarifying_q)
        return {"routing": "card_inquiry", "answer": clarifying_q}

    total_tokens = 0

    # ── Personal eligibility check ────────────────────────────────────────────
    # If the user is asking "나는 받을 수 있어?"-style questions, first verify we
    # actually have the personal facts needed to give a specific answer, rather
    # than letting the LLM fall back to a vague restatement of the card.
    if _query_signals_eligibility_check(user_query):
        logger.info("[6/6][card_inquiry] Eligibility-style question detected — checking known user info...")
        eligibility = await check_eligibility_info(
            user_query=user_query,
            card_context=card_context,
            user_profile_text=user_profile_text,
            chat_history=chat_history,
        )
        logger.info("[6/6][card_inquiry] Eligibility check: status=%s missing_fields=%s",
                    eligibility["status"], eligibility.get("missing_fields"))
        if eligibility["status"] == "missing_info":
            missing_q = await generate_missing_info_question(
                card_context=card_context,
                missing_fields=eligibility.get("missing_fields", []),
                user_query=user_query,
                chat_history=chat_history,
            )
            logger.info("[6/6][card_inquiry] Missing-info question: '%s'", missing_q)
            return {"routing": "card_inquiry", "answer": missing_q, "prompt_tokens": total_tokens}
        is_personal_query = True
    else:
        is_personal_query = False

    logger.info("[6/6][card_inquiry] Searching policy docs for extra context...")
    extra_context = await search_policy_docs(
        user_query,
        card_title=card_title,
        category_id=category_id,
        qdrant_client=qdrant_client,
    )
    logger.info("[6/6][card_inquiry] extra_context found: %s chars", len(extra_context) if extra_context else 0)

    # Generate (MAX_BIAS_RETRIES + 1) candidate answers concurrently and bias-check
    # them concurrently too, instead of the old sequential generate->check->retry
    # chain. Trades extra LLM calls (cost) for lower latency: the worst case used to
    # be N sequential round-trips, now it's one round-trip regardless of how many
    # candidates fail the check.
    async def _generate_and_check(attempt_no: int):
        logger.info("[6/6][card_inquiry] Generating answer candidate %d/%d...", attempt_no + 1, MAX_BIAS_RETRIES + 1)
        generation = await generate_answer_tool(
            user_query=user_query,
            context=card_context,
            extra_context=extra_context or None,
            chat_history=chat_history,
            user_profile_text=user_profile_text,
            is_personal_query=is_personal_query,
        )
        candidate = generation["answer"]
        bias_result = await asyncio.to_thread(check_ai_bias, candidate, _sync_openai_client)
        return generation, candidate, bias_result

    attempts = await asyncio.gather(*[_generate_and_check(i) for i in range(MAX_BIAS_RETRIES + 1)])

    answer = None
    for attempt_no, (generation, candidate, bias_result) in enumerate(attempts):
        total_tokens += generation["prompt_tokens"]
        logger.info(
            "[6/6][card_inquiry] candidate %d/%d is_biased=%s | reason=%s | preview='%s'",
            attempt_no + 1, len(attempts), bias_result.get("is_biased"),
            bias_result.get("reason"), (candidate or "")[:150],
        )
        if not bias_result.get("is_biased", False):
            answer = candidate
            break
    if answer is None:
        answer = "죄송합니다. 현재 해당 질문에 대한 답변을 제공하기 어렵습니다. 다른 방법으로 문의해 주세요."
        logger.error("All %d concurrent candidates were biased. Returning fallback.", len(attempts))

    return {
        "routing":       "card_inquiry",
        "answer":        answer,
        "extra_context": extra_context or None,
        "prompt_tokens": total_tokens,
    }


async def _handle_recommend(
    intent: str,
    reply: str,
    user_profile_text: str,
    seen_card_ids: Optional[list],
    qdrant_client,
    chat_summary: Optional[str] = None,
    **_,
) -> Dict[str, Any]:
    if intent == "recommend_based_on_user_query":
        # classifier sets reply to "현재 관심: {extracted keywords}"
        embed_text = reply.removeprefix("현재 관심:").strip() or user_profile_text
        log_tag = "recommend_query"
    else:
        embed_text = user_profile_text
        log_tag = "recommend_profile"

    logger.info("[6/6][%s] Fetching recommendations | embed_text='%s'", log_tag, embed_text[:100])
    rec_result = chat_card_recommendations(
        user_profile_text=embed_text,
        seen_card_ids=seen_card_ids or [],  # #4: exclude already-seen cards
        top_k=3,
        qdrant_client=qdrant_client,
    )

    recommendations = rec_result["recommendations"]
    recommended_ids = [r["card_id"] for r in recommendations]
    hits_titles_combined = ", ".join(r["title"] for r in recommendations if r.get("title"))
    # #7: pass content snippets so the LLM can write a more specific intro message
    card_summaries = [
        {"title": r.get("title", ""), "content": r.get("content", "")}
        for r in recommendations
    ]
    logger.info("[6/6][%s] Found %d cards: titles='%s'", log_tag, len(recommendations), hits_titles_combined[:150])

    rec_message = await generate_recommend_message(user_profile_text, hits_titles_combined, card_summaries, chat_summary)
    logger.info("[6/6][%s] rec_message preview='%s'", log_tag, (rec_message or "")[:100])

    # Critique-and-revise: the consistency check used to only log a warning on
    # mismatch and ship the inconsistent message anyway. Now the critic's verdict
    # actually feeds back into one regeneration attempt before the message goes out.
    # This adds a real extra round-trip, but only on the (uncommon) mismatch path.
    consistent = await check_message_card_consistency(rec_message, card_summaries)
    if not consistent:
        logger.warning(
            "[6/6][%s] MISMATCH — critiquing and regenerating | message='%s' | cards='%s'",
            log_tag, rec_message, hits_titles_combined,
        )
        revision_note = (
            f"이전 시도: '{rec_message}' — 이 문장은 추천된 카드 내용과 맞지 않는다는 평가를 받았습니다. "
            "카드 내용에 실제로 부합하는 문장으로 다시 작성하세요."
        )
        revised_message = await generate_recommend_message(
            user_profile_text, hits_titles_combined, card_summaries, chat_summary,
            revision_note=revision_note,
        )
        revised_consistent = await check_message_card_consistency(revised_message, card_summaries)
        logger.info(
            "[6/6][%s] revision consistent=%s | revised='%s'",
            log_tag, revised_consistent, (revised_message or "")[:100],
        )
        rec_message = revised_message

    return {
        "routing":         "recommend",
        "recommendations": recommended_ids,
        "message":         rec_message,
    }


async def _handle_recommend_reason(
    user_profile_text: str,
    card_context: str,
    total_tokens: int,
    **_,
) -> Dict[str, Any]:
    logger.info("[6/6][recommend_reason] Generating recommendation rationale...")
    generation = await generate_recommend_reason(
        user_profile_text=user_profile_text,
        card_context=card_context,
    )
    total_tokens += generation["prompt_tokens"]
    logger.info("[6/6][recommend_reason] Answer preview='%s'", (generation["answer"] or "")[:100])
    return {
        "routing":       "recommend_reason",
        "answer":        generation["answer"],
        "prompt_tokens": total_tokens,
    }


_INTENT_HANDLERS = {
    "daily_life":                      _handle_daily_life,
    "card_inquiry":                    _handle_card_inquiry,
    "recommend_based_on_user_profile": _handle_recommend,
    "recommend_based_on_user_query":   _handle_recommend,
    "recommend_reason":                _handle_recommend_reason,
}



async def handle_chat_request_stream(payload: Dict[str, Any], qdrant_client=None):
    """
    Async generator for streaming responses.

    Yields SSE-formatted strings:
      - data: {"type": "meta", ...}   — metadata before text starts
      - data: {"type": "chunk", "text": "..."}  — text tokens (card_inquiry only)
      - data: {"type": "done", ...}   — final metadata (summary, tokens, etc.)
    """
    import json as _json

    user_id    = payload["user_id"]
    user_query = payload["user_query"]
    card_id    = payload.get("card_id")
    if card_id is not None:
        card_id = str(card_id)

    logger.info("[stream][1] start user_id=%s card_id=%s query='%s'", user_id, card_id, user_query[:100])

    def _sse(obj: dict) -> str:
        return f"data: {_json.dumps(obj, ensure_ascii=False)}\n\n"

    # ── Hate / profanity gate ─────────────────────────────────────────────────
    # Both checks read only user_query and don't depend on each other's result,
    # so they're run concurrently — but the precedence for which error gets
    # raised when both fail stays the same as the old sequential order
    # (hate_result checked first, then llm_profanity_result).
    logger.info("[stream][2] running hate/profanity gate")
    hate_result, llm_profanity_result = await asyncio.gather(
        asyncio.to_thread(run_hate_detection, user_query, qdrant_client=qdrant_client, openai_client=_sync_openai_client),
        llm_profanity_check(user_query),
    )
    if not hate_result["passed"]:
        logger.warning("[stream][2] hate detection blocked: layer=%s matched='%s'", hate_result["violation_type"], hate_result.get("matched"))
        raise ChatBlockedError(
            status_code=400,
            detail={
                "error":      "profanity_detected",
                "status":     "PROFANE",
                "reason":     hate_result["message"],
                "censored":   user_query.replace(hate_result["matched"], "*" * len(hate_result["matched"])) if hate_result["matched"] else user_query,
                "layer":      hate_result["violation_type"],
                "categories": {hate_result["violation_type"]: True},
            },
        )

    if not llm_profanity_result["passed"]:
        matched = llm_profanity_result.get("matched", "")
        logger.warning("[stream][2] llm profanity check blocked: matched='%s'", matched)
        raise ChatBlockedError(
            status_code=400,
            detail={
                "error":      "profanity_detected",
                "status":     "PROFANE",
                "reason":     llm_profanity_result["message"],
                "censored":   user_query.replace(matched, "*" * len(matched)) if matched else user_query,
                "layer":      "llm_profanity",
                "categories": {"llm_profanity": True},
            },
        )
    logger.info("[stream][2] profanity gate passed")

    chat_session_id = payload.get("chat_session_id") or str(uuid.uuid4())
    chat_history    = payload.get("chat_history") or []
    chat_summary    = payload.get("chat_summary") or ""
    recent_msg_ids  = payload.get("recent_msg_ids") or []

    # ── Fetch card context ────────────────────────────────────────────────────
    # card_data (full MySQL row, forwarded by Django) is the source of truth for
    # content — Qdrant's policity_cards collection only embeds `intro`, so it's
    # used for recommendation/search, never for full-content lookups by card_id.
    # Done before classify_user_intent (which needs full_card_context as input),
    # but moved ahead of compress_history too so that call can run concurrently
    # with classification below instead of blocking it.
    card_data    = payload.get("card_data")
    logger.info("===CARD_DATA=======%s", card_data)
    # light_card_context = ""  # cheap slice: eligibility/missing-info checks
    eligibility_card_context = ""  # cheap slice: eligibility/missing-info checks
    full_card_context   = ""  # full slice: main answer generation
    card_title   = ""
    category_id  = None
    if card_data:
        card_title   = card_data.get("title", "")
        category_id  = card_data.get("category_id")
        eligibility_card_context = build_eligibility_card_context(card_data)
        full_card_context  = build_full_card_context(card_data)
        logger.info("[stream][4] card_data provided by Django, title='%s' category_id=%s", card_title, category_id)
    elif card_id:
        logger.info("[stream][4] no card_data — falling back to Qdrant intro-only fetch for card_id=%s", card_id)
        card_payload = fetch_card_by_id(card_id, qdrant_client=qdrant_client)
        light_card_context = full_card_context = _build_card_context(card_payload)
        card_title   = card_payload.get("title", "")
        category_id  = card_payload.get("category_id")
        logger.info("[stream][4] card fetched title='%s' category_id=%s", card_title, category_id)
    else:
        logger.info("[stream][4] no card_id — skipping card fetch")

    # ── Compress history + recommend gate (concurrent) ────────────────────────
    # compress_history only reads chat_history and the recommend gate only reads
    # user_query — neither depends on the other's result, so they're run
    # concurrently. classify_user_intent needs the gate's result (allow_recommend),
    # so it has to wait for that one specifically.
    recent_turns = chat_history[-4:]
    allow_recommend_reason = _query_signals_recommend_reason(user_query)

    async def _maybe_compress_history():
        if not payload.get("request_summary"):
            return ""
        logger.info("[stream][3] compressing chat history (%d messages)", len(chat_history))
        summary = await compress_history(chat_history)
        logger.info("[stream][3] history compressed")
        return summary

    async def _recommend_gate():
        if _prior_turn_was_clarifying_question(chat_history):
            return True
        return await llm_signals_recommendation(user_query)

    new_summary, allow_recommend = await asyncio.gather(
        _maybe_compress_history(),
        _recommend_gate(),
    )

    logger.info("[stream][5] classifying intent allow_recommend=%s allow_recommend_reason=%s", allow_recommend, allow_recommend_reason)
    classification = await classify_user_intent(
        user_query=user_query,
        user_profile_text=payload["user_profile_text"],
        seen_card_ids=payload["seen_card_ids"],
        chat_session_id=payload["chat_session_id"],
        recent_turns=recent_turns,
        card_context=full_card_context,
        allow_recommend=allow_recommend,
        allow_recommend_reason=allow_recommend_reason,
    )

    intent       = classification["intent"]
    reply        = classification["reply"]
    reason       = classification["reason"]
    total_tokens = classification["prompt_tokens"]

    # User explicitly asked for cards (e.g. "카드 추천", "다른 카드") — force the
    # recommend intent regardless of what the classifier returned. The classifier
    # sometimes labels these as card_inquiry even while saying in its own reasoning
    # that the user wants a recommendation, which would otherwise route this into
    # the policity_docs/DDG cascade below and answer with literal credit-card web
    # results instead of running the actual card recommendation.
    if not full_card_context and _query_explicitly_requests_cards(user_query):
        logger.info(
            "[stream][5] explicit card-recommendation request — overriding intent='%s' to recommend",
            intent,
        )
        intent = "recommend_based_on_user_profile"

    # After 3 consecutive daily_life turns, force a recommendation.
    daily_life_count: int = payload.get("daily_life_count", 0)
    if intent == "daily_life":
        if daily_life_count >= 3:
            logger.info("[stream][5] daily_life_count=%d >= 3 — overriding to recommend", daily_life_count)
            intent = "recommend_based_on_user_profile"
            daily_life_count = 0
        else:
            daily_life_count += 1
    else:
        daily_life_count = 0

    # If we already asked a clarifying question last turn and the classifier still wants
    # to ask another one (no specific card in context), the user's reply is almost certainly
    # answering the previous question — don't ask again, recommend instead.
    #
    # Otherwise (first time hitting this turn), try to actually answer the card-less
    # query before giving up to a clarifying question: policity_docs first, then a
    # DuckDuckGo fallback. This is resolved here (before the meta event) so "routing"
    # below can reflect which source answered the query, and so clarifying_question_count
    # only increments on turns that genuinely fall through to tier 3 (asking again) —
    # not on turns that got answered from docs or the web.
    clarifying_question_count: int = payload.get("clarifying_question_count", 0)
    card_inquiry_routing: Optional[str] = None
    policy_doc_context = ""
    web_search_results: list = []

    if intent == "card_inquiry" and not full_card_context:
        if clarifying_question_count >= 1:
            logger.info(
                "[stream][5] clarifying_question_count=%d >= 1 — overriding to recommend instead of re-asking",
                clarifying_question_count,
            )
            intent = "recommend_based_on_user_profile"
            clarifying_question_count = 0
        else:
            # Fetch policity_docs and DuckDuckGo concurrently (they don't depend on
            # each other) instead of only trying DDG after docs come back empty, then
            # have a judge call pick whichever source actually answers the question —
            # a non-empty docs result isn't necessarily a relevant one.
            logger.info("[stream][5] no card_data — searching policity_docs + DuckDuckGo concurrently for query='%s'", user_query[:100])
            policy_doc_context, web_search_results = await asyncio.gather(
                search_policy_docs(user_query, qdrant_client=qdrant_client),
                duckduckgo_search(user_query),
            )
            source = await judge_source_relevance(user_query, policy_doc_context, web_search_results)
            logger.info("[stream][5] source relevance judge picked '%s'", source)
            if source == "docs":
                card_inquiry_routing = "policity_docs"
                web_search_results = []
                clarifying_question_count = 0
            elif source == "web":
                card_inquiry_routing = "web_search"
                policy_doc_context = ""
                clarifying_question_count = 0
            else:
                card_inquiry_routing = "clarifying_question"
                policy_doc_context = ""
                web_search_results = []
                clarifying_question_count += 1
    else:
        clarifying_question_count = 0

    # For recommend_based_on_user_query specifically (a recommend tied to an extracted
    # topic) with no card_data: check policity_docs before trusting the raw Qdrant
    # card-similarity match. new_chat_card_recommendations has no relevance threshold,
    # so it always returns top_k cards even when none are actually about what the user
    # asked (e.g. "서울시 청년 정책" pulling 전남/충남 cards). If policity_docs has nothing
    # relevant either, fall back to DuckDuckGo instead of presenting weak card matches
    # as if they were a real recommendation.
    #
    # recommend_based_on_user_profile is deliberately excluded from this gate: it's used
    # either for a maximally generic "what's good for me" ask with no extractable topic
    # (classify_user_intent already only chooses this when there's no topic to search
    # docs for) or for the daily_life_count>=3 escalation override below — in both cases
    # there's no real query topic to check doc relevance against, so checking it would
    # incorrectly divert a profile-based recommendation into a web-search answer about
    # unrelated small-talk words.
    #
    # Exception: if the user explicitly asked for cards ("카드 추천", "다른 카드"), skip
    # this gate entirely — they want card recommendations specifically, not to be
    # informed about a topic, so policity_docs/DDG relevance is the wrong question to
    # ask here. Always run the actual recommendation in that case.
    recommend_web_fallback = False
    if intent == "recommend_based_on_user_query" and not full_card_context:
        if _query_explicitly_requests_cards(user_query):
            logger.info("[stream][5] explicit card-recommendation request — skipping policity_docs/DDG gate")
        else:
            # Same concurrent-fetch-then-judge pattern as the card_inquiry cascade
            # above: run policity_docs and DuckDuckGo at the same time instead of
            # only checking DDG once docs come back empty.
            logger.info("[stream][5] no card_data — checking policity_docs + DuckDuckGo concurrently before recommending cards")
            recommend_doc_context, web_search_results = await asyncio.gather(
                search_policy_docs(user_query, qdrant_client=qdrant_client),
                duckduckgo_search(user_query),
            )
            source = await judge_source_relevance(user_query, recommend_doc_context, web_search_results)
            logger.info("[stream][5] source relevance judge picked '%s'", source)
            if source == "docs":
                logger.info("[stream][5] judge picked policity_docs — proceeding with card recommendation")
            elif source == "web":
                recommend_web_fallback = True
            else:
                web_search_results = []

    logger.info(
        "[stream][5] intent='%s' reason='%s' tokens=%d daily_life_count=%d clarifying_question_count=%d "
        "card_inquiry_routing=%s recommend_web_fallback=%s",
        intent, reason, total_tokens, daily_life_count, clarifying_question_count,
        card_inquiry_routing, recommend_web_fallback,
    )

    # ── Send metadata before text starts ─────────────────────────────────────
    yield _sse({
        "type":            "meta",
        "routing":         card_inquiry_routing or ("web_search" if recommend_web_fallback else intent),
        "intent_reason":   reason,
        "chat_session_id": chat_session_id,
        "card_id":         card_id,
    })

    # ── Stream or resolve answer ──────────────────────────────────────────────
    logger.info("[stream][6] handling intent='%s'", intent)
    if intent == "card_inquiry":
        if not full_card_context:
            if card_inquiry_routing == "policity_docs":
                logger.info("[stream][6] card_inquiry — answering from policity_docs (no card selected)")
                answer_chunks: list[str] = []
                async for chunk in generate_answer_tool_stream(
                    user_query=user_query,
                    context="",
                    extra_context=policy_doc_context,
                    chat_history=chat_history,
                    user_profile_text=payload.get("user_profile_text") or "",
                    is_personal_query=False,
                ):
                    answer_chunks.append(chunk)
                    yield _sse({"type": "chunk", "text": chunk})
                answer = "".join(answer_chunks)
                logger.info("[stream][6] policity_docs answer complete len=%d", len(answer))

            elif card_inquiry_routing == "web_search":
                logger.info("[stream][6] card_inquiry — answering from DuckDuckGo search (no policity_docs match)")
                disclaimer = "해당 메시지나 질문에 대한 내부 데이터가 없습니다."
                web_answer = await _generate_checked_web_search_answer(
                    user_query=user_query,
                    search_results=web_search_results,
                    user_profile_text=payload.get("user_profile_text") or "",
                    chat_history=chat_history,
                )
                yield _sse({"type": "chunk", "text": disclaimer + "\n\n"})
                yield _sse({"type": "web_search", "sources": web_search_results})
                yield _sse({"type": "chunk", "text": web_answer})
                answer = disclaimer + "\n\n" + web_answer
                logger.info("[stream][6] web_search answer complete len=%d", len(answer))

            else:
                logger.info("[stream][6] card_inquiry — no card/doc/web match, generating clarifying question")
                answer = await generate_clarifying_question(
                    user_query=user_query,
                    user_profile_text=payload.get("user_profile_text") or "",
                    chat_history=chat_history,
                )
                yield _sse({"type": "chunk", "text": answer})
        else: #card_context.type == 'policy' || 'news'
            if card_data.get('type') == 'policy':
                user_profile_text = payload.get("user_profile_text") or ""
                is_personal_query = (
                    _query_signals_eligibility_check(user_query)
                    or _prior_turn_was_eligibility_question(chat_history)
                )
                missing_info_answer = None
                if is_personal_query:
                    logger.info("[stream][6] eligibility-style question detected — checking known info...")
                    eligibility = await check_eligibility_info(
                        user_query=user_query,
                        card_context=eligibility_card_context,
                        user_profile_text=user_profile_text,
                        chat_history=chat_history,
                    )
                    logger.info("[stream][6] eligibility check: status=%s missing_fields=%s",
                                eligibility["status"], eligibility.get("missing_fields"))
                    if eligibility["status"] == "missing_info":
                        missing_info_answer = await generate_missing_info_question(
                            card_context=full_card_context,
                            missing_fields=eligibility.get("missing_fields", []),
                            user_query=eligibility_card_context,
                            chat_history=chat_history,
                        )

                if missing_info_answer is not None:
                    logger.info("[stream][6] card_inquiry — missing personal info, asking clarifying question")
                    answer = missing_info_answer
                    yield _sse({"type": "chunk", "text": answer})
                else:
                    # maybe? search policity_docs by card_id metadata 
                    logger.info("[stream][6] card_inquiry — searching policy docs for extra context")
                    extra_context = await search_policy_docs(
                        user_query,
                        card_title=card_title,
                        category_id=category_id,
                        qdrant_client=qdrant_client,
                    )
                    logger.info("[stream][6] streaming answer chunks | is_personal_query=%s", is_personal_query)
                    answer_chunks: list[str] = []
                    async for chunk in generate_answer_tool_stream(
                        user_query=user_query,
                        context=full_card_context,
                        extra_context=extra_context or None,
                        chat_history=chat_history,
                        user_profile_text=user_profile_text,
                        is_personal_query=is_personal_query,
                    ):
                        answer_chunks.append(chunk)
                        yield _sse({"type": "chunk", "text": chunk})
                    answer = "".join(answer_chunks)
                    logger.info("[stream][6] card_inquiry answer complete len=%d", len(answer))

    elif intent == "daily_life":
        logger.info("[stream][6] daily_life — returning classify reply directly")
        answer = reply
        yield _sse({"type": "chunk", "text": answer})

    elif intent in ("recommend_based_on_user_profile", "recommend_based_on_user_query"):
        if recommend_web_fallback:
            logger.info("[stream][6] recommend — no policity_docs match, answering from DuckDuckGo search")
            disclaimer = "해당 메시지나 질문에 대한 내부 데이터가 없습니다."
            web_answer = await _generate_checked_web_search_answer(
                user_query=user_query,
                search_results=web_search_results,
                user_profile_text=payload.get("user_profile_text") or "",
                chat_history=chat_history,
            )
            yield _sse({"type": "chunk", "text": disclaimer + "\n\n"})
            yield _sse({"type": "web_search", "sources": web_search_results})
            yield _sse({"type": "chunk", "text": web_answer})
            answer = disclaimer + "\n\n" + web_answer
            logger.info("[stream][6] recommend web_search answer complete len=%d", len(answer))
        else:
            logger.info("[stream][6] recommend intent='%s'", intent)
            partial = await _handle_recommend(
                intent=intent,
                reply=reply,
                user_profile_text=payload.get("user_profile_text") or "",
                seen_card_ids=payload.get("seen_card_ids") or [],
                qdrant_client=qdrant_client,
                chat_summary=chat_summary,
            )
            yield _sse({"type": "recommend", **partial})
            answer = partial.get("message", "")
            logger.info("[stream][6] recommend done hits=%d", len(partial.get("recommendations", [])))

    elif intent == "recommend_reason":
        logger.info("[stream][6] recommend_reason — generating reason")
        recommend_reason_context = (
            build_recommend_reason_context(card_data) if card_data else card_context
        )
        generation = await generate_recommend_reason(
            user_profile_text=payload.get("user_profile_text") or "",
            card_context=recommend_reason_context,
        )
        total_tokens += generation["prompt_tokens"]
        answer = generation["answer"]
        yield _sse({"type": "chunk", "text": answer})
        logger.info("[stream][6] recommend_reason done tokens=%d", generation["prompt_tokens"])

    else:
        logger.info("[stream][6] fallback intent='%s'", intent)
        answer = reply or ""
        if answer:
            yield _sse({"type": "chunk", "text": answer})

    # ── Done event with final metadata ────────────────────────────────────────
    chat_history.append({"role": "user",      "content": user_query})
    chat_history.append({"role": "assistant", "content": answer})

    logger.info(
        "[stream][7] done total_tokens=%d daily_life_count=%d clarifying_question_count=%d",
        total_tokens, daily_life_count, clarifying_question_count,
    )
    yield _sse({
        "type":                       "done",
        "new_summary":                new_summary,
        "recent_msg_ids":             recent_msg_ids,
        "prompt_tokens":              total_tokens,
        "foul_count":                 payload.get("foul_count", 0),
        "daily_life_count":           daily_life_count,
        "clarifying_question_count":  clarifying_question_count,
        "chat_history":               chat_history,
    })


















