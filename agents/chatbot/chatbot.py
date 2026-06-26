"""

"""
from __future__ import annotations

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
)
from .qdrant import (
    _build_card_context,
    fetch_card_by_id,
    new_chat_card_recommendations,
    # recommend_cards_tool,
    search_policy_docs,
)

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

_sync_openai_client = OpenAI()
classifier = BiasClassifier()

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
    answer = None
    for attempt in range(MAX_BIAS_RETRIES + 1):
        logger.info("[6/6][card_inquiry] Generating answer (attempt %d/%d)...", attempt + 1, MAX_BIAS_RETRIES + 1)
        generation = await generate_answer_tool(
            user_query=user_query,
            context=card_context,
            extra_context=extra_context or None,
            chat_history=chat_history,
            user_profile_text=user_profile_text,
            is_personal_query=is_personal_query,
        )
        total_tokens += generation["prompt_tokens"]
        candidate = generation["answer"]
        logger.info("[6/6][card_inquiry] Answer candidate preview='%s'", (candidate or "")[:150])
        bias_result = check_ai_bias(candidate, _sync_openai_client)
        logger.info("[6/6][card_inquiry] AI bias check: is_biased=%s | reason=%s",
                    bias_result.get("is_biased"), bias_result.get("reason"))
        if not bias_result.get("is_biased", False):
            answer = candidate
            break
        logger.warning("Bias in LLM output (attempt %d/%d): %s",
                       attempt + 1, MAX_BIAS_RETRIES + 1, bias_result.get("reason", ""))
        if attempt == MAX_BIAS_RETRIES:
            answer = "죄송합니다. 현재 해당 질문에 대한 답변을 제공하기 어렵습니다. 다른 방법으로 문의해 주세요."
            logger.error("Max bias retries exhausted. Returning fallback.")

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
    rec_result = new_chat_card_recommendations(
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

    rec_message = await generate_recommend_message(user_profile_text, hits_titles_combined, card_summaries)
    logger.info("[6/6][%s] rec_message preview='%s'", log_tag, (rec_message or "")[:100])

    consistent = await check_message_card_consistency(rec_message, card_summaries)
    if not consistent:
        logger.warning(
            "[6/6][%s] MISMATCH — message does not match cards | message='%s' | cards='%s'",
            log_tag, rec_message, hits_titles_combined,
        )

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


# async def handle_chat_request(payload: Dict[str, Any], qdrant_client=None) -> Dict[str, Any]:
#     """

#     """
#     user_id    = payload["user_id"]
#     user_query = payload["user_query"]
#     card_id    = payload.get("card_id")
#     if card_id is not None:
#         card_id = str(card_id)

#     logger.info("━━━ [handle_chat_request] START | user_id=%s | card_id=%s | query='%s'",
#                 user_id, card_id, user_query[:60])

#     # ── Hate / profanity gate ─────────────────────────────────────────────────
#     logger.info("[1/6] Running hate/profanity detection...")
#     hate_result = run_hate_detection(user_query, qdrant_client=qdrant_client, openai_client=_sync_openai_client)
#     logger.info("[1/6] Hate detection result: passed=%s | violation_type=%s | matched=%s",
#                 hate_result["passed"], hate_result.get("violation_type"), hate_result.get("matched"))
#     if not hate_result["passed"]:
#         logger.warning("Hate/profanity DETECTED (type=%s): %s", hate_result["violation_type"], hate_result["message"])
#         raise ChatBlockedError(
#             status_code=400,
#             detail={
#                 "error":      "profanity_detected",
#                 "status":     "PROFANE",
#                 "reason":     hate_result["message"],
#                 "censored":   user_query.replace(hate_result["matched"], "*" * len(hate_result["matched"])) if hate_result["matched"] else user_query,
#                 "layer":      hate_result["violation_type"],
#                 "categories": {hate_result["violation_type"]: True},
#             },
#         )

#     # ── LLM profanity gate (3rd layer) ───────────────────────────────────────
#     logger.info("[1b/6] Running LLM profanity check...")
#     llm_profanity_result = await llm_profanity_check(user_query)
#     logger.info("[1b/6] LLM profanity check: passed=%s | matched=%s",
#                 llm_profanity_result["passed"], llm_profanity_result.get("matched"))
#     if not llm_profanity_result["passed"]:
#         matched = llm_profanity_result.get("matched", "")
#         logger.warning("LLM profanity DETECTED: %s", llm_profanity_result["message"])
#         raise ChatBlockedError(
#             status_code=400,
#             detail={
#                 "error":      "profanity_detected",
#                 "status":     "PROFANE",
#                 "reason":     llm_profanity_result["message"],
#                 "censored":   user_query.replace(matched, "*" * len(matched)) if matched else user_query,
#                 "layer":      "llm_profanity",
#                 "categories": {"llm_profanity": True},
#             },
#         )

#     # ── Bias gate ─────────────────────────────────────────────────────────────
#     # logger.info("[2/6] Running user query bias check...")
#     # user_bias_result = check_content_bias(user_query, classifier)
#     # logger.info("[2/6] Bias check result: passed=%s | reason=%s",
#     #             user_bias_result.get("passed", True), user_bias_result.get("reason"))
#     # if not user_bias_result.get("passed", True):
#     #     logger.warning("User query BIAS DETECTED: %s", user_bias_result.get("reason", ""))
#     #     raise ChatBlockedError(
#     #         status_code=400,
#     #         detail={
#     #             "error":   "biased_query",
#     #             "status":  "BIASED",
#     #             "reason":  user_bias_result.get("reason", ""),
#     #             "message": "특정 정당·후보·정책을 지지하거나 비방하는 답변하지 않습니다.",
#     #         },
#     #     )

#     # ── Unpack session state ──────────────────────────────────────────────────
#     chat_session_id               = payload.get("chat_session_id") or str(uuid.uuid4())
#     chat_history                  = payload.get("chat_history") or []
#     chat_summary                  = payload.get("chat_summary") or ""
#     recent_msg_ids                  = payload.get("recent_msg_ids") or []
    
#     # ── Compress history ──────────────────────────────────────────────────────
#     logger.info("[3/6] History compression: request_summary=%s | history_len=%d",
#                 payload.get("request_summary"), len(chat_history))
#     request_summary    = payload.get("request_summary")
#     new_summary = ""
#     if request_summary:
#         new_summary = await compress_history(chat_history)
#         logger.info("[3/6] History compressed. new_summary preview='%s'", new_summary[:100] if new_summary else "empty")

#     # ── Fetch card context ────────────────────────────────────────────────────
#     logger.info("[4/6] Fetching card context: card_id=%s", card_id)
#     card_context  = ""
#     card_title    = ""
#     category_id   = None
#     if card_id:
#         card_payload = fetch_card_by_id(card_id, qdrant_client=qdrant_client)
#         card_context = _build_card_context(card_payload)
#         card_title   = card_payload.get("title", "")
#         category_id  = card_payload.get("category_id")
#         if not card_payload:
#             logger.warning("[4/6] card_id '%s' not found in Qdrant", card_id)
#         else:
#             logger.info("[4/6] Card context built. title='%s' category_id=%s preview='%s'",
#                         card_title, category_id, card_context[:120])
#     else:
#         logger.info("[4/6] No card_id provided, skipping card context fetch.")

#     # ── Classify intent ───────────────────────────────────────────────────────
#     # Last few full turns (both user and assistant, chronological) — gives the classifier
#     # the assistant's preceding reply so it can tell when the current message is a
#     # context-dependent follow-up ("그거 어디서 신청해?") rather than standalone small-talk.
#     recent_turns = chat_history[-4:]
#     logger.info("[5/6] Classifying intent: user_profile_text='%s' | seen_card_ids=%s | recent_turns=%s",
#                 (payload.get("user_profile_text") or "")[:100],
#                 payload.get("seen_card_ids"),
#                 [f"{m.get('role')}:{(m.get('content') or '')[:60]}" for m in recent_turns])

#     allow_recommend = _query_signals_recommendation(user_query)
#     allow_recommend_reason = _query_signals_recommend_reason(user_query)
#     if not allow_recommend:
#         logger.info("[5/6] Keyword pre-filter: no recommendation keywords found → classifying without recommend paths")
#     if not allow_recommend_reason:
#         logger.info("[5/6] Keyword pre-filter: no recommend-reason keywords found → classifying without recommend_reason path")

#     classification = await classify_user_intent(
#         user_query=user_query,
#         # chat_summary=payload["chat_summary"],
#         user_profile_text=payload["user_profile_text"],
#         seen_card_ids=payload["seen_card_ids"],
#         chat_session_id=payload["chat_session_id"],
#         # daily life
#         recent_turns=recent_turns,
#         # card inquiry
#         card_context=card_context,
#         allow_recommend=allow_recommend,
#         allow_recommend_reason=allow_recommend_reason,
#     )

#     intent       = classification["intent"]
#     reply        = classification["reply"]
#     reason       = classification["reason"]
#     total_tokens = classification["prompt_tokens"]

#     daily_life_count: int = payload.get("daily_life_count", 0)
#     if intent == "daily_life":
#         if daily_life_count >= 3:
#             logger.info("[5/6] daily_life_count=%d >= 3 — overriding to recommend", daily_life_count)
#             intent = "recommend_based_on_user_profile"
#             daily_life_count = 0
#         else:
#             daily_life_count += 1
#     else:
#         daily_life_count = 0

#     logger.info("[5/6] Intent classified → '%s' | reason='%s' | reply preview='%s' | tokens=%s | daily_life_count=%d",
#                 intent, reason, (reply or "")[:100], total_tokens, daily_life_count)


#     # ── Route ─────────────────────────────────────────────────────────────────
#     logger.info("[6/6] Routing to intent branch: '%s'", intent)

#     handler = _INTENT_HANDLERS.get(intent)
#     if handler is None:
#         logger.warning("[6/6] Unrecognized intent='%s' — no branch matched.", intent)
#         partial: Dict[str, Any] = {}
#     else:
#         partial = await handler(
#             intent=intent,
#             reply=reply,
#             user_query=user_query,
#             card_context=card_context,
#             card_title=card_title,
#             category_id=category_id,
#             user_profile_text=payload.get("user_profile_text") or "",
#             seen_card_ids=payload.get("seen_card_ids") or [],
#             total_tokens=total_tokens,
#             qdrant_client=qdrant_client,
#             chat_history=chat_history,
#         )

#     result: Dict[str, Any] = {
#         "chat_session_id":  chat_session_id,
#         "card_id":          card_id,
#         "routing":          intent,
#         "intent_reason":    reason,
#         "answer":           None,
#         "message":          None,
#         "recommendations":  None,
#         "new_summary":      new_summary,
#         "recent_msg_ids":   recent_msg_ids,
#         "prompt_tokens":    total_tokens,
#         "daily_life_count": daily_life_count,
#         **partial,
#     }

#     # ── Append turn to history ────────────────────────────────────────────────
#     chat_history.append({"role": "user",      "content": user_query})
#     chat_history.append({"role": "assistant", "content": result.get("answer") or ""})
#     result["chat_history"] = chat_history

#     logger.info("━━━ [handle_chat_request] DONE | routing=%s | tokens=%s | history_len=%d",
#                 result.get("routing"), result.get("prompt_tokens"), len(chat_history))
#     return result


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
    logger.info("[stream][2] running hate/profanity gate")
    hate_result = run_hate_detection(user_query, qdrant_client=qdrant_client, openai_client=_sync_openai_client)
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

    llm_profanity_result = await llm_profanity_check(user_query)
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
    recent_msg_ids  = payload.get("recent_msg_ids") or []

    # ── Compress history ──────────────────────────────────────────────────────
    new_summary = ""
    if payload.get("request_summary"):
        logger.info("[stream][3] compressing chat history (%d messages)", len(chat_history))
        new_summary = await compress_history(chat_history)
        logger.info("[stream][3] history compressed")

    # ── Fetch card context ────────────────────────────────────────────────────
    card_context = ""
    card_title   = ""
    category_id  = None
    if card_id:
        logger.info("[stream][4] fetching card context for card_id=%s", card_id)
        card_payload = fetch_card_by_id(card_id, qdrant_client=qdrant_client)
        card_context = _build_card_context(card_payload)
        card_title   = card_payload.get("title", "")
        category_id  = card_payload.get("category_id")
        logger.info("[stream][4] card fetched title='%s' category_id=%s", card_title, category_id)
    else:
        logger.info("[stream][4] no card_id — skipping card fetch")

    # ── Classify intent ───────────────────────────────────────────────────────
    recent_turns = chat_history[-4:]
    allow_recommend        = _query_signals_recommendation(user_query)
    allow_recommend_reason = _query_signals_recommend_reason(user_query)

    logger.info("[stream][5] classifying intent allow_recommend=%s allow_recommend_reason=%s", allow_recommend, allow_recommend_reason)
    classification = await classify_user_intent(
        user_query=user_query,
        user_profile_text=payload["user_profile_text"],
        seen_card_ids=payload["seen_card_ids"],
        chat_session_id=payload["chat_session_id"],
        recent_turns=recent_turns,
        card_context=card_context,
        allow_recommend=allow_recommend,
        allow_recommend_reason=allow_recommend_reason,
    )

    intent       = classification["intent"]
    reply        = classification["reply"]
    reason       = classification["reason"]
    total_tokens = classification["prompt_tokens"]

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

    logger.info("[stream][5] intent='%s' reason='%s' tokens=%d daily_life_count=%d", intent, reason, total_tokens, daily_life_count)

    # ── Send metadata before text starts ─────────────────────────────────────
    yield _sse({
        "type":            "meta",
        "routing":         intent,
        "intent_reason":   reason,
        "chat_session_id": chat_session_id,
        "card_id":         card_id,
    })

    # ── Stream or resolve answer ──────────────────────────────────────────────
    logger.info("[stream][6] handling intent='%s'", intent)
    if intent == "card_inquiry":
        if not card_context:
            logger.info("[stream][6] card_inquiry — no card context, generating clarifying question")
            answer = await generate_clarifying_question(
                user_query=user_query,
                user_profile_text=payload.get("user_profile_text") or "",
                chat_history=chat_history,
            )
            yield _sse({"type": "chunk", "text": answer})
        else:
            user_profile_text = payload.get("user_profile_text") or ""
            is_personal_query = _query_signals_eligibility_check(user_query)
            missing_info_answer = None
            if is_personal_query:
                logger.info("[stream][6] eligibility-style question detected — checking known info...")
                eligibility = await check_eligibility_info(
                    user_query=user_query,
                    card_context=card_context,
                    user_profile_text=user_profile_text,
                    chat_history=chat_history,
                )
                logger.info("[stream][6] eligibility check: status=%s missing_fields=%s",
                            eligibility["status"], eligibility.get("missing_fields"))
                if eligibility["status"] == "missing_info":
                    missing_info_answer = await generate_missing_info_question(
                        card_context=card_context,
                        missing_fields=eligibility.get("missing_fields", []),
                        user_query=user_query,
                        chat_history=chat_history,
                    )

            if missing_info_answer is not None:
                logger.info("[stream][6] card_inquiry — missing personal info, asking clarifying question")
                answer = missing_info_answer
                yield _sse({"type": "chunk", "text": answer})
            else:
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
                    context=card_context,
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
        logger.info("[stream][6] recommend intent='%s'", intent)
        partial = await _handle_recommend(
            intent=intent,
            reply=reply,
            user_profile_text=payload.get("user_profile_text") or "",
            seen_card_ids=payload.get("seen_card_ids") or [],
            qdrant_client=qdrant_client,
        )
        yield _sse({"type": "recommend", **partial})
        answer = partial.get("message", "")
        logger.info("[stream][6] recommend done hits=%d", len(partial.get("cards", [])))

    elif intent == "recommend_reason":
        logger.info("[stream][6] recommend_reason — generating reason")
        generation = await generate_recommend_reason(
            user_profile_text=payload.get("user_profile_text") or "",
            card_context=card_context,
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

    logger.info("[stream][7] done total_tokens=%d daily_life_count=%d", total_tokens, daily_life_count)
    yield _sse({
        "type":             "done",
        "new_summary":      new_summary,
        "recent_msg_ids":   recent_msg_ids,
        "prompt_tokens":    total_tokens,
        "foul_count":       payload.get("foul_count", 0),
        "daily_life_count": daily_life_count,
        "chat_history":     chat_history,
    })


















