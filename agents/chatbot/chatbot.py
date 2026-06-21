"""

"""
from __future__ import annotations

import logging
import os
import uuid
from typing import Any, Dict

from openai import OpenAI

from agents.bias_check import BiasClassifier, check_ai_bias, check_content_bias
from agents.hate_detection import run_hate_detection, llm_profanity_check

from .llm import (
    classify_user_intent,
    compress_history,
    generate_answer_tool,
    generate_clarifying_question,
    generate_recommend_message,
    generate_recommend_reason,
)
from .qdrant import (
    _build_card_context,
    fetch_card_by_id,
    new_chat_card_recommendations,
    recommend_cards_tool,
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

def _query_signals_recommendation(query: str) -> bool:
    """Return True only if the query contains explicit recommendation-seeking language."""
    q = query.strip()
    return any(kw in q for kw in _RECOMMEND_KEYWORDS)

def _query_signals_recommend_reason(query: str) -> bool:
    """Return True only if the query is asking WHY a card was recommended."""
    q = query.strip()
    return any(kw in q for kw in _RECOMMEND_REASON_KEYWORDS)

_sync_openai_client = OpenAI()
classifier = BiasClassifier()

# Re-export symbols the API layer imports directly.
__all__ = [
    "ChatBlockedError",
    "handle_chat_request",
    "new_chat_card_recommendations",
    "generate_recommend_message",
]



class ChatBlockedError(Exception):
    """Raised when a request is blocked (profanity / bias). Carries the HTTP detail dict."""
    def __init__(self, status_code: int, detail: Dict[str, Any]):
        self.status_code = status_code
        self.detail      = detail
        super().__init__(str(detail))


async def handle_chat_request(payload: Dict[str, Any], qdrant_client=None) -> Dict[str, Any]:
    """

    """
    user_id    = payload["user_id"]
    user_query = payload["user_query"]
    card_id    = payload.get("card_id")
    if card_id is not None:
        card_id = str(card_id)

    logger.info("━━━ [handle_chat_request] START | user_id=%s | card_id=%s | query='%s'",
                user_id, card_id, user_query[:60])

    # ── Hate / profanity gate ─────────────────────────────────────────────────
    logger.info("[1/6] Running hate/profanity detection...")
    hate_result = run_hate_detection(user_query, qdrant_client=qdrant_client, openai_client=_sync_openai_client)
    logger.info("[1/6] Hate detection result: passed=%s | violation_type=%s | matched=%s",
                hate_result["passed"], hate_result.get("violation_type"), hate_result.get("matched"))
    if not hate_result["passed"]:
        logger.warning("Hate/profanity DETECTED (type=%s): %s", hate_result["violation_type"], hate_result["message"])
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

    # ── LLM profanity gate (3rd layer) ───────────────────────────────────────
    logger.info("[1b/6] Running LLM profanity check...")
    llm_profanity_result = await llm_profanity_check(user_query)
    logger.info("[1b/6] LLM profanity check: passed=%s | matched=%s",
                llm_profanity_result["passed"], llm_profanity_result.get("matched"))
    if not llm_profanity_result["passed"]:
        matched = llm_profanity_result.get("matched", "")
        logger.warning("LLM profanity DETECTED: %s", llm_profanity_result["message"])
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

    # ── Bias gate ─────────────────────────────────────────────────────────────
    # logger.info("[2/6] Running user query bias check...")
    # user_bias_result = check_content_bias(user_query, classifier)
    # logger.info("[2/6] Bias check result: passed=%s | reason=%s",
    #             user_bias_result.get("passed", True), user_bias_result.get("reason"))
    # if not user_bias_result.get("passed", True):
    #     logger.warning("User query BIAS DETECTED: %s", user_bias_result.get("reason", ""))
    #     raise ChatBlockedError(
    #         status_code=400,
    #         detail={
    #             "error":   "biased_query",
    #             "status":  "BIASED",
    #             "reason":  user_bias_result.get("reason", ""),
    #             "message": "특정 정당·후보·정책을 지지하거나 비방하는 답변하지 않습니다.",
    #         },
    #     )

    # ── Unpack session state ──────────────────────────────────────────────────
    chat_session_id               = payload.get("chat_session_id") or str(uuid.uuid4())
    chat_history                  = payload.get("chat_history") or []
    chat_summary                  = payload.get("chat_summary") or ""
    recent_msg_ids                  = payload.get("recent_msg_ids") or []
    
    # ── Compress history ──────────────────────────────────────────────────────
    logger.info("[3/6] History compression: request_summary=%s | history_len=%d",
                payload.get("request_summary"), len(chat_history))
    request_summary    = payload.get("request_summary")
    new_summary = ""
    if request_summary:
        new_summary = await compress_history(chat_history)
        logger.info("[3/6] History compressed. new_summary preview='%s'", new_summary[:100] if new_summary else "empty")

    # ── Fetch card context ────────────────────────────────────────────────────
    logger.info("[4/6] Fetching card context: card_id=%s", card_id)
    card_context = ""
    if card_id:
        card_payload = fetch_card_by_id(card_id, qdrant_client=qdrant_client)
        card_context = _build_card_context(card_payload)
        if not card_payload:
            logger.warning("[4/6] card_id '%s' not found in Qdrant", card_id)
        else:
            logger.info("[4/6] Card context built. preview='%s'", card_context[:150])
    else:
        logger.info("[4/6] No card_id provided, skipping card context fetch.")

    # ── Classify intent ───────────────────────────────────────────────────────
    logger.info("[5/6] Classifying intent: user_profile_text='%s' | seen_card_ids=%s | last_2_user_msgs=%s",
                (payload.get("user_profile_text") or "")[:100],
                payload.get("seen_card_ids"),
                [m.get("content", "")[:60] for m in (([msg for msg in chat_history if msg.get("role") == "user"])[-2:])])
    # Filter the list to only include user messages
    user_messages = [msg for msg in chat_history if msg.get("role") == "user"]
    last_2_user_msgs = user_messages[-2:]

    allow_recommend = _query_signals_recommendation(user_query)
    allow_recommend_reason = _query_signals_recommend_reason(user_query)
    if not allow_recommend:
        logger.info("[5/6] Keyword pre-filter: no recommendation keywords found → classifying without recommend paths")
    if not allow_recommend_reason:
        logger.info("[5/6] Keyword pre-filter: no recommend-reason keywords found → classifying without recommend_reason path")

    classification = await classify_user_intent(
        user_query=user_query,
        # chat_summary=payload["chat_summary"],
        user_profile_text=payload["user_profile_text"],
        seen_card_ids=payload["seen_card_ids"],
        chat_session_id=payload["chat_session_id"],
        # daily life
        last_2_user_msgs=last_2_user_msgs,
        # card inquiry
        card_context=card_context,
        allow_recommend=allow_recommend,
        allow_recommend_reason=allow_recommend_reason,
    )

    intent       = classification["intent"]
    reply        = classification["reply"]
    reason       = classification["reason"]
    total_tokens = classification["prompt_tokens"]
    logger.info("[5/6] Intent classified → '%s' | reason='%s' | reply preview='%s' | tokens=%s",
                intent, reason, (reply or "")[:100], total_tokens)


    result: Dict[str, Any] = {
        "chat_session_id":               chat_session_id,
        "card_id":                       card_id,
        "routing":                       intent,
        "intent_reason":                 classification["reason"],
        "answer":                        None,
        "message":                       None,
        "recommendations":               None,
        "new_summary":                  new_summary,
        "recent_msg_ids":                  recent_msg_ids,
        "prompt_tokens":                 total_tokens,
    }

    # ── Route ─────────────────────────────────────────────────────────────────
    # "intent": "<daily_life|card_inquiry|recommend_based_on_user_profile|recommend_based_on_user_query>",

    logger.info("[6/6] Routing to intent branch: '%s'", intent)

    if intent == "daily_life":
        logger.info("[6/6][daily_life] Using classifier reply directly.")
        result.update({
            "routing":                       "daily_life",
            "answer":                        classification["reply"],
        })

    elif intent == "card_inquiry":
        if not card_context:
            logger.info("[6/6][card_inquiry] No card context — generating clarifying question via LLM.")
            clarifying_q = await generate_clarifying_question(
                user_query=user_query,
                user_profile_text=payload.get("user_profile_text") or "",
            )
            logger.info("[6/6][card_inquiry] Clarifying question: '%s'", clarifying_q)
            result.update({
                "routing": "card_inquiry",
                "answer":  clarifying_q,
            })
            chat_history.append({"role": "user",      "content": user_query})
            chat_history.append({"role": "assistant", "content": result["answer"]})
            result["chat_history"] = chat_history
            logger.info("━━━ [handle_chat_request] DONE | routing=card_inquiry (clarify) | tokens=%s | history_len=%d",
                        result.get("prompt_tokens"), len(chat_history))
            return result

        logger.info("[6/6][card_inquiry] Searching policy docs for extra context...")
        # todo: RAG
        extra_context = await search_policy_docs(user_query, qdrant_client=qdrant_client)
        logger.info("[6/6][card_inquiry] extra_context found: %s chars", len(extra_context) if extra_context else 0)
        answer        = None
        for attempt in range(MAX_BIAS_RETRIES + 1):
            logger.info("[6/6][card_inquiry] Generating answer (attempt %d/%d)...", attempt + 1, MAX_BIAS_RETRIES + 1)
            generation   = await generate_answer_tool(
                user_query=user_query,
                context=card_context,
                extra_context=extra_context or None,
            )
            total_tokens += generation["prompt_tokens"]
            candidate     = generation["answer"]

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

        result.update({
            "routing":       "card_inquiry",
            "answer":        answer,
            "extra_context": extra_context or None,
            "prompt_tokens": total_tokens,
        })
    elif intent == "recommend_based_on_user_profile":
        logger.info("[6/6][recommend_profile] Fetching recommendations by user profile...")
        user_profile_text = payload["user_profile_text"]
        rec_result  = new_chat_card_recommendations(
            user_profile_text=user_profile_text,
            # seen_card_ids=payload["seen_card_ids"],
            top_k=3,
            qdrant_client=qdrant_client,
        )

        recommendations = rec_result["recommendations"]
        recommended_ids = [r["card_id"] for r in recommendations]
        hits_titles_combined = ", ".join(r["title"] for r in recommendations if r.get("title"))
        logger.info("[6/6][recommend_profile] Found %d cards: titles='%s'", len(recommendations), hits_titles_combined[:150])

        rec_message = await generate_recommend_message(user_profile_text, hits_titles_combined)
        logger.info("[6/6][recommend_profile] rec_message preview='%s'", (rec_message or "")[:100])

        result.update({
            "routing":                       "recommend",
            "recommendations":               recommended_ids,
            "message":                       rec_message,
        })

    elif intent == "recommend_based_on_user_query":
        logger.info("[6/6][recommend_query] Fetching recommendations by user query...")
        user_profile_text = payload["user_profile_text"]

        rec_result = new_chat_card_recommendations(
            user_profile_text=user_profile_text,
            # seen_card_ids=payload["seen_card_ids"],
            top_k=3,
            qdrant_client=qdrant_client
        )

        recommendations = rec_result["recommendations"]
        recommended_ids = [r["card_id"] for r in recommendations]
        hits_titles_combined = ", ".join(r["title"] for r in recommendations if r.get("title"))
        logger.info("[6/6][recommend_query] Found %d cards: titles='%s'", len(recommendations), hits_titles_combined[:150])

        rec_message = await generate_recommend_message(user_profile_text, hits_titles_combined)
        logger.info("[6/6][recommend_query] rec_message preview='%s'", (rec_message or "")[:100])

        result.update({
            "routing":                       "recommend",
            "recommendations":               recommended_ids,
            "message":                       rec_message,
        })

    elif intent == "recommend_reason":
        logger.info("[6/6][recommend_reason] Generating recommendation rationale...")
        generation = await generate_recommend_reason(
            user_profile_text=payload.get("user_profile_text") or "",
            card_context=card_context,
        )
        total_tokens += generation["prompt_tokens"]
        logger.info("[6/6][recommend_reason] Answer preview='%s'", (generation["answer"] or "")[:100])
        result.update({
            "routing":       "recommend_reason",
            "answer":        generation["answer"],
            "prompt_tokens": total_tokens,
        })

    else:
        logger.warning("[6/6] Unrecognized intent='%s' — no branch matched.", intent)

    # ── Append turn to history ────────────────────────────────────────────────
    chat_history.append({"role": "user",      "content": user_query})
    chat_history.append({"role": "assistant", "content": result.get("answer") or ""})
    result["chat_history"] = chat_history

    logger.info("━━━ [handle_chat_request] DONE | routing=%s | tokens=%s | history_len=%d",
                result.get("routing"), result.get("prompt_tokens"), len(chat_history))
    return result


















