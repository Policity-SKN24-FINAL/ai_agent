"""

"""
from __future__ import annotations

import logging
import os
import uuid
from typing import Any, Dict

from openai import OpenAI

from agents.bias_check import BiasClassifier, check_ai_bias, check_content_bias
from agents.hate_detection import run_hate_detection

from .llm import (
    classify_user_intent,
    compress_history,
    generate_answer_tool,
    generate_recommend_message,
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
    hate_result = run_hate_detection(user_query, qdrant_client=qdrant_client, openai_client=_sync_openai_client)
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

    # ── Bias gate ─────────────────────────────────────────────────────────────
    user_bias_result = check_content_bias(user_query, classifier)
    if user_bias_result.get("is_biased", False):
        logger.warning("User query BIAS DETECTED: %s", user_bias_result.get("reason", ""))
        raise ChatBlockedError(
            status_code=400,
            detail={
                "error":   "biased_query",
                "status":  "BIASED",
                "reason":  user_bias_result.get("reason", ""),
                "message": "특정 정당·후보·정책을 지지하거나 비방하는 답변하지 않습니다.",
            },
        )

    # ── Unpack session state ──────────────────────────────────────────────────
    chat_session_id               = payload.get("chat_session_id") or str(uuid.uuid4())
    chat_history                  = payload.get("chat_history") or []
    chat_summary                  = payload.get("chat_summary") or ""

    # ── Compress history ──────────────────────────────────────────────────────
    request_summary    = payload.get("request_summary") 
    new_summary = ""
    if request_summary:
        new_summary = await compress_history(chat_history)

    # ── Fetch card context ────────────────────────────────────────────────────
    card_context = ""
    if card_id:
        card_payload = fetch_card_by_id(card_id, qdrant_client=qdrant_client)
        card_context = _build_card_context(card_payload)
        if not card_payload:
            logger.warning("card_id '%s' not found in Qdrant", card_id)

    # ── Classify intent ───────────────────────────────────────────────────────
    # Filter the list to only include user messages
    user_messages = [msg for msg in chat_history if msg.get("role") == "user"]
    last_2_user_msgs = user_messages[-2:]
    
    classification = await classify_user_intent(
        user_query=user_query,
        chat_summary=payload["chat_summary"],
        user_profile_text=payload["user_profile_text"],
        seen_card_ids=payload["seen_card_ids"],
        chat_session_id=payload["chat_session_id"],
        # daily life
        last_2_user_msgs=last_2_user_msgs,
        # card inquiry
        card_context=card_context,
    )

    intent       = classification["intent"]
    reply       = classification["reply"]
    reason = classification["reason"]
    total_tokens = classification["prompt_tokens"]
    logger.info("Intent → '%s'", intent)
    logger.info("reason → '%s'", reason)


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

    if intent == "daily_life":
        updated_count = daily_life_conversation_count + 1
        if updated_count >= 3:
            rec_result      = recommend_cards_tool(user_query=user_query, exclude_card_id=card_id, top_k=3, qdrant_client=qdrant_client)
            recommended_ids = [r["card_id"] for r in rec_result["recommendations"]]
            rec_message     = await generate_recommend_message(user_query)
            result.update({
                "routing":                       "recommend",
                "daily_life_conversation_count": 0,
                "recommendations":               recommended_ids,
                "message":                       rec_message,
            })
        else:
            result.update({
                "routing":                       "daily_life",
                "daily_life_conversation_count": updated_count,
                "answer":                        classification["reply"],
            })
        daily_life_conversation_count = result["daily_life_conversation_count"]

    elif intent == "card_inquiry":
        # todo: RAG
        extra_context = await search_policy_docs(user_query, qdrant_client=qdrant_client)
        answer        = None
        for attempt in range(MAX_BIAS_RETRIES + 1):
            generation   = await generate_answer_tool(
                user_query=user_query,
                context=card_context,
                extra_context=extra_context or None,
            )
            total_tokens += generation["prompt_tokens"]
            candidate     = generation["answer"]

            bias_result = check_ai_bias(candidate, classifier)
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
        user_profile_text = payload["user_profile_text"] 
        rec_result  = new_chat_card_recommendations(
            user_profile_text=user_profile_text,
            # seen_card_ids=payload["seen_card_ids"],
            top_k=5,
            qdrant_client=_get_qdrant_client(),
        )

        recommendations = rec_result["recommendations"]
        recommended_ids = [r["card_id"] for r in recommendations]
        hits_titles_combined = ", ".join(r["title"] for r in recommendations if r.get("title"))

        rec_message = await generate_recommend_message(body.user_profile_text, hits_titles_combined)

        result.update({
            "routing":                       "recommend",
            "recommendations":               recommended_ids,
            "message":                       rec_message,
        })


    elif intent == "recommend_based_on_user_query":
        user_profile_text = payload["user_profile_text"]

        rec_result = new_chat_card_recommendations(
            user_profile_text=user_profile_text,
            # seen_card_ids=payload["seen_card_ids"],
            top_k=5,
            qdrant_client=_get_qdrant_client(),
        )

        recommendations = rec_result["recommendations"]
        recommended_ids = [r["card_id"] for r in recommendations]
        hits_titles_combined = ", ".join(r["title"] for r in recommendations if r.get("title"))

        rec_message = await generate_recommend_message(body.user_profile_text, hits_titles_combined)

        result.update({
            "routing":                       "recommend",
            "recommendations":               recommended_ids,
            "message":                       rec_message,
        })

    else:  
        print("============================= no intent? =============================")

    # ── Append turn to history ────────────────────────────────────────────────
    chat_history.append({"role": "user",      "content": user_query})
    chat_history.append({"role": "assistant", "content": result.get("answer") or ""})
    result["chat_history"] = chat_history

    logger.info("━━━ [handle_chat_request] DONE | routing=%s | tokens=%s | history_len=%d",
                result.get("routing"), result.get("prompt_tokens"), len(chat_history))
    return result


















