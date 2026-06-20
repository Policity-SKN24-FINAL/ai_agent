"""
api/chatbot.py
POLICITY 챗봇 FastAPI 라우터

POST /chat/message          — 챗봇 응답 (단일)
POST /chat/recommendations  — 첫 채팅 카드 추천
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Union

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from agents.chatbot.chatbot import (
    ChatBlockedError,
    _generate_recommend_message,
    handle_chat_request,
    new_chat_card_recommendations,
)

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/chat", tags=["chatbot"])


def _get_qdrant_client():
    from main import _state
    qdrant_client = _state.get("qdrant_client")
    if qdrant_client is None:
        raise HTTPException(status_code=503, detail="Qdrant 초기화 중입니다.")
    return qdrant_client


# ── 스키마 ───────────────────────────────────────────────────────────────────

class ChatRequest(BaseModel):
    user_id:   Union[str, int]
    user_query: str

    card_id:         Optional[Union[str, int]] = None
    chat_session_id: Optional[str] = None

    chat_history: Optional[List[Dict[str, Any]]] = Field(
        default=None,
        description="Prior turns [{role, content}]; loaded from MySQL by Django.",
    )
    chat_summary: Optional[str] = Field(
        default=None,
        description="Existing compressed summary string from MySQL.",
    )
    daily_life_conversation_count: int = Field(
        default=0,
        description="Running casual-turn counter; persisted by Django.",
    )
    foul_count: int = Field(
        default=0,
        description="Cumulative profanity/bias violation counter; persisted by Django.",
    )


class ChatResponse(BaseModel):
    chat_session_id: str
    card_id:         Optional[Union[str, int]] = None

    routing:       str
    intent_reason: Optional[str] = None

    answer:          Optional[str]       = None
    message:         Optional[str]       = None
    recommendations: Optional[List[str]] = None
    extra_context:   Optional[str]       = None

    chat_history:                  List[Dict[str, Any]]
    chat_summary:                  str
    daily_life_conversation_count: int

    history_was_compressed: bool
    model:                  str
    prompt_tokens:          int
    foul_count:             int


class RecommendationRequest(BaseModel):
    user_id:           int
    target_categories: List[str]
    last_20_msgs:      Optional[str] = None


class CardHit(BaseModel):
    id:      str
    score:   Optional[float] = None
    title:   Optional[str]   = None
    payload: Optional[Dict]  = None


class RecommendationResponse(BaseModel):
    user_id: int
    message: Optional[str] = None
    results: List[CardHit]
    total:   int


# ── 엔드포인트 ────────────────────────────────────────────────────────────────

@router.post("/message", response_model=ChatResponse, summary="챗봇 메시지 전송")
async def send_message(body: ChatRequest):
    """
    사용자 메시지를 받아 의도를 분류하고 답변 또는 카드 추천을 반환합니다.

    Django가 chat_history / chat_summary / daily_life_conversation_count를
    MySQL에서 로드해 전달하고, 응답의 갱신값을 다시 저장해야 합니다.

    routing 값:
      - daily_life   → 일상 대화 응답; count +1
      - card_inquiry → RAG 기반 카드·정책 답변
      - recommend    → 카드 추천 (count >= 3 또는 주제 이탈)
    """
    try:
        result = await handle_chat_request(body.model_dump(), qdrant_client=_get_qdrant_client())
        result["foul_count"] = body.foul_count
        return result
    except ChatBlockedError as e:
        detail = dict(e.detail)
        detail["foul_count"] = body.foul_count + 1
        raise HTTPException(status_code=e.status_code, detail=detail)
    except Exception as e:
        logger.exception("챗봇 응답 오류")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/recommendations", response_model=RecommendationResponse, summary="첫 채팅 카드 추천")
async def recommend_cards(body: RecommendationRequest):
    """
    Django가 사용자 관심사 카테고리를 넘기면, Qdrant cards 컬렉션에서
    관련 카드를 검색해 반환합니다. (첫 채팅 / 신규 세션 전용)
    """
    try:
        raw  = new_chat_card_recommendations(
            target_categories=body.target_categories,
            last_20_msgs=body.last_20_msgs,
            qdrant_client=_get_qdrant_client(),
        )
        hits = [
            CardHit(
                id      = str(point.id),
                score   = getattr(point, "score", None),
                title   = point.payload.get("title") if point.payload else None,
                payload = point.payload,
            )
            for point in raw["results"]
        ]
        message = await _generate_recommend_message(body.last_20_msgs or ", ".join(body.target_categories))
        return RecommendationResponse(user_id=body.user_id, message=message, results=hits, total=len(hits))
    except Exception as e:
        logger.exception("카드 추천 오류")
        raise HTTPException(status_code=500, detail=str(e))
