"""
api/chatbot_routes.py
POLICITY 챗봇 FastAPI 라우터
"""
from __future__ import annotations

import asyncio
import logging
from typing import Optional

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field, field_validator

from config import CHAT_MAX_INPUT_CHARS
from agents.chatbot.claude_chatbot import (
    chat,
    chat_stream,
    get_card_recommendations,
    new_session,
    remove_session,
    get_sessions,
    get_history,
)

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/chat", tags=["chatbot"])


# ── 스키마 ───────────────────────────────────────────────────────────────────
class SessionCreateRequest(BaseModel):
    user_id: Optional[int] = None


class SessionResponse(BaseModel):
    session_id: int


class ChatRequest(BaseModel):
    session_id: int
    message: str = Field(..., min_length=1)

    @field_validator("message")
    @classmethod
    def validate_length(cls, v: str) -> str:
        if len(v) > CHAT_MAX_INPUT_CHARS:
            raise ValueError(f"메시지는 {CHAT_MAX_INPUT_CHARS}자 이하여야 합니다.")
        return v.strip()


class ChatResponse(BaseModel):
    session_id: int
    reply: str


class MessageItem(BaseModel):
    role: str
    content: str


class HistoryResponse(BaseModel):
    session_id: int
    messages: list[MessageItem]


class CardItem(BaseModel):
    id: Optional[str] = None
    title: Optional[str] = None
    summary: Optional[str] = None
    score: Optional[float] = None


class RecommendResponse(BaseModel):
    session_id: int
    cards: list[CardItem]


class SessionListResponse(BaseModel):
    sessions: list[dict]


# ── 세션 관리 ─────────────────────────────────────────────────────────────────
@router.post("/sessions", response_model=SessionResponse, summary="새 채팅 세션 생성")
async def create_session(body: SessionCreateRequest):
    """새로운 채팅 세션을 생성합니다."""
    try:
        session_id = new_session(user_id=body.user_id)
        return SessionResponse(session_id=session_id)
    except Exception as e:
        logger.exception("세션 생성 오류")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/sessions", response_model=SessionListResponse, summary="세션 목록 조회")
async def list_sessions(user_id: Optional[int] = Query(None)):
    """사용자의 채팅 세션 목록을 반환합니다."""
    try:
        sessions = get_sessions(user_id=user_id)
        return SessionListResponse(sessions=sessions)
    except Exception as e:
        logger.exception("세션 목록 조회 오류")
        raise HTTPException(status_code=500, detail=str(e))


@router.delete("/sessions/{session_id}", summary="채팅 세션 삭제")
async def delete_session(session_id: int):
    """채팅 세션과 대화 기록을 삭제합니다."""
    try:
        remove_session(session_id)
        return {"deleted": True, "session_id": session_id}
    except Exception as e:
        logger.exception("세션 삭제 오류")
        raise HTTPException(status_code=500, detail=str(e))


# ── 대화 기록 ─────────────────────────────────────────────────────────────────
@router.get(
    "/sessions/{session_id}/history",
    response_model=HistoryResponse,
    summary="대화 기록 조회",
)
async def get_chat_history(session_id: int):
    """세션의 전체 대화 기록을 반환합니다."""
    try:
        messages = get_history(session_id)
        return HistoryResponse(
            session_id=session_id,
            messages=[MessageItem(**m) for m in messages],
        )
    except Exception as e:
        logger.exception("대화 기록 조회 오류")
        raise HTTPException(status_code=500, detail=str(e))


# ── 채팅 (단일 응답) ──────────────────────────────────────────────────────────
@router.post("/message", response_model=ChatResponse, summary="챗봇 메시지 전송")
async def send_message(body: ChatRequest):
    """
    사용자 메시지를 전송하고 챗봇 응답을 반환합니다.

    - RAG(검색 증강 생성)로 관련 뉴스·정책을 검색한 후 답변합니다.
    - 최근 대화 기록을 유지하여 맥락을 보존합니다.
    """
    try:
        reply = await chat(
            session_id=body.session_id,
            user_message=body.message,
        )
        return ChatResponse(session_id=body.session_id, reply=reply)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        logger.exception("챗봇 응답 오류")
        raise HTTPException(status_code=500, detail="챗봇 응답 중 오류가 발생했습니다.")


# ── 채팅 (스트리밍) ───────────────────────────────────────────────────────────
@router.post("/message/stream", summary="챗봇 스트리밍 응답 (SSE)")
async def send_message_stream(body: ChatRequest):
    """
    Server-Sent Events 방식으로 챗봇 응답을 스트리밍합니다.

    클라이언트는 `text/event-stream`으로 수신하며, 각 청크는 `data: <text>\\n\\n` 형식입니다.
    """

    async def sse_generator():
        try:
            async for chunk in chat_stream(
                session_id=body.session_id,
                user_message=body.message,
            ):
                # SSE 형식: data: <내용>\n\n
                yield f"data: {chunk}\n\n"
        except ValueError as e:
            yield f"event: error\ndata: {e}\n\n"
        except Exception as e:
            logger.exception("스트리밍 오류")
            yield "event: error\ndata: 응답 중 오류가 발생했습니다.\n\n"
        finally:
            yield "event: done\ndata: [DONE]\n\n"

    return StreamingResponse(
        sse_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",  # Nginx 버퍼링 비활성화
        },
    )


# ── 카드 추천 ─────────────────────────────────────────────────────────────────
@router.post(
    "/recommend",
    response_model=RecommendResponse,
    summary="관련 정책 카드 추천",
)
async def recommend_cards(body: ChatRequest):
    """
    사용자 메시지와 관련된 정책 카드를 추천합니다.
    """
    try:
        cards = await get_card_recommendations(
            session_id=body.session_id,
            query=body.message,
        )
        return RecommendResponse(
            session_id=body.session_id,
            cards=[CardItem(**c) for c in cards],
        )
    except Exception as e:
        logger.exception("카드 추천 오류")
        raise HTTPException(status_code=500, detail=str(e))
