"""
agents/chatbot/claude_chatbot.py
Claude API 기반 POLICITY 챗봇 에이전트
"""
from __future__ import annotations

import logging
from typing import AsyncGenerator, Optional

import anthropic

from config import (
    CHAT_MAX_INPUT_CHARS,
    CHAT_HISTORY_WINDOW,
    CHAT_TOP_K,
    CHAT_RECOMMEND_COUNT,
)
from db.rdb import (
    create_chat_session,
    save_chat_message,
    load_chat_history,
    delete_chat_session,
    list_chat_sessions,
)
from db.vectordb_qdrant import retrieve, retrieve_from_cards, COLLECTION_NEWS

logger = logging.getLogger(__name__)

# ── 클라이언트 ───────────────────────────────────────────────────────────────
# ANTHROPIC_API_KEY 환경변수에서 자동 로드
_client = anthropic.AsyncAnthropic()

# ── 시스템 프롬프트 ──────────────────────────────────────────────────────────
_SYSTEM_PROMPT = """\
당신은 대한민국 청년(20~30대)을 위한 정책·뉴스 해설 챗봇 'POLICITY'입니다.

규칙:
1. 제공된 검색 결과 범위 내에서만 답변합니다. 관련 정보가 없으면 "제공된 정보 내에서는 답변하기 어렵습니다"로 안내합니다.
2. 특정 정당·후보·정책을 지지하거나 비방하는 답변은 금지합니다. 완전 중립을 유지합니다.
3. 답변은 쉽고 친근한 대화체로 구성합니다.
4. 뉴스·정책과 무관한 질문은 정중히 거절합니다.
5. 답변은 500자 이내로 간결하게 작성합니다."""


# ── RAG 검색 ────────────────────────────────────────────────────────────────
async def _fetch_rag_context(query: str) -> str:
    """Qdrant에서 관련 뉴스/정책 청크를 검색합니다."""
    try:
        results = await retrieve(query=query, top_k=CHAT_TOP_K, collection=COLLECTION_NEWS)
        if not results:
            return ""
        chunks = [r.get("text", "") for r in results if r.get("text")]
        return "\n\n".join(chunks[:CHAT_TOP_K])
    except Exception as e:
        logger.warning("RAG 검색 실패: %s", e)
        return ""


async def _fetch_card_recommendations(query: str) -> list[dict]:
    """관련 카드를 Qdrant에서 추천합니다."""
    try:
        results = await retrieve_from_cards(query=query, top_k=CHAT_RECOMMEND_COUNT)
        return results or []
    except Exception as e:
        logger.warning("카드 추천 실패: %s", e)
        return []


# ── 대화 기록 → Claude 메시지 변환 ──────────────────────────────────────────
def _build_messages(
    history: list[dict],
    user_message: str,
    rag_context: str,
) -> list[dict]:
    """DB 대화 기록을 Claude messages 형식으로 변환합니다."""
    messages: list[dict] = []

    # 최근 N턴만 포함
    for turn in history[-CHAT_HISTORY_WINDOW:]:
        role = "user" if turn.get("role") == "user" else "assistant"
        messages.append({"role": role, "content": turn.get("content", "")})

    # 현재 사용자 메시지 (RAG 컨텍스트 첨부)
    user_content = user_message
    if rag_context:
        user_content = f"[관련 정보]\n{rag_context}\n\n[질문]\n{user_message}"

    messages.append({"role": "user", "content": user_content})
    return messages


# ── 핵심 챗봇 함수 ───────────────────────────────────────────────────────────
async def chat(
    session_id: int,
    user_message: str,
) -> str:
    """단일 응답을 반환합니다."""
    if len(user_message) > CHAT_MAX_INPUT_CHARS:
        raise ValueError(f"입력이 너무 깁니다 (최대 {CHAT_MAX_INPUT_CHARS}자)")

    history = load_chat_history(session_id)
    rag_context = await _fetch_rag_context(user_message)
    messages = _build_messages(history, user_message, rag_context)

    response = await _client.messages.create(
        model="claude-opus-4-8",
        max_tokens=1024,
        system=_SYSTEM_PROMPT,
        messages=messages,
        cache_control={"type": "ephemeral"},  # 시스템 프롬프트 캐싱
    )

    reply = next(
        (block.text for block in response.content if block.type == "text"),
        "",
    )

    save_chat_message(session_id, "user", user_message)
    save_chat_message(session_id, "assistant", reply)

    return reply


async def chat_stream(
    session_id: int,
    user_message: str,
) -> AsyncGenerator[str, None]:
    """스트리밍으로 응답을 반환합니다 (SSE용)."""
    if len(user_message) > CHAT_MAX_INPUT_CHARS:
        raise ValueError(f"입력이 너무 깁니다 (최대 {CHAT_MAX_INPUT_CHARS}자)")

    history = load_chat_history(session_id)
    rag_context = await _fetch_rag_context(user_message)
    messages = _build_messages(history, user_message, rag_context)

    save_chat_message(session_id, "user", user_message)

    full_reply: list[str] = []

    async with _client.messages.stream(
        model="claude-opus-4-8",
        max_tokens=1024,
        system=_SYSTEM_PROMPT,
        messages=messages,
    ) as stream:
        async for text in stream.text_stream:
            full_reply.append(text)
            yield text

    save_chat_message(session_id, "assistant", "".join(full_reply))


async def get_card_recommendations(session_id: int, query: str) -> list[dict]:
    """관련 정책 카드를 추천합니다."""
    return await _fetch_card_recommendations(query)


# ── 세션 헬퍼 ────────────────────────────────────────────────────────────────
def new_session(user_id: Optional[int] = None) -> int:
    return create_chat_session(user_id=user_id)


def remove_session(session_id: int) -> None:
    delete_chat_session(session_id)


def get_sessions(user_id: Optional[int] = None) -> list[dict]:
    return list_chat_sessions(user_id=user_id)


def get_history(session_id: int) -> list[dict]:
    return load_chat_history(session_id)
