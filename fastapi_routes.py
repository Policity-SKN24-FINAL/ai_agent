"""
ai_agent/fastapi_routes.py
토론 API 라우터

엔드포인트:
  POST /debate/sessions                          토론 세션 생성 + 초기 state 저장
  GET  /debate/sessions/{session_id}/stream      SSE: 다음 interrupt까지 실행 스트리밍
  POST /debate/sessions/{session_id}/input       사용자 발언 입력 (user_turn)
  POST /debate/sessions/{session_id}/action      사용자 선택 (next / extra / question)
  GET  /debate/sessions/{session_id}/state       현재 LangGraph 상태 조회

흐름:
  1. POST /sessions → initial_state 생성 → graph에 저장 (첫 invoke까지 실행)
  2. GET  /sessions/{id}/stream → SSE: interrupt까지 스트리밍
  3. POST /sessions/{id}/input or /action → state update
  4. 다시 GET /sessions/{id}/stream → 재개 → 반복
"""
import asyncio
import json
import logging
from typing import Optional

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from agents.debate.state import make_initial_state

logger = logging.getLogger(__name__)

debate_router = APIRouter(tags=["debate"])

# ── 요청 스키마 ──────────────────────────────────────────────────────────────

class SessionCreateRequest(BaseModel):
    debate_session_id: int
    policy_card:       dict
    mode:              str   # "ai_vs_ai" | "ai_vs_user"
    difficulty:        str = "hard"
    user_stance:       Optional[str] = None  # "pro" | "con" (ai_vs_user 전용)


class UserInputRequest(BaseModel):
    user_input: str


class UserActionRequest(BaseModel):
    user_action:     str            # "next" | "extra" | "question"
    question_target: Optional[str] = None  # "pro" | "con"


class QuestionRequest(BaseModel):
    user_input:      str
    question_target: str  # "pro" | "con"


# ── 헬퍼 ────────────────────────────────────────────────────────────────────

def _get_graph():
    from main import _state
    graph = _state.get("graph")
    if graph is None:
        raise HTTPException(status_code=503, detail="그래프 초기화 중입니다.")
    return graph


def _thread_config(session_id: int) -> dict:
    return {"configurable": {"thread_id": str(session_id)}}


def _stage_to_round(stage: str) -> str:
    mapping = {"position": "1", "pro_round": "2", "con_round": "3", "summary": "4", "done": "4"}
    return mapping.get(stage, "1")


def _make_sse(event_type: str, data: dict) -> str:
    return f"data: {json.dumps({'type': event_type, **data}, ensure_ascii=False)}\n\n"


# ── 세션 생성 ────────────────────────────────────────────────────────────────

@debate_router.post("/sessions")
async def create_session(req: SessionCreateRequest):
    """
    LangGraph initial state 생성 후 첫 invoke (position stage까지 실행).
    interrupt_before=['user_turn','user_choice'] 이므로
    AI vs AI에서는 position 양측 발언 후 user_choice interrupt에서 중단.
    """
    graph = _get_graph()
    config = _thread_config(req.debate_session_id)

    initial_state = make_initial_state(
        debate_id   = req.debate_session_id,
        mode        = req.mode,
        difficulty  = req.difficulty,
        policy_card = req.policy_card,
        user_stance = req.user_stance,
    )

    try:
        # checkpoint에 initial state 저장만 (stream은 별도 GET /stream 에서)
        await graph.aupdate_state(config, initial_state)
    except Exception as e:
        logger.error(f"세션 생성 실패 (id={req.debate_session_id}): {e}")
        raise HTTPException(status_code=500, detail=str(e))

    return {"debate_session_id": req.debate_session_id, "ok": True}


# ── SSE 스트리밍 ─────────────────────────────────────────────────────────────

@debate_router.get("/sessions/{session_id}/stream")
async def stream_session(session_id: int):
    """
    LangGraph를 재개하여 다음 interrupt 지점까지 실행하고
    각 노드 출력을 SSE로 전송.

    SSE 이벤트 타입:
      message      - AI 발언 완료 (content, participant, msg_type, sources)
      round_update - 라운드 변경 (stage, round)
      waiting      - interrupt 발생, 사용자 입력/선택 대기
      error        - 오류
    """
    graph  = _get_graph()
    config = _thread_config(session_id)

    async def event_generator():
        # 스트리밍 시작 직전에 generation_start 이벤트 전송
        # 클라이언트는 이 시점부터 실제 AI 생성 구간을 측정 가능
        # (초기 로딩 = generation_start 수신 - 토론 시작 클릭)
        import time as _time
        yield _make_sse("generation_start", {"timestamp_ms": round(_time.time() * 1000)})

        try:
            async for chunk in graph.astream(None, config=config, stream_mode="updates"):
                for node_name, node_output in chunk.items():
                    if not isinstance(node_output, dict):
                        continue

                    # 새 메시지 이벤트
                    new_messages = node_output.get("messages", [])
                    for msg in new_messages:
                        if msg.get("msg_type") == "summary":
                            # summary는 content가 JSON 문자열
                            try:
                                summary_data = json.loads(msg["content"])
                            except Exception:
                                summary_data = {"raw": msg["content"]}
                            yield _make_sse("summary", {"data": summary_data})
                        else:
                            yield _make_sse("message", {
                                "participant":    msg.get("participant", ""),
                                "msg_type":       msg.get("msg_type", ""),
                                "content":        msg.get("content", ""),
                                "sources":        msg.get("sources", []),
                                "response_time_ms": node_output.get("last_speech_time_ms", 0),
                            })

                    # 라운드 변경 이벤트
                    stage = node_output.get("current_stage")
                    if stage:
                        yield _make_sse("round_update", {
                            "stage": stage,
                            "round": _stage_to_round(stage),
                        })

                    # 사용자 입력 경고
                    warning = node_output.get("user_input_warning")
                    if warning:
                        yield _make_sse("warning", {"message": warning})

        except Exception as e:
            logger.error(f"스트리밍 오류 (session={session_id}): {e}")
            yield _make_sse("error", {"message": str(e)})
            return

        # 스트림 종료: interrupt 또는 완료
        try:
            snapshot = await graph.aget_state(config)
            if snapshot and snapshot.next:
                # interrupt 발생 — 사용자 입력/선택 대기
                next_node = snapshot.next[0] if snapshot.next else ""
                wait_type = "user_turn" if next_node == "user_turn" else "user_choice"
                current_state = snapshot.values or {}
                stage = current_state.get("current_stage", "")
                if stage == "pro_round":
                    extra_used = current_state.get("pro_extra_count", 0)
                elif stage == "con_round":
                    extra_used = current_state.get("con_extra_count", 0)
                else:
                    extra_used = 0
                yield _make_sse("waiting", {
                    "wait_type":       wait_type,
                    "current_stage":   stage,
                    "current_round":   current_state.get("current_round", 1),
                    "extra_available": extra_used < 2,   # MAX_EXTRA_ROUNDS = 2
                })
        except Exception as e:
            logger.warning(f"상태 조회 실패: {e}")

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control":     "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


# ── 사용자 발언 입력 ─────────────────────────────────────────────────────────

@debate_router.post("/sessions/{session_id}/input")
async def user_input(session_id: int, req: UserInputRequest):
    """
    user_turn interrupt 재개용.
    user_input을 state에 주입 후 graph가 다음 interrupt까지 실행.
    유효성 검사 결과 반환 (valid, warning).
    """
    graph  = _get_graph()
    config = _thread_config(session_id)

    try:
        # user_input만 state에 주입 (as_node 없음 → 그래프가 user_turn부터 재개)
        await graph.aupdate_state(config, {"user_input": req.user_input})
    except Exception as e:
        logger.error(f"user_input 처리 실패 (session={session_id}): {e}")
        raise HTTPException(status_code=500, detail=str(e))

    # 유효성 결과는 /stream에서 warning 이벤트로 전달됨
    return {"valid": True, "warning": None}


# ── 사용자 선택 ──────────────────────────────────────────────────────────────

@debate_router.post("/sessions/{session_id}/action")
async def user_action(session_id: int, req: UserActionRequest):
    """
    user_choice interrupt 재개용.
    user_action(next/extra/question)을 state에 주입.
    실제 AI 응답 스트리밍은 이후 GET /stream 호출 시 진행.
    """
    graph  = _get_graph()
    config = _thread_config(session_id)

    update: dict = {"user_action": req.user_action}
    if req.question_target:
        update["question_target"] = req.question_target

    try:
        # user_action만 주입 (as_node 없음 → 그래프가 user_choice부터 재개해서 직접 처리)
        await graph.aupdate_state(config, update)
    except Exception as e:
        logger.error(f"user_action 처리 실패 (session={session_id}): {e}")
        raise HTTPException(status_code=500, detail=str(e))

    return {"ok": True}


# ── 현재 상태 조회 ───────────────────────────────────────────────────────────

@debate_router.get("/sessions/{session_id}/state")
async def get_session_state(session_id: int):
    """현재 LangGraph 상태 + 메시지 이력 반환"""
    graph  = _get_graph()
    config = _thread_config(session_id)

    try:
        snapshot = await graph.aget_state(config)
    except Exception as e:
        raise HTTPException(status_code=404, detail=f"세션을 찾을 수 없습니다: {e}")

    if not snapshot or not snapshot.values:
        raise HTTPException(status_code=404, detail="세션을 찾을 수 없습니다.")

    state = snapshot.values
    return {
        "debate_session_id": state.get("debate_id"),
        "mode":              state.get("mode"),
        "current_stage":     state.get("current_stage"),
        "current_round":     state.get("current_round"),
        "current_speaker":   state.get("current_speaker"),
        "next_node":         list(snapshot.next) if snapshot.next else [],
        "messages":          state.get("messages", []),
    }


# ── AI vs AI 질문 처리 (그래프 우회) ────────────────────────────────────────

@debate_router.post("/sessions/{session_id}/question")
async def ask_question(session_id: int, req: QuestionRequest):
    """
    AI vs AI 모드에서 사용자 질문을 직접 처리.
    LangGraph interrupt를 우회하여 대상 AI 에이전트에게 직접 질문하고 답변 반환.
    결과 메시지는 LangGraph state에 추가.
    """
    from main import _state
    from agents.debate.tools import ConAgent, ProAgent, UserFilterTools
    from agents.debate.state import DebateMessage

    graph  = _get_graph()
    config = _thread_config(session_id)

    snapshot = await graph.aget_state(config)
    if not snapshot or not snapshot.values:
        raise HTTPException(status_code=404, detail="세션을 찾을 수 없습니다.")

    state       = snapshot.values
    policy_card = state.get("policy_card", {})
    history     = list(state.get("messages", []))
    difficulty  = state.get("difficulty", "hard")

    qdrant_client = _state.get("qdrant_client")
    openai_client = _state.get("openai_client")

    # ── 입력 검증 (사용자 질문에도 동일한 필터 적용) ─────────────────────────
    user_filter  = UserFilterTools(openai_client, qdrant_client)
    policy_title = policy_card.get("title", "")
    filter_result = await asyncio.get_event_loop().run_in_executor(
        None, lambda: user_filter.check(req.user_input, policy_title)
    )
    if not filter_result["passed"]:
        logger.info(f"질문 필터 차단 (session={session_id}): {filter_result.get('violation_type')}")
        return {"error": filter_result["message"]}

    # 질문 대상 에이전트 선택
    if req.question_target == "pro":
        agent = ProAgent(openai_client, qdrant_client)
    else:
        agent = ConAgent(openai_client, qdrant_client)

    # history에 사용자 질문 추가 후 답변 생성 (동기 → executor)
    question_msg = DebateMessage(
        participant="user",
        msg_type="position",
        content=req.user_input,
        sources=[],
    )
    history_with_q = history + [question_msg]

    loop = asyncio.get_event_loop()
    try:
        speech, sources, _ = await loop.run_in_executor(
            None,
            lambda: agent.generate(
                policy=policy_card,
                msg_type="question_ans",
                history=history_with_q,
                difficulty=difficulty,
            ),
        )
    except Exception as e:
        logger.error(f"질문 답변 생성 실패: {e}")
        raise HTTPException(status_code=500, detail=str(e))

    answer_msg = DebateMessage(
        participant=req.question_target,
        msg_type="question_ans",
        content=speech,
        sources=sources,
    )

    # LangGraph state에 두 메시지 추가 (질문 + 답변)
    await graph.aupdate_state(config, {
        "messages":      [question_msg, answer_msg],
        "user_action":   None,
    })

    return {
        "participant": req.question_target,
        "msg_type":    "question_ans",
        "content":     speech,
        "sources":     sources,
    }
