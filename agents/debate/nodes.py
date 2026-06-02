"""
debate_agent/nodes.py
LangGraph 노드 함수 모음

노드 목록:
  route_node          : 오케스트레이터 — 다음 노드 결정
  pro_speech_node     : Pro 에이전트 발언 생성
  con_speech_node     : Con 에이전트 발언 생성
  bias_check_node     : 편향검토 에이전트
  evidence_check_node : 근거확인 에이전트
  save_message_node   : 승인된 발언 저장 + 진행 상태 업데이트
  user_turn_node      : 사용자 발언 처리 (AI vs User)
  user_choice_node    : 라운드 종료 후 사용자 선택 대기
  summary_node        : 주장 다지기 생성
"""
from __future__ import annotations

import json
import logging
from typing import Callable, Dict, Optional

from openai import OpenAI

from .prompts import (
    CON_SYSTEM_EASY,
    CON_SYSTEM_HARD,
    MSG_TYPE_INSTRUCTION,
    NO_USER_FEEDBACK_INSTRUCTION,
    PRO_SYSTEM_EASY,
    PRO_SYSTEM_HARD,
    SUMMARY_PROMPT,
    USER_FEEDBACK_INSTRUCTION,
)
from .state import DebateMessage, DebateState
from .tools import DebateTools

logger = logging.getLogger(__name__)

MAX_BIAS_RETRY     = 3
MAX_EVIDENCE_RETRY = 3
MAX_ROUND_TURNS    = 3
MAX_EXTRA_ROUNDS   = 2


# ════════════════════════════════════════════════════════════════════════════
# 헬퍼
# ════════════════════════════════════════════════════════════════════════════

def _llm(messages: list, client: OpenAI, max_tokens: int = 600) -> str:
    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=messages,
        max_tokens=max_tokens,
        temperature=0.7,
    )
    return resp.choices[0].message.content.strip()


def _build_history_text(messages: list[DebateMessage]) -> str:
    """이력을 프롬프트용 텍스트로 변환"""
    lines = []
    for m in messages[-8:]:          # 최근 8개만
        label = {"pro": "찬성", "con": "반대", "user": "사용자"}.get(m["participant"], m["participant"])
        lines.append(f"[{label} / {m['msg_type']}] {m['content'][:300]}")
    return "\n".join(lines)


def _get_msg_type(state: DebateState) -> str:
    """현재 스테이지·스텝에 맞는 msg_type 반환"""
    stage = state["current_stage"]
    step  = state["current_turn_step"]
    if stage == "position":
        return "position"
    # pro_round / con_round
    step_map = {"argument": "argument", "rebuttal": "rebuttal", "response": "response"}
    return step_map.get(step, "argument")


# ════════════════════════════════════════════════════════════════════════════
# 노드 팩토리
# ════════════════════════════════════════════════════════════════════════════

def make_nodes(tools: DebateTools, openai_client: OpenAI, engine=None):
    """
    모든 노드 함수를 생성해 dict로 반환.

    Parameters
    ----------
    tools          : DebateTools 인스턴스
    openai_client  : OpenAI 클라이언트
    engine         : SQLAlchemy engine (RDB 저장용, None이면 스킵)
    """

    # ── RDB 저장 헬퍼 ────────────────────────────────────────────────────
    def _save_to_rdb(state: DebateState, content: str, msg_type: str, participant: str):
        if engine is None:
            return
        try:
            from db.rdb import save_debate_message
            p_map = {"pro": state.get("pro_participant_id"), "con": state.get("con_participant_id"), "user": state.get("user_participant_id")}
            p_id = p_map.get(participant, 0) or 0
            save_debate_message(engine, state["debate_id"], p_id, content, msg_type.upper())
        except Exception as e:
            logger.warning(f"RDB 저장 오류: {e}")

    # ── 발언 생성 공통 함수 ──────────────────────────────────────────────
    def _generate_speech(state: DebateState, speaker: str) -> tuple[str, list]:
        """RAG 검색 → 발언 생성, (speech, sources) 반환"""
        policy     = state["policy_card"]
        difficulty = state["difficulty"]
        msg_type   = _get_msg_type(state)

        # RAG 검색
        sources = tools.search_evidence(policy.get("title", ""))

        # 시스템 프롬프트 선택
        evidence_text = tools.format_sources_text(sources)
        prompt_kwargs = {
            "policy_title":      policy.get("title", ""),
            "policy_background": str(policy.get("background", policy.get("CORE", "")))[:600],
            "policy_summary":    " ".join(policy.get("summary_points", []))[:300],
            "evidence":          evidence_text,
        }
        if speaker == "pro":
            system = (PRO_SYSTEM_EASY if difficulty == "easy" else PRO_SYSTEM_HARD).format(**prompt_kwargs)
        else:
            system = (CON_SYSTEM_EASY if difficulty == "easy" else CON_SYSTEM_HARD).format(**prompt_kwargs)

        # 대화 이력 + 지시문
        history_text = _build_history_text(state["messages"])
        instruction  = MSG_TYPE_INSTRUCTION.get(msg_type, "")
        user_content = f"[이전 토론 이력]\n{history_text}\n\n[지시]\n{instruction}" if history_text else instruction

        messages = [
            {"role": "system", "content": system},
            {"role": "user",   "content": user_content},
        ]
        speech = _llm(messages, openai_client, max_tokens=600)
        return speech, sources

    # ────────────────────────────────────────────────────────────────────
    # 1. route_node — 오케스트레이터
    # ────────────────────────────────────────────────────────────────────
    def route_node(state: DebateState) -> dict:
        """다음 노드를 결정하기 위해 _next 필드를 설정 (실제 라우팅은 조건부 엣지에서)"""
        # route_node 자체는 상태를 변경하지 않고 그대로 반환
        # 조건부 엣지 함수(route_decision)가 실제 분기를 처리
        return {}

    # ────────────────────────────────────────────────────────────────────
    # 2. pro_speech_node — Pro 에이전트
    # ────────────────────────────────────────────────────────────────────
    def pro_speech_node(state: DebateState) -> dict:
        logger.info(f"[Pro] 발언 생성 (stage={state['current_stage']}, retry={state['bias_retry_count']}+{state['evidence_retry_count']})")
        speech, sources = _generate_speech(state, "pro")
        return {
            "pending_speech":   speech,
            "pending_sources":  sources,
            "regenerate_speaker": "pro",
            # 재생성 진입 시 카운터는 유지 (bias/evidence_check_node에서 증가)
        }

    # ────────────────────────────────────────────────────────────────────
    # 3. con_speech_node — Con 에이전트
    # ────────────────────────────────────────────────────────────────────
    def con_speech_node(state: DebateState) -> dict:
        logger.info(f"[Con] 발언 생성 (stage={state['current_stage']}, retry={state['bias_retry_count']}+{state['evidence_retry_count']})")
        speech, sources = _generate_speech(state, "con")
        return {
            "pending_speech":   speech,
            "pending_sources":  sources,
            "regenerate_speaker": "con",
        }

    # ────────────────────────────────────────────────────────────────────
    # 4. bias_check_node — 편향검토 에이전트
    # ────────────────────────────────────────────────────────────────────
    def bias_check_node(state: DebateState) -> dict:
        speech = state.get("pending_speech", "")
        result = tools.check_ai_bias(speech)
        passed = result["passed"]
        logger.info(f"[편향검토] passed={passed}, reason={result['reason']}")

        new_retry = state["bias_retry_count"] + (0 if passed else 1)
        # 3회 초과 시 강제 통과
        if new_retry >= MAX_BIAS_RETRY and not passed:
            logger.warning(f"[편향검토] 최대 재시도 도달 → 강제 통과")
            passed = True

        return {
            "bias_check_passed": passed,
            "bias_retry_count":  new_retry,
        }

    # ────────────────────────────────────────────────────────────────────
    # 5. evidence_check_node — 근거확인 에이전트
    # ────────────────────────────────────────────────────────────────────
    def evidence_check_node(state: DebateState) -> dict:
        speech   = state.get("pending_speech", "")
        sources  = state.get("pending_sources", [])
        difficulty = state["difficulty"]

        # 사실 정확성 (항상)
        fact_result = tools.verify_factual_accuracy(speech, sources)
        passed = fact_result["passed"]
        reason = fact_result["reason"]
        logger.info(f"[근거확인] factual={passed}")

        # 출처 충분성 (hard 모드만)
        if passed and difficulty == "hard":
            src_result = tools.verify_source_sufficiency(speech, sources)
            passed = src_result["passed"]
            reason = src_result["reason"]
            logger.info(f"[근거확인] source_sufficiency={passed}")

        new_retry = state["evidence_retry_count"] + (0 if passed else 1)
        if new_retry >= MAX_EVIDENCE_RETRY and not passed:
            logger.warning(f"[근거확인] 최대 재시도 도달 → 강제 통과")
            passed = True

        return {
            "evidence_check_passed": passed,
            "evidence_retry_count":  new_retry,
        }

    # ────────────────────────────────────────────────────────────────────
    # 6. save_message_node — 발언 저장 + 진행 상태 업데이트
    # ────────────────────────────────────────────────────────────────────
    def save_message_node(state: DebateState) -> dict:
        speech  = state.get("pending_speech", "")
        sources = state.get("pending_sources", [])
        stage   = state["current_stage"]
        speaker = state["current_speaker"]
        msg_type = _get_msg_type(state)

        # DebateMessage 생성
        msg = DebateMessage(
            participant=speaker,
            msg_type=msg_type,
            content=speech,
            sources=sources,
        )

        # RDB 저장
        _save_to_rdb(state, speech, msg_type, speaker)

        # 다음 상태 계산
        updates = _advance_state(state)
        updates["messages"]         = [msg]
        updates["pending_speech"]   = None
        updates["pending_sources"]  = None
        updates["bias_retry_count"]     = 0
        updates["evidence_retry_count"] = 0
        updates["bias_check_passed"]    = False
        updates["evidence_check_passed"]= False
        updates["regenerate_speaker"]   = None

        logger.info(f"[저장] {speaker}/{msg_type} → 다음: {updates.get('current_stage')}/{updates.get('current_speaker')}")
        return updates

    def _advance_state(state: DebateState) -> dict:
        """발언 저장 후 다음 스테이지·스피커·스텝 계산"""
        stage  = state["current_stage"]
        step   = state["current_turn_step"]
        round_ = state["current_round"]
        mode   = state["mode"]
        user_stance = state.get("user_stance")

        updates: dict = {}

        # ── 입장 제시 단계 ──────────────────────────────────────────────
        if stage == "position":
            speaker = state["current_speaker"]
            if speaker == "pro":
                updates["position_pro_done"] = True
                updates["current_speaker"]   = "con"
            else:
                updates["position_con_done"] = True
                # 입장 제시 완료 → pro_round 진입
                updates["current_stage"]     = "pro_round"
                updates["current_round"]     = 1
                updates["current_turn_step"] = "argument"
                # AI vs User: 사용자가 pro면 user 차례
                if mode == "ai_vs_user" and user_stance == "pro":
                    updates["current_speaker"] = "user"
                else:
                    updates["current_speaker"] = "pro"
            return updates

        # ── pro_round / con_round ────────────────────────────────────────
        if stage in ("pro_round", "con_round"):
            # 현재 라운드의 리드 사이드
            lead = "pro" if stage == "pro_round" else "con"
            opp  = "con" if lead == "pro" else "pro"

            # step 순서: argument → rebuttal → response
            if step == "argument":
                # 다음: 상대방 반박
                next_speaker = opp
                if mode == "ai_vs_user" and user_stance == opp:
                    next_speaker = "user"
                updates["current_turn_step"] = "rebuttal"
                updates["current_speaker"]   = next_speaker

            elif step == "rebuttal":
                # 다음: 리드 쪽 답변
                next_speaker = lead
                if mode == "ai_vs_user" and user_stance == lead:
                    next_speaker = "user"
                updates["current_turn_step"] = "response"
                updates["current_speaker"]   = next_speaker

            elif step == "response":
                # 1턴 완료
                if round_ < MAX_ROUND_TURNS:
                    # 다음 턴
                    updates["current_round"]     = round_ + 1
                    updates["current_turn_step"] = "argument"
                    next_speaker = lead
                    if mode == "ai_vs_user" and user_stance == lead:
                        next_speaker = "user"
                    updates["current_speaker"] = next_speaker
                else:
                    # 3턴 완료 → user_choice 대기
                    updates["current_stage"] = "user_choice"

            return updates

        return updates

    # ────────────────────────────────────────────────────────────────────
    # 7. user_turn_node — 사용자 발언 처리 (AI vs User)
    # ────────────────────────────────────────────────────────────────────
    def user_turn_node(state: DebateState) -> dict:
        """
        사용자 입력을 검사(금칙어·주제이탈)하고
        유효하면 pending_speech에 저장, 아니면 경고 반환.
        이 노드 앞에서 interrupt_before로 멈추므로
        재개 시 state["user_input"]에 값이 들어온다.
        """
        user_input = state.get("user_input", "")
        if not user_input:
            # 아직 입력 없음 (첫 진입) → 그냥 반환, 그래프가 interrupt
            return {}

        policy_title = state["policy_card"].get("title", "")
        result = tools.check_user_input(user_input, policy_title)

        if not result["passed"]:
            logger.info(f"[사용자 입력 거부] type={result['violation_type']}")
            return {
                "user_input_valid":   False,
                "user_input_warning": result["message"],
                "user_input":         None,   # 초기화 (재입력 대기)
            }

        # 유효 → pending_speech에 올려두고 save_message_node로
        msg_type = _get_msg_type(state)
        _save_to_rdb(state, user_input, msg_type, "user")

        msg = DebateMessage(
            participant="user",
            msg_type=msg_type,
            content=user_input,
            sources=[],
        )
        updates = _advance_state(state)
        updates["messages"]           = [msg]
        updates["user_input"]         = None
        updates["user_input_valid"]   = True
        updates["user_input_warning"] = None
        updates["pending_speech"]     = None
        updates["bias_retry_count"]       = 0
        updates["evidence_retry_count"]   = 0
        return updates

    # ────────────────────────────────────────────────────────────────────
    # 8. user_choice_node — 라운드 종료 후 사용자 선택 대기
    # ────────────────────────────────────────────────────────────────────
    def user_choice_node(state: DebateState) -> dict:
        """
        interrupt_before로 중단 후 user_action이 채워지면 재개.
        user_action: "question" | "extra" | "next"
        """
        action = state.get("user_action")
        if not action:
            return {}   # 아직 선택 없음 → interrupt

        stage = state["current_stage"]
        lead  = "pro" if stage == "user_choice" and state.get("_last_round_stage") == "pro_round" else "con"
        # _last_round_stage 추적이 복잡하므로 messages 이력로 추론
        last_stage = _infer_last_round_stage(state)

        if action == "next":
            # 다음 라운드 또는 주장 다지기로 이동
            if last_stage == "pro_round":
                next_stage   = "con_round"
                lead_speaker = "con"
                if state["mode"] == "ai_vs_user" and state.get("user_stance") == "con":
                    lead_speaker = "user"
                return {
                    "current_stage":     next_stage,
                    "current_round":     1,
                    "current_turn_step": "argument",
                    "current_speaker":   lead_speaker,
                    "user_action":       None,
                }
            else:
                return {
                    "current_stage": "summary",
                    "user_action":   None,
                }

        if action == "extra":
            # 추가 토론 요청
            extra_key = "pro_extra_count" if last_stage == "pro_round" else "con_extra_count"
            cur_extra = state.get(extra_key, 0)
            if cur_extra >= MAX_EXTRA_ROUNDS:
                # 추가 불가 → 무시하고 대기 (UI에서 비활성화해야 하지만 방어)
                return {"user_action": None}

            lead  = "pro" if last_stage == "pro_round" else "con"
            opp   = "con" if lead == "pro" else "pro"
            next_spk = opp
            if state["mode"] == "ai_vs_user" and state.get("user_stance") == opp:
                next_spk = "user"

            return {
                "current_stage":     last_stage,          # 라운드로 복귀
                "current_turn_step": "extra_rebuttal" if False else "rebuttal",  # extra_rebuttal 처리는 step으로
                "current_speaker":   next_spk,
                extra_key:           cur_extra + 1,
                "user_action":       None,
            }

        if action == "question":
            # 질문 입력은 user_turn_node에서 처리
            return {
                "current_stage": state["current_stage"],   # 유지
                "user_action":   None,
                "current_speaker": "user",
            }

        return {"user_action": None}

    def _infer_last_round_stage(state: DebateState) -> str:
        """messages 이력으로 마지막 라운드 스테이지 추론"""
        for msg in reversed(state.get("messages", [])):
            if msg["msg_type"] in ("argument", "rebuttal", "response"):
                # 발화자로 판단
                if msg["participant"] in ("pro", "user") and state.get("user_stance") == "pro":
                    return "pro_round"
                if msg["participant"] == "pro":
                    return "pro_round"
                if msg["participant"] in ("con", "user") and state.get("user_stance") == "con":
                    return "con_round"
                if msg["participant"] == "con":
                    return "con_round"
        return "pro_round"

    # ────────────────────────────────────────────────────────────────────
    # 9. summary_node — 주장 다지기
    # ────────────────────────────────────────────────────────────────────
    def summary_node(state: DebateState) -> dict:
        logger.info("[주장다지기] 생성 중...")
        policy = state["policy_card"]
        has_user = state["mode"] == "ai_vs_user"

        transcript = "\n".join([
            f"[{'찬성' if m['participant']=='pro' else '반대' if m['participant']=='con' else '사용자'} / {m['msg_type']}] {m['content'][:200]}"
            for m in state["messages"]
            if m["msg_type"] != "summary"
        ])[:4000]

        user_feedback_instruction = (
            USER_FEEDBACK_INSTRUCTION if has_user else NO_USER_FEEDBACK_INSTRUCTION
        )

        prompt = SUMMARY_PROMPT.format(
            policy_title=policy.get("title", ""),
            transcript=transcript,
            user_feedback_instruction=user_feedback_instruction,
        )

        try:
            from openai import OpenAI as _OAI
            resp = openai_client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": prompt}],
                response_format={"type": "json_object"},
                max_tokens=900,
                temperature=0,
            )
            summary_data = json.loads(resp.choices[0].message.content)
        except Exception as e:
            logger.warning(f"summary_node 오류: {e}")
            summary_data = {"overview": str(e), "pro_summary": {}, "con_summary": {}, "user_feedback": {}}

        summary_msg = DebateMessage(
            participant="system",
            msg_type="summary",
            content=json.dumps(summary_data, ensure_ascii=False),
            sources=[],
        )

        # RDB 저장
        _save_to_rdb(state, json.dumps(summary_data, ensure_ascii=False), "summary", "pro")

        return {
            "messages":      [summary_msg],
            "current_stage": "done",
        }

    # ────────────────────────────────────────────────────────────────────
    # 반환
    # ────────────────────────────────────────────────────────────────────
    return {
        "route":          route_node,
        "pro_speech":     pro_speech_node,
        "con_speech":     con_speech_node,
        "bias_check":     bias_check_node,
        "evidence_check": evidence_check_node,
        "save_message":   save_message_node,
        "user_turn":      user_turn_node,
        "user_choice":    user_choice_node,
        "summary":        summary_node,
    }


# ════════════════════════════════════════════════════════════════════════════
# 조건부 엣지 함수 (graph.py에서 사용)
# ════════════════════════════════════════════════════════════════════════════

def route_decision(state: DebateState) -> str:
    """route_node 이후 다음 노드 결정"""
    stage   = state["current_stage"]
    speaker = state["current_speaker"]
    mode    = state["mode"]

    if stage == "done":
        return "END"
    if stage == "summary":
        return "summary"
    if stage == "user_choice":
        return "user_choice"

    # 사용자 차례 (AI vs User)
    if mode == "ai_vs_user" and speaker == "user":
        return "user_turn"

    # AI 차례
    if speaker == "pro":
        return "pro_speech"
    return "con_speech"


def after_bias_check(state: DebateState) -> str:
    """편향검토 후 라우팅"""
    if state["bias_check_passed"]:
        return "evidence_check"
    # 실패했지만 이미 최대 재시도 → evidence_check로 강제 진행
    if state["bias_retry_count"] >= MAX_BIAS_RETRY:
        return "evidence_check"
    # 재생성
    return state.get("regenerate_speaker", "pro") + "_speech"


def after_evidence_check(state: DebateState) -> str:
    """근거확인 후 라우팅"""
    if state["evidence_check_passed"]:
        return "save_message"
    if state["evidence_retry_count"] >= MAX_EVIDENCE_RETRY:
        return "save_message"
    return state.get("regenerate_speaker", "pro") + "_speech"


def after_user_turn(state: DebateState) -> str:
    """user_turn_node 후 라우팅"""
    if state.get("user_input_valid") is False:
        # 입력 거부 → 다시 user_turn (interrupt 재진입)
        return "user_turn"
    if state.get("user_input_valid") is True:
        # 저장 완료 → route로
        return "route"
    # 아직 입력 없음 (첫 interrupt)
    return "user_turn"


def after_user_choice(state: DebateState) -> str:
    """user_choice_node 후 라우팅"""
    stage = state["current_stage"]
    if stage == "summary":
        return "summary"
    if stage == "done":
        return "END"
    # 라운드 재진입 또는 질문
    return "route"
