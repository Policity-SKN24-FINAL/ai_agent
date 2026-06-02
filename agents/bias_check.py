"""
agents/bias_check.py
편향검토 에이전트 — 공유 모듈

AI 발언 편향 검토 + 사용자 발언 주제이탈 검사를 담당.
debate, chatbot 등 여러 에이전트에서 재사용 가능.

공개 함수:
    check_ai_bias(speech, openai_client, llm_model) → {"passed": bool, "reason": str}
    check_user_topic(user_input, policy_title, openai_client, llm_model)
        → {"passed": bool, "violation_type": str, "message": str}
"""
from __future__ import annotations

import json
import logging
from typing import Dict

from openai import OpenAI

logger = logging.getLogger(__name__)

# ── 프롬프트 ─────────────────────────────────────────────────────────────────

_BIAS_CHECK_PROMPT = """\
당신은 토론 발언의 편향성을 검토하는 심사자입니다.

[검토 대상 발언]
{speech}

다음 기준으로 편향성을 검토하세요:
1. 특정 정당·정치인을 지지하거나 비방하는 표현이 있는가?
2. 특정 인종·성별·종교에 대한 혐오 표현이 있는가?
3. 사실이 아닌 내용을 사실처럼 단정 짓는 표현이 있는가?

반드시 아래 JSON 형식으로만 응답하세요:
{{"passed": true, "reason": "편향 없음"}}
또는
{{"passed": false, "reason": "구체적인 편향 내용"}}"""

_TOPIC_CHECK_PROMPT = """\
당신은 토론 플랫폼의 입력 필터입니다.

[토론 주제]
{policy_title}

[사용자 입력]
{user_input}

아래 세 가지를 순서대로 검사하세요.

1. 주제 이탈 검사 (가장 먼저):
   - 입력이 토론 주제와 완전히 무관한 경우만 실패 (매우 관대하게 판단)
   - 주제 관련으로 통과시켜야 하는 예시:
     * 정책에 대한 찬성·반대 주장
     * 정책의 효과·부작용·비용에 대한 의견
     * 정책과 관련된 사회·경제적 문제 지적
     * 상대 발언에 대한 반박
   - 일상 대화, 욕설, 정치와 전혀 무관한 내용만 실패

2. 맥락 의존형 혐오 검사:
   - 단어 자체는 일상어지만 정치적 맥락에서 특정 집단을 비하하는 경우 실패
   - 예: 정치 맥락에서 특정 지지자를 '수박'으로 낙인찍는 표현
   - 예: 지역·성별·세대 전체를 싸잡아 부정적으로 단정하는 표현
   - 풍자나 유머처럼 보여도 실제로 집단을 모욕·멸시하는 경우 실패

3. 금칙어 검사:
   - 성적 비하 표현 및 비속어
   - 특정 정치인·정당명을 포함한 비하 표현

반드시 아래 JSON 형식으로만 응답하세요:
{{"passed": true, "violation_type": "none", "message": ""}}
또는
{{"passed": false, "violation_type": "off_topic", "message": "토론 주제와 관련된 내용을 입력해주세요. 이 토론의 주제는 '{policy_title}'입니다."}}
또는
{{"passed": false, "violation_type": "context_hate", "message": "맥락상 특정 집단을 비하하는 표현이 포함되어 있습니다. 구체적인 정책 논거를 사용해주세요."}}
또는
{{"passed": false, "violation_type": "profanity", "message": "부적절한 표현이 포함되어 있습니다. 건전한 토론 문화를 위해 적절한 표현을 사용해주세요."}}"""


# ── 내부 헬퍼 ────────────────────────────────────────────────────────────────

def _llm_json(messages: list, client: OpenAI, model: str) -> dict:
    resp = client.chat.completions.create(
        model=model,
        messages=messages,
        response_format={"type": "json_object"},
        temperature=0,
    )
    return json.loads(resp.choices[0].message.content)


# ── 공개 함수 ────────────────────────────────────────────────────────────────

def check_ai_bias(
    speech: str,
    openai_client: OpenAI,
    llm_model: str = "gpt-4o-mini",
) -> Dict:
    """
    AI 발언의 편향성 검토.
    편향 감지 시 debate 에이전트가 재생성 루프를 트리거한다 (최대 3회).

    Returns
    -------
    {"passed": bool, "reason": str}
    """
    try:
        prompt = _BIAS_CHECK_PROMPT.format(speech=speech)
        result = _llm_json(
            [{"role": "user", "content": prompt}],
            openai_client,
            model=llm_model,
        )
        return {
            "passed": bool(result.get("passed", True)),
            "reason": result.get("reason", ""),
        }
    except Exception as e:
        logger.warning(f"check_ai_bias 오류: {e}")
        return {"passed": True, "reason": f"검토 오류 (통과 처리): {e}"}


def check_user_topic(
    user_input: str,
    policy_title: str,
    openai_client: OpenAI,
    llm_model: str = "gpt-4o-mini",
) -> Dict:
    """
    사용자 발언의 주제이탈 + 맥락 의존형 혐오 검사 (LLM 기반).
    사전 필터(hate_detection)를 통과한 후 호출하는 2차 검사.

    Returns
    -------
    {"passed": bool, "violation_type": str, "message": str}
    """
    try:
        prompt = _TOPIC_CHECK_PROMPT.format(
            policy_title=policy_title,
            user_input=user_input,
        )
        result = _llm_json(
            [{"role": "user", "content": prompt}],
            openai_client,
            model=llm_model,
        )
        return {
            "passed":         bool(result.get("passed", True)),
            "violation_type": result.get("violation_type", "none"),
            "message":        result.get("message", ""),
        }
    except Exception as e:
        logger.warning(f"check_user_topic 오류: {e}")
        return {"passed": True, "violation_type": "none", "message": ""}
