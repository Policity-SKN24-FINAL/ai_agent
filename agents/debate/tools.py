"""
agents/debate/tools.py
토론 에이전트 툴 모음 (DebateTools 클래스)

search_evidence → db.retriever.retrieve_all 사용
필터 파이프라인: 1차(사전) → 2차(LLM 주제이탈+맥락혐오) → 3차(벡터)
"""
from __future__ import annotations

import json
import logging
from typing import Dict, List, Optional

from openai import OpenAI

from .filters import quick_filter
from .hate_vector import vector_hate_filter
from .prompts import (
    BIAS_CHECK_PROMPT,
    COMBINED_VERIFY_PROMPT,
    FACTUAL_VERIFY_PROMPT,
    SOURCE_VERIFY_PROMPT,
    USER_INPUT_CHECK_PROMPT,
)

logger = logging.getLogger(__name__)


def _llm_json(messages: list, client: OpenAI, model: str = "gpt-4o-mini") -> dict:
    resp = client.chat.completions.create(
        model=model,
        messages=messages,
        response_format={"type": "json_object"},
        temperature=0,
    )
    return json.loads(resp.choices[0].message.content)


def _format_sources(results: List[Dict]) -> str:
    if not results:
        return "관련 자료 없음"
    lines = []
    for r in results:
        meta     = r.get("metadata", {})
        doc_type = meta.get("doc_type", "news")
        url      = meta.get("source_url", meta.get("url", ""))
        snippet  = r.get("content", "")[:200]

        if doc_type == "policies":
            lines.append(
                f"[정책] {meta.get('title','')} · {meta.get('department','')}\n"
                f"  내용: {snippet}\n  출처: {url or '(URL 없음)'}"
            )
        elif doc_type == "bills":
            lines.append(
                f"[법안] {meta.get('title','')} (의안번호 {meta.get('bill_num','')})\n"
                f"  내용: {snippet}\n  출처: {url or '(URL 없음)'}"
            )
        else:
            pub  = meta.get("publisher", meta.get("press", "?"))
            date = str(meta.get("published_at", ""))[:10]
            lines.append(
                f"[기사] {pub} ({date})\n"
                f"  내용: {snippet}\n  출처: {url or '(URL 없음)'}"
            )
    return "\n\n".join(lines)


class DebateTools:

    def __init__(
        self,
        vector_client,
        openai_client: OpenAI,
        model_key: str = "ko-sroberta",
        llm_model: str = "gpt-4o-mini",
    ):
        self.vector_client = vector_client
        self.openai_client = openai_client
        self.model_key     = model_key
        self.llm_model     = llm_model

    # ── 1. RAG 검색 ──────────────────────────────────────────────────────

    def search_evidence(
        self,
        query: str,
        top_k: int = 5,
        article_k: int = 3,
        policy_k: int = 3,
        bill_k: int = 3,
    ) -> List[Dict]:
        try:
            from db.retriever import retrieve_all
            return retrieve_all(
                query=query,
                client=self.vector_client,
                model_key=self.model_key,
                openai_client=self.openai_client,
                top_k=top_k,
                news_k=article_k,
                policy_k=policy_k,
                bill_k=bill_k,
            )
        except Exception as e:
            logger.warning(f"search_evidence 오류: {e}")
            return []

    # ── 2. 통합 검증 (편향 + 사실 정확성 + 출처 충분성) ─────────────────

    def verify_combined(self, speech: str, sources: List[Dict], is_hard: bool = False) -> Dict:
        """편향·사실정확성·출처충분성을 LLM 호출 1번으로 검증."""
        try:
            prompt = COMBINED_VERIFY_PROMPT.format(
                speech=speech, sources=_format_sources(sources)
            )
            result = _llm_json([{"role": "user", "content": prompt}],
                               self.openai_client, model=self.llm_model)
            bias    = result.get("bias",    {})
            factual = result.get("factual", {})
            source  = result.get("source",  {})

            # 편향 or 사실 오류는 항상 체크, 출처는 hard 모드만
            if not bool(bias.get("passed", True)):
                return {"passed": False, "reason": bias.get("reason", ""), "failed": "bias"}
            if not bool(factual.get("passed", True)):
                return {"passed": False, "reason": factual.get("reason", ""), "failed": "factual"}
            if is_hard and not bool(source.get("passed", True)):
                return {"passed": False, "reason": source.get("reason", ""), "failed": "source"}
            return {"passed": True, "reason": "통과"}
        except Exception as e:
            logger.warning(f"verify_combined 오류: {e}")
            return {"passed": True, "reason": f"검증 오류: {e}"}

    # ── 하위 호환용 개별 메서드 (nodes.py 직접 참조 시 사용) ─────────────

    def verify_factual_accuracy(self, speech: str, sources: List[Dict]) -> Dict:
        try:
            prompt = FACTUAL_VERIFY_PROMPT.format(
                speech=speech, sources=_format_sources(sources)
            )
            result = _llm_json([{"role": "user", "content": prompt}],
                               self.openai_client, model=self.llm_model)
            return {"passed": bool(result.get("passed", True)), "reason": result.get("reason", "")}
        except Exception as e:
            logger.warning(f"verify_factual_accuracy 오류: {e}")
            return {"passed": True, "reason": f"검증 오류: {e}"}

    def verify_source_sufficiency(self, speech: str, sources: List[Dict]) -> Dict:
        try:
            prompt = SOURCE_VERIFY_PROMPT.format(
                speech=speech, sources=_format_sources(sources)
            )
            result = _llm_json([{"role": "user", "content": prompt}],
                               self.openai_client, model=self.llm_model)
            return {"passed": bool(result.get("passed", True)), "reason": result.get("reason", "")}
        except Exception as e:
            logger.warning(f"verify_source_sufficiency 오류: {e}")
            return {"passed": True, "reason": f"검증 오류: {e}"}

    # ── 3. AI 발언 편향 검토 ─────────────────────────────────────────────

    def check_ai_bias(self, speech: str) -> Dict:
        try:
            prompt = BIAS_CHECK_PROMPT.format(speech=speech)
            result = _llm_json([{"role": "user", "content": prompt}],
                               self.openai_client, model=self.llm_model)
            return {"passed": bool(result.get("passed", True)), "reason": result.get("reason", "")}
        except Exception as e:
            logger.warning(f"check_ai_bias 오류: {e}")
            return {"passed": True, "reason": f"검토 오류: {e}"}

    # ── 5. 사용자 입력 검사 ───────────────────────────────────────────────

    def check_user_input(self, user_input: str, policy_title: str) -> Dict:
        """
        1차: 사전 필터  — 명백한 멸칭·혐오어 즉시 차단
        2차: LLM        — 주제이탈 + 맥락 의존형 혐오
        3차: 벡터 유사도 — 변형·우회 표현
        """
        # 1차
        r1 = quick_filter(user_input)
        if not r1["passed"]:
            logger.info(f"사전필터 차단: [{r1['violation_type']}] '{r1['matched']}'")
            return {"passed": False, "violation_type": r1["violation_type"], "message": r1["message"]}

        # 2차
        try:
            prompt = USER_INPUT_CHECK_PROMPT.format(
                policy_title=policy_title, user_input=user_input
            )
            result = _llm_json([{"role": "user", "content": prompt}],
                               self.openai_client, model=self.llm_model)
            if not bool(result.get("passed", True)):
                return {
                    "passed": False,
                    "violation_type": result.get("violation_type", "none"),
                    "message": result.get("message", ""),
                }
        except Exception as e:
            logger.warning(f"check_user_input LLM 오류: {e}")

        # 3차
        r3 = vector_hate_filter(user_input, self.vector_client, self.openai_client)
        if not r3["passed"]:
            logger.info(f"벡터필터 차단: [{r3['violation_type']}] score={r3['score']}")
            return {"passed": False, "violation_type": r3["violation_type"], "message": r3["message"]}

        return {"passed": True, "violation_type": "none", "message": ""}

    def format_sources_text(self, sources: List[Dict]) -> str:
        return _format_sources(sources)
