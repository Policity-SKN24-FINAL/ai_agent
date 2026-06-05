import json
import logging
from typing import Dict

from openai import OpenAI
from qdrant_client import QdrantClient

from config import LLM_MODEL, LLM_MODEL_FAST, MAX_ARTICLES_PER_CARD
from utils import llm
from db.qdrant_upload import upsert_card
from agents.bias_check import BiasClassifier, check_content_bias, check_ai_bias

from .state import NewsCardState
from .prompts import (
    EXTRACT_PROMPT,
    SUMMARY_PROMPT,
    CORE_PROMPT,
    PERSPECTIVES_PROMPT,
)

logger = logging.getLogger(__name__)

MAX_RETRY = 1


class NodeManager:
    def __init__(self, qdrant_client: QdrantClient, openai_client: OpenAI):
        self.qdrant_client = qdrant_client
        self.client        = openai_client
        self.classifier    = BiasClassifier("BarryKim34/kr-electra-political-bias")

    # ══════════════════════════════════════════════════════════════════════════
    # 공통 노드
    # ══════════════════════════════════════════════════════════════════════════

    def extract_facts_node(self, state: NewsCardState) -> Dict:
        articles  = (state.get("articles") or [])[:MAX_ARTICLES_PER_CARD]
        extracted = []

        for art in articles:
            try:
                raw = llm(
                    [{"role": "user", "content": EXTRACT_PROMPT.format(
                        publisher = art.get("press", art.get("publisher", "")),
                        title     = art.get("title", ""),
                        url       = art.get("url", ""),
                        content   = art.get("content", "")[:3000],
                    )}],
                    self.client, model=LLM_MODEL_FAST, max_tokens=800, json_mode=True,
                )
                extracted.append(json.loads(raw))
            except Exception as e:
                logger.warning(f"기사 추출 실패 ({art.get('title','')[:30]}): {e}")

        if len(extracted) < 2:
            return {"extracted_facts": extracted,
                    "error": f"사실 추출 부족: {len(extracted)}건"}

        logger.info(f"[extract_facts] {len(extracted)}개 기사 사실 추출")
        return {"extracted_facts": extracted}

    def generate_summary_node(self, state: NewsCardState) -> Dict:
        facts_text = json.dumps(state["extracted_facts"], ensure_ascii=False, indent=2)
        try:
            raw  = llm(
                [{"role": "user", "content": SUMMARY_PROMPT.format(
                    extracted_facts=facts_text)}],
                self.client, model=LLM_MODEL, max_tokens=600, json_mode=True,
            )
            data = json.loads(raw)
            logger.info(f"[generate_summary] title='{data.get('title','')}'")
            return {"summary": data}
        except Exception as e:
            logger.warning(f"SUMMARY 생성 실패: {e}")
            return {"summary": {}}

    # ══════════════════════════════════════════════════════════════════════════
    # 병렬 브랜치 노드
    # ══════════════════════════════════════════════════════════════════════════

    def run_core_branch(self, state: NewsCardState) -> Dict:
        """
        core_content 생성 + KR-ELECTRA 편향 검사 브랜치.
        재시도 최대 MAX_RETRY회. 초과 시 skipped=True.
        """
        facts_text = json.dumps(state.get("extracted_facts", []),
                                ensure_ascii=False, indent=2)

        for attempt in range(MAX_RETRY + 1):
            logger.info(f"[core_branch] 생성 시도 {attempt+1}/{MAX_RETRY+1}")
            try:
                raw  = llm(
                    [{"role": "user", "content": CORE_PROMPT.format(
                        extracted_facts=facts_text)}],
                    self.client, model=LLM_MODEL, max_tokens=3000, json_mode=True,
                )
                data = json.loads(raw)
                core = data.get("core_content", "")
            except Exception as e:
                logger.warning(f"CORE 생성 실패: {e}")
                core = ""

            if not core:
                break

            # 편향 검사 (KR-ELECTRA ML)
            result = check_content_bias(core, self.classifier)
            logger.info(f"[core_branch] bias label={result['label']} "
                        f"conf={result['confidence']} attempt={attempt+1}")

            if result["passed"]:
                return {
                    "parallel_results": [{"type": "core", "skipped": False,
                                          "core_content":        core,
                                          "discussion_question": data.get("discussion_question", "")}],
                    "bias_log": {"CORE": result},
                }

            if attempt >= MAX_RETRY:
                logger.warning("[core_branch] 재시도 초과 → skipped")
                break

            logger.info(f"[core_branch] 편향 감지 → 재생성 (attempt={attempt+1})")

        return {
            "parallel_results": [{"type": "core", "skipped": True,
                                   "core_content": "", "discussion_question": ""}],
            "bias_log": {"CORE": {"passed": False}},
        }

    def run_perspectives_branch(self, state: NewsCardState) -> Dict:
        """
        perspectives 생성 + Constitutional AI 편향 검사 브랜치.
        재시도 최대 MAX_RETRY회. 초과 시 skipped=True.

        뉴스 카드의 perspectives는 언론사별 입장이라 편향이 있는 게 정상.
        Constitutional AI는 특정 정당·정치인 지지/비방 등 태도 수위만 검사.
        """
        parts = []
        for i, fact in enumerate(state.get("extracted_facts", []), 1):
            pub = fact.get("publisher", f"언론사{i}")
            parts.append(f"[기사 {i} | {pub}]\n"
                         f"{json.dumps(fact, ensure_ascii=False, indent=2)}")
        facts_by_media = "\n\n---\n\n".join(parts)

        for attempt in range(MAX_RETRY + 1):
            logger.info(f"[perspectives_branch] 생성 시도 {attempt+1}/{MAX_RETRY+1}")
            try:
                raw  = llm(
                    [{"role": "user", "content": PERSPECTIVES_PROMPT.format(
                        extracted_facts_by_media=facts_by_media)}],
                    self.client, model=LLM_MODEL, max_tokens=1200, json_mode=True,
                )
                data = json.loads(raw)
                pvs  = data.get("perspectives", [])
                srcs = data.get("sources", [])
            except Exception as e:
                logger.warning(f"PERSPECTIVES 생성 실패: {e}")
                pvs, srcs = [], []

            if not pvs:
                break

            # 편향 검사 (Constitutional AI) — 언론사 입장 전체를 하나의 텍스트로 합쳐서 검사
            combined = " ".join(p.get("stance", "") for p in pvs)
            result   = check_ai_bias(combined, self.client, llm_model="gpt-4o-mini")
            logger.info(f"[perspectives_branch] bias passed={result['passed']} "
                        f"attempt={attempt+1}")

            if result["passed"]:
                return {
                    "parallel_results": [{"type": "perspectives", "skipped": False,
                                          "perspectives": pvs, "sources": srcs}],
                    "bias_log": {"OPINION": result},
                }

            if attempt >= MAX_RETRY:
                logger.warning("[perspectives_branch] 재시도 초과 → skipped")
                break

            logger.info(f"[perspectives_branch] 편향 감지 → 재생성 (attempt={attempt+1})")

        return {
            "parallel_results": [{"type": "perspectives", "skipped": True,
                                   "perspectives": [], "sources": []}],
            "bias_log": {"OPINION": {"passed": False}},
        }

    # ══════════════════════════════════════════════════════════════════════════
    # assemble — parallel_results에서 core/perspectives 조립
    # ══════════════════════════════════════════════════════════════════════════

    def assemble_node(self, state: NewsCardState) -> Dict:
        results  = state.get("parallel_results", [])
        by_type  = {r["type"]: r for r in results}

        core_result  = by_type.get("core",         {})
        pvs_result   = by_type.get("perspectives", {})

        # skipped 브랜치가 하나라도 있으면 카드 폐기
        if core_result.get("skipped") or pvs_result.get("skipped"):
            skipped = [k for k, v in by_type.items() if v.get("skipped")]
            logger.warning(f"[assemble] 편향 초과 브랜치: {skipped} → 카드 폐기")
            return {"bias_skip_card": True}

        summary = dict(state.get("summary", {}))
        if core_result.get("discussion_question"):
            summary["discussion_question"] = core_result["discussion_question"]

        card_data = {
            "SUMMARY": summary,
            "CORE":    core_result.get("core_content", ""),
            "OPINION": pvs_result.get("perspectives", []),
            "SOURCE":  pvs_result.get("sources", []),
        }
        logger.info(f"[assemble] 카드 조립 완료: '{summary.get('title', '')}'")
        return {"card_data": card_data}

    # ══════════════════════════════════════════════════════════════════════════
    # save
    # ══════════════════════════════════════════════════════════════════════════

    def save_node(self, state: NewsCardState) -> Dict:
        card_data = state.get("card_data", {})
        if not card_data:
            return {"error": "card_data 없음"}
        try:
            card_id = upsert_card(self.qdrant_client, card_data, "NEWS")
            logger.info(f"[save] 뉴스 카드 #{card_id} Qdrant 저장 완료")
            return {"card_id": card_id}
        except Exception as e:
            return {"error": str(e)}