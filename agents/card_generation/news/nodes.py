import json
import logging
from typing import Dict, List, Optional, Tuple

from openai import OpenAI
from qdrant_client import QdrantClient

from config import LLM_MODEL, LLM_MODEL_FAST, MAX_ARTICLES_PER_CARD
from utils import llm
from retrieval.retriever import upsert_card

from .state import NewsCardState
from .prompts import (
    EXTRACT_PROMPT,
    SUMMARY_PROMPT,
    CORE_PROMPT,
    PERSPECTIVES_PROMPT,
    BIAS_PROMPT,
)

logger = logging.getLogger(__name__)

MAX_RETRY = 1


class NodeManager:
    def __init__(self, qdrant_client: QdrantClient, openai_client: OpenAI):
        self.qdrant_client = qdrant_client
        self.client        = openai_client

    # ── 사실 추출 ─────────────────────────────────────────────────────────────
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
            return {"extracted_facts": extracted, "error": f"사실 추출 부족: {len(extracted)}건"}

        logger.info(f"[extract_facts] {len(extracted)}개 기사 사실 추출")
        return {"extracted_facts": extracted}

    # ── SUMMARY 생성 ──────────────────────────────────────────────────────────
    def generate_summary_node(self, state: NewsCardState) -> Dict:
        facts_text = json.dumps(state["extracted_facts"], ensure_ascii=False, indent=2)
        try:
            raw  = llm(
                [{"role": "user", "content": SUMMARY_PROMPT.format(extracted_facts=facts_text)}],
                self.client, model=LLM_MODEL, max_tokens=600, json_mode=True,
            )
            data = json.loads(raw)
            logger.info(f"[generate_summary] title='{data.get('title','')}'")
            return {"summary": data}
        except Exception as e:
            logger.warning(f"SUMMARY 생성 실패: {e}")
            return {"summary": {}}

    # ── CORE 생성 ─────────────────────────────────────────────────────────────
    def generate_core_node(self, state: NewsCardState) -> Dict:
        return self._do_generate_core(state)

    def regenerate_core_node(self, state: NewsCardState) -> Dict:
        logger.info("[regenerate_core] 편향 감지 → 재생성")
        result = self._do_generate_core(state)
        result["core_retry"] = state.get("core_retry", 0) + 1
        return result

    def _do_generate_core(self, state: NewsCardState) -> Dict:
        facts_text = json.dumps(state.get("extracted_facts", []), ensure_ascii=False, indent=2)
        try:
            raw  = llm(
                [{"role": "user", "content": CORE_PROMPT.format(extracted_facts=facts_text)}],
                self.client, model=LLM_MODEL, max_tokens=3000, json_mode=True,
            )
            data = json.loads(raw)
            core = data.get("core_content", "")
            logger.info(f"[generate_core] {len(core)}자")
            return {
                "core_content":        core,
                "discussion_question": data.get("discussion_question", ""),
            }
        except Exception as e:
            logger.warning(f"CORE 생성 실패: {e}")
            return {"core_content": "", "discussion_question": ""}

    # ── CORE 편향 검토 ────────────────────────────────────────────────────────
    def check_bias_core_node(self, state: NewsCardState) -> Dict:
        passed, log_entry = self._check_bias(state.get("core_content", ""), "CORE")
        bias_log = dict(state.get("bias_log", {}))
        bias_log["CORE"] = log_entry
        logger.info(f"[check_bias_core] {'통과' if passed else '편향 감지'}")
        return {"core_bias_passed": passed, "bias_log": bias_log}

    # ── OPINION 생성 ──────────────────────────────────────────────────────────
    def generate_perspectives_node(self, state: NewsCardState) -> Dict:
        return self._do_generate_perspectives(state)

    def regenerate_perspectives_node(self, state: NewsCardState) -> Dict:
        logger.info("[regenerate_perspectives] 편향 감지 → 재생성")
        result = self._do_generate_perspectives(state)
        result["perspectives_retry"] = state.get("perspectives_retry", 0) + 1
        return result

    def _do_generate_perspectives(self, state: NewsCardState) -> Dict:
        parts = []
        for i, fact in enumerate(state.get("extracted_facts", []), 1):
            pub = fact.get("publisher", f"언론사{i}")
            parts.append(f"[기사 {i} | {pub}]\n{json.dumps(fact, ensure_ascii=False, indent=2)}")
        facts_by_media = "\n\n---\n\n".join(parts)

        try:
            raw  = llm(
                [{"role": "user", "content": PERSPECTIVES_PROMPT.format(
                    extracted_facts_by_media=facts_by_media,
                )}],
                self.client, model=LLM_MODEL, max_tokens=1200, json_mode=True,
            )
            data = json.loads(raw)
            pvs  = data.get("perspectives", [])
            logger.info(f"[generate_perspectives] {len(pvs)}개 언론사")
            return {
                "perspectives": pvs,
                "sources":      data.get("sources", []),
            }
        except Exception as e:
            logger.warning(f"PERSPECTIVES 생성 실패: {e}")
            return {"perspectives": [], "sources": []}

    # ── OPINION 편향 검토 ─────────────────────────────────────────────────────
    def check_bias_perspectives_node(self, state: NewsCardState) -> Dict:
        pvs_str = json.dumps(state.get("perspectives", []), ensure_ascii=False)
        passed, log_entry = self._check_bias(pvs_str, "OPINION")
        bias_log = dict(state.get("bias_log", {}))
        bias_log["OPINION"] = log_entry
        logger.info(f"[check_bias_perspectives] {'통과' if passed else '편향 감지'}")
        return {"perspectives_bias_passed": passed, "bias_log": bias_log}

    # ── 조립 ──────────────────────────────────────────────────────────────────
    def assemble_node(self, state: NewsCardState) -> Dict:
        summary = dict(state.get("summary", {}))
        if state.get("discussion_question"):
            summary["discussion_question"] = state["discussion_question"]

        card_data = {
            "SUMMARY": summary,
            "CORE":    state.get("core_content", ""),
            "OPINION": state.get("perspectives", []),
            "SOURCE":  state.get("sources", []),
        }
        logger.info(f"[assemble] 카드 조립 완료: '{summary.get('title', '')}'")
        return {"card_data": card_data}

    # ── 저장 ──────────────────────────────────────────────────────────────────
    def save_node(self, state: NewsCardState) -> Dict:
        """Qdrant에 카드 저장. RDB 저장은 Django에서 관리."""
        card_data = state.get("card_data", {})
        if not card_data:
            return {"error": "card_data 없음"}

        try:
            card_id = upsert_card(self.qdrant_client, card_data, "NEWS")
            logger.info(f"[save] 뉴스 카드 #{card_id} Qdrant 저장 완료")
            return {"card_id": card_id}
        except Exception as e:
            return {"error": str(e)}

    # ── 편향 검사 헬퍼 ────────────────────────────────────────────────────────
    def _check_bias(
        self, content: str, tab_type: str
    ) -> Tuple[bool, Tuple[bool, str, Optional[str]]]:
        try:
            raw = llm(
                [{"role": "user", "content": BIAS_PROMPT.format(content=content[:3000])}],
                self.client, model=LLM_MODEL_FAST, max_tokens=800, json_mode=True,
            )
            result   = json.loads(raw)
            is_det   = result.get("has_bias", False)
            det_text = result.get("detected_text", "")
            action   = "DETECTED" if is_det else None
        except Exception:
            is_det, det_text, action = False, "", None

        return not is_det, (is_det, det_text, action)
