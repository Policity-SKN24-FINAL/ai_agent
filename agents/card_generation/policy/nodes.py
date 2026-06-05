"""
agents/card_generation/policy/nodes.py (병렬 구조)

변경사항:
  - run_core_branch: core 생성 + KR-ELECTRA 편향 검사 (최대 2회 재시도)
  - run_pro_branch:  찬성 생성 + Constitutional AI 편향 검사 (최대 2회 재시도)
  - run_con_branch:  반대 생성 + Constitutional AI 편향 검사 (최대 2회 재시도)
  - 각 브랜치 독립적으로 재시도 → parallel_results에 결과 수집
  - assemble_node: parallel_results에서 core/pro/con 조립
"""
import json
import logging
from typing import Dict, List, TypedDict

from openai import OpenAI
from qdrant_client import QdrantClient
from langgraph.graph import StateGraph, END, START

from config import LLM_MODEL, LLM_MODEL_FAST
from utils import llm
from db.retriever import upsert_card

from .state import PolicyCardState
from .prompts import (
    EXTRACT_POLICY_PROMPT, EXTRACT_ARTICLE_PROMPT,
    SUMMARY_PROMPT,
    CORE_PROMPT, CORE_SUPERVISOR_PROMPT,
    PROS_PROMPT, PROS_SUPERVISOR_PROMPT,
    CONS_PROMPT, CONS_SUPERVISOR_PROMPT,
)
from .tools import web_search
from agents.bias_check import BiasClassifier, check_content_bias, check_ai_bias

logger = logging.getLogger(__name__)

MAX_RETRY = 2


def _log(msg: str) -> None:
    logger.info(msg)
    print(msg, flush=True)


# ── 서브그래프 공용 State ──────────────────────────────────────────────────
class SubTeamState(TypedDict, total=False):
    policy_facts:        str
    article_facts:       str
    search_context:      str
    draft:               str
    next_worker:         str
    supervisor_feedback: str
    loop_count:          int


# ══════════════════════════════════════════════════════════════════════════════
# NodeManager
# ══════════════════════════════════════════════════════════════════════════════
class NodeManager:
    def __init__(self, qdrant_client: QdrantClient, openai_client: OpenAI,
                 model_key: str = "large"):
        self.qdrant_client = qdrant_client
        self.client        = openai_client
        self.model_key     = model_key

        self.core_team = self._build_team(
            supervisor_fn=self._core_supervisor,
            searcher_fn=self._core_searcher,
            generator_fn=self._core_generator,
        )
        self.pros_team = self._build_team(
            supervisor_fn=self._pros_supervisor,
            searcher_fn=None,
            generator_fn=self._pros_generator,
        )
        self.cons_team = self._build_team(
            supervisor_fn=self._cons_supervisor,
            searcher_fn=self._cons_searcher,
            generator_fn=self._cons_generator,
        )

        # KR-ELECTRA 편향 분류기 (core_content 검사용)
        self.classifier = BiasClassifier("BarryKim34/kr-electra-political-bias")

    # ── 공용 서브그래프 빌더 ─────────────────────────────────────────────────
    def _build_team(self, supervisor_fn, generator_fn, searcher_fn=None) -> StateGraph:
        team = StateGraph(SubTeamState)
        team.add_node("Supervisor", supervisor_fn)
        team.add_node("Generator",  generator_fn)
        team.add_edge(START, "Generator")
        team.add_edge("Generator", "Supervisor")

        if searcher_fn:
            team.add_node("Searcher", searcher_fn)
            team.add_edge("Searcher", "Supervisor")
            team.add_conditional_edges(
                "Supervisor",
                lambda s: s.get("next_worker", "FINISH"),
                {"SEARCH": "Searcher", "GENERATE": "Generator", "FINISH": END},
            )
        else:
            team.add_conditional_edges(
                "Supervisor",
                lambda s: s.get("next_worker", "FINISH"),
                {"GENERATE": "Generator", "FINISH": END},
            )
        return team.compile()

    def _call_supervisor(self, prompt: str) -> Dict:
        try:
            raw = llm(
                [{"role": "user", "content": prompt}],
                self.client, model=LLM_MODEL_FAST, max_tokens=300, json_mode=True,
            )
            res = json.loads(raw)
            return {
                "next_worker":         res.get("next_worker", "FINISH"),
                "supervisor_feedback": res.get("feedback", ""),
            }
        except Exception as e:
            _log(f"⚠️  Supervisor 파싱 실패: {e}")
            return {"next_worker": "FINISH", "supervisor_feedback": ""}

    # ── CORE 서브그래프 ───────────────────────────────────────────────────────
    def _core_supervisor(self, state: SubTeamState) -> Dict:
        if state.get("loop_count", 0) >= 3:
            return {"next_worker": "FINISH", "supervisor_feedback": "최대 반복 도달"}
        prompt = CORE_SUPERVISOR_PROMPT.format(
            draft          = state.get("draft", "아직 없음"),
            policy_facts   = state.get("policy_facts", ""),
            article_facts  = state.get("article_facts", ""),
            search_context = state.get("search_context", "없음"),
            loop_count     = state.get("loop_count", 0),
        )
        result = self._call_supervisor(prompt)
        _log(f"⚖️  [CORE Supervisor] → {result['next_worker']} | {result['supervisor_feedback'][:60]}")
        return result

    def _core_searcher(self, state: SubTeamState) -> Dict:
        query = state.get("supervisor_feedback", "")
        _log(f"🔎 [CORE Searcher] '{query}'")
        result = web_search(query)
        return {
            "search_context": state.get("search_context", "") + f"\n[검색: {query}]\n{result}",
            "loop_count":     state.get("loop_count", 0) + 1,
        }

    def _core_generator(self, state: SubTeamState) -> Dict:
        prompt = (f"[지시사항]: {state.get('supervisor_feedback', '')}\n\n" if state.get('supervisor_feedback') else "") + \
                 CORE_PROMPT.format(
                     policy_facts   = state.get("policy_facts", ""),
                     article_facts  = state.get("article_facts", ""),
                     search_context = state.get("search_context", "없음"),
                 )
        try:
            draft = llm(
                [{"role": "user", "content": prompt}],
                self.client, model=LLM_MODEL, max_tokens=3000, json_mode=True,
            )
            _log(f"✍️  [CORE Generator] {len(draft)}자 초안 생성")
            return {"draft": draft, "loop_count": state.get("loop_count", 0) + 1}
        except Exception as e:
            _log(f"⚠️  CORE Generator 실패: {e}")
            return {"draft": "{}", "loop_count": state.get("loop_count", 0) + 1}

    # ── PROS 서브그래프 ───────────────────────────────────────────────────────
    def _pros_supervisor(self, state: SubTeamState) -> Dict:
        if state.get("loop_count", 0) >= 2:
            return {"next_worker": "FINISH", "supervisor_feedback": "최대 반복 도달"}
        prompt = PROS_SUPERVISOR_PROMPT.format(
            draft      = state.get("draft", "아직 없음"),
            loop_count = state.get("loop_count", 0),
        )
        result = self._call_supervisor(prompt)
        _log(f"⚖️  [PROS Supervisor] → {result['next_worker']} | {result['supervisor_feedback'][:60]}")
        return result

    def _pros_generator(self, state: SubTeamState) -> Dict:
        prompt = (f"[지시사항]: {state.get('supervisor_feedback', '')}\n\n" if state.get('supervisor_feedback') else "") + \
                 PROS_PROMPT.format(
                     policy_facts  = state.get("policy_facts", ""),
                     article_facts = state.get("article_facts", ""),
                 )
        try:
            draft = llm(
                [{"role": "user", "content": prompt}],
                self.client, model=LLM_MODEL, max_tokens=1000, json_mode=True,
            )
            _log(f"✍️  [PROS Generator] {len(draft)}자 초안 생성")
            return {"draft": draft, "loop_count": state.get("loop_count", 0) + 1}
        except Exception as e:
            _log(f"⚠️  PROS Generator 실패: {e}")
            return {"draft": "{}", "loop_count": state.get("loop_count", 0) + 1}

    # ── CONS 서브그래프 ───────────────────────────────────────────────────────
    def _cons_supervisor(self, state: SubTeamState) -> Dict:
        if state.get("loop_count", 0) >= 3:
            return {"next_worker": "FINISH", "supervisor_feedback": "최대 반복 도달"}
        prompt = CONS_SUPERVISOR_PROMPT.format(
            draft          = state.get("draft", "아직 없음"),
            policy_facts   = state.get("policy_facts", ""),
            search_context = state.get("search_context", "없음"),
            loop_count     = state.get("loop_count", 0),
        )
        result = self._call_supervisor(prompt)
        _log(f"⚖️  [CONS Supervisor] → {result['next_worker']} | {result['supervisor_feedback'][:60]}")
        return result

    def _cons_searcher(self, state: SubTeamState) -> Dict:
        raw_query = state.get("supervisor_feedback", "")
        query = raw_query.strip("'\"").split("',")[0].split("\",")[0].strip("'\" ")
        _log(f"🔎 [CONS Searcher] '{query}'")
        result = web_search(query)
        return {
            "search_context": state.get("search_context", "") + f"\n[비판검색: {query}]\n{result}",
            "loop_count":     state.get("loop_count", 0) + 1,
        }

    def _cons_generator(self, state: SubTeamState) -> Dict:
        prompt = (f"[지시사항]: {state.get('supervisor_feedback', '')}\n\n" if state.get('supervisor_feedback') else "") + \
                 CONS_PROMPT.format(
                     policy_facts   = state.get("policy_facts", ""),
                     article_facts  = state.get("article_facts", ""),
                     search_context = state.get("search_context", "없음"),
                 )
        try:
            draft = llm(
                [{"role": "user", "content": prompt}],
                self.client, model=LLM_MODEL, max_tokens=1500, json_mode=True,
            )
            _log(f"✍️  [CONS Generator] {len(draft)}자 초안 생성")
            return {"draft": draft, "loop_count": state.get("loop_count", 0) + 1}
        except Exception as e:
            _log(f"⚠️  CONS Generator 실패: {e}")
            return {"draft": "{}", "loop_count": state.get("loop_count", 0) + 1}

    # ══════════════════════════════════════════════════════════════════════════
    # 공통 노드
    # ══════════════════════════════════════════════════════════════════════════

    def extract_facts_node(self, state: PolicyCardState) -> Dict:
        source   = state.get("source", {})
        doc_text = json.dumps(source, ensure_ascii=False, default=str)[:5000]
        try:
            policy_facts = json.loads(llm(
                [{"role": "user", "content": EXTRACT_POLICY_PROMPT.format(policy_doc=doc_text)}],
                self.client, model=LLM_MODEL_FAST, max_tokens=1000, json_mode=True,
            ))
        except Exception as e:
            return {"error": f"정책 사실 추출 실패: {e}"}

        article_facts = []
        for art in (state.get("related_articles") or [])[:5]:
            try:
                article_facts.append(json.loads(llm(
                    [{"role": "user", "content": EXTRACT_ARTICLE_PROMPT.format(
                        publisher = art.get("press", art.get("publisher", "")),
                        title     = art.get("title", ""),
                        content   = art.get("content", "")[:2000],
                    )}],
                    self.client, model=LLM_MODEL_FAST, max_tokens=600, json_mode=True,
                )))
            except Exception:
                pass

        _log(f"📋 [extract_facts] 정책: '{policy_facts.get('name','')}' | 기사: {len(article_facts)}건")
        return {"policy_facts": policy_facts, "article_facts": article_facts}

    def generate_summary_node(self, state: PolicyCardState) -> Dict:
        try:
            summary = json.loads(llm(
                [{"role": "user", "content": SUMMARY_PROMPT.format(
                    policy_facts=json.dumps(state.get("policy_facts", {}), ensure_ascii=False),
                )}],
                self.client, model=LLM_MODEL, max_tokens=800, json_mode=True,
            ))
            _log(f"📝 [generate_summary] title='{summary.get('title','')}'")
            return {"summary": summary}
        except Exception:
            return {"summary": {}}

    # ══════════════════════════════════════════════════════════════════════════
    # 병렬 브랜치 노드 (Send API로 호출됨)
    # 각 브랜치는 독립적으로 생성 + 편향 검사 + 재시도 수행
    # 완료 후 parallel_results에 결과를 담아 반환
    # ══════════════════════════════════════════════════════════════════════════

    def run_core_branch(self, state: PolicyCardState) -> Dict:
        """
        core_content 생성 + KR-ELECTRA 편향 검사 브랜치.
        재시도 최대 MAX_RETRY회. 초과 시 skipped=True.
        """
        policy_facts_str  = json.dumps(state.get("policy_facts", {}), ensure_ascii=False)
        article_facts_str = json.dumps(state.get("article_facts", []), ensure_ascii=False)
        feedback          = ""

        for attempt in range(MAX_RETRY + 1):
            _log(f"🚀 [core_branch] 생성 시도 {attempt+1}/{MAX_RETRY+1}")
            initial: SubTeamState = {
                "policy_facts":        policy_facts_str,
                "article_facts":       article_facts_str,
                "search_context":      "",
                "draft":               "",
                "next_worker":         "",
                "supervisor_feedback": feedback,
                "loop_count":          0,
            }
            final = self.core_team.invoke(initial, {"recursion_limit": 20})
            try:
                data = json.loads(final.get("draft", "{}"))
                core = data.get("core_content", "")
            except Exception:
                core = ""

            if not core:
                _log("⚠️  [core_branch] core_content 없음")
                break

            # 편향 검사 (KR-ELECTRA)
            result = check_content_bias(core, self.classifier)
            _log(f"🔍 [core_branch] bias label={result['label']} conf={result['confidence']}")

            if result["passed"]:
                _log(f"✅ [core_branch] 통과 (attempt={attempt+1})")
                return {
                    "parallel_results": [{"type": "core", "skipped": False,
                                          "core_content":        core,
                                          "discussion_question": data.get("discussion_question", "")}],
                    "bias_log": {"core": result},
                }

            if attempt >= MAX_RETRY:
                _log(f"🚫 [core_branch] 재시도 초과 → skipped")
                break

            feedback = (
                f"core_content가 '{result['label']}' 성향으로 판단됨 "
                f"(확신도 {result['confidence']}/10). "
                "특정 정치 성향 없이 사실 중심으로 재작성하세요."
            )

        return {
            "parallel_results": [{"type": "core", "skipped": True,
                                   "core_content": "", "discussion_question": ""}],
            "bias_log": {"core": {"passed": False}},
        }

    def run_pro_branch(self, state: PolicyCardState) -> Dict:
        """
        찬성 의견 생성 + Constitutional AI 편향 검사 브랜치.
        재시도 최대 MAX_RETRY회. 초과 시 skipped=True.
        """
        policy_facts_str  = json.dumps(state.get("policy_facts", {}), ensure_ascii=False)
        article_facts_str = json.dumps(state.get("article_facts", []), ensure_ascii=False)
        feedback          = ""

        for attempt in range(MAX_RETRY + 1):
            _log(f"🚀 [pro_branch] 생성 시도 {attempt+1}/{MAX_RETRY+1}")
            initial: SubTeamState = {
                "policy_facts":        policy_facts_str,
                "article_facts":       article_facts_str,
                "search_context":      "",
                "draft":               "",
                "next_worker":         "",
                "supervisor_feedback": feedback,
                "loop_count":          0,
            }
            final    = self.pros_team.invoke(initial, {"recursion_limit": 10})
            try:
                data     = json.loads(final.get("draft", "{}"))
                argument = data.get("argument", "")
            except Exception:
                argument = ""

            if not argument:
                _log("⚠️  [pro_branch] argument 없음")
                break

            # 편향 검사 (Constitutional AI)
            result = check_ai_bias(argument, self.client, llm_model="gpt-4o-mini")
            _log(f"🔍 [pro_branch] bias passed={result['passed']}")

            if result["passed"]:
                _log(f"✅ [pro_branch] 통과 (attempt={attempt+1})")
                return {
                    "parallel_results": [{"type": "pro", "skipped": False,
                                          "argument": argument}],
                    "bias_log": {"pro": result},
                }

            if attempt >= MAX_RETRY:
                _log(f"🚫 [pro_branch] 재시도 초과 → skipped")
                break

            feedback = (
                f"찬성 의견이 헌법 제{result.get('violated_article')}조 위반 "
                f"({result.get('reason', '')}). "
                "정당·정치세력 평가나 상대 낙인 없이 정책 효과 중심으로 재작성하세요."
            )

        return {
            "parallel_results": [{"type": "pro", "skipped": True, "argument": ""}],
            "bias_log": {"pro": {"passed": False}},
        }

    def run_con_branch(self, state: PolicyCardState) -> Dict:
        """
        반대 의견 생성 + Constitutional AI 편향 검사 브랜치.
        재시도 최대 MAX_RETRY회. 초과 시 skipped=True.
        """
        policy_facts_str  = json.dumps(state.get("policy_facts", {}), ensure_ascii=False)
        article_facts_str = json.dumps(state.get("article_facts", []), ensure_ascii=False)
        feedback          = ""

        for attempt in range(MAX_RETRY + 1):
            _log(f"🚀 [con_branch] 생성 시도 {attempt+1}/{MAX_RETRY+1}")
            initial: SubTeamState = {
                "policy_facts":        policy_facts_str,
                "article_facts":       article_facts_str,
                "search_context":      "",
                "draft":               "",
                "next_worker":         "",
                "supervisor_feedback": feedback,
                "loop_count":          0,
            }
            final    = self.cons_team.invoke(initial, {"recursion_limit": 20})
            try:
                data     = json.loads(final.get("draft", "{}"))
                argument = data.get("argument", "")
            except Exception:
                argument = ""

            if not argument:
                _log("⚠️  [con_branch] argument 없음")
                break

            # 편향 검사 (Constitutional AI)
            result = check_ai_bias(argument, self.client, llm_model="gpt-4o-mini")
            _log(f"🔍 [con_branch] bias passed={result['passed']}")

            if result["passed"]:
                _log(f"✅ [con_branch] 통과 (attempt={attempt+1})")
                return {
                    "parallel_results": [{"type": "con", "skipped": False,
                                          "argument": argument}],
                    "bias_log": {"con": result},
                }

            if attempt >= MAX_RETRY:
                _log(f"🚫 [con_branch] 재시도 초과 → skipped")
                break

            feedback = (
                f"반대 의견이 헌법 제{result.get('violated_article')}조 위반 "
                f"({result.get('reason', '')}). "
                "정당·정치세력 평가나 상대 낙인 없이 정책 문제점 중심으로 재작성하세요."
            )

        return {
            "parallel_results": [{"type": "con", "skipped": True, "argument": ""}],
            "bias_log": {"con": {"passed": False}},
        }

    # ══════════════════════════════════════════════════════════════════════════
    # assemble — parallel_results에서 core/pro/con 조립
    # ══════════════════════════════════════════════════════════════════════════

    def assemble_node(self, state: PolicyCardState) -> Dict:
        results = state.get("parallel_results", [])

        # type별로 인덱싱
        by_type = {r["type"]: r for r in results}

        core_result = by_type.get("core", {})
        pro_result  = by_type.get("pro",  {})
        con_result  = by_type.get("con",  {})

        # skipped인 브랜치가 하나라도 있으면 카드 폐기
        if core_result.get("skipped") or pro_result.get("skipped") or con_result.get("skipped"):
            skipped = [k for k, v in by_type.items() if v.get("skipped")]
            _log(f"🚫 [assemble] 편향 초과 브랜치: {skipped} → 카드 폐기")
            return {"bias_skip_card": True}

        summary = dict(state.get("summary", {}))
        if core_result.get("discussion_question"):
            summary["discussion_question"] = core_result["discussion_question"]

        perspectives = []
        if pro_result.get("argument"):
            perspectives.append({"stance": "찬성", "argument": pro_result["argument"]})
        if con_result.get("argument"):
            perspectives.append({"stance": "반대", "argument": con_result["argument"]})

        card_data = {
            "SUMMARY": summary,
            "CORE":    core_result.get("core_content", ""),
            "OPINION": perspectives,
            "SOURCE":  {
                "url":  state.get("source", {}).get("url", ""),
                "name": state.get("source", {}).get("name", ""),
            },
        }
        _log(f"🗂️  [assemble] 카드 조립 완료: '{summary.get('title', '')}'")
        return {"card_data": card_data}

    def save_node(self, state: PolicyCardState) -> Dict:
        card_data = state.get("card_data", {})
        if not card_data:
            return {"error": "card_data 없음"}
        try:
            card_id = upsert_card(
                self.qdrant_client, card_data,
                state.get("card_type", "POLICY"),
            )
            _log(f"💾 [save] {state.get('card_type')} 카드 #{card_id} Qdrant 저장 완료")
            return {"card_id": card_id}
        except Exception as e:
            return {"error": str(e)}