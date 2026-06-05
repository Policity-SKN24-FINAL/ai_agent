"""
agents/card_generation/policy/graph.py

병렬 카드 생성 그래프 (Send API 기반)

흐름:
  extract_facts → generate_summary → fan_out
                                       ↓
                    ┌──────────────────┼──────────────────┐
               [core branch]     [pro branch]      [con branch]
               generate_core    generate_pros    generate_cons
                    ↓                ↓                ↓
              bias_check_core   bias_check_pro   bias_check_con
               (ML 분류기)     (Constitutional) (Constitutional)
                    └──────────────────┼──────────────────┘
                                       ↓  (parallel_results 누적)
                                   assemble → save
"""
import logging
from typing import Dict, List, Optional

from openai import OpenAI
from qdrant_client import QdrantClient
from langgraph.graph import StateGraph, END, START
from langgraph.types import Send

from .state import PolicyCardState
from .nodes import NodeManager

logger = logging.getLogger(__name__)


class PolicyCardGenerator:
    def __init__(
        self,
        qdrant_client: QdrantClient,
        openai_client: OpenAI,
        model_key: str = "large",
    ):
        self.node_manager = NodeManager(qdrant_client, openai_client, model_key)
        self.graph        = self._build_graph()

    def run(
        self,
        source: Dict,
        related_articles: Optional[List[Dict]] = None,
        card_type: str = "POLICY",
        save: bool = False,
    ) -> Optional[Dict]:
        initial: PolicyCardState = {
            "source":           source,
            "related_articles": related_articles or [],
            "card_type":        card_type,
            "policy_facts":     {},
            "article_facts":    [],
            "summary":          {},
            "parallel_results": [],
            "bias_log":         {},
            "bias_skip_card":   False,
            "save_to_db":       save,
            "card_data":        None,
            "card_id":          None,
            "error":            None,
        }
        result = self.graph.invoke(initial)

        if result.get("bias_skip_card") or result.get("error") or not result.get("card_data"):
            return None

        return {
            "card_id":   result.get("card_id"),
            "card_type": card_type,
            "tabs":      result.get("card_data"),
            "title":     result.get("card_data", {}).get("SUMMARY", {}).get("title", ""),
        }

    def _build_graph(self) -> StateGraph:
        g  = StateGraph(PolicyCardState)
        nm = self.node_manager

        # ── 공통 노드 ────────────────────────────────────────────────────────
        g.add_node("extract_facts",    nm.extract_facts_node)
        g.add_node("generate_summary", nm.generate_summary_node)

        # ── 병렬 브랜치 노드 ─────────────────────────────────────────────────
        g.add_node("run_core_branch", nm.run_core_branch)   # core 생성 + 편향 검사
        g.add_node("run_pro_branch",  nm.run_pro_branch)    # 찬성 생성 + 편향 검사
        g.add_node("run_con_branch",  nm.run_con_branch)    # 반대 생성 + 편향 검사

        # ── 조립 / 저장 ──────────────────────────────────────────────────────
        g.add_node("assemble", nm.assemble_node)
        g.add_node("save",     nm.save_node)

        # ── 엣지 ─────────────────────────────────────────────────────────────
        g.add_edge(START, "extract_facts")

        g.add_conditional_edges(
            "extract_facts",
            lambda s: END if s.get("error") else "generate_summary",
        )

        # generate_summary → 3개 브랜치 팬아웃 (Send API)
        g.add_conditional_edges(
            "generate_summary",
            lambda s: [
                Send("run_core_branch", {**s, "_branch": "core"}),
                Send("run_pro_branch",  {**s, "_branch": "pro"}),
                Send("run_con_branch",  {**s, "_branch": "con"}),
            ],
        )

        # 각 브랜치 → assemble (parallel_results reducer로 자동 수집)
        g.add_edge("run_core_branch", "assemble")
        g.add_edge("run_pro_branch",  "assemble")
        g.add_edge("run_con_branch",  "assemble")

        g.add_conditional_edges(
            "assemble",
            lambda s: "save" if s.get("save_to_db") and not s.get("error") else END,
        )
        g.add_edge("save", END)

        return g.compile()