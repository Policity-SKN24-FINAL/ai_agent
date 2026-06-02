import logging
from typing import Dict, List, Optional

from openai import OpenAI
from qdrant_client import QdrantClient
from langgraph.graph import StateGraph, END, START

from .state import NewsCardState
from .nodes import NodeManager, MAX_RETRY

logger = logging.getLogger(__name__)


class NewsCardGenerator:
    def __init__(
        self,
        qdrant_client: QdrantClient,
        openai_client: OpenAI,
    ):
        self.node_manager = NodeManager(qdrant_client, openai_client)
        self.graph        = self._build_graph()

    def run(
        self,
        articles: List[Dict],
        save: bool = False,
    ) -> Optional[Dict]:
        initial: NewsCardState = {
            "articles":               articles,
            "extracted_facts":        [],
            "summary":                {},
            "core_content":           "",
            "discussion_question":    "",
            "core_retry":             0,
            "core_bias_passed":       False,
            "perspectives":           [],
            "sources":                [],
            "perspectives_retry":     0,
            "perspectives_bias_passed": False,
            "bias_log":               {},
            "bias_skip_card":         False,
            "save_to_db":             save,
            "card_data":              None,
            "card_id":                None,
            "error":                  None,
        }
        result = self.graph.invoke(initial)

        if result.get("bias_skip_card") or result.get("error") or not result.get("card_data"):
            return None

        card_data = result.get("card_data")
        return {
            "card_id":   result.get("card_id"),
            "card_type": "NEWS",
            "tabs":      card_data,
            "title":     card_data.get("SUMMARY", {}).get("title", ""),
        }

    def _build_graph(self) -> StateGraph:
        g  = StateGraph(NewsCardState)
        nm = self.node_manager

        g.add_node("extract_facts",           nm.extract_facts_node)
        g.add_node("generate_summary",        nm.generate_summary_node)
        g.add_node("generate_core",           nm.generate_core_node)
        g.add_node("check_bias_core",         nm.check_bias_core_node)
        g.add_node("regenerate_core",         nm.regenerate_core_node)
        g.add_node("generate_perspectives",   nm.generate_perspectives_node)
        g.add_node("check_bias_perspectives", nm.check_bias_perspectives_node)
        g.add_node("regenerate_perspectives", nm.regenerate_perspectives_node)
        g.add_node("assemble",                nm.assemble_node)
        g.add_node("save",                    nm.save_node)

        g.add_edge(START, "extract_facts")
        g.add_conditional_edges(
            "extract_facts",
            lambda s: END if s.get("error") else "generate_summary",
        )
        g.add_edge("generate_summary", "generate_core")
        g.add_edge("generate_core",    "check_bias_core")
        g.add_conditional_edges(
            "check_bias_core",
            self._route_core_bias,
            {"ok": "generate_perspectives", "retry": "regenerate_core", "skip": END},
        )
        g.add_edge("regenerate_core",       "check_bias_core")
        g.add_edge("generate_perspectives", "check_bias_perspectives")
        g.add_conditional_edges(
            "check_bias_perspectives",
            self._route_perspectives_bias,
            {"ok": "assemble", "retry": "regenerate_perspectives", "skip": END},
        )
        g.add_edge("regenerate_perspectives", "check_bias_perspectives")
        g.add_conditional_edges(
            "assemble",
            lambda s: "save" if s.get("save_to_db") and not s.get("error") else END,
        )
        g.add_edge("save", END)

        return g.compile()

    def _route_core_bias(self, state: NewsCardState) -> str:
        if state.get("core_bias_passed"):
            return "ok"
        if state.get("core_retry", 0) < MAX_RETRY:
            return "retry"
        logger.warning("CORE 편향 재생성 후에도 통과 실패 → 카드 스킵")
        return "skip"

    def _route_perspectives_bias(self, state: NewsCardState) -> str:
        if state.get("perspectives_bias_passed"):
            return "ok"
        if state.get("perspectives_retry", 0) < MAX_RETRY:
            return "retry"
        logger.warning("PERSPECTIVES 편향 재생성 후에도 통과 실패 → 카드 스킵")
        return "skip"
