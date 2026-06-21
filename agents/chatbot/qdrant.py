"""
agents/chatbot/qdrant.py
Qdrant helpers: embedding, card fetch, semantic search, recommendations.
"""
from __future__ import annotations

import logging
import os
from typing import Any, Dict, List, Optional

from qdrant_client import models
from qdrant_client.http.models import FieldCondition, Filter, MatchValue, MatchAny
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)

EMBED_MODEL     = os.getenv("EMBED_MODEL", "jhgan/ko-sroberta-multitask")
TOP_K_RAG       = 5
TOP_K_RECOMMEND = 3

logger.info("Loading embedding model: %s", EMBED_MODEL)
_model = SentenceTransformer(EMBED_MODEL)
logger.info("Embedding model loaded")


def embed(text: str) -> List[float]:
    return _model.encode(text).tolist()


def new_chat_card_recommendations(
    user_profile_text: str,
    seen_card_ids: Optional[list[int]] = None,
    qdrant_client: Optional[Any] = None,
    top_k: int = 3,
) -> Dict[str, Any]:
    query_vector = embed(user_profile_text)

    hits = qdrant_client.search(
        collection_name="policity_cards",
        query_vector=query_vector,
        query_filter=Filter(
            must_not=[
                FieldCondition(
                    key="card_id",
                    match=MatchAny(any=seen_card_ids or [])
                )
            ]
        ),
        limit=top_k,
        with_payload=True,
    )

    return {
        "recommendations": [
            {
                "card_id": str(h.payload.get("card_id", h.id)),
                "title": h.payload.get("title"),  # add this if you need titles downstream
                "score": h.score,
            }
            for h in hits
        ]
    }


    # if last_20_msgs:
    #     query_vector   = embed(last_20_msgs)
    #     search_results = qdrant_client.search(
    #         collection_name="policity_cards",
    #         query_vector=query_vector,
    #         query_filter=models.Filter(should=category_conditions),
    #         limit=top_k,
    #         with_payload=True,
    #     )
    # else:
    #     search_results = qdrant_client.scroll(
    #         collection_name="policity_cards",
    #         scroll_filter=models.Filter(should=category_conditions),
    #         limit=top_k,
    #         with_payload=True,
    #     )[0]

    # return card_ids


def recommend_cards_tool(
    #todo: maybe add target_categories
    user_query: str,
    exclude_card_id: Optional[str],
    top_k: int = 3,
    qdrant_client=None,
) -> Dict:
    """Semantic search over the policity_cards collection, excluding the current card."""
    logger.info("[recommend_cards_tool] query='%s' | exclude=%s | top_k=%d",
                user_query[:60], exclude_card_id, top_k)
    query_vec = embed(user_query)

    must_not = []
    if exclude_card_id:
        must_not.append(FieldCondition(key="card_id", match=MatchValue(value=exclude_card_id)))

    hits = qdrant_client.search(
        collection_name="policity_cards",
        query_vector=query_vec,
        query_filter=Filter(must_not=must_not) if must_not else None,
        limit=top_k,
        with_payload=True,
    )
    return {
        "recommendations": [
            {"card_id": str(h.payload.get("card_id", h.id)), "score": h.score}
            for h in hits
        ]
    }


def _build_card_context(payload: Dict) -> str:
    return "\n".join(
        f"{k}: {v}" for k, v in payload.items() if isinstance(v, str) and v.strip()
    )


def fetch_card_by_id(card_id: str, collection_name: str = "policity_cards", qdrant_client=None) -> Dict:
    logger.info("[fetch_card_by_id] card_id='%s' collection='%s'", card_id, collection_name)
    results = qdrant_client.scroll(
        collection_name=collection_name,
        scroll_filter=Filter(must=[FieldCondition(key="card_id", match=MatchValue(value=int(card_id)))]),
        limit=1,
        with_payload=True,
        with_vectors=False,
    )
    points = results[0]
    return points[0].payload if points else {}


async def search_policy_docs(user_query: str, top_k: int = 5, qdrant_client=None) -> str:
    query_vec = embed(user_query)
    try:
        hits = qdrant_client.search(
            collection_name="policity_docs",
            query_vector=query_vec,
            limit=top_k,
            with_payload=True,
        )
        
        # --- ADDED: Log the total number of hits found ---
        logger.info("[search_policy_docs] Found %d hits for query: '%s'", len(hits), user_query)
        
        url_keys = {"url", "link", "source", "href", "출처", "source_url"}
        lines    = []
        for i, h in enumerate(hits, 1):
            payload    = h.payload or {}
            meta_parts = [
                f"{k}: {v}"
                for k, v in payload.items()
                if isinstance(v, str) and v.strip() and k.lower() not in url_keys
            ]
            source_url = next(
                (payload[k] for k in ("source_url", "url", "link", "href", "출처", "source")
                 if k in payload and payload[k]), ""
            )
            line = f"[{i}] (policity_docs, score={h.score:.4f}) {' | '.join(meta_parts)}"
            if source_url:
                line += f" | source_url: {source_url}"
                
            # --- ADDED: Log each individual formatted line ---
            logger.info("[search_policy_docs] Hit %d added: %s", i, line)
            
            lines.append(line)
            
        return "\n".join(lines)
        
    except Exception as e:
        # --- IMPROVED: Log the actual exception so you know WHY it failed ---
        logger.warning("[search_policy_docs] Search failed, returning empty context. Error: %s", e)
        return ""

        

# async def search_policy_docs(user_query: str, top_k: int = 5, qdrant_client=None) -> str:
#     query_vec = embed(user_query)
#     try:
#         hits     = qdrant_client.search(
#             collection_name="policity_docs",
#             query_vector=query_vec,
#             limit=top_k,
#             with_payload=True,
#         )
#         url_keys = {"url", "link", "source", "href", "출처", "source_url"}
#         lines    = []
#         for i, h in enumerate(hits, 1):
#             payload    = h.payload or {}
#             meta_parts = [
#                 f"{k}: {v}"
#                 for k, v in payload.items()
#                 if isinstance(v, str) and v.strip() and k.lower() not in url_keys
#             ]
#             source_url = next(
#                 (payload[k] for k in ("source_url", "url", "link", "href", "출처", "source")
#                  if k in payload and payload[k]), ""
#             )
#             line = f"[{i}] (policity_docs, score={h.score:.4f}) {' | '.join(meta_parts)}"
#             if source_url:
#                 line += f" | source_url: {source_url}"
#             lines.append(line)
#         return "\n".join(lines)
#     except Exception:
#         logger.warning("[search_policy_docs] Search failed, returning empty context")
#         return ""
