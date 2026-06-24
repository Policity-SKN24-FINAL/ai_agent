"""
db/retriever.py
Qdrant 기반 RAG 검색 — 단일 컬렉션 (policity_docs)

컬렉션: policity_docs
  doc_type 필드로 news / policy / bill 구분

모델: ko-sroberta (jhgan/ko-sroberta-multitask, 768d dense)

공개 함수:
    retrieve_all(query, client, top_k, news_k, policy_k, bill_k) → List[Dict]
    retrieve(query, client, doc_type, top_k) → List[Dict]
"""
from __future__ import annotations

import logging
from typing import Dict, List, Optional

from qdrant_client import QdrantClient
from qdrant_client import models as qmodels

logger = logging.getLogger(__name__)

COLLECTION_NAME = "policity_docs"
SCORE_THRESHOLD = 0.35   # 코사인 하한. 테스트 해보며 0.30~0.45 조정
_embedder = None


def _get_embedder():
    global _embedder
    if _embedder is None:
        from sentence_transformers import SentenceTransformer
        _embedder = SentenceTransformer("jhgan/ko-sroberta-multitask")
    return _embedder


def _embed(query: str) -> List[float]:
    return _get_embedder().encode(query).tolist()


def _search(
    client: QdrantClient,
    query_vec: List[float],
    top_k: int,
    doc_type: Optional[str] = None,
) -> List[Dict]:
    """단일 컬렉션에서 doc_type 필터 적용 검색"""
    filters = None
    if doc_type:
        filters = qmodels.Filter(
            must=[qmodels.FieldCondition(
                key="doc_type",
                match=qmodels.MatchValue(value=doc_type),
            )]
        )

    try:
        # qdrant-client >= 1.7 + server >= 1.10: query_points 사용
        if hasattr(client, "query_points"):
            try:
                resp = client.query_points(
                    collection_name=COLLECTION_NAME,
                    query=query_vec,
                    query_filter=filters,
                    limit=top_k,
                    with_payload=True,
                )
                results = resp.points
            except Exception:
                # server가 /query를 지원하지 않으면 search로 fallback
                results = client.search(
                    collection_name=COLLECTION_NAME,
                    query_vector=query_vec,
                    query_filter=filters,
                    limit=top_k,
                    with_payload=True,
                )
        else:
            results = client.search(
                collection_name=COLLECTION_NAME,
                query_vector=query_vec,
                query_filter=filters,
                limit=top_k,
                with_payload=True,
            )
    except Exception as e:
        logger.warning(f"검색 실패 [doc_type={doc_type}]: {e}")
        return []

    return [
        {
            "content":  r.payload.get("content", ""),
            "metadata": {k: v for k, v in r.payload.items() if k != "content"},
            "score":    r.score,
        }
        for r in results
    ]


def retrieve(
    query: str,
    client: QdrantClient,
    doc_type: Optional[str] = None,
    top_k: int = 5,
) -> List[Dict]:
    """
    단일 컬렉션 검색.

    Parameters
    ----------
    query    : 검색 쿼리
    client   : QdrantClient
    doc_type : "news" | "policy" | "bill" | None (전체)
    top_k    : 반환 개수
    """
    try:
        vec = _embed(query)
        return _search(client, vec, top_k, doc_type)
    except Exception as e:
        logger.warning(f"retrieve 실패: {e}")
        return []


def retrieve_all(
    query: str,
    client: QdrantClient,
    top_k: int = 5,
    news_k: int = 3,
    policy_k: int = 3,
    bill_k: int = 3,
    **kwargs,  # model_key, openai_client 등 호환성 인자 무시
) -> List[Dict]:
    """
    뉴스·정책·법안 각각 검색 후 score 내림차순 병합.

    Parameters
    ----------
    query    : 검색 쿼리
    client   : QdrantClient
    top_k    : 최종 반환 개수
    news_k   : 뉴스 검색 개수
    policy_k : 정책 검색 개수
    bill_k   : 법안 검색 개수
    """
    try:
        vec = _embed(query)
    except Exception as e:
        logger.warning(f"임베딩 실패: {e}")
        return []

    results: List[Dict] = []

    for doc_type, k in [("news", news_k), ("policy", policy_k), ("bill", bill_k)]:
        try:
            hits = _search(client, vec, k, doc_type)
            # 점수 하한 미만 제거 — 주제 무관 저점수 문서 차단
            hits = [h for h in hits if h.get("score", 0.0) >= SCORE_THRESHOLD - 1e-9]
            logger.info(f"retrieve_all [{doc_type}] top_score={hits[0]['score']:.3f} kept={len(hits)}" if hits else f"retrieve_all [{doc_type}] kept=0 (all below threshold)")
            results.extend(hits)
        except Exception as e:
            logger.warning(f"retrieve_all [{doc_type}] 실패: {e}")

    results.sort(key=lambda x: x["score"], reverse=True)
    return results[:top_k]
