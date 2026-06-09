"""
api/embed.py
텍스트 임베딩 엔드포인트 — jhgan/ko-sroberta-multitask (768d)

외부 서버에서 POST /embed 로 호출해 벡터를 받아 사용합니다.
"""
import asyncio
import logging

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from db.retriever import _embed

logger = logging.getLogger(__name__)

router = APIRouter(tags=["embed"])


class EmbedRequest(BaseModel):
    text: str = Field(..., min_length=1, description="임베딩할 텍스트")


class EmbedResponse(BaseModel):
    embedding: list[float]
    dim: int


@router.post("/embed", response_model=EmbedResponse)
async def embed_text(req: EmbedRequest):
    """
    텍스트를 ko-sroberta-multitask 모델로 임베딩하여 768차원 벡터를 반환합니다.
    """
    try:
        loop = asyncio.get_event_loop()
        vector = await loop.run_in_executor(None, _embed, req.text)
        return EmbedResponse(embedding=vector, dim=len(vector))
    except Exception as e:
        logger.error(f"임베딩 실패: {e}")
        raise HTTPException(status_code=500, detail=str(e))
