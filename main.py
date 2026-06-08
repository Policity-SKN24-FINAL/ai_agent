"""
main.py
POLICITY AI Agent FastAPI 서버 진입점
"""
import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api.chatbot_routes import router as chatbot_router

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)

app = FastAPI(
    title="POLICITY AI Agent",
    description="대한민국 청년을 위한 정책·뉴스 해설 AI 서비스",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(chatbot_router)


@app.get("/health")
async def health():
    return {"status": "ok"}
