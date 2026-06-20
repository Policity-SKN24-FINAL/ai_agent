"""
agents/chatbot/chatbot.py
핵심 챗봇 비즈니스 로직 — FastAPI 의존성 없음.

세션 상태(chat_history, chat_summary, daily_life_conversation_count)는
호출자(API 레이어 또는 Django)가 MySQL에서 로드해 요청마다 전달하고,
응답으로 돌아온 갱신값을 다시 저장한다.
"""
from __future__ import annotations

import json
import logging
import os
import re
import urllib.request
import uuid
from typing import Any, Dict, List, Optional, Tuple

from dotenv import load_dotenv
from openai import AsyncOpenAI, OpenAI
from qdrant_client import models
from qdrant_client.http.models import FieldCondition, Filter, MatchValue
from sentence_transformers import SentenceTransformer

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# ── Config ────────────────────────────────────────────────────────────────────
OPENAI_API_KEY   = os.getenv("OPENAI_API_KEY")
OPENAI_MODEL     = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
EMBED_MODEL      = os.getenv("EMBED_MODEL", "jhgan/ko-sroberta-multitask")
MAX_BIAS_RETRIES = 2
TOP_K_RAG        = 5
TOP_K_RECOMMEND  = 3
RECENT_TURNS_KEEP = int(os.getenv("RECENT_TURNS_KEEP") or 4)
SUMMARY_THRESHOLD = int(os.getenv("SUMMARY_THRESHOLD") or 10)

# ── Embedding model (loaded once at startup) ──────────────────────────────────
logger.info("Loading embedding model: %s", EMBED_MODEL)
_model = SentenceTransformer(EMBED_MODEL)
logger.info("Embedding model loaded")

# ── OpenAI clients ────────────────────────────────────────────────────────────
_sync_openai_client  = OpenAI()
openai_client        = AsyncOpenAI()

# ── Bias check ────────────────────────────────────────────────────────────────
from agents.bias_check import BiasClassifier, check_content_bias, check_ai_bias  # noqa: E402

classifier = BiasClassifier()


# ── Custom exception (replaces raising HTTPException from business logic) ─────

class ChatBlockedError(Exception):
    """Raised when a request is blocked (profanity / bias). Carries the HTTP detail dict."""
    def __init__(self, status_code: int, detail: Dict[str, Any]):
        self.status_code = status_code
        self.detail      = detail
        super().__init__(str(detail))


# ══════════════════════════════════════════════════════════════════════════════
#  Profanity check
# ══════════════════════════════════════════════════════════════════════════════

POLITICAL_SLURS: list[str] = [
    "찢재명", "찢", "이재앙", "쥐명", "재앙", "드럼통",
    "ㅉㅈㅁ", "ㅇㅈㅇ",
    "윤도리도리", "굥", "윤틀러", "윤가", "멍윤",
    "ㅇㅅㅇ", "ㄱ",
    "닭그네", "닭근혜", "근혜", "ㄷㄱㄴ",
    "문재앙", "달창", "달빠",
    "쥐박", "쥐박이", "2mb", "ㅇㅁㅂ", "2ㅁㅂ",
    "놈현", "이기", "고무현", "운지",
    "한가발", "한뚜껑",
    "안절수", "안물안궁",
    "홍가", "홍준놈",
]

GROUP_STIGMA: list[str] = [
    "틀딱", "틀딱충", "노틀딱", "꼰틀딱",
    "토착왜구", "왜구", "친일파",
    "국짐", "국짐당", "국개당",
    "2찍", "일찍", "이찍",
    "대깨문", "개딸", "문빠", "명빠",
    "좌빨", "빨갱이", "종북", "주사파",
    "좌좀", "좌좀충",
    "민주당충", "만주당", "더불어만진당",
    "변절자충", "한동훈줌", "한줌", "개딸충",
]

REGIONAL_SLURS: list[str] = [
    "홍어", "홍어새끼", "홍어충", "홍어년",
    "절라디언", "절라도", "라도", "좌라리안",
    "과메기", "개쌍도", "흉노", "통구이", "경상도개",
    "서울충", "수도충",
]

THREAT_WORDS: list[str] = [
    "척결", "격리해야", "몰아내자", "없애야", "박멸",
    "때려죽", "죽여야", "죽여버", "끌어내려", "쫓아내",
    "처단", "단두대", "교수형", "감옥 보내",
    "학살", "씨를 말려",
]

SUFFIX_PATTERNS: list[str] = [
    r"\S{1,6}충",
    r"틀\S{1,4}",
    r"\S{1,4}년",
    r"\S{1,4}놈",
    r"\S{1,4}새끼",
]

_POLITICAL_CTX = (
    r"(정치인?|의원|대통령|후보|지지자?|진영|정당|민주당|국민의힘|"
    r"보수|진보|좌파|우파|탄핵|구속|청문회|선거|투표)"
)

CONTEXT_PATTERNS: list[Tuple[str, str]] = [
    (r"수박",          _POLITICAL_CTX),
    (r"그분",          r"(범죄|비리|의혹|몸통|배후|주범)"),
    (r"몸통",          r"(대통령|의원|후보|정치)"),
    (r"(탄핵|구속)", r"(당장|빨리|즉각|무조건|꼭|반드시).{0,10}(해라|해|시켜|보내)"),
]

FALSE_POSITIVE_WHITELIST: set[str] = {
    "올해", "내년", "작년", "명년",
    "청년", "소년", "노년", "중년", "장년", "유년", "연년",
    "광년", "학년", "회년", "기념년", "주년",
    "벌레", "해충", "모기", "충분", "충격", "충성", "충고",
    "충남", "충북", "충청", "보충", "충원",
    "놈놈놈",
}

_COMPILED_SUFFIX  = [re.compile(p) for p in SUFFIX_PATTERNS]
_COMPILED_CONTEXT = [(re.compile(kw), re.compile(ctx)) for kw, ctx in CONTEXT_PATTERNS]


def _political_check(text: str) -> Optional[str]:
    lower = text.lower()
    for word in POLITICAL_SLURS:
        if word in lower:
            return f'political slur: "{word}"'
    for word in GROUP_STIGMA:
        if word in lower:
            return f'group stigma: "{word}"'
    for word in REGIONAL_SLURS:
        if word in lower:
            return f'regional slur: "{word}"'
    for word in THREAT_WORDS:
        if word in lower:
            return f'threat expression: "{word}"'
    if not any(wl in lower for wl in FALSE_POSITIVE_WHITELIST):
        for pattern in _COMPILED_SUFFIX:
            m = pattern.search(text)
            if m:
                return f'hate suffix pattern: "{m.group()}"'
    for kw_re, ctx_re in _COMPILED_CONTEXT:
        if kw_re.search(text) and ctx_re.search(text):
            return f'context pattern match: "{kw_re.pattern}" + political context'
    return None


def _censor_political(text: str, matched_word: str) -> str:
    return text.replace(matched_word, "*" * len(matched_word))


try:
    from korcen import korcen as _korcen
    _KORCEN_AVAILABLE = True
except ImportError:
    _KORCEN_AVAILABLE = False
    logger.warning("korcen not installed — profanity layer 1 disabled")

from better_profanity import profanity as _bp  # noqa: E402
_bp.load_censor_words()

_KO_STATIC_WORDS: set = set()


def _load_static_korean_wordlist() -> None:
    url = "https://raw.githubusercontent.com/hlog2e/bad_word_list/master/word_list.json"
    _KO_STATIC_WORDS.update(["씨발", "개새끼", "좆같은", "병신", "존나", "개씨발", "씨발놈", "씨발년"])
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            words = data if isinstance(data, list) else data.get("badWordList", [])
            _KO_STATIC_WORDS.update(w.strip() for w in words if w.strip())
        logger.info("Static Korean word list loaded: %d entries", len(_KO_STATIC_WORDS))
    except Exception as exc:
        logger.warning("Could not fetch Korean word list (%s). Using fallback seed.", exc)


_load_static_korean_wordlist()


def _contains_hangul(text: str) -> bool:
    return any(
        "가" <= ch <= "힣" or "ᄀ" <= ch <= "ᇿ" or "㄰" <= ch <= "㆏"
        for ch in text
    )


def _static_ko_check(text: str) -> Optional[str]:
    lower = text.lower()
    for word in _KO_STATIC_WORDS:
        if word in lower:
            return word
    return None


def _censor_ko(text: str, found_word: str) -> str:
    return text.replace(found_word, "*" * len(found_word))


class _LLMModerationResponse:
    pass


def _llm_profanity_check(text: str) -> Dict[str, Any]:
    from pydantic import BaseModel, Field as PydanticField

    class _Resp(BaseModel):
        is_profane: bool = PydanticField(description="True if text contains profanity.")
        reason:     str  = PydanticField(description="Why flagged, or 'No profanity found'.")
        censored:   str  = PydanticField(description="Text with offensive words replaced by *.")
        category:   str  = PydanticField(description="none|general|sexual|belittle|political|regional|group_stigma|threat")

    try:
        system_prompt = (
            "You are a strict content moderation engine for Korean and English text. "
            "Detect profanity, hate speech, political slurs, regional discrimination, and threat expressions. "
            "Be vigilant of visual bypasses (e.g., '씨.발'). If clean, mark is_profane as false."
        )
        completion = _sync_openai_client.beta.chat.completions.parse(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user",   "content": f"Analyze this text: {text}"},
            ],
            response_format=_Resp,
            temperature=0.0,
            timeout=4.0,
        )
        parsed = completion.choices[0].message.parsed
        if parsed:
            return {"is_profane": parsed.is_profane, "reason": parsed.reason,
                    "censored": parsed.censored, "category": parsed.category}
    except Exception as exc:
        logger.warning("LLM profanity check failed: %s", exc)
    return {"is_profane": False, "reason": "No profanity found", "censored": text, "category": "none"}


def profanity_check_tool(text: str) -> Dict[str, Any]:
    """
    Multi-layer profanity / hate-speech detector.
    Returns: {is_profane, censored, reason, status, layer, categories}
    """
    is_profane = False
    censored   = text
    reason     = "No profanity found"
    status     = "CLEAN"
    layer      = "none"
    categories: Dict[str, bool] = {
        "general": False, "sexual": False, "belittle": False,
        "political": False, "regional": False, "group_stigma": False, "threat": False,
    }

    pol_reason = _political_check(text)
    if pol_reason:
        is_profane = True
        reason     = f"Political/regional hate detected: {pol_reason}"
        layer      = "political_dict"
        status     = "PROFANE"
        if "slur" in pol_reason:       categories["political"]    = True
        elif "regional" in pol_reason: categories["regional"]     = True
        elif "group" in pol_reason:    categories["group_stigma"] = True
        elif "threat" in pol_reason:   categories["threat"]       = True
        else:                          categories["political"]    = True
        raw_word = pol_reason.split('"')[1] if '"' in pol_reason else ""
        censored = _censor_political(text, raw_word) if raw_word else text

    if not is_profane and _KORCEN_AVAILABLE and _contains_hangul(text):
        cat_general  = _korcen.general(text)
        cat_sexual   = _korcen.sexual(text)
        cat_belittle = _korcen.belittle(text)
        categories.update({"general": cat_general, "sexual": cat_sexual, "belittle": cat_belittle})
        if any([cat_general, cat_sexual, cat_belittle]):
            is_profane = True
            fired      = [k for k in ("general", "sexual", "belittle") if categories[k]]
            reason     = f"Korean profanity detected (korcen): {', '.join(fired)}"
            layer      = "korcen"
            censored   = _korcen.highlight_profanity(text, highlight_char="*")
            status     = "PROFANE"

    if not is_profane and _KO_STATIC_WORDS and _contains_hangul(text):
        matched = _static_ko_check(text)
        if matched:
            is_profane = True
            reason     = f'Korean profanity detected (static list): "{matched}"'
            layer      = "static_wordlist"
            censored   = _censor_ko(text, matched)
            status     = "PROFANE"

    if not is_profane and _bp.contains_profanity(text):
        is_profane = True
        reason     = "Profanity detected (English filter)"
        layer      = "better_profanity"
        censored   = _bp.censor(text)
        status     = "PROFANE"

    if not is_profane:
        llm_result = _llm_profanity_check(text)
        if llm_result["is_profane"]:
            is_profane = True
            reason     = f"Flagged by AI: {llm_result['reason']}"
            layer      = "gpt_4o_mini"
            censored   = llm_result["censored"]
            status     = "PROFANE"
            cat_name   = llm_result["category"]
            if cat_name in categories:
                categories[cat_name] = True
            else:
                categories["general"] = True

    return {"is_profane": is_profane, "censored": censored, "reason": reason,
            "status": status, "layer": layer, "categories": categories}


# ══════════════════════════════════════════════════════════════════════════════
#  Card recommendations (first-chat flow)
# ══════════════════════════════════════════════════════════════════════════════

def new_chat_card_recommendations(
    target_categories: List[str],
    last_20_msgs: Optional[str] = None,
    qdrant_client: Optional[Any] = None,
) -> Dict[str, Any]:
    top_k  = int(os.getenv("TOP_K_RECOMMEND", "3"))
    client = qdrant_client
    category_conditions = [
        models.FieldCondition(key="content", match=models.MatchText(text=cat))
        for cat in target_categories
    ]

    if last_20_msgs:
        query_vector   = _model.encode(last_20_msgs).tolist()
        search_results = client.search(
            collection_name="policity_cards",
            query_vector=query_vector,
            query_filter=models.Filter(should=category_conditions),
            limit=top_k,
            with_payload=True,
        )
    else:
        search_results = client.scroll(
            collection_name="policity_cards",
            scroll_filter=models.Filter(should=category_conditions),
            limit=top_k,
            with_payload=True,
        )[0]

    return {"results": search_results}


# ══════════════════════════════════════════════════════════════════════════════
#  Qdrant helpers
# ══════════════════════════════════════════════════════════════════════════════

def embed(text: str) -> List[float]:
    return _model.encode(text).tolist()


def recommend_cards_tool(
    user_query: str,
    exclude_card_id: Optional[str],
    top_k: int = 3,
    qdrant_client=None,
) -> Dict:
    """Semantic search over the policity_cards collection, excluding the current card."""
    logger.info("[recommend_cards_tool] query='%s' | exclude=%s | top_k=%d",
                user_query[:60], exclude_card_id, top_k)
    qdrant    = qdrant_client
    query_vec = embed(user_query)

    must_not = []
    if exclude_card_id:
        must_not.append(FieldCondition(key="card_id", match=MatchValue(value=exclude_card_id)))

    hits = qdrant.search(
        collection_name="policity_cards",
        query_vector=query_vec,
        query_filter=Filter(must_not=must_not) if must_not else None,
        limit=top_k,
        with_payload=True,
    )
    recommendations = [
        {"card_id": str(h.payload.get("card_id", h.id)), "score": h.score}
        for h in hits
    ]
    return {"recommendations": recommendations}


def _build_card_context(payload: Dict) -> str:
    return "\n".join(
        f"{k}: {v}" for k, v in payload.items() if isinstance(v, str) and v.strip()
    )


def _fetch_card_by_id(card_id: str, collection_name: str = "policity_cards", qdrant_client=None) -> Dict:
    logger.info("[_fetch_card_by_id] card_id='%s' collection='%s'", card_id, collection_name)
    qdrant  = qdrant_client
    results = qdrant.scroll(
        collection_name=collection_name,
        scroll_filter=Filter(must=[FieldCondition(key="card_id", match=MatchValue(value=card_id))]),
        limit=1,
        with_payload=True,
        with_vectors=False,
    )
    points = results[0]
    return points[0].payload if points else {}


async def _search_policy_docs(user_query: str, top_k: int = 5, qdrant_client=None) -> str:
    qdrant    = qdrant_client
    query_vec = embed(user_query)
    try:
        hits    = qdrant.search(
            collection_name="policity_docs",
            query_vector=query_vec,
            limit=top_k,
            with_payload=True,
        )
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
            lines.append(line)
        return "\n".join(lines)
    except Exception:
        logger.warning("[_search_policy_docs] Search failed, returning empty context")
        return ""


# ══════════════════════════════════════════════════════════════════════════════
#  LLM helpers
# ══════════════════════════════════════════════════════════════════════════════

async def generate_answer_tool(
    user_query: str,
    context: str,
    extra_context: Optional[str],
    chat_history: List[Dict],
) -> Dict:
    system_content = (
        "You are a helpful political information assistant. "
        "Answer STRICTLY using only the card context and policy documents provided. "
        "If context is insufficient, respond: "
        "'죄송합니다. 해당 질문에 대한 관련 정보를 찾을 수 없습니다. 다른 질문을 해주시거나, 관련 카드를 확인해 주세요.' "
        "Be factual, balanced, and concise. Always respond in Korean. "
        "Limit to 1,500 characters. "
        "When referencing information from policy documents, include its source as [출처](source_url) "
        "using the source_url field provided in the document context. "
        "If no source_url is available, omit the link."
    )
    context_block = f"Card context:\n{context}"
    if extra_context:
        context_block += f"\n\nRelated policy documents:\n{extra_context}"

    valid_history = [
        m for m in chat_history
        if isinstance(m, dict) and m.get("role") in ("user", "assistant", "system") and "content" in m
    ]
    messages  = [{"role": "system", "content": system_content}]
    messages += valid_history
    messages.append({"role": "user", "content": f"{context_block}\n\nQuestion: {user_query}"})

    response = await openai_client.chat.completions.create(
        model=OPENAI_MODEL,
        messages=messages,
        temperature=0.3,
        max_tokens=1000,
    )
    return {
        "answer":        response.choices[0].message.content.strip(),
        "prompt_tokens": response.usage.prompt_tokens if response.usage else 0,
    }


async def _summarise_history(
    chat_history: List[Dict],
    existing_summary: Optional[str] = None,
) -> str:
    valid_msgs  = [m for m in chat_history if isinstance(m, dict) and "role" in m and "content" in m]
    turns_text  = "\n".join(f"{m['role'].upper()}: {m['content']}" for m in valid_msgs)
    prior_block = f"Prior summary:\n{existing_summary}\n\n" if existing_summary else ""
    response = await openai_client.chat.completions.create(
        model=OPENAI_MODEL,
        messages=[
            {
                "role":    "system",
                "content": (
                    "You are a conversation summariser. "
                    "Produce a concise factual summary (3-6 sentences) in Korean. "
                    "Preserve: topics discussed, card IDs mentioned, decisions made, user intent. "
                    "Plain text only — no headers, no bullets."
                ),
            },
            {"role": "user", "content": f"{prior_block}New turns to summarise:\n{turns_text}"},
        ],
        temperature=0,
        max_tokens=300,
    )
    return response.choices[0].message.content.strip()


async def _compress_history(
    chat_history: List[Dict],
    existing_summary: Optional[str] = None,
) -> tuple[List[Dict], str, bool]:
    if len(chat_history) <= SUMMARY_THRESHOLD:
        return chat_history, existing_summary or "", False

    turns_to_summarise = chat_history[:-RECENT_TURNS_KEEP]
    recent_turns       = chat_history[-RECENT_TURNS_KEEP:]
    new_summary        = await _summarise_history(turns_to_summarise, existing_summary)

    summary_msg = {"role": "system", "content": f"[Conversation summary so far]: {new_summary}"}
    return [summary_msg] + recent_turns, new_summary, True


async def _generate_recommend_message(user_query: str) -> str:
    """Generate a short, friendly intro message for card recommendations."""
    try:
        response = await openai_client.chat.completions.create(
            model=OPENAI_MODEL,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a friendly political information assistant. "
                        "Given the user's message, write ONE short sentence (15-30 characters) "
                        "in Korean that naturally introduces card recommendations. "
                        "Examples: '이런 카드는 어떤가요?', '추천할 만한 카드를 찾아봤어요!', '이 카드들이 도움이 될 것 같아요.' "
                        "Always respond in Korean only. Vary the phrasing based on context. "
                        "Reply with ONLY the sentence, no quotes."
                    ),
                },
                {"role": "user", "content": user_query},
            ],
            temperature=0.7,
            max_tokens=50,
        )
        return response.choices[0].message.content.strip()
    except Exception as exc:
        logger.warning("Failed to generate recommend message: %s", exc)
        return "이런 카드는 어떤가요?"


async def _classify_user_intent(
    user_query: str,
    card_context: str,
    daily_life_conversation_count: int,
) -> Dict[str, Any]:
    if daily_life_conversation_count >= 3:
        return {
            "intent": "recommend", "reply": "",
            "reason": "daily_life_conversation_count reached threshold (3).",
            "prompt_tokens": 0,
        }

    system_prompt = """You are an intent classifier and conversational assistant.

Given a user message and a card context, classify into one of:
1. "daily_life"   – casual small-talk unrelated to the card
2. "card_inquiry" – question or comment directly about the card content
3. "recommend"    – does not clearly fit either above

Respond ONLY with valid JSON (no markdown fences):
{
  "intent": "<daily_life|card_inquiry|recommend>",
  "reply": "<friendly reply if daily_life, else empty string>",
  "reason": "<one sentence explaining classification>"
}

If intent is daily_life, reply must not exceed 1,500 characters.
Always write the "reply" field in Korean."""

    response = await openai_client.chat.completions.create(
        model=OPENAI_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user",   "content": f"Card context:\n{card_context}\n\nUser message:\n{user_query}"},
        ],
        temperature=0,
    )
    raw    = response.choices[0].message.content.strip()
    tokens = response.usage.prompt_tokens

    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        parsed = {"intent": "card_inquiry", "reply": "", "reason": "Could not parse LLM response."}

    return {
        "intent":        parsed.get("intent", "card_inquiry"),
        "reply":         parsed.get("reply", ""),
        "reason":        parsed.get("reason", ""),
        "prompt_tokens": tokens,
    }


# ══════════════════════════════════════════════════════════════════════════════
#  Main entry point
# ══════════════════════════════════════════════════════════════════════════════

async def handle_chat_request(payload: Dict[str, Any], qdrant_client=None) -> Dict[str, Any]:
    """
    Core chatbot logic called by the API layer.

    Payload keys (required):  user_id, user_query
    Payload keys (optional):  card_id, chat_session_id, chat_history,
                              chat_summary, daily_life_conversation_count

    Returns a dict the caller must inspect and persist (chat_history,
    chat_summary, daily_life_conversation_count) back to MySQL.

    Raises:
        ChatBlockedError — profanity or biased query detected
    """
    user_id    = payload["user_id"]
    user_query = payload["user_query"]
    card_id    = payload.get("card_id")
    if card_id is not None:
        card_id = str(card_id)

    logger.info("━━━ [handle_chat_request] START | user_id=%s | card_id=%s | query='%s'",
                user_id, card_id, user_query[:60])

    # ── Profanity gate ────────────────────────────────────────────────────────
    profanity_result = profanity_check_tool(user_query)
    if profanity_result["is_profane"]:
        logger.warning("Profanity DETECTED (layer=%s): %s", profanity_result["layer"], profanity_result["reason"])
        raise ChatBlockedError(
            status_code=400,
            detail={
                "error":      "profanity_detected",
                "status":     "PROFANE",
                "reason":     profanity_result["reason"],
                "censored":   profanity_result["censored"],
                "layer":      profanity_result["layer"],
                "categories": profanity_result["categories"],
            },
        )

    # ── Bias gate ─────────────────────────────────────────────────────────────
    user_bias_result = check_content_bias(user_query, classifier)
    if user_bias_result.get("is_biased", False):
        logger.warning("User query BIAS DETECTED: %s", user_bias_result.get("reason", ""))
        raise ChatBlockedError(
            status_code=400,
            detail={
                "error":   "biased_query",
                "status":  "BIASED",
                "reason":  user_bias_result.get("reason", ""),
                "message": "특정 정당·후보·정책을 지지하거나 비방하는 답변하지 않습니다.",
            },
        )

    # ── Unpack session state ──────────────────────────────────────────────────
    chat_session_id               = payload.get("chat_session_id") or str(uuid.uuid4())
    chat_history                  = payload.get("chat_history") or []
    chat_summary                  = payload.get("chat_summary") or ""
    daily_life_conversation_count = payload.get("daily_life_conversation_count") or 0

    # ── Compress history ──────────────────────────────────────────────────────
    effective_history, updated_summary, was_compressed = await _compress_history(
        chat_history, chat_summary
    )
    if was_compressed:
        chat_history = chat_history[-RECENT_TURNS_KEEP:]
        chat_summary = updated_summary

    # ── Fetch card context ────────────────────────────────────────────────────
    card_context = ""
    if card_id:
        card_payload = _fetch_card_by_id(card_id, qdrant_client=qdrant_client)
        card_context = _build_card_context(card_payload)
        if not card_payload:
            logger.warning("card_id '%s' not found in Qdrant", card_id)

    # ── Classify intent ───────────────────────────────────────────────────────
    classification = await _classify_user_intent(
        user_query=user_query,
        card_context=card_context,
        daily_life_conversation_count=daily_life_conversation_count,
    )
    intent       = classification["intent"]
    total_tokens = classification["prompt_tokens"]
    logger.info("Intent → '%s'", intent)

    result: Dict[str, Any] = {
        "chat_session_id":               chat_session_id,
        "card_id":                       card_id,
        "routing":                       intent,
        "intent_reason":                 classification["reason"],
        "answer":                        None,
        "message":                       None,
        "recommendations":               None,
        "extra_context":                 None,
        "chat_history":                  chat_history,
        "chat_summary":                  chat_summary,
        "daily_life_conversation_count": daily_life_conversation_count,
        "history_was_compressed":        was_compressed,
        "model":                         OPENAI_MODEL,
        "prompt_tokens":                 total_tokens,
    }

    # ── Route ─────────────────────────────────────────────────────────────────
    if intent == "daily_life":
        updated_count = daily_life_conversation_count + 1
        if updated_count >= 3:
            rec_result      = recommend_cards_tool(user_query=user_query, exclude_card_id=card_id, top_k=3, qdrant_client=qdrant_client)
            recommended_ids = [r["card_id"] for r in rec_result["recommendations"]]
            rec_message     = await _generate_recommend_message(user_query)
            result.update({
                "routing":                       "recommend",
                "daily_life_conversation_count": 0,
                "recommendations":               recommended_ids,
                "message":                       rec_message,
            })
        else:
            result.update({
                "routing":                       "daily_life",
                "daily_life_conversation_count": updated_count,
                "answer":                        classification["reply"],
            })
        daily_life_conversation_count = result["daily_life_conversation_count"]

    elif intent == "recommend":
        rec_result      = recommend_cards_tool(user_query=user_query, exclude_card_id=card_id, top_k=3, qdrant_client=qdrant_client)
        recommended_ids = [r["card_id"] for r in rec_result["recommendations"]]
        rec_message     = await _generate_recommend_message(user_query)
        result.update({
            "routing":                       "recommend",
            "recommendations":               recommended_ids,
            "daily_life_conversation_count": 0,
            "message":                       rec_message,
        })

    else:  # card_inquiry
        extra_context = await _search_policy_docs(user_query, qdrant_client=qdrant_client)
        answer        = None
        for attempt in range(MAX_BIAS_RETRIES + 1):
            generation   = await generate_answer_tool(
                user_query=user_query,
                context=card_context,
                extra_context=extra_context or None,
                chat_history=effective_history,
            )
            total_tokens += generation["prompt_tokens"]
            candidate     = generation["answer"]

            bias_result = check_ai_bias(candidate, classifier)
            if not bias_result.get("is_biased", False):
                answer = candidate
                break
            logger.warning("Bias in LLM output (attempt %d/%d): %s",
                           attempt + 1, MAX_BIAS_RETRIES + 1, bias_result.get("reason", ""))
            if attempt == MAX_BIAS_RETRIES:
                answer = "죄송합니다. 현재 해당 질문에 대한 답변을 제공하기 어렵습니다. 다른 방법으로 문의해 주세요."
                logger.error("Max bias retries exhausted. Returning fallback.")

        result.update({
            "routing":       "card_inquiry",
            "answer":        answer,
            "extra_context": extra_context or None,
            "prompt_tokens": total_tokens,
        })

    # ── Append turn to history ────────────────────────────────────────────────
    chat_history.append({"role": "user",      "content": user_query})
    chat_history.append({"role": "assistant", "content": result.get("answer") or ""})
    result["chat_history"] = chat_history

    logger.info("━━━ [handle_chat_request] DONE | routing=%s | tokens=%s | history_len=%d",
                result.get("routing"), result.get("prompt_tokens"), len(chat_history))
    return result
