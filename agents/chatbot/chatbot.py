#!/usr/bin/env python
# coding: utf-8

# ## Cell 1: Confiuration & Environment 

# In[ ]:


import os
from pathlib import Path
import logging  # 1. Import the standard logging module
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

# 2. Configure the logger format and level
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__) # 3. Initialize the logger instance

load_dotenv()  # load .env file if present

# ── LLM (OpenAI — used for generation + bias/relevance judges only) ────────
OPENAI_API_KEY   = os.getenv('OPENAI_API_KEY')
OPENAI_MODEL     = os.getenv('OPENAI_MODEL', 'gpt-4o-mini')


# ── Embedding model (local HuggingFace — NOT OpenAI) ──────────────────────
EMBED_MODEL      = os.getenv('EMBED_MODEL', 'jhgan/ko-sroberta-multitask')

# ── Qdrant (local disk only — no server, no cloud) ─────────────────────────
QDRANT_PATH      = os.getenv('QDRANT_PATH', str(Path(__file__).resolve().parents[2] / 'qdrant_storage'))

# ── Agent settings ─────────────────────────────────────────────────────────
MAX_BIAS_RETRIES = 2          # max regeneration attempts on bias detection
TOP_K_RAG        = 5          # top-k chunks retrieved per query
TOP_K_RECOMMEND  = 3          # top-k card recommendations

print('✅ Configuration loaded')
print(f'   LLM model  : {OPENAI_MODEL}')
print(f'   Embed model: {EMBED_MODEL}  ← local HuggingFace (768-dim)')
print(f'   Qdrant path: {QDRANT_PATH}  ← local disk (bills/cards/news/policies)')

# ── Qdrant Path & Collection Verification ──────────────────────────────────
REQUIRED_COLLECTIONS = {'hate_speech', 'cards', 'policity_docs'}

# 1. Verify the root Qdrant storage directory exists
if not os.path.isdir(QDRANT_PATH):
    raise FileNotFoundError(f"❌ Qdrant storage path not found at: {os.path.abspath(QDRANT_PATH)}")

# 2. Check for the internal 'collection' directory structure
# Local Qdrant disk storage typically organizes collections under 'collections' or 'collection'
collections_dir = os.path.join(QDRANT_PATH, 'collections')

# Fallback in case your specific setup named the folder literally 'collection'
# if not os.path.exists(collections_dir):
#     collections_dir = os.path.join(QDRANT_PATH, 'collection')

if not os.path.isdir(collections_dir):
    raise FileNotFoundError(f"❌ Qdrant collection folder missing inside: {QDRANT_PATH}")

# 3. Identify which expected collections are actually present
existing_collections = set(os.listdir(collections_dir))
missing_collections = REQUIRED_COLLECTIONS - existing_collections

if missing_collections:
    raise FileNotFoundError(
        f"❌ Missing required Qdrant collections: {list(missing_collections)}\n"
        f"   Found in '{collections_dir}': {list(existing_collections)}"
    )# ── Load embedding model once at startup (heavy — ~500ms) ────────────────────
logger.info("Loading embedding model: %s", EMBED_MODEL)
_model = SentenceTransformer(EMBED_MODEL)
logger.info("Embedding model loaded ✅")

print("✅ Qdrant storage path and all required collections verified successfully!")


# ── Load embedding model once at startup (heavy — ~500ms) ────────────────────
logger.info("Loading embedding model: %s", EMBED_MODEL)
_model = SentenceTransformer(EMBED_MODEL)
logger.info("Embedding model loaded ✅")


# ## fastapi

# In[ ]:


"""
FastAPI wrapper — Cell 3: Card Recommendations
===============================================
POST /recommendations

Wraps new_chat_card_recommendations() so it can be called over HTTP
from the Django server (or any client) after resolving user interests.
"""

import logging
import traceback
from typing import Dict, List, Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Card Recommendations API")


# ── Request / Response schemas ────────────────────────────────────────────

class RecommendationRequest(BaseModel):
    """Fields forwarded from the Django server after resolving user interests."""
    user_id: int
    target_categories: List[str]          # e.g. ["거주", "일자리"]
    last_20_msgs: Optional[str] = None    # serialised recent chat for hybrid search


class CardHit(BaseModel):
    id: str
    score: Optional[float] = None
    title: Optional[str] = None
    payload: Optional[Dict] = None


class RecommendationResponse(BaseModel):
    user_id: int
    results: List[CardHit]
    total: int


# ── Global exception handler ──────────────────────────────────────────────

@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    tb = traceback.format_exc()
    logger.error("Unhandled exception:\n%s", tb)
    return JSONResponse(
        status_code=500,
        content={"detail": str(exc), "traceback": tb},
    )


# ── Endpoint ──────────────────────────────────────────────────────────────

@app.post("/recommendations", response_model=RecommendationResponse)
async def get_recommendations(req: RecommendationRequest):
    """
    Called by Django after resolving user_interests → category names.

    Flow:
        Django  →  POST /recommendations  →  LLM server (this)
                                          ↓
                   returns card_ids  ←  Qdrant cards collection
        Django  →  fetches card details from AWS RDS MySQL
    """
    logger.info(
        "Recommendation request | user_id=%s | categories=%s | has_msgs=%s",
        req.user_id, req.target_categories, bool(req.last_20_msgs),
    )
    try:
        raw = new_chat_card_recommendations(
            target_categories=req.target_categories,
            last_20_msgs=req.last_20_msgs,
        )
        hits = [
            CardHit(
                id=str(point.id),
                score=getattr(point, "score", None),
                title=point.payload.get("title") if point.payload else None,
                payload=point.payload,
            )
            for point in raw["results"]
        ]
        return RecommendationResponse(
            user_id=req.user_id,
            results=hits,
            total=len(hits),
        )
    except Exception as e:
        tb = traceback.format_exc()
        logger.error("Error in /recommendations:\n%s", tb)
        raise HTTPException(status_code=500, detail={"error": str(e), "traceback": tb})


# ## Cell 2: Profanity Check

# In[2]:


#  Layer 4 : GPT-4o-Mini Verification

import os
from pydantic import BaseModel, Field
from openai import OpenAI
import re
import json
import unicodedata
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

# Sync client used only by _llm_profanity_check (must stay sync — called from sync context)
_sync_openai_client = OpenAI()

# 1. Define the exact response structure we want the model to return
class LLMModerationResponse(BaseModel):
    is_profane: bool = Field(description="True if text contains profanity, slurs, targeted hate, or extreme toxicity.")
    reason: str = Field(description="A concise reason why the text was flagged, or 'No profanity found' if clean.")
    censored: str = Field(description="The original text, but with the specific offensive words replaced by asterisks. If clean, output original text.")
    category: str = Field(description="Must choose exactly one: 'none', 'general', 'sexual', 'belittle', 'political', 'regional', 'group_stigma', 'threat'.")

def _llm_profanity_check(text: str) -> Dict[str, Any]:
    """
    Final defense layer using gpt-4o-mini to inspect implicit and context-based 
    Korean and English toxicity that bypassed keyword/regex filters.
    """
    try:
        system_prompt = (
            "You are a strict, highly accurate content moderation engine specializing in Korean "
            "and English text, focusing heavily on modern Korean digital communication nuances.\n\n"
            "Analyze the text for:\n"
            "1. Standard profanity, vulgarity, or sexual explicit language.\n"
            "2. Implicit insults, passive-aggressive belittling, or mocking targeting specific individuals.\n"
            "3. Modern Korean political slurs, community-specific hate speech (Ilbe, Megalia, Femco terminologies), "
            "and subtle regional discrimination.\n"
            "4. Coded threat expressions or incitement to physical harm.\n\n"
            "Be vigilant of visual bypasses (e.g., separating syllables with dots/spaces like '씨.발' or 'ㄴㄱㅁ').\n"
            "If the text is clean, mark is_profane as false."
        )

        # Using beta structured outputs to guarantee schema alignment
        completion = _sync_openai_client.beta.chat.completions.parse(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Analyze this text: {text}"}
            ],
            response_format=LLMModerationResponse,
            temperature=0.0, # Zero temperature keeps evaluations deterministic
            timeout=4.0      # Hard limit to prevent cascading app latency
        )
        
        parsed_res = completion.choices[0].message.parsed
        if parsed_res:
            return {
                "is_profane": parsed_res.is_profane,
                "reason": parsed_res.reason,
                "censored": parsed_res.censored,
                "category": parsed_res.category
            }
    except Exception as exc:
        # Fail-silent/log path: Don't crash user workflow if API times out or drops
        print(f"⚠️ LLM Layer execution failed or timed out: {exc}")
        
    return {"is_profane": False, "reason": "No profanity found", "censored": text, "category": "none"}





# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  profanity_check_tool  –  Korean-first, English fallback               ║
# ║  Layer 0 : political/regional/group dict  (Code 1)                     ║
# ║  Layer 1 : korcen          (Korean Jamo-aware keyword filter)          ║
# ║  Layer 2 : static word list (hlog2e/bad_word_list raw JSON fallback)   ║
# ║  Layer 3 : better_profanity (English)                                  ║
# ╚══════════════════════════════════════════════════════════════════════════╝

# ── [Code 1] Political / regional dictionaries ─────────────────────────────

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

CONTEXT_PATTERNS: list[tuple[str, str]] = [
    (r"수박",   _POLITICAL_CTX),
    (r"그분",   r"(범죄|비리|의혹|몸통|배후|주범)"),
    (r"몸통",   r"(대통령|의원|후보|정치)"),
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

# Pre-compile suffix regexes once at import time
_COMPILED_SUFFIX = [re.compile(p) for p in SUFFIX_PATTERNS]
_COMPILED_CONTEXT = [
    (re.compile(kw), re.compile(ctx))
    for kw, ctx in CONTEXT_PATTERNS
]


def _political_check(text: str) -> Optional[str]:
    lower = text.lower()

    # 1. Exact-word lists
    for word in POLITICAL_SLURS:
        if word in lower:
            return f'political slur: "{word}"'  # Fixed quotes
    for word in GROUP_STIGMA:
        if word in lower:
            return f'group stigma: "{word}"'     # Fixed quotes
    for word in REGIONAL_SLURS:
        if word in lower:
            return f'regional slur: "{word}"'    # Fixed quotes
    for word in THREAT_WORDS:
        if word in lower:
            return f'threat expression: "{word}"' # Fixed quotes

    # 2. Suffix patterns
    if not any(wl in lower for wl in FALSE_POSITIVE_WHITELIST):
        for pattern in _COMPILED_SUFFIX:
            m = pattern.search(text)
            if m:
                return f'hate suffix pattern: "{m.group()}"' # Fixed quotes

    # 3. Context-dependent patterns
    for kw_re, ctx_re in _COMPILED_CONTEXT:
        if kw_re.search(text) and ctx_re.search(text):
            return f'context pattern match: "{kw_re.pattern}" + political context'

    return None


def _censor_political(text: str, matched_word: str) -> str:
    """Replace the matched word with asterisks."""
    return text.replace(matched_word, "*" * len(matched_word))


# ── korcen ─────────────────────────────────────────────────────────────────
try:
    from korcen import korcen as _korcen
    _KORCEN_AVAILABLE = True
except ImportError:
    _KORCEN_AVAILABLE = False
    print("⚠️  korcen not installed — Layer 1 disabled. Run: pip install korcen")

# ── better_profanity ────────────────────────────────────────────────────────
from better_profanity import profanity as _bp
_bp.load_censor_words()

# ── static Korean wordlist ──────────────────────────────────────────────────
_KO_STATIC_WORDS: set = set()

def _load_static_korean_wordlist() -> None:
    # FIX: Pointing to the actual root-level 'word_list.json' file
    url = (
        "https://raw.githubusercontent.com/hlog2e/bad_word_list"
        "/master/word_list.json"
    )
    # Always include these regardless of whether the remote fetch succeeds
    _KO_STATIC_WORDS.update(["씨발", "개새끼", "좆같은", "병신", "존나", "개씨발", "씨발놈", "씨발년"])
    try:
        # A simple User-Agent header keeps GitHub's raw API happy and prevents blocking
        req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8"))

            # The repository structure is a direct JSON Array (list) of strings
            words = data if isinstance(data, list) else data.get("badWordList", [])
            _KO_STATIC_WORDS.update(w.strip() for w in words if w.strip())

        print(f"✅ Static Korean word list loaded: {len(_KO_STATIC_WORDS)} entries")
    except Exception as exc:
        print(f"⚠️  Could not fetch Korean word list ({exc}). Using local fallback seed.")
        
_load_static_korean_wordlist()


# ── helpers ─────────────────────────────────────────────────────────────────

def _contains_hangul(text: str) -> bool:
    return any(
        '\uAC00' <= ch <= '\uD7A3'
        or '\u1100' <= ch <= '\u11FF'
        or '\u3130' <= ch <= '\u318F'
        for ch in text
    )

def _static_ko_check(text: str) -> Optional[str]:
    lower = text.lower()
    for word in _KO_STATIC_WORDS:
        if word in lower:
            return word
    return None

def _censor_ko(text: str, found_word: str) -> str:
    return text.replace(found_word, '*' * len(found_word))


# ── main tool ────────────────────────────────────────────────────────────────

def profanity_check_tool(text: str) -> Dict[str, Any]:
    """
    Detects profanity / hate-speech in user input.

    Layers:
      0 – Political/regional/group slur dictionary + regex (Code 1)
      1 – korcen  (Korean Jamo-aware)
      2 – Static Korean word list (hlog2e/bad_word_list)
      3 – better_profanity (English / mixed)

    Returns:
        dict:
            is_profane  (bool)
            censored    (str)
            reason      (str)
            status      (str)  – 'PROFANE' | 'CLEAN'
            layer       (str)  – which layer fired, or 'none'
            categories  (dict) – {general, sexual, belittle, political, regional,
                                   group_stigma, threat} booleans
    """
    is_profane = False
    censored   = text
    reason     = 'No profanity found'
    status     = 'CLEAN'
    layer      = 'none'
    categories: Dict[str, bool] = {
        'general':     False,
        'sexual':      False,
        'belittle':    False,
        'political':   False,
        'regional':    False,
        'group_stigma': False,
        'threat':      False,
    }

    # ── Layer 0 : political / regional dict ───────────────────────────────
    pol_reason = _political_check(text)
    if pol_reason:
        is_profane = True
        reason     = f'Political/regional hate detected (dict): {pol_reason}'
        layer      = 'political_dict'
        status     = 'PROFANE'
        # Tag category more precisely
        if 'slur' in pol_reason:
            categories['political'] = True
        elif 'regional' in pol_reason:
            categories['regional'] = True
        elif 'group' in pol_reason:
            categories['group_stigma'] = True
        elif 'threat' in pol_reason:
            categories['threat'] = True
        else:
            categories['political'] = True
        # Best-effort censor: replace the extracted word token
        raw_word = pol_reason.split('"')[1] if '"' in pol_reason else ''
        censored = _censor_political(text, raw_word) if raw_word else text

    # ── Layer 1 : korcen ──────────────────────────────────────────────────
    if not is_profane and _KORCEN_AVAILABLE and _contains_hangul(text):
        cat_general  = _korcen.general(text)
        cat_sexual   = _korcen.sexual(text)
        cat_belittle = _korcen.belittle(text)
        categories.update({'general': cat_general, 'sexual': cat_sexual, 'belittle': cat_belittle})
        if any([cat_general, cat_sexual, cat_belittle]):
            is_profane = True
            fired      = [k for k in ('general', 'sexual', 'belittle') if categories[k]]
            reason     = f'Korean profanity detected (korcen): {", ".join(fired)}'
            layer      = 'korcen'
            censored   = _korcen.highlight_profanity(text, highlight_char='*')
            status     = 'PROFANE'

    # ── Layer 2 : static Korean word list ─────────────────────────────────
    if not is_profane and _KO_STATIC_WORDS and _contains_hangul(text):
        matched = _static_ko_check(text)
        if matched:
            is_profane = True
            reason     = f'Korean profanity detected (static list): "{matched}"'
            layer      = 'static_wordlist'
            censored   = _censor_ko(text, matched)
            status     = 'PROFANE'

    # ── Layer 3 : better_profanity ────────────────────────────────────────
    if not is_profane:
        if _bp.contains_profanity(text):
            is_profane = True
            reason     = 'Profanity detected (English filter)'
            layer      = 'better_profanity'
            censored   = _bp.censor(text)
            status     = 'PROFANE'

    # ── Layer 4 : GPT-4o-Mini Verification ───────────────────────────────
    if not is_profane:
        llm_result = _llm_profanity_check(text)
        if llm_result['is_profane']:
            is_profane = True
            reason     = f"Flagged by AI Verification: {llm_result['reason']}"
            layer      = 'gpt_4o_mini'
            censored   = llm_result['censored']
            status     = 'PROFANE'

            cat_name = llm_result['category']
            if cat_name in categories:
                categories[cat_name] = True
            else:
                categories['general'] = True

    return {
        'is_profane': is_profane,
        'censored':   censored,
        'reason':     reason,
        'status':     status,
        'layer':      layer,
        'categories': categories,
    }


# In[3]:


# ── Quick tests (notebook only — disabled for server) ─────────────────────────
# _TEST_CASES = [...]
# for label, sample in _TEST_CASES: ...


# ## Cell 3: User's New/First Chat Card Recommendations 
# {
#     categories: ["거주", "일자리"],
#     user_id: 1,
# }
# 1) Django server: user_id, find categories.names through user_interests, return categories (string of words)
# 2) LLM server Fast API: categories (string of words) search through cards collection and return card_ids
# 3) Django server: get cards via card_ids from AWS RDS myslq (save to chat_messages, chat_msg_cards)

# In[4]:


import os
from pathlib import Path
from typing import Dict, Any, List, Optional
from qdrant_client import QdrantClient, models
from sentence_transformers import SentenceTransformer

def new_chat_card_recommendations(
    target_categories: List[str],
    last_20_msgs: Optional[str] = None
) -> Dict[str, Any]:
    
    print(f"{target_categories=}")
    print(f"{last_20_msgs}")

    # CRITICAL CHECK: Verify if data exists
    qdrant_path_obj = Path(QDRANT_PATH)
    expected_collections_dir = qdrant_path_obj / "collections"  #  Works perfectly!

    if not expected_collections_dir.exists():
        print(f"❌ WARNING: Your existing collections folder was NOT found at: {expected_collections_dir}")
    else:
        print(f"✅ Found existing data directory at: {expected_collections_dir}")

    TOP_K_RECOMMEND = int(os.getenv('TOP_K_RECOMMEND', '3'))

    # Clean up any existing client connections
    if 'client' in locals() or 'client' in globals():
        try: client.close()
        except: pass

    client = QdrantClient(path=str(QDRANT_PATH))
    COLLECTION_NAME = "cards"

    # Inspect the collection
    collection_info = client.get_collection(collection_name=COLLECTION_NAME)
    print(f"🔹 Total vectors in collection: {collection_info.points_count}")
    print(f"🔹 Vector configuration: {collection_info.config.params.vectors}")

    scroll_results, _ = client.scroll(collection_name=COLLECTION_NAME, limit=1)
    if scroll_results:
        print(f"🔹 Sample Payload structure: {scroll_results[0].payload}")
    else:
        print("❌ The collection exists, but it contains ZERO documents!")

    # Model Init & Vector Generation
    model = SentenceTransformer(EMBED_MODEL)

    # Build category filter conditions (always applied)
    category_conditions = [
        models.FieldCondition(
            key="content",
            match=models.MatchText(text=category)
        )
        for category in target_categories
    ]

    try:
        if last_20_msgs:
            # Encode last_20_msgs as the semantic query vector
            query_vector = model.encode(last_20_msgs).tolist()

            # Hybrid search: semantic vector from last_20_msgs + category filter
            search_results = client.query_points(
                collection_name=COLLECTION_NAME,
                query=query_vector,
                query_filter=models.Filter(
                    should=category_conditions
                ),
                limit=TOP_K_RECOMMEND,
                with_payload=True
            ).points

        else:
            # No message context — search purely by category filter, no vector
            search_results = client.scroll(
                collection_name=COLLECTION_NAME,
                scroll_filter=models.Filter(
                    should=category_conditions
                ),
                limit=TOP_K_RECOMMEND,
                with_payload=True
            )[0]  # scroll returns (points, next_page_offset)

        # Output results
        print(f"\n--- Top {TOP_K_RECOMMEND} Results ---")
        for i, hit in enumerate(search_results, start=1):
            score = getattr(hit, 'score', 'N/A')
            score_str = f"{score:.4f}" if isinstance(score, float) else score
            print(f"[{i}] Score: {score_str} | ID: {hit.id} | Title: {hit.payload.get('title')}")

        return {"results": search_results}

    except ValueError as e:
        print(f"❌ Error: Could not find the collection '{COLLECTION_NAME}' inside {expected_collections_dir}")
        raise e

    except Exception as e:
        print(f"❌ Error during query: {e}")
        raise e

    finally:
        client.close()


# In[5]:


# test code — notebook only, disabled for server use
# new_chat_card_recommendations tests were here


# ## Cell 4: bias check

# In[ ]:


# Import the functions and the classifier class
from agents.bias_check import BiasClassifier, check_content_bias, check_ai_bias, check_user_topic

# 1. Initialize the classifier (Do this once)
classifier = BiasClassifier()

# content_result = check_content_bias(user_query, classifier)  # test snippet — not for module-level execution


# ## Cell 5: Intent Routing
# 1) daily life conversation 
# 2) question or comment about the card  content 
# 3) if none of these above or the daily life conversation count is 3 (daily life conversation count is state).  
# ----------------------------------------------------------------------
# 1) LLM (opan ai model) replies to daily life conversation  add +1 to the dailylife_conversation_count 
# if 
# 2)  LLM answers to the user_query with the card_context retrieved by searching by card_id in card collection and also extra_context by searching user_query in policity_docs collection
# 3) card recommendation 
# 
# - if request parameter data daily life conversation count is 3, then route to option 3) card recommendation.

# ### Visual

# In[6]:


from IPython.display import Image, display
import graphviz

dot = graphviz.Digraph(
    name="card_relevance_and_answer_tool",
    comment="RAG Intent Routing Pipeline",
    format="png",
)

# ── Global graph style ───────────────────────────────────────────────────────
dot.attr(
    bgcolor="#0f1117",
    fontname="Courier New",
    fontcolor="#f0f0f0",
    rankdir="TB",
    splines="polyline",    # polyline keeps xlabels visible (ortho drops them)
    nodesep="0.7",
    ranksep="0.8",
    pad="0.5",
    dpi="180",
)
dot.attr("node", fontname="Courier New", fontcolor="#f0f0f0", fontsize="10",
         style="filled,rounded", penwidth="1.8")
dot.attr("edge", fontname="Courier New", fontcolor="#d0d0a0", fontsize="9",
         color="#606070", penwidth="1.5", arrowsize="0.85")

# ════════════════════════════════════════════════════════════════════════════
#  NODES
# ════════════════════════════════════════════════════════════════════════════

# Entry
dot.node("entry",
    "card_relevance_and_answer_tool()\n"
    "card_id · user_query · chat_history\n"
    "collection_name · daily_life_conversation_count",
    shape="rectangle", fillcolor="#1e3a5f", color="#4a9eff", fontsize="9")

# Step 1
dot.node("fetch",
    "[1] Fetch card payload\n"
    "qdrant.retrieve( collection_name, card_id )",
    shape="rectangle", fillcolor="#1a3d2e", color="#4aff91")

# Threshold guard
dot.node("threshold",
    "daily_life_count\n>= 3 ?",
    shape="diamond", fillcolor="#4a3000", color="#ffb347", fontsize="10")

# Step 2 – classify
dot.node("classify",
    "[2] _classify_user_intent()\n"
    "LLM -> { intent, reply, reason }",
    shape="rectangle", fillcolor="#1a3d2e", color="#4aff91")

# Intent router
dot.node("router",
    "intent ?",
    shape="diamond", fillcolor="#4a3000", color="#ffb347", fontsize="11")

# ── Route 1: daily_life (purple) ─────────────────────────────────────────────
dot.node("inc_count",
    "[3a] updated_count = count + 1",
    shape="rectangle", fillcolor="#2d1b4e", color="#b47aff")

dot.node("count_check",
    "updated_count\n>= 3 ?",
    shape="diamond", fillcolor="#4a3000", color="#ffb347", fontsize="10")

dot.node("ret_daily",
    "[4a] Return conversational reply\n"
    "routing = daily_life\n"
    "count += 1",
    shape="rectangle", fillcolor="#1a1a2e", color="#b47aff")

# ── Route 3: recommend (red) ─────────────────────────────────────────────────
dot.node("rec_tool",
    "[4c] recommend_cards_tool()\n"
    "exclude card_id · top_k = 3",
    shape="rectangle", fillcolor="#3d1a1a", color="#ff6b6b")

dot.node("ret_rec",
    "[5c] Return recommendations\n"
    "routing = recommend\n"
    "recommendations = [ card_id x3 ]",
    shape="rectangle", fillcolor="#1a1a2e", color="#ff6b6b")

# ── Route 2: card_inquiry (green) ────────────────────────────────────────────
dot.node("policy_search",
    "[3b] Search policy_docs\n"
    "qdrant.search( policy_docs, embed(query), limit=5 )",
    shape="rectangle", fillcolor="#1a2e1a", color="#4aff91")

dot.node("gen_answer",
    "[4b] generate_answer_tool()\n"
    "context = card_context\n"
    "extra_context = policy_hits",
    shape="rectangle", fillcolor="#1a2e1a", color="#4aff91")

dot.node("ret_answer",
    "[5b] Return grounded answer\n"
    "routing = card_inquiry\n"
    "answer · context · extra_context",
    shape="rectangle", fillcolor="#1a1a2e", color="#4aff91")

# ════════════════════════════════════════════════════════════════════════════
#  EDGES  (use xlabel= so labels render with polyline splines)
# ════════════════════════════════════════════════════════════════════════════

dot.edge("entry",         "fetch",          color="#4a9eff")
dot.edge("fetch",         "threshold",      color="#4aff91")
dot.edge("threshold",     "classify",       xlabel="No ",           color="#4aff91")
dot.edge("threshold",     "rec_tool",       xlabel="Yes\n(force)",  color="#ffb347")
dot.edge("classify",      "router",         color="#4aff91")
dot.edge("router",        "inc_count",      xlabel="daily_life ",   color="#b47aff")
dot.edge("router",        "rec_tool",       xlabel="recommend ",    color="#ff6b6b")
dot.edge("router",        "policy_search",  xlabel="card_inquiry ", color="#4aff91")
dot.edge("inc_count",     "count_check",    color="#b47aff")
dot.edge("count_check",   "ret_daily",      xlabel="No ",           color="#b47aff")
dot.edge("count_check",   "rec_tool",       xlabel="Yes",           color="#ffb347")
dot.edge("rec_tool",      "ret_rec",        color="#ff6b6b")
dot.edge("policy_search", "gen_answer",     color="#4aff91")
dot.edge("gen_answer",    "ret_answer",     color="#4aff91")

# ════════════════════════════════════════════════════════════════════════════
#  LEGEND
# ════════════════════════════════════════════════════════════════════════════
with dot.subgraph(name="cluster_legend") as lg:
    lg.attr(label="Legend", fontcolor="#a0a0b0", fontname="Courier New", fontsize="9",
            color="#303040", style="filled", fillcolor="#13131d", margin="10")
    lg.node("l_entry",    "Entry / Parameters",    shape="rectangle", fillcolor="#1e3a5f", color="#4a9eff", fontsize="8")
    lg.node("l_process",  "Process Step",           shape="rectangle", fillcolor="#1a3d2e", color="#4aff91", fontsize="8")
    lg.node("l_decision", "Decision",               shape="diamond",   fillcolor="#4a3000", color="#ffb347", fontsize="8")
    lg.node("l_route1",   "Route 1  daily_life",   shape="rectangle", fillcolor="#2d1b4e", color="#b47aff", fontsize="8")
    lg.node("l_route2",   "Route 2  card_inquiry", shape="rectangle", fillcolor="#1a2e1a", color="#4aff91", fontsize="8")
    lg.node("l_route3",   "Route 3  recommend",    shape="rectangle", fillcolor="#3d1a1a", color="#ff6b6b", fontsize="8")
    lg.node("l_terminal", "Terminal / Return",      shape="rectangle", fillcolor="#1a1a2e", color="#7a9eff", fontsize="8")
    for a, b in [("l_entry","l_process"), ("l_process","l_decision"),
                 ("l_decision","l_route1"), ("l_route1","l_route2"),
                 ("l_route2","l_route3"),   ("l_route3","l_terminal")]:
        lg.edge(a, b, style="invis")

# ── Render & display (notebook only — disabled for server) ───────────────────
# output_path = dot.render("rag_pipeline_graphviz", cleanup=True)
# display(Image(output_path))
# print(f"✅  Saved -> {output_path}")


# ### Main Logic

# In[ ]:


"""
Core chatbot logic — called by the FastAPI layer.

Session state (chat_history, chat_summary, daily_life_conversation_count)
is passed in through the request payload and returned in the response.
The caller (FastAPI route / frontend) owns persistence.

Card data is retrieved from Qdrant by filtering on card_id metadata.
"""

import json
import logging
import uuid
from typing import Any, Dict, List, Optional
import os
from openai import AsyncOpenAI
from qdrant_client.http.models import Filter, FieldCondition, MatchValue
from dotenv import load_dotenv

logger = logging.getLogger(__name__)

load_dotenv()  
# ── Config ────────────────────────────────────────────────────────────────────
OPENAI_MODEL = "gpt-4o-mini"
RECENT_TURNS_KEEP = int(os.getenv('RECENT_TURNS_KEEP') or 4)
SUMMARY_THRESHOLD = int(os.getenv('SUMMARY_THRESHOLD') or 10)

openai_client = AsyncOpenAI()           # reads OPENAI_API_KEY from env

def get_qdrant_client() -> QdrantClient:
    return QdrantClient(path=str(QDRANT_PATH))

def embed(text: str) -> List[float]:
    return _model.encode(text).tolist()

def recommend_cards_tool(
    user_query: str,
    exclude_card_id: Optional[str],
    top_k: int = 3,
) -> Dict:
    """Semantic search over the cards collection, excluding the current card."""
    logger.info("[recommend_cards_tool] query='%s' | exclude=%s | top_k=%d", user_query[:60], exclude_card_id, top_k)
    qdrant     = get_qdrant_client()
    query_vec  = embed(user_query)

    must_not = []
    if exclude_card_id:
        must_not.append(FieldCondition(key="card_id", match=MatchValue(value=exclude_card_id)))

    hits = qdrant.query_points(
        collection_name="cards",
        query=query_vec,
        query_filter=Filter(must_not=must_not) if must_not else None,
        limit=top_k,
        with_payload=True,
    ).points
    recommendations = [
        {"card_id": str(h.payload.get("card_id", h.id)), "score": h.score}
        for h in hits
    ]
    logger.info("[recommend_cards_tool] Found %d recommendations: %s", len(recommendations), [r["card_id"] for r in recommendations])
    return {"recommendations": recommendations}

async def generate_answer_tool(
    user_query: str,
    context: str,
    extra_context: Optional[str],
    chat_history: List[Dict],
) -> Dict:
    system_content = (
        "You are a helpful political information assistant. "
        "Answer the user's question using the provided card context and policy documents. "
        "Be factual, balanced, and concise. Respond in the same language as the user."
    )
    context_block = f"Card context:\n{context}"
    if extra_context:
        context_block += f"\n\nRelated policy documents:\n{extra_context}"

    messages = [{"role": "system", "content": system_content}]
    messages += chat_history
    messages.append({"role": "user", "content": f"{context_block}\n\nQuestion: {user_query}"})

    response = await openai_client.chat.completions.create(
        model=OPENAI_MODEL,
        messages=messages,
        temperature=0.3,
        max_tokens=800,
    )
    return {
        "answer": response.choices[0].message.content.strip(),
        "prompt_tokens": response.usage.prompt_tokens if response.usage else 0,
    }

# ── History compression ───────────────────────────────────────────────────────

async def _summarise_history(
    chat_history: List[Dict],
    existing_summary: Optional[str] = None,
) -> str:
    """LLM-based compression of old turns, folding in any prior summary."""
    turns_text  = "\n".join(f"{m['role'].upper()}: {m['content']}" for m in chat_history)
    prior_block = f"Prior summary:\n{existing_summary}\n\n" if existing_summary else ""

    response = await openai_client.chat.completions.create(
        model=OPENAI_MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a conversation summariser. "
                    "Produce a concise factual summary (3-6 sentences). "
                    "Preserve: topics discussed, card IDs mentioned, decisions made, user intent. "
                    "Plain text only — no headers, no bullets."
                ),
            },
            {
                "role": "user",
                "content": f"{prior_block}New turns to summarise:\n{turns_text}",
            },
        ],
        temperature=0,
        max_tokens=300,
    )
    return response.choices[0].message.content.strip()


async def _compress_history(
    chat_history: List[Dict],
    existing_summary: Optional[str] = None,
) -> tuple[List[Dict], str, bool]:
    """
    If history is too long, summarise old turns and return a compressed list.

    Returns:
        (effective_history, updated_summary, was_compressed)
    """
    if len(chat_history) <= SUMMARY_THRESHOLD:
        return chat_history, existing_summary or "", False

    turns_to_summarise = chat_history[:-RECENT_TURNS_KEEP]
    recent_turns       = chat_history[-RECENT_TURNS_KEEP:]
    new_summary        = await _summarise_history(turns_to_summarise, existing_summary)

    summary_system_msg = {
        "role":    "system",
        "content": f"[Conversation summary so far]: {new_summary}",
    }
    return [summary_system_msg] + recent_turns, new_summary, True


# ── Qdrant helpers ────────────────────────────────────────────────────────────

def _build_card_context(payload: Dict) -> str:
    """Convert a card payload dict into a readable string for the LLM."""
    return "\n".join(
        f"{k}: {v}"
        for k, v in payload.items()
        if isinstance(v, str) and v.strip()
    )


def _fetch_card_by_id(card_id: str, collection_name: str = "cards") -> Dict:
    """
    Fetch a card from Qdrant by filtering on the card_id metadata field.
    Returns the payload dict of the first match, or {} if not found.

    Qdrant filter targets the 'card_id' field inside each point's payload,
    so card_id does NOT need to match the Qdrant point UUID.
    """
    logger.info("[_fetch_card_by_id] Fetching card_id='%s' from collection='%s'", card_id, collection_name)
    qdrant = get_qdrant_client()
    results = qdrant.scroll(
        collection_name=collection_name,
        scroll_filter=Filter(
            must=[
                FieldCondition(
                    key="card_id",              # metadata field in payload
                    match=MatchValue(value=card_id),
                )
            ]
        ),
        limit=1,
        with_payload=True,
        with_vectors=False,                     # no need for vectors here
    )
    points = results[0]                         # scroll() returns (points, next_offset)
    found = bool(points)
    logger.info("[_fetch_card_by_id] Result: %s", "found payload" if found else "NOT FOUND (empty payload)")
    return points[0].payload if points else {}


async def _search_policy_docs(user_query: str, top_k: int = 5) -> str:
    """Search the policy_docs Qdrant collection and return formatted hits."""
    logger.info("[_search_policy_docs] Searching policy_docs | query='%s' | top_k=%d", user_query[:60], top_k)
    qdrant    = get_qdrant_client()
    query_vec = embed(user_query)
    try:
        hits = qdrant.query_points(
            collection_name="policy_docs",
            query=query_vec,
            limit=top_k,
            with_payload=True,
        ).points
        lines = []
        for i, h in enumerate(hits, 1):
            payload_text = " | ".join(
                f"{k}: {v}"
                for k, v in h.payload.items()
                if isinstance(v, str) and v.strip()
            )
            lines.append(f"[{i}] (policy_docs, score={h.score:.4f}) {payload_text}")
        logger.info("[_search_policy_docs] Found %d hits", len(hits))
        return "\n".join(lines)
    except Exception:
        logger.warning("[_search_policy_docs] Search failed, returning empty context")
        return ""


# ── Intent classification ─────────────────────────────────────────────────────

async def _classify_user_intent(
    user_query: str,
    card_context: str,
    daily_life_conversation_count: int,
) -> Dict[str, Any]:
    """Returns { intent, reply, reason, prompt_tokens }."""
    logger.info("[_classify_user_intent] Classifying | daily_life_count=%d | query='%s'", daily_life_conversation_count, user_query[:60])
    if daily_life_conversation_count >= 3:
        logger.info("[_classify_user_intent] → FORCED intent=recommend (daily_life_count >= 3)")
        return {
            "intent":        "recommend",
            "reply":         "",
            "reason":        "daily_life_conversation_count reached threshold (3).",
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
}"""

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

    result_intent = parsed.get("intent", "card_inquiry")
    logger.info("[_classify_user_intent] → intent=%s | reason='%s'", result_intent, parsed.get("reason", "")[:80])
    return {
        "intent":        result_intent,
        "reply":         parsed.get("reply", ""),
        "reason":        parsed.get("reason", ""),
        "prompt_tokens": tokens,
    }


# ── Main entry point called by FastAPI ───────────────────────────────────────

async def handle_chat_request(payload: Dict[str, Any]) -> Dict[str, Any]:
    """
    Called by POST /chat.

    The caller is responsible for all persistence (MySQL or otherwise).
    Session state is passed IN via payload and returned OUT in the response
    so the caller can save it.

    Payload keys
    ────────────
    Required:
        user_id          (str)        – identifies the user
        user_query       (str)        – the user's message this turn

    Optional:
        card_id          (str|None)   – used to filter cards in Qdrant by metadata
        chat_session_id  (str|None)   – auto-generated if absent
        chat_history     (list)       – prior turns [{role, content}], default []
        chat_summary     (str)        – existing summary from DB, default ""
        daily_life_conversation_count (int) – running casual-turn count, default 0

    Response keys
    ─────────────
    Stateful fields the caller MUST persist back to MySQL after each call:
        chat_history                  – updated turn list (trimmed if compressed)
        chat_summary                  – updated summary string
        daily_life_conversation_count – updated count

    Pipeline fields:
        chat_session_id, card_id, routing, intent_reason,
        answer, recommendations, extra_context,
        history_was_compressed, model, prompt_tokens
    """
    # ── 0a. Profanity gate ────────────────────────────────────────────────────
    user_id         = payload["user_id"]
    user_query      = payload["user_query"]
    card_id         = payload.get("card_id")

    logger.info("━━━ [handle_chat_request] START | user_id=%s | card_id=%s | query='%s'", user_id, card_id, user_query[:60])
    logger.info("[1/5] Profanity check...")
    profanity_result = profanity_check_tool(user_query)
    if profanity_result["is_profane"]:
        logger.warning("[1/5] Profanity DETECTED (layer=%s): %s → blocking request", profanity_result["layer"], profanity_result["reason"])
        raise HTTPException(
            status_code=400,
            detail={
                "error": "profanity_detected",
                "status": "PROFANE",
                "reason": profanity_result["reason"],
                "censored": profanity_result["censored"],
                "layer": profanity_result["layer"],
                "categories": profanity_result["categories"],
            },
        )

    # ── 0b. User-query bias gate ──────────────────────────────────────────────
    user_bias_result = check_content_bias(user_query, classifier)
    if user_bias_result.get("is_biased", False):
        logger.warning("[1/5] User query BIAS DETECTED: %s → blocking request", user_bias_result.get("reason", ""))
        raise HTTPException(
            status_code=400,
            detail={
                "error": "biased_query",
                "status": "BIASED",
                "reason": user_bias_result.get("reason", ""),
                "message": "특정 정당·후보·정책을 지지하거나 비방하는 답변하지 않습니다.",
            },
        )

    # ── Unpack payload (session state comes from caller, not DB) ──────────────
    user_id         = payload["user_id"]
    user_query      = payload["user_query"]
    card_id         = payload.get("card_id")
    chat_session_id = payload.get("chat_session_id") or str(uuid.uuid4())

    # Session state — caller loads from MySQL and passes here
    chat_history                  = payload.get("chat_history") or []
    chat_summary                  = payload.get("chat_summary") or ""
    daily_life_conversation_count = payload.get("daily_life_conversation_count") or 0

    logger.info("[1/5] Profanity check PASSED")

    # ── 1. Compress history if too long ───────────────────────────────────────
    logger.info("[2/5] Compressing history | history_len=%d | summary_len=%d", len(chat_history), len(chat_summary))
    effective_history, updated_summary, was_compressed = await _compress_history(
        chat_history, chat_summary
    )
    if was_compressed:
        chat_history = chat_history[-RECENT_TURNS_KEEP:]   # trim what gets saved back
        chat_summary = updated_summary
        logger.info("[2/5] History compressed for session %s → kept last %d turns", chat_session_id, RECENT_TURNS_KEEP)
    else:
        logger.info("[2/5] History within threshold, no compression")

    # ── 2. Fetch card from Qdrant by card_id metadata filter ──────────────────
    logger.info("[3/5] Fetching card from Qdrant | card_id=%s", card_id)
    card_payload = {}
    card_context = ""
    if card_id:
        card_payload = _fetch_card_by_id(card_id)          # metadata filter, no UUID needed
        card_context = _build_card_context(card_payload)
        if not card_payload:
            logger.warning("[3/5] card_id '%s' not found in Qdrant cards collection", card_id)
        else:
            logger.info("[3/5] Card fetched | keys=%s", list(card_payload.keys()))
    else:
        logger.info("[3/5] No card_id provided, skipping card fetch")

    # ── 3. Classify intent ─────────────────────────────────────────────────────
    logger.info("[4/5] Classifying intent...")
    classification = await _classify_user_intent(
        user_query=user_query,
        card_context=card_context,
        daily_life_conversation_count=daily_life_conversation_count,
    )
    intent       = classification["intent"]
    total_tokens = classification["prompt_tokens"]
    logger.info("[4/5] Intent classified → '%s'", intent)

    result: Dict[str, Any] = {
        # ── identity ──
        "chat_session_id": chat_session_id,
        "card_id":         card_id,
        # ── routing ──
        "routing":         intent,
        "intent_reason":   classification["reason"],
        # ── answer fields (filled below by route) ──
        "answer":          None,
        "recommendations": None,
        "extra_context":   None,
        # ── session state to persist (caller saves these to MySQL) ──
        "chat_history":                  chat_history,   # updated after route
        "chat_summary":                  chat_summary,
        "daily_life_conversation_count": daily_life_conversation_count,
        # ── meta ──
        "history_was_compressed": was_compressed,
        "model":                  OPENAI_MODEL,
        "prompt_tokens":          total_tokens,
    }

    # ── 4. Route ───────────────────────────────────────────────────────────────
    logger.info("[5/5] Routing → '%s'", intent)

    # Route 1: daily_life
    if intent == "daily_life":
        updated_count = daily_life_conversation_count + 1
        logger.info("[5/5] daily_life | updated_count=%d", updated_count)
        if updated_count >= 3:
            logger.info("[5/5] daily_life count >= 3 → switching to recommend_cards_tool")
            rec_result      = recommend_cards_tool(user_query=user_query, exclude_card_id=card_id, top_k=3)
            recommended_ids = [r["card_id"] for r in rec_result["recommendations"]]
            result.update({
                "routing":                       "recommend",
                "daily_life_conversation_count": 0,
                "recommendations":               recommended_ids,
            })
        else:
            result.update({
                "routing":                       "daily_life",
                "daily_life_conversation_count": updated_count,
                "answer":                        classification["reply"],
            })
        daily_life_conversation_count = result["daily_life_conversation_count"]

    # Route 3: recommend
    elif intent == "recommend":
        logger.info("[5/5] recommend → calling recommend_cards_tool")
        rec_result      = recommend_cards_tool(user_query=user_query, exclude_card_id=card_id, top_k=3)
        recommended_ids = [r["card_id"] for r in rec_result["recommendations"]]
        logger.info("[5/5] recommend → recommended %d cards: %s", len(recommended_ids), recommended_ids)
        result.update({
            "routing":                       "recommend",
            "recommendations":               recommended_ids,
            "daily_life_conversation_count": 0,
        })

    # Route 2: card_inquiry
    else:
        logger.info("[5/5] card_inquiry → searching policy_docs + generating answer")
        extra_context = await _search_policy_docs(user_query)

        # ── 0b. Bias gate: generate answer, then check + retry ────────────────
        answer = None
        for attempt in range(MAX_BIAS_RETRIES + 1):
            logger.info("[5/5] generate_answer_tool | attempt=%d/%d", attempt + 1, MAX_BIAS_RETRIES + 1)
            generation   = await generate_answer_tool(
                user_query=user_query,
                context=card_context,
                extra_context=extra_context or None,
                chat_history=effective_history,
            )
            total_tokens += generation["prompt_tokens"]
            candidate     = generation["answer"]

            logger.info("[5/5] Bias check on generated answer...")
            bias_result = check_ai_bias(candidate, classifier)
            if not bias_result.get("is_biased", False):
                logger.info("[5/5] Bias check PASSED")
                answer = candidate
                break
            logger.warning(
                "Bias detected in LLM output (attempt %d/%d): %s",
                attempt + 1, MAX_BIAS_RETRIES + 1, bias_result.get("reason", "")
            )
            if attempt == MAX_BIAS_RETRIES:
                # All retries exhausted — surface a safe fallback
                answer = (
                    "죄송합니다. 현재 해당 질문에 대한 답변을 제공하기 어렵습니다. "
                    "다른 방법으로 문의해 주세요."
                )
                logger.error("Max bias retries (%d) exhausted. Returning fallback.", MAX_BIAS_RETRIES)

        result.update({
            "routing":       "card_inquiry",
            "answer":        answer,
            "extra_context": extra_context or None,
            "prompt_tokens": total_tokens,
        })

    # ── 5. Append this turn to history (caller saves this back to MySQL) ──────
    chat_history.append({"role": "user",      "content": user_query})
    chat_history.append({"role": "assistant", "content": result.get("answer") or ""})
    result["chat_history"] = chat_history

    logger.info("━━━ [handle_chat_request] DONE | routing=%s | tokens=%s | history_len=%d",
                result.get("routing"), result.get("prompt_tokens"), len(chat_history))
    return result


# ### Main Logic Test

# In[ ]:


# import os
# import json
# import logging
# import uuid
# import asyncio
# from typing import Any, Dict, List, Optional

# from openai import AsyncOpenAI
# from qdrant_client.http.models import Filter, FieldCondition, MatchValue


# # ── Required Globals missing from source code ─────────────────────────────────
# OPENAI_MODEL = "gpt-4o-mini"

# openai_client = AsyncOpenAI()

# # ── Missing Dependency Mock / Stubs ───────────────────────────────────────────
# # Replace or ensure these point to your real database connection instances if needed.
# def get_qdrant_client():
#     # Stubbing out to return an object with a no-op scroll/search if not real,
#     # but since you mentioned you have real data, ensure your real import/logic goes here.
#     class MockQdrant:
#         def scroll(self, *args, **kwargs): return ([], None)
#         def search(self, *args, **kwargs): return []
#     return MockQdrant()

# def embed(text: str) -> List[float]:
#     return [0.0] * 1536  # Return dummy embedding vector for search structure

# def recommend_cards_tool(user_query: str, exclude_card_id: Optional[str], top_k: int):
#     return {"recommendations": [{"card_id": "card_abc_123"}, {"card_id": "card_xyz_789"}]}

# async def generate_answer_tool(user_query: str, context: str, extra_context: Optional[str], chat_history: List[Dict]):
#     return {"answer": "This is a generated answer based on card context.", "prompt_tokens": 150}


# # ── Paste of your original code functions ────────────────────────────────────

# async def _summarise_history(chat_history: List[Dict], existing_summary: Optional[str] = None) -> str:
#     turns_text  = "\n".join(f"{m['role'].upper()}: {m['content']}" for m in chat_history)
#     prior_block = f"Prior summary:\n{existing_summary}\n\n" if existing_summary else ""
#     response = await openai_client.chat.completions.create(
#         model=OPENAI_MODEL,
#         messages=[
#             {"role": "system", "content": "You are a conversation summariser. Produce a concise factual summary (3-6 sentences). Plain text only."},
#             {"role": "user", "content": f"{prior_block}New turns to summarise:\n{turns_text}"},
#         ],
#         temperature=0,
#         max_tokens=300,
#     )
#     return response.choices[0].message.content.strip()

# async def _compress_history(chat_history: List[Dict], existing_summary: Optional[str] = None) -> tuple[List[Dict], str, bool]:
#     if len(chat_history) <= SUMMARY_THRESHOLD:
#         return chat_history, existing_summary or "", False
#     turns_to_summarise = chat_history[:-RECENT_TURNS_KEEP]
#     recent_turns       = chat_history[-RECENT_TURNS_KEEP:]
#     new_summary        = await _summarise_history(turns_to_summarise, existing_summary)
#     summary_system_msg = {"role": "system", "content": f"[Conversation summary so far]: {new_summary}"}
#     return [summary_system_msg] + recent_turns, new_summary, True

# def _build_card_context(payload: Dict) -> str:
#     return "\n".join(f"{k}: {v}" for k, v in payload.items() if isinstance(v, str) and v.strip())

# def _fetch_card_by_id(card_id: str, collection_name: str = "cards") -> Dict:
#     qdrant = get_qdrant_client()
#     results = qdrant.scroll(
#         collection_name=collection_name,
#         scroll_filter=Filter(must=[FieldCondition(key="card_id", match=MatchValue(value=card_id))]),
#         limit=1,
#         with_payload=True,
#         with_vectors=False,
#     )
#     points = results[0]
#     return points[0].payload if points else {}

# async def _search_policy_docs(user_query: str, top_k: int = 5) -> str:
#     qdrant    = get_qdrant_client()
#     query_vec = embed(user_query)
#     try:
#         hits = qdrant.search(collection_name="policy_docs", query_vector=query_vec, limit=top_k, with_payload=True)
#         lines = []
#         for i, h in enumerate(hits, 1):
#             payload_text = " | ".join(f"{k}: {v}" for k, v in h.payload.items() if isinstance(v, str) and v.strip())
#             lines.append(f"[{i}] (policy_docs, score={h.score:.4f}) {payload_text}")
#         return "\n".join(lines)
#     except Exception:
#         return ""

# async def _classify_user_intent(user_query: str, card_context: str, daily_life_conversation_count: int) -> Dict[str, Any]:
#     if daily_life_conversation_count >= 3:
#         return {"intent": "recommend", "reply": "", "reason": "Threshold reached.", "prompt_tokens": 0}
#     system_prompt = """You are an intent classifier. Respond ONLY with valid JSON:\n{\n  "intent": "<daily_life|card_inquiry|recommend>",\n  "reply": "<friendly reply if daily_life>",\n  "reason": "<reason>"\n}"""
#     response = await openai_client.chat.completions.create(
#         model=OPENAI_MODEL,
#         messages=[{"role": "system", "content": system_prompt}, {"role": "user", "content": f"Card context:\n{card_context}\n\nUser message:\n{user_query}"}],
#         temperature=0,
#     )
#     raw = response.choices[0].message.content.strip()
#     try:
#         parsed = json.loads(raw)
#     except json.JSONDecodeError:
#         parsed = {"intent": "card_inquiry", "reply": "", "reason": "Failed parse."}
#     return {"intent": parsed.get("intent", "card_inquiry"), "reply": parsed.get("reply", ""), "reason": parsed.get("reason", ""), "prompt_tokens": response.usage.prompt_tokens}

# async def handle_chat_request(payload: Dict[str, Any]) -> Dict[str, Any]:
#     user_id         = payload["user_id"]
#     user_query      = payload["user_query"]
#     card_id         = payload.get("card_id")
#     chat_session_id = payload.get("chat_session_id") or str(uuid.uuid4())
#     chat_history                  = payload.get("chat_history") or []
#     chat_summary                  = payload.get("chat_summary") or ""
#     daily_life_conversation_count = payload.get("daily_life_conversation_count") or 0

#     effective_history, updated_summary, was_compressed = await _compress_history(chat_history, chat_summary)
#     if was_compressed:
#         chat_history = chat_history[-RECENT_TURNS_KEEP:]
#         chat_summary = updated_summary

#     card_payload = {}
#     card_context = ""
#     if card_id:
#         card_payload = _fetch_card_by_id(card_id)
#         card_context = _build_card_context(card_payload)

#     classification = await _classify_user_intent(user_query=user_query, card_context=card_context, daily_life_conversation_count=daily_life_conversation_count)
#     intent       = classification["intent"]
#     total_tokens = classification["prompt_tokens"]

#     result: Dict[str, Any] = {
#         "chat_session_id": chat_session_id,
#         "card_id":         card_id,
#         "routing":         intent,
#         "intent_reason":   classification["reason"],
#         "answer":          None,
#         "recommendations": None,
#         "extra_context":   None,
#         "chat_history":                  chat_history,
#         "chat_summary":                  chat_summary,
#         "daily_life_conversation_count": daily_life_conversation_count,
#         "history_was_compressed": was_compressed,
#         "model":                  OPENAI_MODEL,
#         "prompt_tokens":          total_tokens,
#     }

#     if intent == "daily_life":
#         updated_count = daily_life_conversation_count + 1
#         if updated_count >= 3:
#             rec_result      = recommend_cards_tool(user_query=user_query, exclude_card_id=card_id, top_k=3)
#             result.update({"routing": "recommend", "daily_life_conversation_count": updated_count, "recommendations": [r["card_id"] for r in rec_result["recommendations"]]})
#         else:
#             result.update({"routing": "daily_life", "daily_life_conversation_count": updated_count, "answer": classification["reply"]})
#     elif intent == "recommend":
#         rec_result      = recommend_cards_tool(user_query=user_query, exclude_card_id=card_id, top_k=3)
#         result.update({"routing": "recommend", "recommendations": [r["card_id"] for r in rec_result["recommendations"]]})
#     else:
#         extra_context = await _search_policy_docs(user_query)
#         generation    = await generate_answer_tool(user_query=user_query, context=card_context, extra_context=extra_context or None, chat_history=effective_history)
#         total_tokens += generation["prompt_tokens"]
#         result.update({"routing": "card_inquiry", "answer": generation["answer"], "extra_context": extra_context or None, "prompt_tokens": total_tokens})

#     chat_history.append({"role": "user",      "content": user_query})
#     chat_history.append({"role": "assistant", "content": result.get("answer") or ""})
#     result["chat_history"] = chat_history
#     return result


# # ── TEST EXECUTION IN NOTEBOOK ───────────────────────────────────────────────

# # Test 1: Scenario - Card Inquiry (Standard query passing a card_id)
# test_payload_inquiry = {
#     "user_id": "user_test_99",
#     "user_query": "What are the interest rates listed on this card?",
#     "card_id": "real-card-id-from-your-qdrant", # Provide a valid string ID present in your Qdrant db
#     "chat_history": [],
#     "chat_summary": "",
#     "daily_life_conversation_count": 0
# }

# # Test 2: Scenario - Long Chat History (Will trigger History Compression)
# test_payload_compressed = {
#     "user_id": "user_test_99",
#     "user_query": "Can I request an limit upgrade?",
#     "card_id": "real-card-id-from-your-qdrant",
#     "chat_summary": "User previously inquired about standard credit cards.",
#     "daily_life_conversation_count": 0,
#     "chat_history": [
#         {"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello!"},
#         {"role": "user", "content": "How are you"}, {"role": "assistant", "content": "Good!"},
#         {"role": "user", "content": "Tell me a joke"}, {"role": "assistant", "content": "Why did the banana go to the doctor? It wasn't peeling well."},
#         {"role": "user", "content": "What is 2+2"}, {"role": "assistant", "content": "4"},
#         {"role": "user", "content": "Is it raining"}, {"role": "assistant", "content": "Check outside!"},
#         {"role": "user", "content": "Help me with my card"}, {"role": "assistant", "content": "Sure, which card?"}
#     ] # 12 items > SUMMARY_THRESHOLD (10), triggers compression
# }

# print("--- Running Test 1: Card Inquiry ---")
# res1 = await handle_chat_request(test_payload_inquiry)
# print(json.dumps(res1, indent=2))

# print("\n--- Running Test 2: Compression Check ---")
# res2 = await handle_chat_request(test_payload_compressed)
# print(f"History Was Compressed: {res2['history_was_compressed']}")
# print(f"New Summary: {res2['chat_summary']}")
# print(f"Truncated History Count Saved: {len(res2['chat_history'])}")


# ### FastAPI (Intent Routing)

# In[ ]:


"""
FastAPI wrapper — Cell 5: Intent Routing
=========================================
POST /chat

Wraps handle_chat_request() (core chatbot logic).
Session state (chat_history, chat_summary, daily_life_conversation_count)
is passed in through the request body and returned in the response;
the Django caller owns persistence (MySQL).
"""

import logging
import traceback
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

logging.basicConfig(level=logging.DEBUG)
logger = logging.getLogger(__name__)




# ── Request / Response schemas ────────────────────────────────────────────

class ChatRequest(BaseModel):
    # ── Required ──────────────────────────────────────────────────────────
    user_id: str
    user_query: str

    # ── Optional session / card context ───────────────────────────────────
    card_id: Optional[str] = None
    chat_session_id: Optional[str] = None

    # ── Passed from Django; owned and persisted by the caller ─────────────
    chat_history: Optional[List[Dict[str, Any]]] = Field(
        default=None,
        description="Prior turns [{role, content}]; loaded from MySQL by Django.",
    )
    chat_summary: Optional[str] = Field(
        default=None,
        description="Existing compressed summary string from MySQL.",
    )
    daily_life_conversation_count: int = Field(
        default=0,
        description="Running casual-turn counter; persisted by Django.",
    )

    # ── First-chat card rec (Cell 3 flow) ─────────────────────────────────
    target_categories: Optional[List[str]] = None
    last_20_msgs: Optional[str] = None


class ChatResponse(BaseModel):
    # ── Identity ──────────────────────────────────────────────────────────
    chat_session_id: str
    card_id: Optional[str] = None

    # ── Routing result ────────────────────────────────────────────────────
    routing: str                          # "daily_life" | "card_inquiry" | "recommend"
    intent_reason: Optional[str] = None

    # ── Answer / Recommendations ──────────────────────────────────────────
    answer: Optional[str] = None
    recommendations: Optional[List[str]] = None
    extra_context: Optional[str] = None

    # ── Session state — Django MUST persist these back to MySQL ───────────
    chat_history: List[Dict[str, Any]]
    chat_summary: str
    daily_life_conversation_count: int

    # ── Meta ──────────────────────────────────────────────────────────────
    history_was_compressed: bool
    model: str
    prompt_tokens: int


# ── Global exception handler ──────────────────────────────────────────────

@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    tb = traceback.format_exc()
    logger.error("Unhandled exception:\n%s", tb)
    return JSONResponse(
        status_code=500,
        content={"detail": str(exc), "traceback": tb},
    )


# ── Endpoint ──────────────────────────────────────────────────────────────

@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    """
    Main chatbot endpoint.

    The caller (Django) is responsible for:
      1. Loading chat_history, chat_summary, daily_life_conversation_count from MySQL.
      2. Passing them in the request body.
      3. Persisting the updated values returned in the response back to MySQL.

    Intent routing:
      - daily_life   → conversational reply; count +1
      - card_inquiry → RAG answer grounded in card + policy_docs
      - recommend    → card recommendations (triggered at count >= 3)
    """
    logger.info("POST /chat | user_id=%s | card_id=%s", req.user_id, req.card_id)
    try:
        result = await handle_chat_request(req.model_dump())
        logger.info(
            "Routed to [%s] | compressed=%s | tokens=%s",
            result.get("routing"), result.get("history_was_compressed"), result.get("prompt_tokens"),
        )
        return result
    except HTTPException:
        raise
    except Exception as e:
        tb = traceback.format_exc()
        logger.error("Error in /chat:\n%s", tb)
        raise HTTPException(status_code=500, detail={"error": str(e), "traceback": tb})


# ## Backend Code

# In[ ]:


# # backend sql for summary
# def handle_turn(session: dict, card_id: str, user_query: str) -> dict:
#     """
#     session dict holds everything that persists between turns:
#       session["chat_history"]                 – raw turns list
#       session["chat_summary"]                 – loaded from MySQL chat_summary column
#       session["daily_life_conversation_count"]
#     """
#     result = card_relevance_and_answer_tool(
#         card_id=card_id,
#         user_query=user_query,
#         chat_history=session.get("chat_history", []),
#         daily_life_conversation_count=session.get("daily_life_conversation_count", 0),
#         chat_summary=session.get("chat_summary"),   # from MySQL
#     )

#     # ── Persist summary to MySQL if it changed ─────────────────────────────
#     if result["history_was_compressed"]:
#         db.execute(
#             "UPDATE chat_sessions SET chat_summary = %s WHERE session_id = %s",
#             (result["chat_summary"], session["session_id"]),
#         )
#         # Trim the in-memory history to match what was compressed
#         session["chat_history"] = session["chat_history"][-RECENT_TURNS_KEEP:]

#     # ── Append this turn to raw history ───────────────────────────────────
#     session["chat_history"].append({"role": "user",      "content": user_query})
#     session["chat_history"].append({"role": "assistant", "content": result.get("answer", "")})
#     session["daily_life_conversation_count"] = result["daily_life_conversation_count"]
#     session["chat_summary"] = result["chat_summary"]

#     return result  