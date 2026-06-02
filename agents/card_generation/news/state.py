from typing import Dict, List, Optional, TypedDict


class NewsCardState(TypedDict, total=False):
    # ── 입력 ──────────────────────────────────────────────────────────────────
    articles: List[Dict]

    # ── 사실 추출 ─────────────────────────────────────────────────────────────
    extracted_facts: List[Dict]

    # ── SUMMARY 탭 ────────────────────────────────────────────────────────────
    summary: Dict

    # ── CORE 탭 ───────────────────────────────────────────────────────────────
    core_content:          str
    discussion_question:   str
    core_retry:            int
    core_bias_passed:      bool

    # ── OPINION 탭 ────────────────────────────────────────────────────────────
    perspectives:             List[Dict]
    sources:                  List[Dict]
    perspectives_retry:       int
    perspectives_bias_passed: bool

    # ── 편향 로그 ─────────────────────────────────────────────────────────────
    bias_log: Dict

    # ── 제어 ──────────────────────────────────────────────────────────────────
    bias_skip_card: bool
    save_to_db:     bool

    # ── 최종 결과 ─────────────────────────────────────────────────────────────
    card_data: Optional[Dict]
    card_id:   Optional[str]
    error:     Optional[str]
