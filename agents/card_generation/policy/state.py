from typing import Annotated, Dict, List, Optional, TypedDict
import operator


class PolicyCardState(TypedDict, total=False):
    # ── 입력 ──────────────────────────────────────────────────────────────────
    source:           Dict
    related_articles: List[Dict]
    card_type:        str

    # ── 사실 추출 ─────────────────────────────────────────────────────────────
    policy_facts:     Dict
    article_facts:    List[Dict]

    # ── SUMMARY 탭 ────────────────────────────────────────────────────────────
    summary:          Dict

    # ── 병렬 생성 결과 수집 (Send API — reducer로 합산) ──────────────────────
    # 각 브랜치(core / pro / con)가 완료되면 여기에 누적
    parallel_results: Annotated[List[Dict], operator.add]

    # ── 편향 로그 ─────────────────────────────────────────────────────────────
    bias_log:         Annotated[Dict, lambda a, b: {**a, **b}]

    # ── 제어 ──────────────────────────────────────────────────────────────────
    bias_skip_card:   bool
    save_to_db:       bool

    # ── 최종 결과 ─────────────────────────────────────────────────────────────
    card_data:        Optional[Dict]
    card_id:          Optional[int]
    error:            Optional[str]