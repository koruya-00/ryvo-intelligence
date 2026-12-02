"""IP SCOUT — I01 프로필 / I02 관객 도달 / I03 흥행 지속성 / I06 서비스별 IP 확장 평가 / I07 배급사 포트폴리오.

데이터: data/processed/movie_summary.csv(영화 요약) + data/raw 일별 원본(TOP10 진입일만 존재).
 - 관객·매출은 '표본에서 관측된 값'이며, TOP10 이탈 후는 알 수 없다(0이 아님).

실행 예:  python -m src.modules.ip_scout profile 파묘
          python -m src.modules.ip_scout persistence 파묘
          python -m src.modules.ip_scout expand --demo
          python -m src.modules.ip_scout distributor 쇼박스
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.modules.market_scan import load_daily
from src.preprocessing.features import calc_decay_rate

SUMMARY = Path("data/processed/movie_summary.csv")
SCOPE = "분석 범위: 2023-01~2026-01 일별 TOP10 진입 영화 (전체 개봉작/전체 배급작 아님)"


def load_summary() -> pd.DataFrame:
    return pd.read_csv(SUMMARY, parse_dates=["openDt"], dtype={"movieCd": str})


def find_movies(summary: pd.DataFrame, name: str) -> pd.DataFrame:
    """I01: 영화명 검색(부분 일치, 공백 무시). 최근 개봉 순."""
    key = name.replace(" ", "")
    m = summary[summary.movieNm.str.replace(" ", "").str.contains(key, case=False, regex=False)]
    return m.sort_values("openDt", ascending=False)


def profile(row: pd.Series) -> dict:
    """I01 기본 프로필 + I02 관객 도달 규모."""
    return {
        "영화코드": row.movieCd, "영화명": row.movieNm,
        "개봉일": row.openDt.date() if pd.notna(row.openDt) else "미상",
        "장르": row.genres, "상영시간(분)": row.showTm if row.showTm else "미상",
        "배급사": row.distributors if isinstance(row.distributors, str) and row.distributors else "미상",
        "확보 누적 관객(명)": int(row.audi_acc_obs), "확보 누적 매출(원)": int(row.sales_acc_obs),
        "관측일수": int(row.obs_days), "마지막 관측일": row.last_seen,
        "주의": "TOP10 진입 마지막 일자 기준 값. 이후 관객은 포함되지 않음(최종 누적은 더 클 수 있음)",
    }


def persistence(daily: pd.DataFrame, movie_cd: str) -> dict:
    """I03: 주차별 일평균 관객과 주간 감소율. 관측되지 않은 날은 계산에서 제외(0 처리 안 함)."""
    g = daily[daily.movieCd == movie_cd].drop_duplicates("day_index").sort_values("day_index")
    g = g[g.day_index >= 1]
    g = g.assign(week=((g.day_index - 1) // 7 + 1))
    wk = g.groupby("week").agg(일평균관객=("audiCnt", "mean"), 관측일수=("audiCnt", "size")).round(0)
    wk["전주대비(%)"] = (wk.일평균관객.pct_change() * 100).round(1)
    last = int(g.day_index.max()) if len(g) else 0
    out = {"주차별": wk, "관측": f"TOP10 진입일 {len(g)}일 (개봉 1~{last}일차 범위)"}
    d1 = g[g.day_index == 1].audiCnt
    d7 = g[g.day_index == 7].audiCnt
    if len(d1) and len(d7):
        out["1→7일차 감소율"] = round(calc_decay_rate(d1.iloc[0], d7.iloc[0]), 3)
    else:
        out["1→7일차 감소율"] = "1 또는 7일차 미관측"
    return out


# ---------------- I06 서비스별 IP 확장 평가 (규칙 기반) ----------------
CRITERIA = {
    "PLAY": {"play_action": "게임화할 수 있는 대표 행동/명장면", "play_world": "세계관의 확장성",
             "play_repeat": "반복적인 사용자 참여 가능성", "play_ease": "구현 난이도(5=쉬움, 1=매우 어려움)"},
    "SHOP": {"shop_object": "대표 오브젝트/시각적 상징", "shop_product": "상품화 가능성",
             "shop_custom": "커스터마이징 가능성", "shop_feasible": "제작·판매 실현 가능성"},
    "EXPLORE": {"exp_short": "짧은 영상으로 재구성할 요소", "exp_share": "공유·참여 유도 가능성",
                "exp_promo": "영화 홍보 콘텐츠와의 연계성", "exp_ease": "콘텐츠 제작 용이성"},
}
DISCLAIMER = (
    "※ 규칙 기반 기획 적합성 지표입니다. 확인된 기준만 같은 가중치로 평균하며 "
    "미확인 항목은 제외합니다. 실제 소비자 수요나 사업 성공 확률을 뜻하지 않습니다."
)
CONTENT_FEATURES = {
    "worldview": "독특한 세계관",
    "character_symbol": "대표 캐릭터·시각적 상징",
    "merch_object": "상품화 가능한 오브젝트",
    "game_scene": "게임화 가능한 행동·명장면",
    "customization": "커스터마이징 가능성",
    "repeat_engagement": "반복적인 참여 가능성",
    "short_video": "짧은 홍보 영상 활용 요소",
    "production_difficulty": "콘텐츠 제작 난이도",
}
FEATURE_CHOICES = ["미확인", "없음", "약함", "보통", "뚜렷함"]
DIFFICULTY_CHOICES = ["미확인", "낮음", "보통", "높음"]
FEATURE_SCORES = {"없음": 1, "약함": 2, "보통": 3, "뚜렷함": 5}
DIFFICULTY_SCORES = {"낮음": 5, "보통": 3, "높음": 1}
MIN_KNOWN_CRITERIA = 2
FEATURE_TO_CRITERIA = {
    "worldview": ["play_world"],
    "character_symbol": ["shop_object", "exp_promo"],
    "merch_object": ["shop_object", "shop_product"],
    "game_scene": ["play_action"],
    "customization": ["shop_custom"],
    "repeat_engagement": ["play_repeat", "exp_share"],
    "short_video": ["exp_short", "exp_promo"],
    "production_difficulty": ["play_ease", "shop_feasible", "exp_ease"],
}


def evaluate_services(scores: dict, rights_confirmed) -> dict:
    """항목 12개(각 1~5점) → 서비스별 100점 환산, 강점(4점 이상)/부족(2점 이하) 항목, 우선 검토 서비스."""
    all_keys = {k for c in CRITERIA.values() for k in c}
    bad = {k: v for k, v in scores.items() if isinstance(v, bool) or not isinstance(v, int) or not 1 <= v <= 5}
    if bad or all_keys - scores.keys():
        raise ValueError(f"점수는 모든 항목 1~5 정수여야 합니다. 문제: {bad or sorted(all_keys - scores.keys())}")
    res = {}
    for svc, items in CRITERIA.items():
        total = sum(scores[k] for k in items)
        res[svc] = {"점수(100점)": round(total / (5 * len(items)) * 100, 1),
                    "강점": [items[k] for k in items if scores[k] >= 4],
                    "부족": [items[k] for k in items if scores[k] <= 2],
                    "근거": ", ".join(f"{items[k]} {scores[k]}점" for k in items)}
    best = max(v["점수(100점)"] for v in res.values())
    top = [s for s in res if res[s]["점수(100점)"] == best]
    rights = {True: "확인됨", False: "미확인 — 서비스 검토 전 권리 확인 필요", None: "미입력"}[rights_confirmed]
    return {"서비스": res, "우선 검토": top, "IP 권리 확인": rights, "주의": DISCLAIMER}


def evaluate_content_features(
    features: dict[str, str], rights_confirmed: bool | None
) -> dict:
    """확인된 콘텐츠 특징을 기존 I06 기준에 연결해 서비스 적합성을 산출한다."""
    expected = set(CONTENT_FEATURES)
    missing = expected - features.keys()
    extra = features.keys() - expected
    valid_values = set(FEATURE_CHOICES) | {"낮음", "높음"}
    invalid = {
        key: value
        for key, value in features.items()
        if key in expected and value not in valid_values
    }
    if missing or extra or invalid:
        raise ValueError(
            f"콘텐츠 특징 입력을 확인하세요. 누락: {sorted(missing)}, "
            f"알 수 없는 항목: {sorted(extra)}, 잘못된 값: {invalid}"
        )
    if rights_confirmed is not None and not isinstance(rights_confirmed, bool):
        raise ValueError("IP 권리 확인 상태는 True, False 또는 None이어야 합니다.")

    evidence = {key: [] for items in CRITERIA.values() for key in items}
    for feature_key, criteria in FEATURE_TO_CRITERIA.items():
        value = features[feature_key]
        if value == "미확인":
            continue
        if feature_key == "production_difficulty":
            if value not in DIFFICULTY_SCORES:
                raise ValueError("제작 난이도는 낮음, 보통, 높음 또는 미확인으로 입력하세요.")
            score = DIFFICULTY_SCORES[value]
        else:
            if value in ("낮음", "높음"):
                raise ValueError(f"{CONTENT_FEATURES[feature_key]} 입력값이 올바르지 않습니다.")
            score = FEATURE_SCORES[value]
        for criterion in criteria:
            evidence[criterion].append((feature_key, value, score))

    criterion_scores = {
        key: sum(item[2] for item in items) / len(items) if items else None
        for key, items in evidence.items()
    }
    criterion_labels = {
        key: label for items in CRITERIA.values() for key, label in items.items()
    }
    services = {}
    for service, criteria in CRITERIA.items():
        known = [
            (key, criterion_scores[key])
            for key in criteria
            if criterion_scores[key] is not None
        ]
        score = (
            round(sum(value for _, value in known) / (5 * len(known)) * 100, 1)
            if len(known) >= MIN_KNOWN_CRITERIA
            else None
        )
        reasons = []
        for key, value in known:
            sources = ", ".join(
                f"{CONTENT_FEATURES[feature]}: {state} → {source_score}/5"
                for feature, state, source_score in evidence[key]
            )
            reasons.append(f"{criterion_labels[key]} {value:.1f}/5 ({sources})")
        missing_criteria = [
            criterion_labels[key]
            for key in criteria
            if criterion_scores[key] is None
        ]
        services[service] = {
            "점수(100점)": score,
            "정보량": f"{len(known)}/{len(criteria)}",
            "강점": [
                criterion_labels[key] for key, value in known if value >= 4
            ],
            "부족": [
                criterion_labels[key] for key, value in known if value <= 2
            ],
            "근거": reasons or ["확인된 평가 기준 없음"],
            "추가 확인": missing_criteria,
        }

    scored_services = {
        service: result["점수(100점)"]
        for service, result in services.items()
        if result["점수(100점)"] is not None
    }
    if scored_services:
        best_score = max(scored_services.values())
        priority = [
            service
            for service, score in scored_services.items()
            if score == best_score
        ]
    else:
        priority = []

    positive = {
        key
        for key, value in features.items()
        if value in ("약함", "보통", "뚜렷함")
    }
    plans = []
    play_features = positive & {"worldview", "game_scene", "repeat_engagement"}
    if play_features:
        labels = ", ".join(CONTENT_FEATURES[key] for key in sorted(play_features))
        plans.append(
            f"PLAY: 확인된 {labels}를 핵심 상호작용이나 반복 참여 시제품으로 검토합니다."
        )
    shop_features = positive & {"character_symbol", "merch_object", "customization"}
    if shop_features:
        labels = ", ".join(CONTENT_FEATURES[key] for key in sorted(shop_features))
        plans.append(
            f"SHOP: 확인된 {labels}를 활용한 소량 시제품 또는 맞춤화 안을 검토합니다."
        )
    explore_features = positive & {
        "character_symbol",
        "repeat_engagement",
        "short_video",
    }
    if explore_features:
        labels = ", ".join(CONTENT_FEATURES[key] for key in sorted(explore_features))
        plans.append(
            f"EXPLORE: 확인된 {labels}를 짧은 홍보 콘텐츠나 참여 소재로 검토합니다."
        )
    if not plans:
        plans.append("확인된 활용 특징이 없어 기획 방향 제안을 보류합니다.")

    follow_up = []
    unknown_features = [
        CONTENT_FEATURES[key]
        for key, value in features.items()
        if value == "미확인"
    ]
    if unknown_features:
        follow_up.append("미확인 콘텐츠 특징: " + ", ".join(unknown_features))
    for service, result in services.items():
        if result["추가 확인"]:
            follow_up.append(
                f"{service} 추가 확인 기준: " + ", ".join(result["추가 확인"])
            )
    if rights_confirmed is not True:
        follow_up.append("서비스 검토 전에 IP 권리 보유자와 이용 범위를 확인합니다.")
    if not follow_up:
        follow_up.append("실제 소비자 반응과 제작 원가는 별도로 검증해야 합니다.")

    rights = {
        True: "확인됨",
        False: "미확인 — 서비스 검토 전 권리 확인 필요",
        None: "미입력",
    }[rights_confirmed]
    return {
        "서비스": services,
        "우선 검토": priority,
        "IP 권리 확인": rights,
        "기획 방향": plans,
        "추가 확인": follow_up,
        "주의": DISCLAIMER,
    }


def ask_scores():
    """콘솔에서 12개 항목을 직접 입력받는다."""
    scores = {}
    for svc, items in CRITERIA.items():
        for k, label in items.items():
            while True:
                try:
                    v = int(input(f"[{svc}] {label} (1~5): "))
                    if 1 <= v <= 5:
                        scores[k] = v
                        break
                except ValueError:
                    pass
                print("1~5 사이 정수를 입력하세요.")
    return scores, input("IP 권리 확인 완료? (y/n): ").strip().lower() == "y"


# ---------------- I07 배급사 포트폴리오 ----------------
GENRE_DIRECTION = {  # 장르 → 협업 검토 방향(참고용 규칙)
    "PLAY": {"액션", "범죄", "스릴러", "SF", "미스터리", "공포(호러)", "어드벤처", "판타지", "전쟁"},
    "SHOP": {"애니메이션", "가족", "판타지", "어드벤처", "사극"},
    "EXPLORE": {"드라마", "코미디", "멜로/로맨스", "다큐멘터리", "뮤지컬"},
}


def distributor_portfolio(summary: pd.DataFrame, name: str) -> dict:
    # M03 과 같은 기준: 개봉 2023년 이후 작품만(과거 개봉작의 재상영 제외)
    s = summary[summary.distributors.fillna("").str.contains(name, regex=False) & (summary.openDt >= "2023-01-01")]
    if s.empty:
        return {}
    comp = s.genre.value_counts(normalize=True).mul(100).round(1)
    top = s.sort_values("audi_acc_obs", ascending=False).head(5)[["movieNm", "openDt", "genre", "audi_acc_obs"]]
    score = {svc: float(comp[comp.index.isin(gs)].sum()) for svc, gs in GENRE_DIRECTION.items()}
    ordered = sorted(score, key=score.get, reverse=True)
    return {"배급사 일치 이름": sorted({d for x in s.distributors for d in x.split("|") if name in d}),
            "작품 수": len(s), "주요 작품": top, "장르 구성(%)": comp,
            "작품당 관객 평균": round(s.audi_acc_obs.mean()), "작품당 관객 중앙값": round(s.audi_acc_obs.median()),
            "협업 검토 방향(장르 구성 기반 참고, 장르 비중 순)": ordered,
            "주의": "개봉 2023년 이후 작품 기준. 장르 규칙에 따른 참고 방향일 뿐, 배급사의 협업 의사·IP 권리 보유 여부는 알 수 없음. " + SCOPE}


def _show(d: dict) -> None:
    for k, v in d.items():
        if isinstance(v, (pd.DataFrame, pd.Series)):
            print(f"- {k}:\n{v.to_string()}")
        else:
            print(f"- {k}: {v}")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["profile", "persistence", "expand", "distributor"])
    ap.add_argument("name", nargs="?")
    ap.add_argument("--demo", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "expand":
        if a.demo:  # 시연용 예시 입력(실제 평가 아님)
            scores = dict(play_action=4, play_world=3, play_repeat=4, play_ease=2, shop_object=5, shop_product=4,
                          shop_custom=3, shop_feasible=4, exp_short=5, exp_share=4, exp_promo=4, exp_ease=5)
            rights = False
            print("(시연용 예시 입력값)")
        else:
            scores, rights = ask_scores()
        r = evaluate_services(scores, rights)
        for s, v in r["서비스"].items():
            print(f"[{s}] {v['점수(100점)']}점 | 강점: {v['강점'] or '-'} | 부족: {v['부족'] or '-'}\n    근거: {v['근거']}")
        print("우선 검토:", r["우선 검토"], "| IP 권리:", r["IP 권리 확인"])
        print(r["주의"])
        return
    summary = load_summary()
    print(SCOPE)
    if a.cmd == "distributor":
        r = distributor_portfolio(summary, a.name)
        _show(r) if r else print("해당 배급사 작품이 분석 범위에 없습니다.")
        return
    m = find_movies(summary, a.name)
    if m.empty:
        print("검색 결과 없음")
        return
    if len(m) > 1:
        print("검색 결과:\n", m[["movieCd", "movieNm", "openDt"]].head(10).to_string(index=False))
    row = m.iloc[0]
    _show(profile(row) if a.cmd == "profile" else persistence(load_daily(), row.movieCd))


if __name__ == "__main__":
    main()
