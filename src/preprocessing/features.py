"""영화 1편 = 학습 데이터 1행 변환 (특징 X, 정답 Y 계산).

Y(정답): 개봉 8~30일차 추가 관객 수 (일별 관객 합)
X(입력): 1~7일차까지의 정보만 사용 → 미래(8일차 이후) 데이터는 절대 X에 넣지 않는다(데이터 누출 방지).
"""
from __future__ import annotations

import pandas as pd


def calc_decay_rate(day1_audi: float, day7_audi: float) -> float:
    """★ GitHub Copilot 으로 직접 구현해 볼 함수 ★ (아래 '사용법' 참고)

    관객 감소율 = 개봉 1일차 대비 7일차 관객이 얼마나 줄었는지 (0~1 근처, 클수록 급감).
    지금은 동작 확인용 기본 구현이 들어 있으며, Copilot 으로 개선/재작성해도 된다.
    """
    if day1_audi is None or pd.isna(day1_audi) or day1_audi <= 0:
        return float("nan")  # 계산 불가는 0이 아니라 결측
    return 1 - day7_audi / day1_audi


def select_complete_movies(daily: pd.DataFrame, open_from: str, open_to: str) -> list[str]:
    """개봉일이 범위 안이고 1~30일차가 모두 관측된 영화 코드만 고른다(결측 영화는 제외)."""
    d = daily[(daily.openDt >= open_from) & (daily.openDt <= open_to) & daily.day_index.between(1, 30)]
    d = d.drop_duplicates(["movieCd", "day_index"])  # 중복 행 제거
    cnt = d.groupby("movieCd").day_index.nunique()
    return sorted(cnt[cnt == 30].index.tolist())


def build_row(g: pd.DataFrame, info: dict) -> dict:
    """영화 1편의 일별 데이터 g(1~30일차)와 상세정보 info → 학습 행 1개."""
    g = g.drop_duplicates("day_index").set_index("day_index").sort_index()
    w1 = g.loc[1:7]   # 입력용 구간
    w2 = g.loc[8:30]  # 정답 구간
    day1, day7 = w1.audiCnt.loc[1], w1.audiCnt.loc[7]
    genres = info["genres"].split("|") if info.get("genres") else []
    return {
        "movieCd": info["movieCd"], "movieNm": info["movieNm"], "openDt": g.openDt.iloc[0].date(),
        "genre": genres[0] if genres else "미상",
        "showTm": info["showTm"],
        "open_month": g.openDt.iloc[0].month,
        "day1_audi": day1,
        "day7_audi": day7,
        "first7_audi_sum": w1.audiCnt.sum(),
        "daily_avg_audi": w1.audiCnt.mean(),
        "decay_rate": calc_decay_rate(day1, day7),
        "avg_scrn": w1.scrnCnt.mean(),
        "avg_show": w1.showCnt.mean(),
        "y_audi_8_30": w2.audiCnt.sum(),
    }
