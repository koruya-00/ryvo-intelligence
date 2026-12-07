"""MARKET SCAN — M01 전체 시장 규모 / M02 성장률 / M03 장르별 시장 매력도.

★ 중요한 데이터 범위 ★
 KOBIS 일별 박스오피스 API 는 하루 TOP10 만 제공한다. 따라서 여기서 합산하는 값은
 '전체 극장 시장'이 아니라 **'분석 표본(일별 TOP10 합계)'** 이다. 화면에도 항상 그렇게 표시한다.
 공식 연도별 전체 통계(KOBIS 통계 파일)를 data/external/official_yearly.csv
 (컬럼: year,audience,sales) 로 직접 넣어 두면 함께 비교 출력한다. 자동 다운로드는 하지 않는다.

실행:  python -m src.modules.market_scan
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.collectors.kobis_collector import KobisCollector
from src.preprocessing.build_training import END, START

SAMPLE_NOTE = "※ 분석 표본 = 일별 박스오피스 TOP10 합계 (전체 시장 규모 아님)"
OFFICIAL = Path("data/external/official_yearly.csv")
SUMMARY = Path("data/processed/movie_summary.csv")
MIN_GENRE_FILMS = 20
MIN_GENRE_COMPARISONS = 5


def load_daily() -> pd.DataFrame:
    # API 호출 없이 저장된 원본만 읽는다(client 불필요)
    col = KobisCollector.__new__(KobisCollector)
    col.raw_dir = Path("data/raw/kobis")
    return col.build_daily_table(START, END)


def market_size(daily: pd.DataFrame) -> pd.DataFrame:
    """M01: 연도별 표본 관객 수·매출액. 2026년은 일부 기간만 수집돼 제외하고, 일수를 함께 표시."""
    d = daily.assign(year=daily.targetDt.dt.year)
    t = d.groupby("year").agg(관객수=("audiCnt", "sum"), 매출액=("salesAmt", "sum"),
                              수집일수=("targetDt", "nunique"), 영화수=("movieCd", "nunique"))
    t = t[t.수집일수 >= 365]  # 완전한 연도만
    if OFFICIAL.exists():
        off = pd.read_csv(OFFICIAL).set_index("year")
        t["공식_관객수"] = off["audience"]; t["공식_매출액"] = off["sales"]
        t["표본/공식(관객)"] = (t.관객수 / t.공식_관객수).round(3)
    return t


def growth(t: pd.DataFrame) -> pd.DataFrame:
    """M02: 전년 대비 성장률(%). 첫 해는 비교 대상이 없어 결측."""
    g = pd.DataFrame({"관객수_YoY(%)": t.관객수.pct_change() * 100,
                      "매출액_YoY(%)": t.매출액.pct_change() * 100})
    g["평균티켓가(원)"] = (t.매출액 / t.관객수).round(0)
    return g.round(1)


def genre_table(
    summary: pd.DataFrame, open_from="2023-01-01", open_to="2025-12-31"
) -> tuple[pd.DataFrame, int]:
    """M03: 장르별 작품 수·관객 수. 개봉일이 분석 기간 안인 영화만(재개봉/장기상영 제외)."""
    s = summary[(summary.openDt >= open_from) & (summary.openDt <= open_to)]
    g = s.groupby("genre").audi_acc_obs.agg(작품수="count", 총관객수="sum", 평균="mean", 중앙값="median")
    g["관객비중(%)"] = g.총관객수 / g.총관객수.sum() * 100
    g["평균지수"] = g.평균 / s.audi_acc_obs.mean()  # 1.0 = 전체 작품 평균
    g["표본주의"] = (g.작품수 < 5).map({True: "작품 5편 미만", False: ""})
    return g.sort_values("총관객수", ascending=False).round(1), len(s)


def market_insights(
    growth_table: pd.DataFrame, genre_stats: pd.DataFrame
) -> list[str]:
    """기존 성장률·장르 집계표에서 시장 해석 문장 네 개를 만든다."""
    comparable = growth_table.dropna(subset=["관객수_YoY(%)"]).sort_index()
    if comparable.empty:
        growth_text = "선택 기간에는 전년 비교 자료가 없어 표본 시장 성장 추세를 판단하기 어렵습니다."
    else:
        latest = comparable.iloc[-1]
        year = comparable.index[-1]
        audience_growth = float(latest["관객수_YoY(%)"])
        if audience_growth > 2:
            trend = "성장"
        elif audience_growth < -2:
            trend = "감소"
        else:
            trend = "정체"
        growth_text = (
            f"{year}년 TOP10 표본 관객 수는 전년 대비 "
            f"{audience_growth:+.1f}%로 {trend} 추세"
        )
        sales_growth = latest.get("매출액_YoY(%)")
        if pd.notna(sales_growth):
            growth_text = (
                f"{growth_text}이며, 표본 매출액은 "
                f"{float(sales_growth):+.1f}%였습니다."
            )
        else:
            growth_text = f"{growth_text}입니다."

    if genre_stats.empty:
        return [
            growth_text,
            "분석 기간에 장르별 관객 자료가 없어 수요 규모를 비교하기 어렵습니다.",
            "작품당 관객 중앙값을 계산할 자료가 없어 장르별 흥행 실적 비교를 보류합니다.",
            "장르 표본이 없어 우선 시장을 추천하지 않으며, 수집 표본은 굿즈·게임 수요를 뜻하지 않습니다.",
        ]
    reliable = genre_stats[
        (genre_stats["작품수"] >= MIN_GENRE_FILMS)
        & genre_stats["총관객수"].notna()
        & genre_stats["중앙값"].notna()
    ]
    if reliable.empty:
        return [
            growth_text,
            f"분석 기간에 작품 수 {MIN_GENRE_FILMS}편 이상인 장르가 없어 수요 규모를 비교하기 어렵습니다.",
            "표본이 충분한 장르가 없어 작품당 관객 중앙값에 따른 흥행 실적 비교도 보류합니다.",
            "소표본 장르를 우선 시장으로 추천하지 않으며, 모든 관객 수는 TOP10 관측 표본으로 굿즈·게임 수요를 뜻하지 않습니다.",
        ]

    scale_leader = reliable.sort_values("총관객수", ascending=False).iloc[0]
    median_leader = reliable.sort_values("중앙값", ascending=False).iloc[0]
    scale_name = str(scale_leader.name)
    median_name = str(median_leader.name)
    scale_text = (
        f"작품 수 {MIN_GENRE_FILMS}편 이상 장르 중 누적 관객 규모 1위는 "
        f"{scale_name}({scale_leader['총관객수']:,.0f}명·"
        f"{int(scale_leader['작품수'])}편)이며, 작품당 관객 중앙값은 "
        f"{scale_leader['중앙값']:,.0f}명입니다."
    )
    median_text = (
        f"같은 기준에서 작품당 관객 중앙값 1위는 "
        f"{median_name}({median_leader['중앙값']:,.0f}명·"
        f"{int(median_leader['작품수'])}편, 누적 관객 "
        f"{median_leader['총관객수']:,.0f}명)입니다."
    )

    ranks = reliable[["총관객수", "중앙값"]].rank(
        ascending=False, method="min"
    )
    priority = reliable.loc[(ranks["총관객수"] + ranks["중앙값"]).idxmin()]
    priority_name = str(priority.name)
    if OFFICIAL.exists():
        scope_note = (
            "장르별 값은 TOP10 관측 표본이며 공식 전체 시장 통계와 구분해야 합니다."
        )
    else:
        scope_note = (
            "공식 전체 시장 통계는 확보되지 않았고, 이 표본만으로 굿즈·게임 수요를 단정할 수 없습니다."
        )
    priority_text = (
        f"누적 관객 규모와 작품당 중앙값 순위를 함께 본 1차 검토 후보는 "
        f"{priority_name}({priority['총관객수']:,.0f}명·"
        f"{int(priority['작품수'])}편·중앙값 {priority['중앙값']:,.0f}명)입니다. "
        f"{scope_note}"
    )
    return [growth_text, scale_text, median_text, priority_text]


def genre_expected_position(
    training: pd.DataFrame,
    movie_cd: str,
    genre: str,
    predicted_total: float,
) -> dict:
    """예상 30일 관객을 같은 장르 학습 영화들의 실제 중앙값과 비교한다."""
    required = {"movieCd", "genre", "first7_audi_sum", "y_audi_8_30"}
    missing = required - set(training.columns)
    if missing:
        raise ValueError(f"학습 데이터에 필요한 열이 없습니다: {sorted(missing)}")

    sample = training[training.genre == genre].drop_duplicates("movieCd").copy()
    sample = sample[sample.movieCd.astype(str) != str(movie_cd)]
    sample["actual_30d"] = (
        pd.to_numeric(sample.first7_audi_sum, errors="coerce")
        + pd.to_numeric(sample.y_audi_8_30, errors="coerce")
    )
    sample = sample.dropna(subset=["actual_30d"])
    count = len(sample)
    median = (
        float(sample.actual_30d.median())
        if count >= MIN_GENRE_COMPARISONS
        else None
    )
    if median is None:
        conclusion = "표본 부족"
    elif median == 0 and predicted_total > median:
        conclusion = "같은 장르 비교 표본의 중앙값보다 높습니다."
    elif predicted_total > median:
        conclusion = f"같은 장르 비교 표본의 중앙값보다 {((predicted_total / median) - 1) * 100:.1f}% 높습니다."
    elif predicted_total < median:
        conclusion = f"같은 장르 비교 표본의 중앙값보다 {(1 - (predicted_total / median)) * 100:.1f}% 낮습니다."
    else:
        conclusion = "같은 장르 비교 표본의 중앙값과 같습니다."

    return {
        "비교 장르": genre,
        "비교 편수": count,
        "예상 30일 총관객": float(predicted_total),
        "장르 30일 실제 관객 중앙값": median,
        "비교 결과": conclusion,
    }


def main() -> None:
    daily = load_daily()
    t = market_size(daily)
    growth_table = growth(t)
    print("[M01] 연도별 시장 규모 (표본)\n", SAMPLE_NOTE)
    print(t.to_string())
    print("\n[M02] 전년 대비 성장률 (표본 기준)\n", SAMPLE_NOTE)
    print(growth_table.to_string())
    if not OFFICIAL.exists():
        print(f"\n(공식 전체 통계 미확보: 필요하면 {OFFICIAL} 에 year,audience,sales 를 넣으세요)")
    g, n = genre_table(pd.read_csv(SUMMARY, parse_dates=["openDt"]))
    print("\n[Market Insights]")
    for sentence in market_insights(growth_table, g):
        print(f"- {sentence}")
    print(f"\n[M03] 장르별 시장 매력도 — 개봉 2023~2025, 표본 TOP10 진입작 {n}편")
    print("관객 수 = 표본에서 관측된 누적 관객(TOP10 이탈 시 과소 가능). 평균지수 1.0 = 전체 평균")
    print(g.to_string())


if __name__ == "__main__":
    main()
