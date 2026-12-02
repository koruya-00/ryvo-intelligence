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


def genre_table(summary: pd.DataFrame, open_from="2023-01-01", open_to="2025-12-31") -> pd.DataFrame:
    """M03: 장르별 작품 수·관객 수. 개봉일이 분석 기간 안인 영화만(재개봉/장기상영 제외)."""
    s = summary[(summary.openDt >= open_from) & (summary.openDt <= open_to)]
    g = s.groupby("genre").audi_acc_obs.agg(작품수="count", 총관객수="sum", 평균="mean", 중앙값="median")
    g["관객비중(%)"] = g.총관객수 / g.총관객수.sum() * 100
    g["평균지수"] = g.평균 / s.audi_acc_obs.mean()  # 1.0 = 전체 작품 평균
    g["표본주의"] = (g.작품수 < 5).map({True: "작품 5편 미만", False: ""})
    return g.sort_values("총관객수", ascending=False).round(1), len(s)


def main() -> None:
    daily = load_daily()
    t = market_size(daily)
    print("[M01] 연도별 시장 규모 (표본)\n", SAMPLE_NOTE)
    print(t.to_string())
    print("\n[M02] 전년 대비 성장률 (표본 기준)\n", SAMPLE_NOTE)
    print(growth(t).to_string())
    if not OFFICIAL.exists():
        print(f"\n(공식 전체 통계 미확보: 필요하면 {OFFICIAL} 에 year,audience,sales 를 넣으세요)")
    g, n = genre_table(pd.read_csv(SUMMARY, parse_dates=["openDt"]))
    print(f"\n[M03] 장르별 시장 매력도 — 개봉 2023~2025, 표본 TOP10 진입작 {n}편")
    print("관객 수 = 표본에서 관측된 누적 관객(TOP10 이탈 시 과소 가능). 평균지수 1.0 = 전체 평균")
    print(g.to_string())


if __name__ == "__main__":
    main()
