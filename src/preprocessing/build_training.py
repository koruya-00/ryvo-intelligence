"""STEP 02 파이프라인: 수집 → 선별 → 전처리 → data/processed/training.csv

실행:  python -m src.preprocessing.build_training --collect   (수집 포함, 캐시 재사용)
       python -m src.preprocessing.build_training              (이미 받은 원본만 사용)
"""
from __future__ import annotations

import argparse
from datetime import date

import pandas as pd

from src.collectors.kobis_client import KobisClient, KobisError
from src.collectors.kobis_collector import KobisCollector, date_range
from src.preprocessing.features import build_row, select_complete_movies

START, END = date(2023, 1, 1), date(2026, 1, 30)   # 2025-12 개봉작의 30일차까지 포함
OPEN_FROM, OPEN_TO = "2023-01-01", "2025-12-31"
TARGET = 100


def collect(col: KobisCollector) -> None:
    """일별 박스오피스 수집. 캐시된 날짜는 호출하지 않음. 연속 실패 시(한도 초과 등) 중단."""
    streak = 0
    for d in date_range(START, END):
        cached = (col.raw_dir / "daily" / f"{d:%Y%m%d}.json").exists()
        try:
            col.fetch_daily(d)
            streak = 0
        except KobisError:
            streak += 1
            if streak >= 5:
                print("연속 실패 5회 → 중단(한도 초과 가능). 나중에 다시 실행하면 이어서 수집합니다.")
                return
        if not cached and d.day == 1:
            print(f"진행: {d} (호출 {col.client.call_count})", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--collect", action="store_true")
    a = ap.parse_args()
    col = KobisCollector(KobisClient())
    if a.collect:
        collect(col)
    daily = col.build_daily_table(START, END)
    daily["openDt"] = pd.to_datetime(daily["openDt"])
    daily = daily.dropna(subset=["openDt", "audiCnt"])
    ok = select_complete_movies(daily, OPEN_FROM, OPEN_TO)
    print(f"1~30일차 완전 확보 영화: {len(ok)}편 (목표 {TARGET})")
    rows = []
    for cd in ok[:]:
        try:
            info = col.flatten_info(col.fetch_movie_info(cd))
        except KobisError:
            continue
        rows.append(build_row(daily[daily.movieCd == cd], info))
    df = pd.DataFrame(rows).drop_duplicates("movieCd")
    # 전처리: 숫자형 강제 변환, 상영시간 0/결측은 결측으로 두고 중앙값 대치(대치 사실은 플래그로 기록)
    df["showTm"] = pd.to_numeric(df["showTm"], errors="coerce").replace(0, pd.NA)
    df["showTm_imputed"] = df["showTm"].isna().astype(int)
    df["showTm"] = df["showTm"].fillna(df["showTm"].median())
    df.to_csv("data/processed/training.csv", index=False, encoding="utf-8-sig")
    print(df.shape, "→ data/processed/training.csv")
    print(df.isna().sum()[lambda s: s > 0].to_dict() or "결측 없음")


if __name__ == "__main__":
    main()
