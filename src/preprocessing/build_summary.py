"""STEP 04 공통 데이터: 수집된 일별 원본 전체 → 영화별 요약표(movie_summary.csv).

- 일별 박스오피스(TOP10) 원본에 등장한 모든 영화의 상세정보(장르/배급사 등)를 수집(캐시 재사용)
- movie_summary.csv: 영화 1편 1행. 관객/매출 누적값은 '표본에서 마지막으로 관측된 값'이다.
  (TOP10 밖으로 밀리면 관측이 끊기므로 실제 최종 누적보다 작을 수 있음)
실행: python -m src.preprocessing.build_summary
"""
from __future__ import annotations

import pandas as pd

from src.collectors.kobis_client import KobisClient, KobisError
from src.collectors.kobis_collector import KobisCollector
from src.preprocessing.build_training import START, END

OUT = "data/processed/movie_summary.csv"


def main() -> None:
    col = KobisCollector(KobisClient())
    daily = col.build_daily_table(START, END)
    daily["openDt"] = pd.to_datetime(daily["openDt"], errors="coerce")
    streak, fails = 0, []
    for i, cd in enumerate(sorted(daily.movieCd.unique())):
        try:
            col.fetch_movie_info(cd); streak = 0
        except KobisError:
            fails.append(cd); streak += 1
            if streak >= 5:
                print("연속 실패 5회 → 중단. 다시 실행하면 이어서 수집합니다."); break
        if i % 100 == 0:
            print(f"상세 진행 {i} (호출 {col.client.call_count})", flush=True)
    rows = []
    for cd, g in daily.groupby("movieCd"):
        try:
            info = col.flatten_info(col.fetch_movie_info(cd))
        except Exception:
            continue  # 상세 미확보 영화는 요약에서 제외(결측 보존)
        g = g.sort_values("targetDt")
        rows.append({**info, "genre": info["genres"].split("|")[0] if info["genres"] else "미상",
                     "audi_acc_obs": g.audiAcc.max(), "sales_acc_obs": g.salesAcc.max(),
                     "obs_days": g.targetDt.nunique(),
                     "first_seen": g.targetDt.min().date(), "last_seen": g.targetDt.max().date()})
    df = pd.DataFrame(rows)
    df["openDt"] = pd.to_datetime(df["openDt"], format="%Y-%m-%d", errors="coerce").fillna(
        pd.to_datetime(df["openDt"], format="%Y%m%d", errors="coerce"))
    df.to_csv(OUT, index=False, encoding="utf-8-sig")
    print(f"{len(df)}편 → {OUT} (상세 실패 {len(fails)}편)")


if __name__ == "__main__":
    main()
