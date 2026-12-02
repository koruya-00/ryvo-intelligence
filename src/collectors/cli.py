"""수집기 실행 진입점.  사용법(프로젝트 루트에서):
  python -m src.collectors.cli daily --start 20240222 --end 20240331
  python -m src.collectors.cli movie --name 파묘 --open-start 20240201 --open-end 20240331
  python -m src.collectors.cli pilot
"""
from __future__ import annotations

import argparse
import json
import sys

from .kobis_client import KobisClient, KobisError, MissingApiKey
from .kobis_collector import KobisCollector, parse_date
from datetime import timedelta

# 파일럿 대상: (영화명, 개봉일 범위 시작, 끝) — 동명 영화 구분용
PILOT = [("웡카", "20240101", "20240229"), ("파묘", "20240201", "20240331"),
         ("서울의 봄", "20231101", "20231130"), ("범죄도시4", "20240401", "20240430"),
         ("인사이드 아웃 2", "20240601", "20240630")]


def pick(cands: list[dict], name: str) -> dict | None:
    exact = [c for c in cands if c["movieNm"].replace(" ", "") == name.replace(" ", "")]
    return (exact or cands or [None])[0]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="ryvo-collect")
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("daily"); d.add_argument("--start", required=True); d.add_argument("--end", required=True)
    m = sub.add_parser("movie"); m.add_argument("--name", required=True)
    m.add_argument("--open-start"); m.add_argument("--open-end")
    sub.add_parser("pilot")
    a = ap.parse_args(argv)
    try:
        col = KobisCollector(KobisClient())
    except MissingApiKey as e:
        print(f"[중단] {e}"); return 2
    try:
        if a.cmd == "daily":
            s, e = parse_date(a.start), parse_date(a.end)
            failed = col.collect_daily_range(s, e)
            print(f"완료. API 호출 {col.client.call_count}회, 실패 날짜 {len(failed)}개 {failed[:5]}")
        elif a.cmd == "movie":
            for c in col.search_movie(a.name, a.open_start, a.open_end):
                print(c["movieCd"], c["movieNm"], c["openDt"], c.get("genreAlt"))
        else:
            run_pilot(col)
    except KobisError as e:
        print(f"[오류] {e}"); return 1
    return 0


def run_pilot(col: KobisCollector) -> None:
    import pandas as pd
    found = []
    for name, s, e in PILOT:
        c = pick(col.search_movie(name, s, e), name)
        if not c:
            print(f"- {name}: 목록 검색 결과 없음"); continue
        found.append(c); print(f"- {name}: {c['movieCd']} 개봉 {c['openDt']}")
    for c in found:
        o = parse_date(c["openDt"])
        failed = col.collect_daily_range(o, o + timedelta(days=29))
        if failed:
            print(f"  {c['movieNm']} 실패 날짜: {failed}")
    cds = [c["movieCd"] for c in found]
    movies = col.build_movie_table(cds)
    start = min(parse_date(c["openDt"]) for c in found)
    end = max(parse_date(c["openDt"]) for c in found) + timedelta(days=29)
    daily = col.build_daily_table(start, end)
    daily = daily[daily.movieCd.isin(cds)]
    cov = pd.DataFrame([col.coverage(daily, cd) for cd in cds])
    print(cov.drop(columns="missing_day_index").to_string(index=False))
    p1, p2 = col.export_csv(daily, movies, "pilot")
    cov.to_csv(p1.parent / "kobis_coverage_pilot.csv", index=False, encoding="utf-8-sig")
    print("저장:", p1, p2)


if __name__ == "__main__":
    sys.exit(main())
