"""KOBIS 수집기: 원본 JSON 저장 → 영화코드 기준 통합 → CSV 변환.

데이터 흐름
  data/raw/kobis/daily/YYYYMMDD.json   일별 박스오피스 원본(날짜당 1파일; 있으면 재사용 → 중단 후 재개)
  data/raw/kobis/movie_info/<코드>.json  영화 상세 원본
  data/raw/kobis/movie_list/<이름>.json  영화 목록 검색 원본
  data/processed/kobis_*.csv           통합 CSV

주의: 일별 박스오피스 API 는 하루 최대 10편(상위)만 준다. 목록에 없는 날은
'관측되지 않음(결측)'이며 관객 수 0이 아니다. 그래서 영화별 '관측일' 표를 따로 만든다.
"""
from __future__ import annotations

import json
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd

from .kobis_client import KobisClient, KobisError

RAW_DIR = Path("data/raw/kobis")
OUT_DIR = Path("data/processed")

NUM_COLS = ["salesAmt", "salesAcc", "audiCnt", "audiAcc", "scrnCnt", "showCnt"]


def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def parse_date(s: str) -> date:
    return datetime.strptime(s.replace("-", ""), "%Y%m%d").date()


def date_range(start: date, end: date):
    d = start
    while d <= end:
        yield d
        d += timedelta(days=1)


class KobisCollector:
    def __init__(self, client: KobisClient, raw_dir: Path = RAW_DIR):
        self.client = client
        self.raw_dir = Path(raw_dir)
        self.client.error_log = self.client.error_log or self.raw_dir / "errors.jsonl"

    # ---- 1) 일별 박스오피스 -------------------------------------------------
    def fetch_daily(self, d: date, force: bool = False) -> dict:
        path = self.raw_dir / "daily" / f"{d:%Y%m%d}.json"
        if path.exists() and not force:
            return _read_json(path)
        data = self.client.get("daily_boxoffice", targetDt=f"{d:%Y%m%d}", itemPerPage=10)
        _write_json(path, data)
        return data

    def collect_daily_range(self, start: date, end: date) -> list[date]:
        """기간 반복 수집. 실패한 날짜 목록을 반환(나머지는 계속 진행)."""
        failed = []
        for d in date_range(start, end):
            try:
                self.fetch_daily(d)
            except KobisError:
                failed.append(d)  # 상세 원인은 errors.jsonl 에 기록됨
        return failed

    # ---- 2) 영화 목록 / 상세 ----------------------------------------------
    def search_movie(self, name: str, open_start: str | None = None, open_end: str | None = None,
                     force: bool = False) -> list[dict]:
        tag = f"{name}_{open_start or ''}_{open_end or ''}"
        path = self.raw_dir / "movie_list" / f"{tag}.json"
        if path.exists() and not force:
            data = _read_json(path)
        else:
            params = {"movieNm": name, "itemPerPage": 100}
            if open_start:
                params["openStartDt"] = open_start[:4]  # API 는 연도(YYYY)만 허용
            if open_end:
                params["openEndDt"] = open_end[:4]
            data = self.client.get("movie_list", **params)
            _write_json(path, data)
        movies = data["movieListResult"]["movieList"]
        # 개봉일(YYYYMMDD) 정밀 필터는 API 가 지원하지 않으므로 여기서 거른다
        return [m for m in movies
                if (not open_start or m["openDt"] >= open_start) and (not open_end or m["openDt"] <= open_end)]

    def fetch_movie_info(self, movie_cd: str, force: bool = False) -> dict:
        path = self.raw_dir / "movie_info" / f"{movie_cd}.json"
        if path.exists() and not force:
            data = _read_json(path)
        else:
            data = self.client.get("movie_info", movieCd=movie_cd)
            _write_json(path, data)
        return data["movieInfoResult"]["movieInfo"]

    # ---- 3) 통합 / CSV -----------------------------------------------------
    def build_daily_table(self, start: date, end: date) -> pd.DataFrame:
        """저장된 일별 원본을 읽어 (날짜, 영화) 단위 long 테이블 생성. 없는 날짜 파일은 건너뜀."""
        rows = []
        for d in date_range(start, end):
            path = self.raw_dir / "daily" / f"{d:%Y%m%d}.json"
            if not path.exists():
                continue
            for r in _read_json(path)["boxOfficeResult"]["dailyBoxOfficeList"]:
                rows.append({"targetDt": d, "movieCd": r["movieCd"], "movieNm": r["movieNm"],
                             "openDt": r["openDt"], "rank": r["rank"],
                             **{c: r[c] for c in NUM_COLS}})
        df = pd.DataFrame(rows)
        if df.empty:
            return df
        for c in NUM_COLS + ["rank"]:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        df["openDt"] = pd.to_datetime(df["openDt"].str.strip(), errors="coerce")
        df["targetDt"] = pd.to_datetime(df["targetDt"])
        df["day_index"] = (df["targetDt"] - df["openDt"]).dt.days + 1  # 개봉일=1일차
        return df

    @staticmethod
    def flatten_info(info: dict) -> dict:
        dist = [c["companyNm"] for c in info.get("companys", []) if c.get("companyPartNm") == "배급사"]
        return {
            "movieCd": info["movieCd"], "movieNm": info["movieNm"],
            "openDt": info.get("openDt", ""), "showTm": info.get("showTm", ""),
            "genres": "|".join(g["genreNm"] for g in info.get("genres", [])),
            "distributors": "|".join(dist),
            "nations": "|".join(n["nationNm"] for n in info.get("nations", [])),
        }

    def build_movie_table(self, movie_cds: list[str]) -> pd.DataFrame:
        return pd.DataFrame([self.flatten_info(self.fetch_movie_info(cd)) for cd in movie_cds])

    @staticmethod
    def coverage(daily: pd.DataFrame, movie_cd: str, upto_day: int = 30) -> dict:
        """영화 1편의 1~upto_day일차 중 관측된 일수. 미관측은 결측이며 0이 아니다."""
        m = daily[(daily.movieCd == movie_cd) & daily.day_index.between(1, upto_day)]
        seen = set(m.day_index)
        missing = [i for i in range(1, upto_day + 1) if i not in seen]
        return {"movieCd": movie_cd, "observed_days": len(seen), "expected_days": upto_day,
                "missing_ratio": round(len(missing) / upto_day, 3),
                "missing_day_index": missing,
                "observed_1_7": sum(1 for i in seen if i <= 7),
                "observed_8_30": sum(1 for i in seen if i >= 8)}

    def export_csv(self, daily: pd.DataFrame, movies: pd.DataFrame, tag: str) -> tuple[Path, Path]:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        merged = daily.merge(movies.drop(columns=["movieNm", "openDt"]), on="movieCd", how="left")
        p1 = OUT_DIR / f"kobis_daily_merged_{tag}.csv"
        p2 = OUT_DIR / f"kobis_movies_{tag}.csv"
        merged.to_csv(p1, index=False, encoding="utf-8-sig")
        movies.to_csv(p2, index=False, encoding="utf-8-sig")
        return p1, p2
