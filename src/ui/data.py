"""UI 공통: Streamlit 캐시를 적용한 데이터 로더 (화면 조작 때마다 재수집/재학습/재로딩이 일어나지 않도록)."""
from __future__ import annotations

import streamlit as st

from src.modules import ip_scout, market_scan

# 화면이 의존하는 파일과 그 생성 명령 (없으면 화면에서 안내)
REQUIRED = {
    "data/raw/kobis/daily": "python -m src.preprocessing.build_training --collect   # KOBIS_API_KEY 필요(.env)",
    "data/processed/movie_summary.csv": "python -m src.preprocessing.build_summary",
}


@st.cache_data(show_spinner="일별 박스오피스 데이터를 불러오는 중...")
def get_daily():
    return market_scan.load_daily()


@st.cache_data
def get_summary():
    return ip_scout.load_summary()


@st.cache_data
def get_genres() -> list[str]:
    s = get_summary()
    return sorted(s.genre.dropna().unique())


@st.cache_data
def get_distributors() -> list[tuple[str, int]]:
    """개봉 2023년 이후 작품이 있는 배급사와 작품 수(많은 순)."""
    s = get_summary()
    s = s[s.openDt >= "2023-01-01"]
    names = s.distributors.fillna("").str.split("|").explode()
    vc = names[names != ""].value_counts()
    return list(vc.items())


def pw(kind: str, label: str, key: str, default=None, options=None, container=st, **kw):
    """상태 유지 위젯. 값은 'w_<key>' 위젯과 별도로 's_<key>' 에 저장해 두었다가, 메뉴를 다녀온 뒤 다시 그릴 때
    기본값으로 복원한다(Streamlit 은 화면에 없는 위젯 값을 지우므로)."""
    stored = st.session_state.get("s_" + key, default)
    fn, wkey = getattr(container, kind), "w_" + key
    if kind in ("selectbox", "radio"):
        idx = options.index(stored) if stored in options else (options.index(default) if default in options else 0)
        v = fn(label, options, index=idx, key=wkey, **kw)
    elif kind == "multiselect":
        v = fn(label, options, default=[x for x in (stored or []) if x in options], key=wkey, **kw)
    elif kind == "select_slider":
        v = fn(label, options=options, value=stored, key=wkey, **kw)
    else:  # text_input, number_input, slider
        v = fn(label, value=stored, key=wkey, **kw)
    st.session_state["s_" + key] = v
    return v


@st.cache_data(show_spinner="KOBIS 에서 영화 정보를 조회하는 중...", ttl=3600)
def kobis_lookup(name: str):
    """분석 데이터에 없는 영화를 KOBIS 목록/상세 API 로 조회(기존 수집기 재사용, 원본은 캐시 파일 재사용).
    반환: (영화 후보 목록, 오류 메시지). API 키는 화면/로그에 노출하지 않는다."""
    from src.collectors.kobis_client import KobisClient, KobisError, MissingApiKey
    from src.collectors.kobis_collector import KobisCollector
    try:
        col = KobisCollector(KobisClient())
        cands = col.search_movie(name)[:15]
        return [{"movieCd": c["movieCd"], "movieNm": c["movieNm"], "openDt": c["openDt"],
                 "genre": c.get("genreAlt", "")} for c in cands], None
    except MissingApiKey as e:
        return [], str(e)
    except KobisError as e:
        return [], f"KOBIS 조회 실패: {e}"


@st.cache_data(show_spinner=False, ttl=3600)
def kobis_info(movie_cd: str):
    from src.collectors.kobis_client import KobisClient
    from src.collectors.kobis_collector import KobisCollector
    col = KobisCollector(KobisClient())
    return col.flatten_info(col.fetch_movie_info(movie_cd))
