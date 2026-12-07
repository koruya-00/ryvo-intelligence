"""IP SCOUT 화면 (I01 프로필·I02 관객 도달·I03 지속성 / I06 서비스별 IP 확장 평가 / I07 배급사 포트폴리오).
계산은 src/modules/ip_scout.py 재사용."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.modules import ip_scout as ip, strategy_lab as sl
from src.ui import reports, style
from src.ui.data import REQUIRED, get_daily, get_distributors, get_summary, kobis_info, pw, kobis_lookup


def render() -> None:
    style.page_header("IP SCOUT", "영화 IP의 흥행 실적, 서비스별 확장 적합성, 배급사 포트폴리오를 분석합니다.")
    if not style.need_files(REQUIRED):
        return
    t1, t2, t3 = st.tabs(["영화 IP 분석", "IP 확장 평가", "배급사 분석"])
    with t1:
        movie_tab()
    with t2:
        expand_tab()
    with t3:
        distributor_tab()


# ---------------------------------------------------------------- 영화 IP 분석
def movie_tab() -> None:
    summary = get_summary()
    q = pw("text_input", "영화명 검색", "ip_query", "", placeholder="예: 웡카, 파묘, 서울의 봄")
    if not q.strip():
        st.info("영화명을 입력하면 분석 범위(2023-01~2026-01 TOP10 진입작) 안에서 검색합니다.")
        return
    found = ip.find_movies(summary, q.strip())
    if found.empty:
        not_in_scope(q.strip())
        return
    opts = {f"{r.movieNm}  ({r.openDt.date() if pd.notna(r.openDt) else '개봉일 미상'})  {r.movieCd}": r.movieCd
            for r in found.itertuples()}
    label = pw("selectbox", f"검색 결과 {len(found)}편 — 분석할 영화 선택", "ip_pick", None, options=list(opts))
    row = found[found.movieCd == opts[label]].iloc[0]
    p = ip.profile(row)

    st.subheader(p["영화명"])
    k = st.columns(4)
    with k[0]:
        style.card("개봉일", str(p["개봉일"]))
    with k[1]:
        style.card("장르", p["장르"] or "미상")
    with k[2]:
        style.card("상영시간", f"{p['상영시간(분)']:.0f}분" if p["상영시간(분)"] != "미상" else "미상")
    with k[3]:
        style.card("배급사", p["배급사"])
    st.write("")
    k = st.columns(3)
    with k[0]:
        style.card("확보 누적 관객", style.people(p["확보 누적 관객(명)"]), "TOP10 진입 마지막 일자 기준", accent=True)
    with k[1]:
        style.card("확보 누적 매출", style.won(p["확보 누적 매출(원)"]), "TOP10 진입 마지막 일자 기준")
    with k[2]:
        style.card("관측 일수", f"{p['관측일수']}일", f"마지막 관측일 {p['마지막 관측일']}")
    style.note("관객·매출은 일별 박스오피스 <b>TOP10에 진입한 날만</b> 관측됩니다. 이후 관객은 포함되지 않았고(0이 아님), 최종 누적은 더 클 수 있습니다.")

    daily = get_daily()
    g = daily[(daily.movieCd == row.movieCd)].drop_duplicates("day_index").sort_values("day_index")
    g = g[g.day_index >= 1]
    fig = go.Figure(go.Bar(x=g.day_index, y=g.audiCnt, marker_color=style.ACCENT, name="일별 관객"))
    fig.update_layout(title="일별 관객 수 (명, 개봉 후 경과일 기준, TOP10 진입일만)", xaxis_title="개봉 N일차", yaxis_title="명")
    st.plotly_chart(style.style_fig(fig), width="stretch")

    st.subheader("30일 흥행 전망")
    style.note(
        "첫 7일 실적을 바탕으로 한 전망은 <b>콘텐츠 공개 시기를 판단하는 보조 지표</b>입니다. "
        "실제 소비자 수요나 사업 성공 확률을 뜻하지 않습니다."
    )
    forecast_result = None
    forecast_reason = None
    try:
        features = sl.features_from_first7(g, row)
    except ValueError as exc:
        forecast_reason = str(exc)
    else:
        if pd.isna(features["showTm"]) or features["showTm"] <= 0:
            forecast_reason = "상영시간 정보가 없어 예측 입력을 만들 수 없습니다."
        elif any(pd.isna(value) for value in features.values()):
            forecast_reason = "첫 7일 실적 또는 기본정보에 결측이 있어 예측할 수 없습니다."
        elif not Path("models/best_model.joblib").exists():
            forecast_reason = "저장된 예측 모델 파일이 없어 예측할 수 없습니다."
        else:
            forecast_result = sl.forecast(features)

    if forecast_result is None:
        st.info(f"30일 흥행 전망을 계산할 수 없습니다: {forecast_reason}")
    else:
        forecast_cols = st.columns(3)
        with forecast_cols[0]:
            style.card(
                "8~30일차 추가 예상 관객",
                style.people(forecast_result["extra_8_30_pred"]),
                "모델 예측",
                accent=True,
            )
        with forecast_cols[1]:
            style.card(
                "30일 예상 총관객",
                style.people(forecast_result["total_30d_pred"]),
                "첫 7일 실제 + 8~30일차 예상",
                accent=True,
            )
        with forecast_cols[2]:
            ratio = forecast_result["sustain_ratio"]
            ratio_text = f"{ratio:.2f}배" if pd.notna(ratio) else "계산 불가"
            ratio_detail = (
                "향후 23일 일평균 ÷ 첫 7일 일평균"
                if pd.notna(ratio)
                else "첫 7일 일평균이 0명"
            )
            style.card("흥행 지속성 비율", ratio_text, ratio_detail)

    pr = ip.persistence(daily, row.movieCd)
    wk = pr["주차별"]
    st.subheader("흥행 지속성")
    a, b = st.columns([3, 2])
    fig = go.Figure(go.Bar(x=[f"{int(w)}주차" for w in wk.index], y=wk.일평균관객, marker_color="#FFFFFF"))
    fig.update_layout(title="주차별 일평균 관객 수 (명)", yaxis_title="명")
    a.plotly_chart(style.style_fig(fig, 320), width="stretch")
    with b:
        st.dataframe(wk.rename_axis("주차"), width="stretch")
        d = pr["1→7일차 감소율"]
        st.caption(f"1→7일차 감소율: {d if not isinstance(d, float) else f'{d:.3f}'}  (음수면 7일차가 1일차보다 많음 — 주말 효과 등)")
        st.caption(pr["관측"])
    reports.download(
        "현재 분석 리포트 (Markdown)",
        reports.movie_report(
            p,
            wk,
            pr["1→7일차 감소율"],
            forecast_result,
            forecast_reason,
        ),
        f"ryvo_ip_{row.movieCd}.md",
        "dl_ip_movie",
    )


def not_in_scope(name: str) -> None:
    st.warning(f"'{name}' 은(는) 분석 범위(2023-01~2026-01 TOP10 진입작)에 없습니다. KOBIS 영화 목록에서 기본정보만 조회할 수 있습니다.")
    if not st.button("KOBIS 에서 조회", key="ip_kobis_btn"):
        return
    cands, err = kobis_lookup(name)
    if err:
        st.error(err)
        st.caption("API 키는 프로젝트 폴더의 .env 파일에 KOBIS_API_KEY=... 로 저장하세요 (.env.example 참고).")
        return
    if not cands:
        st.info("KOBIS 영화 목록에서도 찾을 수 없습니다.")
        return
    st.dataframe(pd.DataFrame(cands).rename(columns={"movieCd": "영화코드", "movieNm": "영화명", "openDt": "개봉일", "genre": "장르"}),
                 width="stretch")
    info = kobis_info(cands[0]["movieCd"])
    st.markdown(f"**{info['movieNm']}** — 장르 {info['genres'] or '미확보'} · 상영시간 {info['showTm'] or '미확보'}분 · "
                f"배급사 {info['distributors'] or '미확보'}")
    style.note("관객 수·매출액은 <b>미확보</b>입니다. 이 영화는 일별 TOP10 수집 범위에 없어 흥행 실적을 제공할 수 없습니다.", warn=True)


# ---------------------------------------------------------------- IP 확장 평가
def expand_tab() -> None:
    summary = get_summary().sort_values("openDt", ascending=False)
    if summary.empty:
        st.info("평가할 영화 정보가 없습니다.")
        return
    labels = {
        f"{row.movieNm} — {row.openDt.date()} ({row.movieCd})": row.movieCd
        for row in summary.itertuples()
    }
    wonka = summary[summary.movieNm == "웡카"]
    default_code = wonka.iloc[0].movieCd if not wonka.empty else summary.iloc[0].movieCd
    default_label = next(label for label, code in labels.items() if code == default_code)
    selected_label = pw(
        "selectbox",
        "평가 대상 영화 (KOBIS)",
        "ex_movie",
        default_label,
        options=list(labels),
    )
    movie = summary[summary.movieCd == labels[selected_label]].iloc[0]
    movie_info = ip.profile(movie)
    profile_cols = st.columns(3)
    with profile_cols[0]:
        style.card("영화", movie_info["영화명"], str(movie_info["개봉일"]))
    with profile_cols[1]:
        style.card("KOBIS 장르", movie_info["장르"] or "미확보")
    with profile_cols[2]:
        style.card(
            "TOP10 관측 누적 관객",
            style.people(movie_info["확보 누적 관객(명)"]),
            "최종 관객·상품/게임 수요와 다를 수 있음",
        )
    st.write("")
    mode = pw(
        "radio",
        "평가 방식",
        "ex_mode",
        "콘텐츠 특징 자동 평가",
        options=["콘텐츠 특징 자동 평가", "기존 12개 점수 직접 입력"],
        horizontal=True,
    )
    if mode == "콘텐츠 특징 자동 평가":
        st.markdown(
            "각 특징의 확인 수준을 선택합니다. ‘미확인’은 점수 계산에서 제외하고, "
            "수동 점수 입력은 기존 방식을 선택해 이용할 수 있습니다."
        )
        style.note(
            "규칙 변환: 없음 1점 · 약함 2점 · 보통 3점 · 뚜렷함 5점. "
            "제작 난이도는 낮을수록 실행 용이성 점수가 높습니다."
        )
    with st.form("expand_form"):
        if mode == "콘텐츠 특징 자동 평가":
            features = {}
            cols = st.columns(2)
            for index, (key, label) in enumerate(ip.CONTENT_FEATURES.items()):
                options = (
                    ip.DIFFICULTY_CHOICES
                    if key == "production_difficulty"
                    else ip.FEATURE_CHOICES
                )
                features[key] = pw(
                    "selectbox",
                    label,
                    f"ex_feature_{key}",
                    "미확인",
                    options=options,
                    container=cols[index % 2],
                )
        else:
            scores: dict[str, int] = {}
            cols = st.columns(3)
            for col, (service, items) in zip(cols, ip.CRITERIA.items()):
                with col:
                    st.markdown(f"**{service}**")
                    for key, label in items.items():
                        scores[key] = pw(
                            "slider",
                            label,
                            f"ex_{key}",
                            3,
                            min_value=1,
                            max_value=5,
                        )
        rights = pw("radio", "IP 권리 확인 상태", "ex_rights", "미입력", options=["확인됨", "미확인", "미입력"], horizontal=True)
        go_eval = st.form_submit_button("평가 실행")
    if go_eval:
        rights_value = {"확인됨": True, "미확인": False, "미입력": None}[rights]
        result = (
            ip.evaluate_content_features(features, rights_value)
            if mode == "콘텐츠 특징 자동 평가"
            else ip.evaluate_services(scores, rights_value)
        )
        st.session_state["ip_eval"] = {
            "movieCd": movie.movieCd,
            "mode": mode,
            "result": result,
        }
    saved = st.session_state.get("ip_eval")
    if not saved or saved.get("movieCd") != movie.movieCd or saved.get("mode") != mode:
        st.info("특징을 입력하고 '평가 실행'을 누르세요.")
        return
    r = saved["result"]
    st.subheader(f"평가 결과 — {movie_info['영화명']}")
    k = st.columns(4)
    for col, (svc, v) in zip(k[:3], r["서비스"].items()):
        with col:
            score = v["점수(100점)"]
            score_text = f"{score:.1f}점" if score is not None else "정보 부족"
            detail = f"{v.get('정보량', '12/12')} 기준 활용"
            style.card(svc, score_text, detail, accent=svc in r["우선 검토"])
    with k[3]:
        style.card(
            "우선 검토 서비스",
            " · ".join(r["우선 검토"]) if r["우선 검토"] else "추가 정보 필요",
            "산출 가능한 서비스 중 최고 점수",
        )
    st.write("")
    names = list(r["서비스"])
    vals = [
        r["서비스"][service]["점수(100점)"]
        for service in names
    ]
    fig = go.Figure(go.Bar(x=names, y=vals, marker_color=[style.ACCENT if s in r["우선 검토"] else "#7C7C7C" for s in names],
                           text=[f"{v:.1f}" if v is not None else "정보 부족" for v in vals], textposition="outside"))
    fig.update_layout(title="서비스별 기획 적합성 점수", yaxis=dict(range=[0, 110], title="점"))
    st.plotly_chart(style.style_fig(fig, 320), width="stretch")
    if r["IP 권리 확인"].startswith("미확인"):
        style.note(f"<b>IP 권리 확인 상태:</b> {r['IP 권리 확인']}", warn=True)
    else:
        style.note(f"<b>IP 권리 확인 상태:</b> {r['IP 권리 확인']}")
    if "기획 방향" in r:
        st.subheader("기획 방향")
        for direction in r["기획 방향"]:
            st.markdown(f"- {direction}")
        st.subheader("추가 확인 필요 정보")
        for item in r["추가 확인"]:
            st.markdown(f"- {item}")
    for svc, v in r["서비스"].items():
        with st.expander(f"{svc} — 강점 / 부족 / 평가 근거", expanded=False):
            st.markdown("**강점(4점 이상):** " + (", ".join(v["강점"]) or "없음"))
            st.markdown("**부족한 항목(2점 이하):** " + (", ".join(v["부족"]) or "없음"))
            if isinstance(v["근거"], list):
                st.caption("근거: " + " / ".join(v["근거"]))
                if v.get("추가 확인"):
                    st.caption("미확인 기준: " + ", ".join(v["추가 확인"]))
            else:
                st.caption("근거: " + v["근거"])
    st.caption(r["주의"])
    reports.download("현재 평가 리포트 (Markdown)", reports.expand_report(movie_info["영화명"], r), "ryvo_ip_expand.md", "dl_ip_expand")


# ---------------------------------------------------------------- 배급사 분석
def distributor_tab() -> None:
    summary = get_summary()
    dist = get_distributors()
    q = pw("text_input", "배급사명 검색", "dist_query", "", placeholder="예: 쇼박스, 워너, CJ")
    options = [(n, c) for n, c in dist if q.strip().replace(" ", "") in n.replace(" ", "")] if q.strip() else dist
    if not options:
        st.warning("분석 범위에 해당 배급사가 없습니다.")
        return
    label = pw("selectbox", f"배급사 선택 ({len(options)}곳, 작품 수 순)", "dist_pick", None, options=[f"{n}  ({c}편)" for n, c in options])
    name = label.rsplit("  (", 1)[0]
    r = ip.distributor_portfolio(summary, name)
    if not r:
        st.warning("해당 배급사 작품이 분석 범위에 없습니다.")
        return
    style.note("<b>분석 범위:</b> 개봉 2023년 이후, 일별 TOP10에 진입한 작품만 포함합니다. 배급사의 전체 배급작이 아닙니다.")
    k = st.columns(3)
    with k[0]:
        style.card("분석 범위 내 배급 작품", f"{r['작품 수']}편", accent=True)
    with k[1]:
        style.card("작품당 관객 (평균)", style.people(r["작품당 관객 평균"]))
    with k[2]:
        style.card("작품당 관객 (중앙값)", style.people(r["작품당 관객 중앙값"]))
    st.write("")
    s = summary[summary.distributors.fillna("").str.contains(name, regex=False) & (summary.openDt >= "2023-01-01")]
    s = s.sort_values("audi_acc_obs", ascending=False)
    a, b = st.columns(2)
    comp = r["장르 구성(%)"].sort_values()
    fig = go.Figure(go.Bar(y=comp.index, x=comp.values, orientation="h", marker_color=style.ACCENT))
    fig.update_layout(title="장르별 작품 구성 (%)")
    a.plotly_chart(style.style_fig(fig, 340), width="stretch")
    top = s.head(10).iloc[::-1]
    fig = go.Figure(go.Bar(y=top.movieNm, x=top.audi_acc_obs / 1e4, orientation="h", marker_color="#FFFFFF"))
    fig.update_layout(title="작품별 확보 누적 관객 (만 명, 상위 10)")
    b.plotly_chart(style.style_fig(fig, 340), width="stretch")
    st.subheader("배급 작품 목록")
    lst = s[["movieNm", "openDt", "genre", "audi_acc_obs"]].rename(
        columns={"movieNm": "영화명", "openDt": "개봉일", "genre": "장르", "audi_acc_obs": "확보 누적 관객"})
    lst["개봉일"] = lst["개봉일"].dt.date
    st.dataframe(lst, width="stretch", hide_index=True,
                 column_config={"확보 누적 관객": st.column_config.NumberColumn(format="%d")})
    st.subheader("RYVO 협업 검토 방향")
    order = r["협업 검토 방향(장르 구성 기반 참고, 장르 비중 순)"]
    st.markdown(" > ".join(f"**{x}**" for x in order) + "  (장르 구성 비중이 높은 순)")
    st.caption("PLAY: 액션·범죄·스릴러·SF·미스터리·공포·어드벤처·판타지·전쟁 / SHOP: 애니메이션·가족·판타지·어드벤처·사극 / "
               "EXPLORE: 드라마·코미디·멜로·다큐·뮤지컬 (일부 장르는 중복 집계)")
    style.note("위 방향은 장르 구성에 따른 <b>참고용 규칙 결과</b>이며 실제 통계가 아닙니다. 배급사의 협업 의사나 IP 권리 보유 여부는 알 수 없습니다.", warn=True)
    d1, d2, _ = st.columns([1, 1, 2])
    with d1:
        reports.download("현재 분석 리포트 (Markdown)", reports.distributor_report(name, r, lst), "ryvo_distributor.md", "dl_dist_md")
    with d2:
        reports.download("배급 작품 목록 (CSV)", lst.to_csv(index=False), "ryvo_distributor_films.csv", "dl_dist_csv", csv=True)
