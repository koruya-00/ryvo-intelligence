"""MARKET SCAN 화면 (M01 시장 규모 / M02 성장률 / M03 장르별 매력도). 계산은 src/modules/market_scan.py 재사용."""
from __future__ import annotations

import html
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.modules import market_scan as ms, strategy_lab as sl
from src.ui import reports, style
from src.ui.data import REQUIRED, get_daily, get_genres, get_summary, pw


def render() -> None:
    style.page_header("MARKET SCAN", "연도별 극장 시장 규모, 성장률, 장르별 흥행 실적을 분석합니다.")
    if not style.need_files(REQUIRED):
        return
    daily, summary = get_daily(), get_summary()
    size = ms.market_size(daily)
    years = list(size.index)

    c1, c2 = st.columns([1, 2])
    y0, y1 = pw("select_slider", "분석 기간 (연도)", "ms_years", (years[0], years[-1]), options=years, container=c1)
    sel_genres = pw("multiselect", "장르 선택 (비우면 전체)", "ms_genres", [], options=get_genres(), container=c2, placeholder="전체 장르")

    style.note("<b>데이터 범위:</b> 연도별 수치는 KOBIS 일별 박스오피스 <b>TOP10 수집 표본의 합계</b>이며 전체 극장 시장 규모가 아닙니다. "
               "출처: KOBIS Open API, 수집 기간 2023-01-01 ~ 2026-01-30 (완전한 연도만 표시).")
    if not ms.OFFICIAL.exists():
        style.note("공식 전체 시장 통계는 확보하지 못했습니다. 공식 통계가 있으면 <b>data/external/official_yearly.csv</b> "
                   "(컬럼: year,audience,sales)로 저장하면 표본과 함께 비교됩니다.", warn=True)

    sz = size.loc[y0:y1]
    gr = ms.growth(size).loc[y0:y1]
    g_all, n_movies = ms.genre_table(summary, f"{y0}-01-01", f"{y1}-12-31")
    g = g_all[g_all.index.isin(sel_genres)] if sel_genres else g_all

    st.subheader("Market Insights")
    style.note("<br>".join(html.escape(text) for text in ms.market_insights(gr, g_all)))
    st.caption(
        f"관객 성장률 ±2% 이내는 정체로 분류합니다. 요약은 선택 기간 내 전체 장르를 비교하며, "
        f"작품 수 {ms.MIN_GENRE_FILMS}편 미만인 장르는 우선순위 산정에서 제외합니다. "
        "장르 선택은 아래 그래프와 표에 적용됩니다."
    )

    st.subheader("장르 내 예상 흥행 위치")
    st.caption(
        "첫 7일 실적이 확보되고 상영시간이 확인된 영화만 선택 목록에 표시합니다. "
        "상영시간 결측 또는 0 이하 영화는 임의 보정하지 않고 제외합니다."
    )
    model_path = Path("models/best_model.joblib")
    training_path = Path("data/processed/training.csv")
    if not model_path.exists() or not training_path.exists():
        missing_files = [
            str(path) for path in (model_path, training_path) if not path.exists()
        ]
        st.info(
            "예측 모델 또는 학습 데이터가 없어 장르 비교를 표시하지 않습니다. "
            f"기존 MARKET SCAN 분석은 계속 이용할 수 있습니다. 누락 파일: {', '.join(missing_files)}"
        )
    else:
        predictable = sl.predictable_movies(summary, daily)
        if predictable.empty:
            st.info("첫 7일 실적이 모두 확보된 영화가 없어 예측할 수 없습니다.")
        else:
            movie_options = {
                f"{row.movieNm} ({row.openDt.date()}) {row.movieCd}": row.movieCd
                for row in predictable.itertuples()
            }
            default_movie = next(
                (label for label in movie_options if label.startswith("웡카")),
                next(iter(movie_options)),
            )
            selected = pw(
                "selectbox",
                "영화 선택 — 첫 7일 실적 확보",
                "ms_pred_movie",
                default_movie,
                options=list(movie_options),
            )
            movie = predictable[
                predictable.movieCd.astype(str) == str(movie_options[selected])
            ].iloc[0]
            movie_daily = daily[daily.movieCd.astype(str) == str(movie.movieCd)]
            features = sl.features_from_first7(movie_daily, movie)
            prediction = sl.forecast(features)
            training = pd.read_csv(training_path, dtype={"movieCd": str})
            position = ms.genre_expected_position(
                training,
                str(movie.movieCd),
                str(movie.genre),
                prediction["total_30d_pred"],
            )

            results = st.columns(3)
            with results[0]:
                style.card(
                    "30일 예상 총관객",
                    style.people(position["예상 30일 총관객"]),
                    "첫 7일 실적 + 모델 예측",
                    accent=True,
                )
            with results[1]:
                style.card(
                    "같은 장르 비교 작품",
                    f"{position['비교 편수']}편",
                    "선택한 영화는 제외",
                )
            with results[2]:
                median = position["장르 30일 실제 관객 중앙값"]
                style.card(
                    "장르 실제 30일 관객 중앙값",
                    style.people(median) if median is not None else "표본 부족",
                    "비교 가능 작품 5편 이상 필요",
                )
            if median is None:
                st.info(
                    f"{position['비교 장르']} 장르의 비교 대상이 {position['비교 편수']}편으로 "
                    f"5편 미만이어서 흥행 위치 결론을 내리지 않습니다."
                )
            else:
                st.markdown(f"**비교 결과:** {position['비교 결과']}")
            style.note(
                "비교 대상은 training.csv에 포함된, TOP10에서 개봉 후 30일 모두 관측된 흥행작 표본입니다. "
                "각 영화의 실제 30일 관객(first7_audi_sum + y_audi_8_30) 중앙값과 비교하며, "
                "선택한 영화는 비교에서 제외합니다. 전체 개봉작을 대표하는 통계가 아닙니다. "
                "선택한 영화가 모델 학습 데이터에 포함됐을 수 있으므로, 이 결과를 해당 영화의 예측 정확도로 해석하면 안 됩니다."
            )

    report = reports.market_report(y0, y1, sel_genres, sz, gr, g, n_movies)

    def downloads() -> None:
        st.subheader("리포트 다운로드")
        d1, d2, _ = st.columns([1, 1, 2])
        with d1:
            reports.download("현재 분석 리포트 (Markdown)", report, f"ryvo_market_scan_{y0}-{y1}.md", "dl_ms_md")
        with d2:
            reports.download("장르별 표 (CSV)", g.rename_axis("장르").to_csv(), f"ryvo_genre_{y0}-{y1}.csv", "dl_ms_csv", csv=True)

    # ---- M01 핵심 수치 ----
    st.subheader("시장 규모 (표본)")
    k = st.columns(4)
    with k[0]:
        style.card("표본 관객 수 (기간 합계)", style.people(sz.관객수.sum()), f"{y0}~{y1}년 TOP10 합계", accent=True)
    with k[1]:
        style.card("표본 매출액 (기간 합계)", style.won(sz.매출액.sum()), f"{y0}~{y1}년 TOP10 합계")
    with k[2]:
        style.card("평균 티켓 가격", f"{sz.매출액.sum() / sz.관객수.sum():,.0f}원", "표본 매출 ÷ 관객")
    with k[3]:
        style.card("집계 일수", f"{int(sz.수집일수.sum()):,}일", "일별 TOP10 수집 일수")
    st.write("")

    a, b = st.columns(2)
    fig = go.Figure(go.Bar(x=sz.index.astype(str), y=sz.관객수 / 1e4, marker_color=style.ACCENT,
                           text=[f"{v / 1e4:,.0f}" for v in sz.관객수], textposition="outside"))
    fig.update_layout(title="연도별 표본 관객 수 (만 명)", yaxis_title="만 명")
    a.plotly_chart(style.style_fig(fig), width="stretch")
    fig = go.Figure(go.Bar(x=sz.index.astype(str), y=sz.매출액 / 1e8, marker_color="#FFFFFF",
                           text=[f"{v / 1e8:,.0f}" for v in sz.매출액], textposition="outside"))
    fig.update_layout(title="연도별 표본 매출액 (억 원)", yaxis_title="억 원")
    b.plotly_chart(style.style_fig(fig), width="stretch")

    if ms.OFFICIAL.exists():
        off = sz[[c for c in sz.columns if c.startswith("공식") or c.startswith("표본/")]]
        st.dataframe(off, width="stretch")

    # ---- M02 성장률 ----
    st.subheader("시장 성장률 (전년 대비, 표본 기준)")
    if len(gr.dropna(how="all")) == 0 or gr[["관객수_YoY(%)"]].dropna().empty:
        st.info("성장률은 전년 데이터가 있는 연도부터 계산됩니다. 기간을 2개 연도 이상으로 넓혀 보세요.")
    else:
        fig = go.Figure()
        fig.add_bar(x=gr.index.astype(str), y=gr["관객수_YoY(%)"], name="관객 수", marker_color=style.ACCENT)
        fig.add_bar(x=gr.index.astype(str), y=gr["매출액_YoY(%)"], name="매출액", marker_color="#7C7C7C")
        fig.update_layout(title="전년 대비 성장률 (%)", barmode="group", yaxis_title="%")
        st.plotly_chart(style.style_fig(fig, 320), width="stretch")
    st.dataframe(gr.rename_axis("연도"), width="stretch")
    st.caption("첫 해(2023)는 전년 비교 대상이 수집 범위에 없어 성장률을 계산하지 않습니다.")

    # ---- M03 장르 ----
    st.subheader("장르별 시장 매력도")
    style.note(f"<b>분석 범위:</b> 개봉 {y0}~{y1}년, TOP10에 진입한 영화 {n_movies}편. 관객 수는 TOP10 진입 마지막 일자까지의 누적 관객(최종 누적보다 작을 수 있음). "
               "평균지수 1.0 = 전체 작품 평균.")
    if g.empty:
        st.info("선택한 조건에 해당하는 작품이 없습니다.")
        downloads()
        return
    if sel_genres:
        share = g["관객비중(%)"].sum()
        st.caption(f"선택 장르의 표본 관객 비중: {share:.1f}%")
    top = g.sort_values("총관객수")
    a, b = st.columns(2)
    fig = go.Figure(go.Bar(y=top.index, x=top.총관객수 / 1e4, orientation="h", marker_color=style.ACCENT))
    fig.update_layout(title="장르별 총 관객 수 (만 명)")
    a.plotly_chart(style.style_fig(fig, 420), width="stretch")
    comp = g.sort_values("평균")
    fig = go.Figure()
    fig.add_bar(y=comp.index, x=comp.평균 / 1e4, orientation="h", name="평균", marker_color=style.ACCENT)
    fig.add_bar(y=comp.index, x=comp.중앙값 / 1e4, orientation="h", name="중앙값", marker_color="#7C7C7C")
    fig.update_layout(title="작품당 관객 수: 평균 vs 중앙값 (만 명)", barmode="group")
    b.plotly_chart(style.style_fig(fig, 420), width="stretch")
    st.caption("평균이 중앙값보다 훨씬 크면 소수의 대형 흥행작이 평균을 끌어올린 장르입니다.")
    st.dataframe(g.rename_axis("장르"), width="stretch",
                 column_config={"총관객수": st.column_config.NumberColumn(format="%d"),
                                "평균": st.column_config.NumberColumn(format="%d"),
                                "중앙값": st.column_config.NumberColumn(format="%d")})
    downloads()
