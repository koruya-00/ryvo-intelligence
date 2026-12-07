"""STRATEGY LAB 화면 (S01·S02 흥행 예측 / S06 수익성 / S03 모델 성능). 계산은 src/modules/strategy_lab.py 재사용."""
from __future__ import annotations

import math
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.modules import strategy_lab as sl
from src.preprocessing.features import calc_decay_rate
from src.ui import reports, style
from src.ui.data import REQUIRED, get_daily, get_genres, get_summary, pw

MODEL_FILES = {"models/best_model.joblib": "python train.py   # 모델 재생성 (data/processed/training.csv 필요)",
               "data/processed/training.csv": "python -m src.preprocessing.build_training"}


def render() -> None:
    style.page_header("STRATEGY LAB", "30일 흥행 예측, 콘텐츠 공개 시기 참고 지표, 사업 유형별 손익분기점을 계산합니다.")
    if not style.need_files(REQUIRED):
        return
    t1, t2, t3 = st.tabs(["흥행 예측", "수익성 분석", "모델 성능"])
    with t1:
        predict_tab()
    with t2:
        profit_tab()
    with t3:
        model_tab()


# ---------------------------------------------------------------- 흥행 예측
def actual_8_30(daily: pd.DataFrame, cd: str):
    g = daily[(daily.movieCd == cd) & daily.day_index.between(8, 30)].drop_duplicates("day_index")
    return float(g.audiCnt.sum()) if len(g) == 23 else None  # 23일 모두 관측된 경우만 실제값 제공


def predict_tab() -> None:
    if not style.need_files(MODEL_FILES):
        return
    mode = pw("radio", "입력 방식", "pr_mode", "기존 영화 선택", options=["기존 영화 선택", "직접 입력"], horizontal=True)
    if mode == "기존 영화 선택":
        movies = sl.predictable_movies(get_summary(), get_daily())
        names = {f"{r.movieNm}  ({r.openDt.date()})  {r.movieCd}": r.movieCd for r in movies.itertuples()}
        default = next((k for k in names if k.startswith("웡카")), None)  # 기본 선택: 웡카
        label = pw("selectbox", f"영화 선택 — 1~7일차 실적이 확보된 {len(names)}편", "pr_movie", default, options=list(names))
        row = movies[movies.movieCd == names[label]].iloc[0]
        daily = get_daily()
        g = daily[daily.movieCd == row.movieCd]
        feats = sl.features_from_first7(g, row)
        act = actual_8_30(daily, row.movieCd)
        days = g.drop_duplicates("day_index").set_index("day_index").loc[1:7].audiCnt
        show(feats, days, act, title=row.movieNm)
        return
    # ---- 직접 입력: 1~7일차 일별 관객으로 모델 입력 10개를 자동 계산 ----
    style.note("개봉 1~7일차 <b>일별 관객 수</b>와 기본 정보를 입력하세요. 모델 입력 변수(첫 7일 합계·일평균·감소율 등)는 자동 계산됩니다. 아래 기본값은 입력 예시이며 실제 영화 데이터가 아닙니다.")
    with st.form("pr_form"):
        c = st.columns(4)
        genres = get_genres()
        genre = pw("selectbox", "장르", "pr_genre", "드라마", options=genres, container=c[0])
        show_tm = pw("number_input", "상영시간(분)", "pr_showtm", 120, container=c[1], min_value=40, max_value=300)
        month = pw("selectbox", "개봉 월", "pr_month", 10, options=list(range(1, 13)), container=c[2])
        c[3].write("")
        c = st.columns(7)
        defaults = [80000, 95000, 70000, 60000, 58000, 62000, 60000]
        aud = [pw("number_input", f"{i + 1}일차 관객", f"pr_aud{i}", defaults[i], container=c[i], min_value=0, max_value=3_000_000, step=1000) for i in range(7)]
        c = st.columns(2)
        scrn = pw("number_input", "첫 7일 평균 스크린 수", "pr_scrn", 1200, container=c[0], min_value=1, max_value=3500)
        shows = pw("number_input", "첫 7일 평균 일 상영 횟수", "pr_shows", 4500, container=c[1], min_value=1, max_value=20000)
        if st.form_submit_button("예측 실행"):
            if aud[0] <= 0 or aud[6] <= 0:
                st.session_state["pr_input_err"] = "1일차와 7일차 관객 수는 0보다 커야 합니다."
                st.session_state.pop("pr_input", None)
            else:
                st.session_state.pop("pr_input_err", None)
                st.session_state["pr_input"] = ({
                    "genre": genre, "showTm": float(show_tm), "open_month": int(month), "day1_audi": aud[0],
                    "day7_audi": aud[6], "first7_audi_sum": sum(aud), "daily_avg_audi": sum(aud) / 7,
                    "decay_rate": calc_decay_rate(aud[0], aud[6]), "avg_scrn": float(scrn), "avg_show": float(shows)},
                    pd.Series(aud, index=range(1, 8)))
    if st.session_state.get("pr_input_err"):
        st.error(st.session_state["pr_input_err"])
    saved = st.session_state.get("pr_input")
    if saved:
        show(saved[0], saved[1], None, title="직접 입력 영화")
    else:
        st.info("값을 입력하고 '예측 실행'을 누르세요.")


def show(feats: dict, days: pd.Series, actual, title: str) -> None:
    r = sl.forecast(feats)
    st.subheader(title)
    k = st.columns(4)
    with k[0]:
        style.card("첫 7일 실제 관객", style.people(r["first7_actual"]), "입력/관측값")
    with k[1]:
        style.card("8~30일차 추가 예상 관객", style.people(r["extra_8_30_pred"]), "모델 예측", accent=True)
    with k[2]:
        style.card("30일 예상 총관객", style.people(r["total_30d_pred"]), "첫 7일 + 추가 예측", accent=True)
    with k[3]:
        style.card("흥행 지속성 비율", f"{r['sustain_ratio']:.2f}배", "향후 23일 일평균 ÷ 첫 7일 일평균")
    st.write("")
    if actual is not None:
        err = r["extra_8_30_pred"] - actual
        style.note(f"<b>모델 검증 참고:</b> 이 영화의 8~30일차 실제 관객은 {style.people(actual)}입니다 (예측 오차 {err / actual * 100:+.0f}%). "
                   "단, 이 영화가 모델 학습/테스트 데이터에 포함되었을 수 있어 일반 성능으로 해석하면 안 됩니다.")
    else:
        st.caption("8~30일차 실제값이 모두 확보되지 않아(TOP10 밖 구간 존재) 실제값 비교는 제공하지 않습니다.")
    a, b = st.columns([3, 2])
    fig = go.Figure()
    fig.add_bar(x=list(days.index), y=days.values, name="1~7일차 일별 관객", marker_color=style.ACCENT)
    fig.add_scatter(x=[8, 30], y=[r["future23_daily_avg_pred"]] * 2, mode="lines", name="8~30일차 예상 일평균",
                    line=dict(color="#FFFFFF", dash="dash", width=2))
    fig.update_layout(title="첫 7일 일별 관객과 이후 23일 예상 일평균 (명)", xaxis_title="개봉 N일차", yaxis_title="명")
    a.plotly_chart(style.style_fig(fig, 340), width="stretch")
    fig = go.Figure(go.Bar(x=["첫 7일 일평균", "향후 23일 예상 일평균"],
                           y=[r["first7_daily_avg"], r["future23_daily_avg_pred"]], marker_color=["#7C7C7C", style.ACCENT]))
    fig.update_layout(title="일평균 관객 비교 (명)")
    b.plotly_chart(style.style_fig(fig, 340), width="stretch")
    style.note("<b>해석 주의:</b> 이 예측은 콘텐츠 공개 시기와 잠재 관객 규모를 가늠하는 <b>보조 지표</b>입니다. "
               "시간순 내부 교차검증 R²는 약 0.49이며, 독립적인 새 영화 표본에서 검증된 점수는 아닙니다. "
               "극장 관객 수를 굿즈 구매자나 게임 이용자 수로 환산하지 않습니다.", warn=True)
    reports.download("현재 예측 리포트 (Markdown)", reports.forecast_report(title, feats, r, actual), "ryvo_forecast.md", "dl_pr_md")


# ---------------------------------------------------------------- 수익성 분석
def profit_tab() -> None:
    btype = pw("selectbox", "사업 유형", "pf_type", "SHOP 상품 직접 판매", options=list(sl.BUSINESS_TYPES))
    unit, price_label = sl.BUSINESS_TYPES[btype]
    style.note("판매량·계약 수는 <b>사용자가 직접 입력</b>하는 값입니다. 극장 관객 수에서 환산하지 않습니다.")
    c = st.columns(5)
    fixed = pw("number_input", "고정 제작비 (원)", "pf_fixed", 5_000_000.0, container=c[0], min_value=0.0, step=100000.0, format="%.0f")
    lic = pw("number_input", "라이선스 등 고정비용 (원)", "pf_license", 2_000_000.0, container=c[1], min_value=0.0, step=100000.0, format="%.0f")
    price = pw("number_input", f"{price_label} (원)", "pf_price", 25_000.0, container=c[2], min_value=0.0, step=1000.0, format="%.0f")
    var = pw("number_input", "단위당 변동비 (원)", "pf_var", 12_000.0, container=c[3], min_value=0.0, step=1000.0, format="%.0f")
    qty = pw("number_input", f"예상 {unit}", "pf_qty", 800.0, container=c[4], min_value=0.0, step=10.0, format="%.0f")
    r = sl.calc_breakeven(fixed, lic, price, var, qty)
    bep = r["손익분기점"]
    k = st.columns(4)
    with k[0]:
        style.card("총고정비", style.won(r["총고정비"]), "제작비 + 라이선스 등")
    with k[1]:
        style.card("단위당 공헌이익", f"{r['단위당 공헌이익']:,.0f}원", f"{price_label} − 변동비")
    with k[2]:
        style.card(f"손익분기점 ({unit})", f"{bep:,}" if isinstance(bep, int) else "달성 불가", "총고정비 ÷ 공헌이익, 올림", accent=True)
    with k[3]:
        profit = r["예상 이익"]
        style.card("예상 이익", style.won(profit), f"이익률 {r['이익률(%)']}%" if isinstance(r["이익률(%)"], float) else str(r["이익률(%)"]),
                   accent=profit > 0)
    st.write("")
    k = st.columns(2)
    with k[0]:
        style.card("예상 매출액", style.won(r["예상 매출액"]), f"{price:,.0f}원 × {qty:,.0f}")
    with k[1]:
        style.card("예상 총비용", style.won(r["예상 총비용"]), "총고정비 + 변동비 × 수량")
    st.subheader("흥행 예측 참고")
    use_forecast = pw(
        "checkbox",
        "영화를 선택해 30일 예상 총관객 참고값 보기",
        "pf_use_forecast",
        False,
    )
    style.note(
        "손익분기에 필요한 관객 대비 비율은 손익분기점 수량 ÷ 30일 예상 총관객입니다. "
        "<b>필요 조건을 보여주는 값이며 구매 전환율 예측이 아닙니다.</b> "
        "예상 판매량·계약 수는 별도 입력이며 관객 수를 자동으로 입력하지 않습니다."
    )
    if use_forecast:
        if not Path("models/best_model.joblib").exists():
            st.info("저장된 예측 모델 파일이 없어 흥행 예측 참고값을 표시할 수 없습니다.")
        else:
            movies = sl.predictable_movies(get_summary(), get_daily())
            if movies.empty:
                st.info("첫 7일 실적과 상영시간이 확인된 영화가 없어 예측할 수 없습니다.")
            else:
                movie_options = {
                    f"{row.movieNm} ({row.openDt.date()}) {row.movieCd}": row.movieCd
                    for row in movies.itertuples()
                }
                default_movie = next(
                    (label for label in movie_options if label.startswith("웡카")),
                    next(iter(movie_options)),
                )
                selected = pw(
                    "selectbox",
                    "참고할 영화 선택",
                    "pf_movie",
                    default_movie,
                    options=list(movie_options),
                )
                movie = movies[
                    movies.movieCd.astype(str) == str(movie_options[selected])
                ].iloc[0]
                daily = get_daily()
                movie_daily = daily[
                    daily.movieCd.astype(str) == str(movie.movieCd)
                ]
                features = sl.features_from_first7(movie_daily, movie)
                forecast = sl.forecast(features)
                predicted_total = forecast["total_30d_pred"]
                audience_ratio = sl.breakeven_audience_ratio(bep, predicted_total)

                forecast_cols = st.columns(2)
                with forecast_cols[0]:
                    style.card(
                        "선택 영화의 30일 예상 총관객",
                        style.people(predicted_total),
                        "첫 7일 실적 + 모델 예측 참고값",
                        accent=True,
                    )
                with forecast_cols[1]:
                    ratio_text = (
                        f"{audience_ratio:,.4f}%"
                        if audience_ratio is not None
                        else "계산 불가"
                    )
                    style.card(
                        "손익분기에 필요한 관객 대비 비율(%)",
                        ratio_text,
                        "손익분기점 수량 ÷ 예상 총관객",
                    )
                if not isinstance(bep, int):
                    st.info("손익분기점에 도달할 수 없어 관객 대비 비율을 계산하지 않습니다.")
                elif not math.isfinite(predicted_total) or predicted_total <= 0:
                    st.info("예상 총관객이 0 이하라 관객 대비 비율을 계산하지 않습니다.")
    if not isinstance(bep, int):
        style.note("단위당 공헌이익이 0 이하라 <b>손익분기점에 도달할 수 없습니다</b>. 단가를 높이거나 변동비를 낮추세요.", warn=True)
    elif qty < bep:
        style.note(f"예상 수량({qty:,.0f})이 손익분기점({bep:,})보다 적어 <b>손실</b>이 예상됩니다.", warn=True)
    xmax = max(qty, bep if isinstance(bep, int) else 0, 1) * 1.4
    xs = [0, xmax]
    fig = go.Figure()
    fig.add_scatter(x=xs, y=[price * x for x in xs], name="매출액", line=dict(color=style.ACCENT, width=3))
    fig.add_scatter(x=xs, y=[r["총고정비"] + var * x for x in xs], name="총비용", line=dict(color="#FFFFFF", width=3))
    if isinstance(bep, int):
        fig.add_scatter(x=[bep], y=[price * bep], mode="markers+text", name="손익분기점", text=[f"BEP {bep:,}"],
                        textposition="top left", marker=dict(size=12, color=style.ACCENT, line=dict(color="#FFFFFF", width=2)))
    fig.add_vline(x=qty, line=dict(color="#7C7C7C", dash="dash"), annotation_text="예상 수량", annotation_font_color=style.MUTED)
    fig.update_layout(title=f"수량별 매출·총비용 (원, 가로축: {unit})", xaxis_title=unit, yaxis_title="원")
    st.plotly_chart(style.style_fig(fig, 400), width="stretch")
    inp = {"fixed": fixed, "license": lic, "price": price, "var": var, "qty": qty}
    reports.download("현재 수익성 리포트 (Markdown)", reports.profit_report(btype, unit, price_label, inp, r), "ryvo_profitability.md", "dl_pf_md")


# ---------------------------------------------------------------- 모델 성능
def model_tab() -> None:
    if not style.need_files({"reports/model_comparison.csv": "python train.py", **MODEL_FILES}):
        return
    t, sel, n, n_test = sl.load_model_report()
    k = st.columns(4)
    with k[0]:
        style.card("선정 모델", str(sel["모델"]), "시간순 교차검증 기준 선정")
    with k[1]:
        style.card("8~30일차 CV R²", f"{sel['CV_R2(시간순)']:.2f}", "잠정 목표 0.80", accent=True)
    with k[2]:
        style.card("시간순 CV MAE", f"{sel['CV_MAE']:,.0f}명", "평균 절대 오차")
    with k[3]:
        style.card("시간순 CV RMSE", f"{sel['CV_RMSE']:,.0f}명", "큰 오차에 민감한 지표")
    st.write("")
    style.note(
        f"<b>학습 데이터:</b> 실제 영화 {n}편 "
        f"(교차검증 개발 표본 {n - n_test}편 · 기존 홀드아웃 {n_test}편은 이번 평가에서 제외). "
        "위 R²·MAE·RMSE의 정답은 개봉 8~30일차 추가 관객 수입니다."
    )
    st.subheader("알고리즘별 성능 비교")
    show_t = t.drop(columns=["best_params"], errors="ignore").fillna({"선정": ""}).rename(columns={"선정": "선정 여부"})
    show_t = show_t.round({"CV_R2(시간순)": 3, "CV_MAE": 0, "CV_RMSE": 0})
    st.dataframe(show_t, width="stretch", hide_index=True)
    fig = go.Figure(go.Bar(x=t["모델"], y=t["CV_R2(시간순)"],
                           marker_color=[style.ACCENT if s == "★" else "#7C7C7C" for s in t["선정"].fillna("")],
                           text=[f"{v:.2f}" for v in t["CV_R2(시간순)"]], textposition="outside"))
    fig.add_hline(y=0.8, line=dict(color="#FFFFFF", dash="dash"), annotation_text="잠정 목표 0.80", annotation_font_color=style.MUTED)
    fig.update_layout(title="모델별 시간순 교차검증 R²", yaxis=dict(range=[min(-0.4, t["CV_R2(시간순)"].min() - 0.1), 1], title="R²"))
    st.plotly_chart(style.style_fig(fig, 340), width="stretch")
    st.caption(
        "같은 개봉일 영화는 같은 시간순 fold에 포함됩니다. "
        "기존 최종 홀드아웃은 이번 모델 선택·튜닝·평가에 사용하지 않았습니다."
    )
    st.subheader("30일 총관객 기준 평가")
    total_evaluation_path = Path("reports/total_30d_evaluation.csv")
    if total_evaluation_path.exists():
        total_evaluation = pd.read_csv(total_evaluation_path)
        total_display = total_evaluation.rename(
            columns={
                "평가 방식": "평가 기준",
                "R2": "R²",
                "MAE": "MAE(명)",
                "RMSE": "RMSE(명)",
                "평가 영화 수": "검증 영화 수",
            }
        ).round({"R²": 3, "MAE(명)": 0, "RMSE(명)": 0})
        st.dataframe(total_display, width="stretch", hide_index=True)
    else:
        st.info("30일 총관객 평가 파일이 없습니다. `python train.py`로 평가 결과를 생성하세요.")
    style.note(
        "30일 총관객에는 모델 입력으로 이미 알려진 첫 7일 실제 관객이 포함되어 점수가 높아질 수 있습니다. "
        "따라서 같은 검증 영화의 fold별 중앙비율 기준선과 비교해 해석해야 하며, "
        "위의 기존 8~30일차 추가 관객 CV R²도 함께 확인하세요."
    )
    st.subheader("적용 한계")
    for s in sl.LIMITS:
        st.markdown(f"- {s}")
    reports.download("현재 모델 성능 리포트 (Markdown)", reports.model_report_md(t, sel, n, n_test, sl.LIMITS), "ryvo_model_performance.md", "dl_model_md")
