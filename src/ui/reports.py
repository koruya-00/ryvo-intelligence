"""분석 결과 리포트(Markdown/CSV) 생성. 화면에 표시된 현재 결과를 그대로 문서로 만든다(계산 중복 없음).
각 리포트 구성: 분석 대상 / 분석 기간·범위 / 핵심 수치 / 자동 해석 / 데이터 한계.
"""
from __future__ import annotations

from datetime import datetime

import pandas as pd
import streamlit as st

COMMON_LIMIT = "데이터 출처는 KOBIS Open API이며, 일별 박스오피스 TOP10 진입 영화만 수집한 표본입니다(전체 시장·전체 영화가 아님)."


def md_table(df: pd.DataFrame, index: bool = True) -> str:
    d = df.reset_index() if index else df
    head = "| " + " | ".join(str(c) for c in d.columns) + " |\n|" + "---|" * len(d.columns) + "\n"
    rows = ["| " + " | ".join(_fmt(v) for v in r) + " |" for r in d.itertuples(index=False)]
    return head + "\n".join(rows) + "\n"


def _fmt(v) -> str:
    if isinstance(v, float):
        if pd.isna(v):
            return "-"
        if abs(v) < 10:
            return f"{v:.3g}"  # R² 같은 작은 값은 유효숫자 3자리
        return f"{v:,.1f}" if abs(v) < 1000 else f"{v:,.0f}"
    if isinstance(v, int) and not isinstance(v, bool):
        return f"{v:,}"
    return str(v)


def _doc(module: str, target: str, period: str, numbers: list[tuple[str, str]], insights: list[str],
         limits: list[str], extra: str = "") -> str:
    nums = "\n".join(f"- **{k}**: {v}" for k, v in numbers)
    ins = "\n".join(f"- {s}" for s in insights) or "- 해당 없음"
    lim = "\n".join(f"- {s}" for s in [COMMON_LIMIT, *limits])
    return (f"# RYVO Intelligence — {module} 리포트\n\n생성 일시: {datetime.now():%Y-%m-%d %H:%M}\n\n"
            f"## 분석 대상\n{target}\n\n## 분석 기간·범위\n{period}\n\n## 핵심 수치\n{nums}\n\n"
            f"{extra}## 자동 해석\n{ins}\n\n## 데이터 한계\n{lim}\n")


# ---------------------------------------------------------------- MARKET SCAN
def market_report(y0, y1, sel_genres, sz, gr, g, n_movies) -> str:
    ins = []
    yoy = gr["관객수_YoY(%)"].dropna()
    if len(yoy):
        ins.append(f"표본 관객 수는 {yoy.index[-1]}년 전년 대비 {yoy.iloc[-1]:+.1f}%, 매출액은 {gr['매출액_YoY(%)'].dropna().iloc[-1]:+.1f}% 변했습니다.")
    if len(g):
        ins.append(f"선택 조건에서 관객 수가 가장 큰 장르는 '{g.index[0]}'({g['관객비중(%)'].iloc[0]:.1f}%)입니다.")
        big = g[g.작품수 >= 5].sort_values("평균지수", ascending=False)
        if len(big):
            ins.append(f"작품 5편 이상 장르 중 작품당 평균 관객이 가장 높은 장르는 '{big.index[0]}'(평균지수 {big.평균지수.iloc[0]:.1f})입니다.")
        skew = g[(g.작품수 >= 5) & (g.평균 > 3 * g.중앙값)]
        if len(skew):
            ins.append("평균이 중앙값의 3배를 넘는 장르(" + ", ".join(skew.index[:5]) + ")는 소수의 대형 흥행작이 평균을 끌어올린 구조입니다.")
    numbers = [("표본 관객 수 합계", f"{sz.관객수.sum():,.0f}명"), ("표본 매출액 합계", f"{sz.매출액.sum():,.0f}원"),
               ("평균 티켓 가격", f"{sz.매출액.sum() / sz.관객수.sum():,.0f}원")]
    extra = "## 연도별 시장 규모(표본)\n" + md_table(sz.rename_axis("연도")) + "\n## 전년 대비 성장률\n" + md_table(gr.rename_axis("연도")) \
            + "\n## 장르별 실적\n" + (md_table(g.rename_axis("장르")) if len(g) else "해당 작품 없음\n") + "\n"
    return _doc("MARKET SCAN", f"장르: {', '.join(sel_genres) if sel_genres else '전체'}",
                f"분석 연도 {y0}~{y1} (수집 기간 2023-01-01~2026-01-30, 장르 표본은 개봉 {y0}~{y1}년 TOP10 진입작 {n_movies}편)",
                numbers, ins, ["연도별 수치는 TOP10 합계 표본이며 공식 전체 시장 통계가 아닙니다.",
                              "장르별 관객 수는 TOP10 마지막 진입일까지의 누적으로 최종 누적보다 작을 수 있습니다.", "장르는 영화의 첫 번째 장르만 사용했습니다."], extra)


# ---------------------------------------------------------------- IP SCOUT
def movie_report(
    p: dict,
    wk: pd.DataFrame,
    decay,
    outlook: dict | None = None,
    outlook_reason: str | None = None,
) -> str:
    ins = []
    if len(wk) >= 2:
        first, last = wk.일평균관객.iloc[0], wk.일평균관객.iloc[-1]
        ins.append(f"1주차 일평균 {first:,.0f}명 대비 {int(wk.index[-1])}주차 일평균은 {last / first * 100:.1f}% 수준입니다.")
        drops = wk["전주대비(%)"].dropna()
        if len(drops):
            ins.append(f"전주 대비 가장 큰 하락은 {int(drops.idxmin())}주차({drops.min():.1f}%)입니다.")
    if isinstance(decay, float):
        ins.append(f"1→7일차 감소율은 {decay:.3f}입니다" + (" (음수는 7일차가 1일차보다 많다는 뜻으로 주말 효과일 수 있음)." if decay < 0 else "."))
    numbers = [(k, str(p[k])) for k in ["영화코드", "개봉일", "장르", "상영시간(분)", "배급사", "확보 누적 관객(명)", "확보 누적 매출(원)", "관측일수"]]
    if outlook is None:
        forecast_section = (
            "## 30일 흥행 전망\n"
            f"예측할 수 없습니다: {outlook_reason or '첫 7일 실적을 확인할 수 없습니다.'}\n\n"
        )
    else:
        ratio = outlook["sustain_ratio"]
        ratio_text = (
            f"{ratio:.2f}배"
            if pd.notna(ratio)
            else "계산 불가 (첫 7일 평균 관객 0명)"
        )
        forecast_section = (
            "## 30일 흥행 전망\n"
            f"- **8~30일차 추가 예상 관객**: {outlook['extra_8_30_pred']:,.0f}명\n"
            f"- **30일 예상 총관객**: {outlook['total_30d_pred']:,.0f}명\n"
            f"- **흥행 지속성 비율**: {ratio_text}\n\n"
            "이 전망은 콘텐츠 공개 시기를 판단하기 위한 보조 지표이며, "
            "실제 소비자 수요나 사업 성공 확률을 뜻하지 않습니다.\n\n"
        )
    return _doc("IP SCOUT — 영화 IP 분석", p["영화명"], f"개봉일 {p['개봉일']} ~ 마지막 관측일 {p['마지막 관측일']} (TOP10 진입일만)",
                numbers, ins, ["관객·매출은 TOP10 진입일만 관측되며 이후 값은 0이 아니라 미확보입니다.", "확보 누적 값은 최종 누적보다 작을 수 있습니다."],
                forecast_section + "## 주차별 일평균 관객\n" + md_table(wk.rename_axis("주차")) + "\n")


def expand_report(title: str, r: dict) -> str:
    """IP 확장 평가 리포트. 점수는 None(정보 부족)일 수 있고, 근거는 문자열 또는 리스트다."""
    scored = {s: v["점수(100점)"] for s, v in r["서비스"].items() if v["점수(100점)"] is not None}
    if r["우선 검토"] and scored:
        ins = [f"우선 검토 서비스: {', '.join(r['우선 검토'])} (점수 {max(scored.values()):.1f}점)."]
    else:
        ins = ["산출 가능한 서비스가 없어 우선 검토 서비스를 정하지 못했습니다(추가 정보 필요)."]
    for s, v in r["서비스"].items():
        if v["점수(100점)"] is None:
            ins.append(f"{s}: 확인된 평가 기준이 부족해 점수를 산출하지 않았습니다.")
        elif v["부족"]:
            ins.append(f"{s}: 보완이 필요한 항목 — {', '.join(v['부족'])}.")
    ins.append(f"IP 권리 확인 상태: {r['IP 권리 확인']}.")
    ins += [str(d) for d in r.get("기획 방향", [])]
    rows = pd.DataFrame([{"서비스": s, "점수(100점)": "정보 부족" if v["점수(100점)"] is None else v["점수(100점)"],
                          "강점": ", ".join(v["강점"]) or "-", "부족": ", ".join(v["부족"]) or "-",
                          "평가 근거": " / ".join(v["근거"]) if isinstance(v["근거"], list) else v["근거"]}
                         for s, v in r["서비스"].items()])
    extra = "## 서비스별 평가\n" + md_table(rows, index=False) + "\n"
    if r.get("추가 확인"):
        extra += "## 추가 확인 필요 정보\n" + "\n".join(f"- {x}" for x in r["추가 확인"]) + "\n\n"
    return _doc("IP SCOUT — IP 확장 평가", title or "(영화 미지정)", "평가 실행 시점의 입력 기준 (기간 없음)",
                [(s, "정보 부족" if v["점수(100점)"] is None else f"{v['점수(100점)']:.1f}점") for s, v in r["서비스"].items()], ins,
                [r["주의"], "실제 통계가 아닌 입력된 영화 특징에 기반한 규칙 점수입니다."], extra)


def distributor_report(name: str, r: dict, films: pd.DataFrame) -> str:
    comp = r["장르 구성(%)"]
    ins = [f"장르 구성 1위는 '{comp.index[0]}'({comp.iloc[0]:.1f}%)입니다."]
    if r["작품당 관객 중앙값"] > 0:
        ins.append(f"작품당 관객 평균은 중앙값의 {r['작품당 관객 평균'] / r['작품당 관객 중앙값']:.1f}배입니다" +
                   (" — 소수 대형작에 실적이 집중된 포트폴리오입니다." if r["작품당 관객 평균"] > 2 * r["작품당 관객 중앙값"] else "."))
    ins.append("협업 검토 방향(장르 구성 기반 참고 순서): " + " > ".join(r["협업 검토 방향(장르 구성 기반 참고, 장르 비중 순)"]) + ".")
    numbers = [("분석 범위 내 배급 작품", f"{r['작품 수']}편"), ("작품당 관객 평균", f"{r['작품당 관객 평균']:,}명"), ("작품당 관객 중앙값", f"{r['작품당 관객 중앙값']:,}명")]
    return _doc("IP SCOUT — 배급사 분석", name, "개봉 2023년 이후, 2023-01~2026-01 일별 TOP10 진입작", numbers, ins,
                ["배급사의 전체 배급작이 아닌 분석 범위 내 작품만 포함합니다.", "협업 방향은 장르 규칙 기반 참고용이며 배급사의 협업 의사나 IP 권리 보유 여부는 알 수 없습니다."],
                "## 장르 구성(%)\n" + md_table(comp.to_frame("비중(%)").rename_axis("장르")) + "\n## 배급 작품 목록\n" + md_table(films, index=False) + "\n")


# ---------------------------------------------------------------- STRATEGY LAB
def forecast_report(title: str, feats: dict, r: dict, actual) -> str:
    ratio = r["sustain_ratio"]
    level = "완만" if ratio >= 0.5 else ("중간" if ratio >= 0.3 else "빠른")
    ins = [f"첫 7일 일평균 {r['first7_daily_avg']:,.0f}명 대비 향후 23일 예상 일평균은 {r['future23_daily_avg_pred']:,.0f}명(비율 {ratio:.2f}배)으로 {level} 감소 구간입니다 "
           "(0.5 이상 완만 / 0.3~0.5 중간 / 0.3 미만 빠른 — 참고용 임의 기준)."]
    if actual is not None:
        ins.append(f"8~30일차 실제 관객은 {actual:,.0f}명으로 예측 오차는 {(r['extra_8_30_pred'] - actual) / actual * 100:+.0f}%입니다 (학습/테스트 포함 영화일 수 있어 일반 성능이 아님).")
    inp = pd.DataFrame([{"변수": k, "값": v} for k, v in feats.items()])
    return _doc("STRATEGY LAB — 흥행 예측", title, "개봉 1~7일차 실적 → 8~30일차 예측",
                [("첫 7일 실제 관객", f"{r['first7_actual']:,.0f}명"), ("8~30일차 추가 예상 관객", f"{r['extra_8_30_pred']:,.0f}명"),
                 ("30일 예상 총관객", f"{r['total_30d_pred']:,.0f}명"), ("흥행 지속성 비율", f"{ratio:.2f}배")], ins,
                ["학습 데이터가 78편(TOP10 진입 흥행작 위주)이고 모델의 R²는 잠정 목표 0.80에 미달합니다(STRATEGY LAB 모델 성능 탭 참고).", "의사결정 보조 지표이며 관객 수를 굿즈·게임 이용자 수로 환산하지 않습니다."],
                "## 모델 입력값\n" + md_table(inp, index=False) + "\n")


def profit_report(btype: str, unit: str, price_label: str, inp: dict, r: dict) -> str:
    bep, qty = r["손익분기점"], inp["qty"]
    if isinstance(bep, int):
        ins = [f"손익분기점은 {bep:,} ({unit})이며 예상 수량 {qty:,.0f}은(는) " + ("이를 넘어 이익이 예상됩니다." if qty >= bep else "이에 못 미쳐 손실이 예상됩니다.")]
    else:
        ins = ["단위당 공헌이익이 0 이하라 어떤 수량에서도 손익분기점에 도달할 수 없습니다."]
    pm = r["이익률(%)"]
    ins.append(f"예상 이익 {r['예상 이익']:,.0f}원" + (f" (이익률 {pm}%)." if isinstance(pm, float) else "."))
    rows = pd.DataFrame([{"항목": k, "값": v} for k, v in {"고정 제작비": inp["fixed"], "라이선스 등 고정비용": inp["license"], price_label: inp["price"],
                                                           "단위당 변동비": inp["var"], f"예상 {unit}": qty}.items()])
    return _doc("STRATEGY LAB — 수익성 분석", btype, "사용자 입력 시나리오 (기간 없음)",
                [(k, _profit_value(k, v)) for k, v in r.items()], ins,
                ["모든 입력값(비용·단가·수량)은 사용자 가정이며 극장 관객 수에서 환산하지 않았습니다.", "고정비·단가·변동비가 일정하다는 단순 손익분기 모형입니다."],
                "## 입력값\n" + md_table(rows, index=False) + "\n")


def _profit_value(k: str, v) -> str:
    if k == "손익분기점":
        return f"{v:,}" if isinstance(v, int) else str(v)
    if k.startswith("이익률"):
        return f"{v}%" if isinstance(v, float) else str(v)
    return f"{v:,.0f}원"


def model_report_md(t: pd.DataFrame, sel, n: int, n_test: int, limits: list[str]) -> str:
    best = t.sort_values("CV_R2(시간순)").iloc[-1]
    ins = [f"선정 모델은 시간순 교차검증 R² 기준 {sel['모델']}이며 R²는 {sel['CV_R2(시간순)']:.2f}로 잠정 목표 0.80에 미달합니다.",
           f"MAE {sel['CV_MAE']:,.0f}명, RMSE {sel['CV_RMSE']:,.0f}명 수준의 오차가 있어 소규모·대형 흥행작 예측 모두 보수적으로 해석해야 합니다."]
    if best["모델"] != sel["모델"]:
        ins.append(f"R²가 가장 높은 모델은 {best['모델']}({best['CV_R2(시간순)']:.2f})입니다.")
    return _doc("STRATEGY LAB — 모델 성능", f"{sel['모델']} (선정 모델)",
                f"실제 영화 {n}편 중 개발 표본 {n - n_test}편의 시간순 교차검증 (기존 홀드아웃 {n_test}편은 이번 평가에서 제외)",
                [("시간순 CV R²", f"{sel['CV_R2(시간순)']:.3f}"), ("시간순 CV MAE", f"{sel['CV_MAE']:,.0f}명"),
                 ("시간순 CV RMSE", f"{sel['CV_RMSE']:,.0f}명")], ins, limits,
                "## 알고리즘별 성능 비교\n" + md_table(t.drop(columns=["best_params"], errors="ignore").fillna({"선정": ""}), index=False) + "\n")


# ---------------------------------------------------------------- 다운로드 버튼
def download(label: str, text: str, filename: str, key: str, csv: bool = False) -> None:
    st.download_button(label, data=("﻿" + text) if csv else text, file_name=filename, key=key,
                       mime="text/csv" if csv else "text/markdown")
