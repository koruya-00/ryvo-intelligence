"""RYVO 디자인 시스템: 색상 상수, 전역 CSS, Plotly 공통 레이아웃, 공통 UI 조각."""
from __future__ import annotations

from pathlib import Path

import plotly.graph_objects as go
import streamlit as st

BG, SURFACE, ACCENT = "#111111", "#202020", "#C6FA42"
TEXT, MUTED, BORDER = "#FFFFFF", "#A0A0A0", "#333333"
# 보조 계열 색(그래프에서 강조색 외 구분용): 채도를 낮춘 회색 톤
SERIES = [ACCENT, "#FFFFFF", "#7C7C7C", "#4F4F4F"]

CSS = f"""
<style>
.stApp {{ background:{BG}; }}
[data-testid="stSidebar"] {{ background:{SURFACE}; border-right:1px solid {BORDER}; }}
[data-testid="stHeader"] {{ background:transparent; }}
.block-container {{ padding-top:2.2rem; max-width:1280px; }}
h1,h2,h3,h4 {{ letter-spacing:-0.01em; font-weight:700; }}
h1 {{ font-size:1.9rem; }}
.brand {{ font-weight:800; letter-spacing:0.12em; font-size:1.05rem; color:{TEXT}; padding:0.4rem 0 0.2rem; }}
.brand span {{ color:{ACCENT}; }}
.tagline {{ color:{MUTED}; font-size:0.8rem; margin-bottom:1.2rem; }}
.page-sub {{ color:{MUTED}; margin:-0.4rem 0 1.4rem; }}
.card {{ background:{SURFACE}; border:1px solid {BORDER}; border-radius:6px; padding:1rem 1.15rem; height:100%; }}
.card .label {{ color:{MUTED}; font-size:0.78rem; letter-spacing:0.04em; }}
.card .value {{ color:{TEXT}; font-size:1.7rem; font-weight:700; line-height:1.25; }}
.card .value.accent {{ color:{ACCENT}; }}
.card .value.small {{ font-size:1.15rem; line-height:1.5; padding:0.25rem 0; }}
.card .sub {{ color:{MUTED}; font-size:0.78rem; margin-top:0.15rem; }}
.note {{ border-left:3px solid {ACCENT}; background:{SURFACE}; padding:0.6rem 0.9rem; color:{MUTED};
        font-size:0.85rem; border-radius:0 4px 4px 0; margin:0.4rem 0 1rem; }}
.note b {{ color:{TEXT}; }}
.warn {{ border-left-color:#7C7C7C; }}
div[data-baseweb="tab-list"] {{ gap:0.4rem; border-bottom:1px solid {BORDER}; }}
button[data-baseweb="tab"] {{ background:transparent; }}
div.stButton > button, div[data-testid="stFormSubmitButton"] > button {{
    background:{ACCENT}; color:#111111; border:0; font-weight:700; border-radius:4px; }}
div.stButton > button:hover, div[data-testid="stFormSubmitButton"] > button:hover {{ background:#D8FF6E; color:#111111; }}
div[data-testid="stDownloadButton"] > button {{ background:transparent; color:{ACCENT}; border:1px solid {ACCENT}; border-radius:4px; font-weight:600; }}
div[data-testid="stDownloadButton"] > button:hover {{ background:{SURFACE}; color:#D8FF6E; border-color:#D8FF6E; }}
div[data-testid="stDataFrame"] {{ border:1px solid {BORDER}; border-radius:6px; }}
section[data-testid="stSidebar"] label[data-baseweb="radio"] {{ padding:0.35rem 0; }}
</style>
"""


def inject() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def page_header(title: str, sub: str) -> None:
    st.markdown(f"<h1>{title}</h1><div class='page-sub'>{sub}</div>", unsafe_allow_html=True)


def card(label: str, value: str, sub: str = "", accent: bool = False) -> None:
    st.markdown(f"<div class='card'><div class='label'>{label}</div>"
                f"<div class='value{' accent' if accent else ''}{' small' if len(value) > 12 else ''}'>{value}</div>"
                f"<div class='sub'>{sub}</div></div>", unsafe_allow_html=True)


def note(text: str, warn: bool = False) -> None:
    st.markdown(f"<div class='note{' warn' if warn else ''}'>{text}</div>", unsafe_allow_html=True)


def style_fig(fig: go.Figure, height: int = 360) -> go.Figure:
    fig.update_layout(
        height=height, paper_bgcolor=SURFACE, plot_bgcolor=SURFACE, font=dict(color=TEXT, size=13),
        margin=dict(l=48, r=24, t=84, b=44), colorway=SERIES,
        legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0, font=dict(color=MUTED)),
        title=dict(font=dict(size=15), x=0.01, y=0.96, yanchor="top"),
        xaxis=dict(gridcolor=BORDER, zerolinecolor=BORDER, linecolor=BORDER),
        yaxis=dict(gridcolor=BORDER, zerolinecolor=BORDER, linecolor=BORDER))
    fig.update_yaxes(title_text=None)  # 단위는 차트 제목에 표기(세로 축 제목은 한글이 깨져 보임)
    return fig


def need_files(items: dict[str, str]) -> bool:
    """필수 파일이 없으면 생성 방법을 안내하고 False 반환. items = {경로: 생성 명령}"""
    missing = {p: how for p, how in items.items() if not Path(p).exists()}
    for p, how in missing.items():
        st.error(f"필수 파일이 없습니다: {p}")
        st.code(how, language="bash")
    return not missing


def won(v: float) -> str:
    """원 단위 금액을 억/만 단위로 읽기 쉽게."""
    if abs(v) >= 1e8:
        return f"{v / 1e8:,.1f}억 원"
    if abs(v) >= 1e4:
        return f"{v / 1e4:,.0f}만 원"
    return f"{v:,.0f}원"


def people(v: float) -> str:
    if abs(v) >= 1e8:
        return f"{v / 1e8:,.2f}억 명"
    if abs(v) >= 1e4:
        return f"{v / 1e4:,.1f}만 명"
    return f"{v:,.0f}명"
