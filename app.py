"""RYVO Intelligence 웹서비스 진입점.   실행:  streamlit run app.py

화면 구성만 담당한다. 분석 계산은 src/modules/*.py, 화면 조각은 src/ui/*.py 에 있다.
(모델 학습은 train.py 에 분리되어 있고, 여기서는 저장된 모델만 불러와 사용한다.)
"""
import streamlit as st

from src.ui import page_ip_scout, page_market_scan, page_strategy_lab, style

st.set_page_config(page_title="RYVO Intelligence", layout="wide", initial_sidebar_state="expanded")
style.inject()

PAGES = {"MARKET SCAN": page_market_scan, "IP SCOUT": page_ip_scout, "STRATEGY LAB": page_strategy_lab}

with st.sidebar:
    st.markdown("<div class='brand'>RYVO <span>INTELLIGENCE</span></div>"
                "<div class='tagline'>영화 IP 사업 의사결정 지원</div>", unsafe_allow_html=True)
    page = st.radio("MENU", list(PAGES), key="nav", label_visibility="collapsed")
    st.markdown("<div class='tagline' style='margin-top:2rem'>데이터: KOBIS Open API<br>"
                "분석 범위: 2023-01 ~ 2026-01<br>일별 TOP10 진입작</div>", unsafe_allow_html=True)

PAGES[page].render()
