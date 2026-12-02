"""리포트 생성기 테스트 (저장된 실제 데이터가 있을 때만 실행)."""
from pathlib import Path

import pytest

from src.modules import ip_scout as ip
from src.modules import market_scan as ms
from src.modules import strategy_lab as sl
from src.ui import reports

pytestmark = pytest.mark.skipif(not Path("data/processed/movie_summary.csv").exists(), reason="데이터 없음")
SECTIONS = ["## 분석 대상", "## 분석 기간·범위", "## 핵심 수치", "## 자동 해석", "## 데이터 한계"]


def check(md):
    assert all(s in md for s in SECTIONS)


def test_market_and_ip_reports():
    daily, summary = ms.load_daily(), ip.load_summary()
    sz = ms.market_size(daily)
    g, n = ms.genre_table(summary, "2023-01-01", "2025-12-31")
    check(reports.market_report(2023, 2025, [], sz, ms.growth(sz), g, n))
    row = ip.find_movies(summary, "웡카").iloc[0]
    pr = ip.persistence(daily, row.movieCd)
    check(reports.movie_report(ip.profile(row), pr["주차별"], pr["1→7일차 감소율"]))
    check(reports.distributor_report("쇼박스", ip.distributor_portfolio(summary, "쇼박스"),
                                     summary[summary.distributors.fillna("").str.contains("쇼박스")][["movieNm"]]))


def test_expand_and_profit_reports():
    scores = {k: 3 for items in ip.CRITERIA.values() for k in items}
    check(reports.expand_report("테스트", ip.evaluate_services(scores, False)))
    feats = {k: "미확인" for k in ip.CONTENT_FEATURES}  # 전부 미확인 → 점수 None 처리 확인
    check(reports.expand_report("테스트", ip.evaluate_content_features(feats, None)))
    feats[next(iter(feats))] = "뚜렷함"
    check(reports.expand_report("테스트", ip.evaluate_content_features(feats, True)))
    inp = dict(fixed=5e6, license=2e6, price=25000.0, var=12000.0, qty=800.0)
    md = reports.profit_report("SHOP 상품 직접 판매", "판매량(개)", "판매 단가", inp, sl.calc_breakeven(5e6, 2e6, 25000, 12000, 800))
    check(md)
    assert "539" in md
    check(reports.profit_report("PLAY 콘텐츠 제작 계약", "계약 수", "단가", inp, sl.calc_breakeven(1000, 0, 100, 100, 3)))


@pytest.mark.skipif(not Path("reports/model_comparison.csv").exists(), reason="모델 비교표 없음")
def test_model_report():
    t, sel, n, n_test = sl.load_model_report()
    check(reports.model_report_md(t, sel, n, n_test, sl.LIMITS))
