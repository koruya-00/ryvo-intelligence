import pytest
from src.modules.strategy_lab import breakeven_audience_ratio, calc_breakeven


def test_breakeven_ceil():
    r = calc_breakeven(5_000_000, 2_000_000, 25_000, 12_000, 800)
    assert r["손익분기점"] == 539 and r["예상 이익"] == 3_400_000 and r["이익률(%)"] == 17.0


def test_exact_division_not_overrounded():
    assert calc_breakeven(1000, 0, 200, 100, 0)["손익분기점"] == 10


def test_nonpositive_contribution():
    assert "달성 불가" in calc_breakeven(1000, 0, 100, 100, 5)["손익분기점"]
    assert "달성 불가" in calc_breakeven(1000, 0, 100, 150, 5)["손익분기점"]


def test_zero_revenue_margin():
    assert "계산 불가" in str(calc_breakeven(1000, 0, 100, 50, 0)["이익률(%)"])


def test_negative_rejected():
    with pytest.raises(ValueError):
        calc_breakeven(-1, 0, 100, 50, 1)


def test_breakeven_audience_ratio_requires_reachable_breakeven_and_positive_forecast():
    assert breakeven_audience_ratio(539, 2_000_000) == pytest.approx(0.02695)
    assert breakeven_audience_ratio("달성 불가", 2_000_000) is None
    assert breakeven_audience_ratio(539, 0) is None
    assert breakeven_audience_ratio(539, float("nan")) is None
