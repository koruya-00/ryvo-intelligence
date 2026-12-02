import pandas as pd

from src.modules.market_scan import market_insights


def test_market_insights_compares_scale_median_and_sample_size():
    growth = pd.DataFrame(
        {
            "관객수_YoY(%)": [-2.6, -15.5],
            "매출액_YoY(%)": [-6.7, -13.9],
        },
        index=[2024, 2025],
    )
    genres = pd.DataFrame(
        {
            "작품수": [188, 75, 25, 30, 2],
            "총관객수": [10_000_000, 9_000_000, 7_000_000, 8_000_000, 99_000_000],
            "중앙값": [15, 80, 100, 60, 1_000_000],
        },
        index=["애니메이션", "액션", "범죄", "드라마", "사극"],
    )

    insights = market_insights(growth, genres)

    assert len(insights) == 4
    assert "-15.5%" in insights[0] and "감소" in insights[0]
    assert "애니메이션" in insights[1] and "188편" in insights[1]
    assert "범죄" in insights[2] and "25편" in insights[2]
    assert "액션" in insights[3]
    assert all("사극" not in sentence for sentence in insights)


def test_market_insights_handles_missing_comparisons_and_genres():
    growth = pd.DataFrame(
        {"관객수_YoY(%)": [float("nan")], "매출액_YoY(%)": [float("nan")]},
        index=[2023],
    )

    insights = market_insights(growth, pd.DataFrame())

    assert len(insights) == 4
    assert "전년 비교 자료가 없어" in insights[0]
    assert "장르별 관객 자료가 없어" in insights[1]
    assert "우선 시장을 추천하지 않으며" in insights[3]
