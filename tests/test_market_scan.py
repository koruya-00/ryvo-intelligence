import pandas as pd
import pytest

from src.modules.market_scan import genre_expected_position, market_insights
from src.modules.strategy_lab import predictable_movies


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


def test_genre_expected_position_excludes_selected_movie_and_uses_actual_30d_median():
    training = pd.DataFrame(
        {
            "movieCd": ["selected", "a", "b", "c", "d", "e", "other"],
            "genre": ["드라마"] * 6 + ["액션"],
            "first7_audi_sum": [100, 10, 20, 30, 40, 50, 1_000],
            "y_audi_8_30": [900, 90, 180, 270, 360, 450, 9_000],
        }
    )

    result = genre_expected_position(training, "selected", "드라마", 600)

    assert result["비교 편수"] == 5
    assert result["장르 30일 실제 관객 중앙값"] == 300
    assert result["비교 결과"] == "같은 장르 비교 표본의 중앙값보다 100.0% 높습니다."


def test_genre_expected_position_does_not_conclude_with_fewer_than_five_comparisons():
    training = pd.DataFrame(
        {
            "movieCd": ["selected", "a", "b", "c"],
            "genre": ["드라마"] * 4,
            "first7_audi_sum": [100, 10, 20, 30],
            "y_audi_8_30": [900, 90, 180, 270],
        }
    )

    result = genre_expected_position(training, "selected", "드라마", 1_000_000)

    assert result["비교 편수"] == 3
    assert result["장르 30일 실제 관객 중앙값"] is None
    assert result["비교 결과"] == "표본 부족"


def test_predictable_movies_requires_first_week_and_positive_showtime():
    summary = pd.DataFrame(
        {
            "movieCd": ["complete", "incomplete", "missing_runtime", "zero_runtime", "old"],
            "openDt": pd.to_datetime(
                ["2024-01-01", "2024-02-01", "2024-03-01", "2024-04-01", "2022-12-31"]
            ),
            "showTm": [100, 110, float("nan"), 0, 120],
        }
    )
    daily = pd.DataFrame(
        {
            "movieCd": (
                ["complete"] * 7
                + ["incomplete"] * 6
                + ["missing_runtime"] * 7
                + ["zero_runtime"] * 7
                + ["old"] * 7
            ),
            "day_index": (
                list(range(1, 8))
                + list(range(1, 7))
                + list(range(1, 8)) * 3
            ),
        }
    )

    movies = predictable_movies(summary, daily)

    assert movies.movieCd.tolist() == ["complete"]


def test_genre_expected_position_rejects_missing_training_columns():
    with pytest.raises(ValueError, match="필요한 열"):
        genre_expected_position(pd.DataFrame({"genre": []}), "id", "드라마", 1)
