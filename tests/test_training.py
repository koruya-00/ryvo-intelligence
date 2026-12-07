import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge

from src.evaluation import evaluate_regression
from train import (
    OLD_FEATURES,
    evaluate_candidate,
    evaluate_total_30d,
    fold_training_median_total_ratio,
    make_pipeline,
    time_series_splits,
)


def test_pipeline_handles_decay_below_minus_one():
    rows = []
    for index in range(12):
        first7 = 70_000 + index * 1_000
        rows.append(
            {
                "genre": "드라마" if index % 2 else "액션",
                "showTm": 100 + index,
                "open_month": index % 12 + 1,
                "day1_audi": 10_000 + index * 100,
                "day7_audi": 5_000 + index * 100,
                "first7_audi_sum": first7,
                "daily_avg_audi": first7 / 7,
                "decay_rate": -1.2 if index == 0 else 0.4,
                "avg_scrn": 500 + index,
                "avg_show": 1_000 + index,
            }
        )
    X = pd.DataFrame(rows)
    y = np.arange(12, dtype=float) * 1_000 + 10_000
    model = make_pipeline(Ridge(alpha=1), OLD_FEATURES)

    model.fit(X, y)

    assert np.isfinite(model.predict(X)).all()


def test_temporal_splits_keep_same_open_date_together():
    dates = pd.date_range("2025-01-01", periods=10)
    frame = pd.DataFrame({"openDt": np.repeat(dates, 2)})

    for train_idx, valid_idx in time_series_splits(frame, 2, 2):
        train_dates = set(frame.iloc[train_idx]["openDt"])
        valid_dates = set(frame.iloc[valid_idx]["openDt"])
        assert train_dates.isdisjoint(valid_dates)
        assert max(train_dates) < min(valid_dates)


def test_fold_training_median_ratio_uses_only_training_movies():
    train = pd.DataFrame(
        {
            "first7_audi_sum": [100, 200, 300],
            "y_audi_8_30": [100, 600, 0],
        }
    )

    assert fold_training_median_total_ratio(train) == 2.0


def test_total_30d_metrics_add_known_first_week_and_compare_fold_baseline():
    oof_predictions = pd.DataFrame(
        {
            "first7_audi_sum": [100, 200],
            "actual_8_30": [100, 300],
            "predicted_8_30": [150, 250],
            "fold_training_median_ratio": [2.0, 2.0],
        }
    )

    result = evaluate_total_30d(oof_predictions).set_index("평가 방식")

    assert result.loc["선정 모델", "MAE"] == 50
    assert result.loc["선정 모델", "RMSE"] == 50
    assert result.loc["fold별 중앙비율 기준선", "MAE"] == 50
    assert result.loc["fold별 중앙비율 기준선", "RMSE"] == pytest.approx(
        np.sqrt(5000)
    )
    assert result["평가 영화 수"].eq(2).all()


def test_candidate_metrics_reuse_its_oof_predictions():
    rows = []
    for index, open_date in enumerate(pd.date_range("2024-01-01", periods=30)):
        first7 = 70_000 + index * 1_000
        rows.append(
            {
                "movieCd": str(index),
                "openDt": open_date,
                "genre": "드라마" if index % 2 else "액션",
                "showTm": 100 + index,
                "open_month": open_date.month,
                "day1_audi": 10_000 + index * 100,
                "day7_audi": 5_000 + index * 100,
                "first7_audi_sum": first7,
                "daily_avg_audi": first7 / 7,
                "decay_rate": 0.4,
                "avg_scrn": 500 + index,
                "avg_show": 1_000 + index,
                "y_audi_8_30": 100_000 + index * 2_000,
            }
        )
    frame = pd.DataFrame(rows)

    result = evaluate_candidate(
        "Ridge (기존 입력, alpha=30)", frame, include_oof=True
    )
    oof = result["oof_predictions"]
    expected_total_metrics = evaluate_total_30d(oof).iloc[0]
    actual_total = (
        oof["first7_audi_sum"] + oof["actual_8_30"]
    ).to_numpy()
    predicted_total = (
        oof["first7_audi_sum"] + oof["predicted_8_30"]
    ).to_numpy()

    assert oof["fold"].nunique() == 3
    assert result["CV_R2(시간순)"] == pytest.approx(
        evaluate_regression(
            oof["actual_8_30"], oof["predicted_8_30"]
        )["R2"]
    )
    assert expected_total_metrics["R2"] == pytest.approx(
        evaluate_regression(actual_total, predicted_total)["R2"]
    )
