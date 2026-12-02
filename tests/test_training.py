import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from train import OLD_FEATURES, make_pipeline, time_series_splits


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
