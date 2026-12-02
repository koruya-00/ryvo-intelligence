"""저장된 모델(models/best_model.joblib)을 불러와 예측하는 함수. STRATEGY LAB 에서 재사용한다.

주의: 이 예측은 사업 의사결정의 '보조 지표'다. 극장 관객 수를 굿즈/게임 이용자 수로 직접 환산하지 않는다.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

MODEL_PATH = Path("models/best_model.joblib")
FEATURES = ["genre", "showTm", "open_month", "day1_audi", "day7_audi", "first7_audi_sum",
            "daily_avg_audi", "decay_rate", "avg_scrn", "avg_show"]


@lru_cache(maxsize=1)
def load_model(path: str = str(MODEL_PATH)):
    return joblib.load(path)


def predict_extra_audience(features: dict) -> float:
    """개봉 1~7일차 정보(FEATURES 10개) → 8~30일차 추가 관객 수 예측. 음수는 0으로 제한."""
    missing = [f for f in FEATURES if f not in features]
    if missing:
        raise ValueError(f"입력 누락: {missing}")
    X = pd.DataFrame([{f: features[f] for f in FEATURES}])
    return float(np.clip(load_model().predict(X)[0], 0, None))


def predict_total_30d(features: dict) -> dict:
    """첫 7일 실제 관객(first7_audi_sum) + 8~30일차 예측 = 30일 예상 총관객 수."""
    extra = predict_extra_audience(features)
    return {"first7_actual": float(features["first7_audi_sum"]),
            "extra_8_30_pred": extra,
            "total_30d_pred": float(features["first7_audi_sum"]) + extra}
