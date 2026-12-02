"""회귀 성능 평가 함수.

★ GitHub Copilot 실습 대상 ★ : evaluate_regression()
 - 지금은 동작 확인용 기본 구현이 있다. Copilot 으로 직접 다시 구현/개선해 보자.
 - 음수 예측값은 0으로 제한한 뒤 평가한다(관객 수는 음수가 될 수 없음). 학습/평가 모두 같은 기준.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def evaluate_regression(y_true, y_pred) -> dict:
    """R², MAE, RMSE 를 계산해 dict 로 반환 (음수 예측은 0으로 제한)."""
    y_pred = np.clip(np.asarray(y_pred, dtype=float), 0, None)
    return {
        "R2": r2_score(y_true, y_pred),
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
    }
