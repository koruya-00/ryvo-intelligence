"""학습 데이터 내부의 시간순 검증으로 모델을 비교하고 선택한다."""
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import make_scorer, r2_score
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.evaluation import evaluate_regression
from src.prediction import FEATURES

SEED = 42
OUTER_SPLITS = 3
OUTER_TEST_DATES = 6
INNER_SPLITS = 3
INNER_TEST_DATES = 4
RIDGE_OLD_NAME = "Ridge (기존 입력, alpha=30)"
RIDGE_NEW_NAME = "Ridge (중복 입력 축소)"

OLD_FEATURES = FEATURES
REDUCED_FEATURES = [
    "genre",
    "showTm",
    "open_month",
    "first7_audi_sum",
    "avg_scrn",
    "avg_show",
]
LOG_COLS = {
    "showTm",
    "day1_audi",
    "day7_audi",
    "first7_audi_sum",
    "daily_avg_audi",
    "avg_scrn",
    "avg_show",
}

MODEL_SPECS = {
    RIDGE_OLD_NAME: {
        "features": OLD_FEATURES,
        "model": Ridge(alpha=30),
        "grid": None,
    },
    RIDGE_NEW_NAME: {
        "features": REDUCED_FEATURES,
        "model": Ridge(),
        "grid": {
            "regressor__model__alpha": [1, 10, 30, 100, 300, 1000]
        },
    },
    "RandomForest": {
        "features": REDUCED_FEATURES,
        "model": RandomForestRegressor(random_state=SEED),
        "grid": {
            "regressor__model__n_estimators": [100, 300],
            "regressor__model__max_depth": [2, 5],
            "regressor__model__min_samples_leaf": [2, 8],
        },
    },
    "GradientBoosting": {
        "features": REDUCED_FEATURES,
        "model": GradientBoostingRegressor(random_state=SEED),
        "grid": {
            "regressor__model__n_estimators": [50, 100],
            "regressor__model__learning_rate": [0.03, 0.1],
            "regressor__model__max_depth": [2, 3],
        },
    },
}


def clipped_r2(y_true, y_pred):
    """음수 관객 예측을 0으로 제한한 뒤 R²를 계산한다."""
    return r2_score(y_true, np.clip(y_pred, 0, None))


def time_series_splits(
    frame: pd.DataFrame, n_splits: int, test_size_dates: int
):
    """같은 개봉일 영화가 학습·검증에 나뉘지 않도록 날짜 단위로 분할한다."""
    dates = np.sort(frame["openDt"].drop_duplicates().to_numpy())
    splitter = TimeSeriesSplit(n_splits=n_splits, test_size=test_size_dates)
    for train_dates, valid_dates in splitter.split(dates):
        train_mask = frame["openDt"].isin(dates[train_dates])
        valid_mask = frame["openDt"].isin(dates[valid_dates])
        yield np.flatnonzero(train_mask), np.flatnonzero(valid_mask)


def make_pipeline(
    model, feature_columns: list[str], min_frequency: int = 3
):
    """수치 특성을 전처리하고 장르를 원-핫 인코딩한 회귀 Pipeline을 만든다."""
    numeric_columns = [column for column in feature_columns if column != "genre"]
    log_columns = [column for column in numeric_columns if column in LOG_COLS]
    other_columns = [column for column in numeric_columns if column not in LOG_COLS]

    transformers = []
    if log_columns:
        transformers.append(
            (
                "log",
                Pipeline(
                    [
                        (
                            "log",
                            FunctionTransformer(
                                np.log1p, feature_names_out="one-to-one"
                            ),
                        ),
                        ("scale", StandardScaler()),
                    ]
                ),
                log_columns,
            )
        )
    if other_columns:
        if isinstance(model, (RandomForestRegressor, GradientBoostingRegressor)):
            transformers.append(("num", "passthrough", other_columns))
        else:
            transformers.append(("num", StandardScaler(), other_columns))
    transformers.append(
        (
            "genre",
            OneHotEncoder(
                handle_unknown="ignore", min_frequency=min_frequency
            ),
            ["genre"],
        )
    )
    preprocessor = ColumnTransformer(transformers)
    regressor = Pipeline([("pre", preprocessor), ("model", model)])
    return TransformedTargetRegressor(
        regressor, func=np.log1p, inverse_func=np.expm1
    )


def evaluate_candidate(name: str, frame: pd.DataFrame) -> dict:
    """중첩된 시간순 교차검증으로 후보 모델의 성능을 평가한다."""
    spec = MODEL_SPECS[name]
    features = spec["features"]
    actual, predicted, fold_params = [], [], []

    for train_idx, valid_idx in time_series_splits(
        frame, OUTER_SPLITS, OUTER_TEST_DATES
    ):
        train = frame.iloc[train_idx].reset_index(drop=True)
        valid = frame.iloc[valid_idx]
        estimator = make_pipeline(spec["model"], features)
        if spec["grid"] is None:
            estimator.fit(train[features], train["y_audi_8_30"])
            fold_params.append({"alpha": 30})
        else:
            inner_cv = list(
                time_series_splits(train, INNER_SPLITS, INNER_TEST_DATES)
            )
            search = GridSearchCV(
                estimator,
                spec["grid"],
                scoring=make_scorer(clipped_r2),
                cv=inner_cv,
                n_jobs=1,
            )
            search.fit(train[features], train["y_audi_8_30"])
            estimator = search.best_estimator_
            fold_params.append(search.best_params_)

        actual.extend(valid["y_audi_8_30"].tolist())
        predicted.extend(
            np.clip(estimator.predict(valid[features]), 0, None).tolist()
        )

    metrics = evaluate_regression(actual, predicted)
    return {
        "모델": name,
        "CV_R2(시간순)": metrics["R2"],
        "CV_MAE": metrics["MAE"],
        "CV_RMSE": metrics["RMSE"],
        "best_params": json.dumps(fold_params, ensure_ascii=False),
    }


def fit_selected_model(name: str, frame: pd.DataFrame):
    """선택된 모델을 개발용 표본 전체로 다시 학습한다."""
    spec = MODEL_SPECS[name]
    features = spec["features"]
    estimator = make_pipeline(spec["model"], features)
    if spec["grid"] is None:
        estimator.fit(frame[features], frame["y_audi_8_30"])
        return estimator

    cv = list(time_series_splits(frame, INNER_SPLITS, INNER_TEST_DATES))
    search = GridSearchCV(
        estimator,
        spec["grid"],
        scoring=make_scorer(clipped_r2),
        cv=cv,
        n_jobs=1,
    )
    search.fit(frame[features], frame["y_audi_8_30"])
    return search.best_estimator_


def main():
    df = pd.read_csv(
        "data/processed/training.csv", parse_dates=["openDt"]
    ).sort_values(["openDt", "movieCd"], kind="mergesort")
    holdout_size = round(len(df) * 0.2)
    development = df.iloc[:-holdout_size].reset_index(drop=True)
    holdout = df.iloc[-holdout_size:]

    print(
        f"개발 표본 {len(development)}편 "
        f"({development.openDt.min().date()}~{development.openDt.max().date()})"
    )
    print(
        f"기존 홀드아웃 {len(holdout)}편 "
        f"({holdout.openDt.min().date()}~{holdout.openDt.max().date()})"
        " — 이번 튜닝과 평가에 사용하지 않음"
    )

    rows = [evaluate_candidate(name, development) for name in MODEL_SPECS]
    table = pd.DataFrame(rows)
    baseline_score = table.loc[
        table["모델"] == RIDGE_OLD_NAME, "CV_R2(시간순)"
    ].iloc[0]
    alternatives = table[table["모델"] != RIDGE_OLD_NAME]
    best_alternative = alternatives.sort_values(
        "CV_R2(시간순)", ascending=False
    ).iloc[0]
    if best_alternative["CV_R2(시간순)"] > baseline_score:
        best_name = best_alternative["모델"]
    else:
        best_name = RIDGE_OLD_NAME

    table["선정"] = table["모델"].eq(best_name).map(
        {True: "★", False: ""}
    )
    table.to_csv(
        "reports/model_comparison.csv", index=False, encoding="utf-8-sig"
    )
    print(table.drop(columns="best_params").to_string(index=False))
    print("선정 모델:", best_name)

    best = fit_selected_model(best_name, development)
    joblib.dump(best, "models/best_model.joblib")
    print(
        "저장 완료: models/best_model.joblib "
        "(모델 선택은 개발 표본의 시간순 CV로만 수행)"
    )


if __name__ == "__main__":
    main()
