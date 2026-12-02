"""모델 학습·비교 (응용 SW 와 분리). 실행: python train.py

1) 개봉일 기준 분할: 오래된 80% = 학습, 최근 20% = 최종 테스트(모델 선정/튜닝에 사용하지 않음)
2) 학습 데이터 안에서만 5-겹 교차검증 + GridSearch 로 튜닝
3) 최종 테스트는 선정된 모델로 딱 한 번 평가
4) 모델(전처리 Pipeline 포함)을 joblib 으로 저장
"""
import joblib
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import make_scorer, r2_score
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.evaluation import evaluate_regression
from src.prediction import FEATURES

SEED = 42
LOG_COLS = ["day1_audi", "day7_audi", "first7_audi_sum", "daily_avg_audi", "avg_scrn", "avg_show"]
PLAIN_COLS = ["showTm", "open_month", "decay_rate"]


def clipped_r2(y, p):  # 튜닝 점수도 '음수 예측 → 0' 기준으로 계산
    return r2_score(y, np.clip(p, 0, None))


def make_pipeline(model) -> Pipeline:
    """전처리(로그변환·스케일링·원-핫) + 모델. 타깃은 log1p 로 변환해 학습하고 원래 단위로 되돌린다."""
    pre = ColumnTransformer([
        ("log", Pipeline([("log", FunctionTransformer(np.log1p)), ("sc", StandardScaler())]), LOG_COLS),
        ("num", StandardScaler(), PLAIN_COLS),
        ("genre", OneHotEncoder(handle_unknown="ignore", min_frequency=3), ["genre"]),
    ])
    reg = TransformedTargetRegressor(Pipeline([("pre", pre), ("model", model)]),
                                     func=np.log1p, inverse_func=np.expm1)
    return reg


def main():
    df = pd.read_csv("data/processed/training.csv", parse_dates=["openDt"]).sort_values("openDt")
    n_test = round(len(df) * 0.2)
    train, test = df.iloc[:-n_test], df.iloc[-n_test:]
    print(f"학습 {len(train)}편 ({train.openDt.min().date()}~{train.openDt.max().date()}), "
          f"테스트 {len(test)}편 ({test.openDt.min().date()}~{test.openDt.max().date()})")
    Xtr, ytr, Xte, yte = train[FEATURES], train.y_audi_8_30, test[FEATURES], test.y_audi_8_30

    cv = KFold(5, shuffle=True, random_state=SEED)
    candidates = {
        "Baseline(평균)": (DummyRegressor(strategy="mean"), {}),
        "LinearRegression(Ridge)": (Ridge(), {"regressor__model__alpha": [0.1, 1, 10, 30]}),
        "RandomForest": (RandomForestRegressor(random_state=SEED),
                         {"regressor__model__n_estimators": [100, 300],
                          "regressor__model__max_depth": [3, 5, None],
                          "regressor__model__min_samples_leaf": [1, 3]}),
        "GradientBoosting": (GradientBoostingRegressor(random_state=SEED),
                             {"regressor__model__n_estimators": [50, 100, 200],
                              "regressor__model__learning_rate": [0.03, 0.1],
                              "regressor__model__max_depth": [2, 3]}),
    }
    rows, fitted = [], {}
    for name, (model, grid) in candidates.items():
        gs = GridSearchCV(make_pipeline(model), grid or {"regressor__model": [model]},
                          scoring=make_scorer(clipped_r2), cv=cv, n_jobs=1).fit(Xtr, ytr)
        m = evaluate_regression(yte, gs.predict(Xte))   # 테스트는 선정 후 참고용 기록
        fitted[name] = gs.best_estimator_
        rows.append({"모델": name, "CV_R2(학습내부)": round(gs.best_score_, 3),
                     "Test_R2": round(m["R2"], 3), "Test_MAE": round(m["MAE"]), "Test_RMSE": round(m["RMSE"]),
                     "best_params": {k.split("__")[-1]: v for k, v in gs.best_params_.items() if "__" in k}})
    table = pd.DataFrame(rows)
    print(table.drop(columns="best_params").to_string(index=False))

    # 모델 선정은 '학습 내부 교차검증 R²' 로만 한다 (테스트 결과로 고르지 않음)
    best_name = table.sort_values("CV_R2(학습내부)").iloc[-1]["모델"]
    best = fitted[best_name]
    print("선정 모델:", best_name)
    table["선정"] = table["모델"].eq(best_name).map({True: "★", False: ""})
    table.to_csv("reports/model_comparison.csv", index=False, encoding="utf-8-sig")

    joblib.dump(best, "models/best_model.joblib")
    pred = np.clip(best.predict(Xte), 0, None)
    plt.rcParams["font.family"] = "Malgun Gothic"; plt.rcParams["axes.unicode_minus"] = False
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(yte / 1e4, pred / 1e4); lim = max(yte.max(), pred.max()) / 1e4 * 1.05
    ax.plot([0, lim], [0, lim], "k--", lw=1)
    ax.set(xlabel="실제 8~30일차 관객 (만 명)", ylabel="예측 (만 명)",
           title=f"{best_name} 테스트 {len(test)}편 (R²={evaluate_regression(yte, pred)['R2']:.2f})")
    fig.tight_layout(); fig.savefig("reports/actual_vs_pred.png", dpi=120)


if __name__ == "__main__":
    main()
