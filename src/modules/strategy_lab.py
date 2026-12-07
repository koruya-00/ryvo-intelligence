"""STRATEGY LAB — S01 추가 관객 예측 / S02 미래 흥행 지속성 / S03 모델 성능 / S06 손익분기점·수익성.

예측은 STEP 03 의 src/prediction.py(저장된 joblib 모델)를 그대로 재사용한다. 재학습하지 않는다.
극장 관객 수를 굿즈 구매자/게임 이용자 수로 환산하지 않는다 — S06 의 판매량·계약 수는 항상 사용자가 직접 입력한다.

실행 예:  python -m src.modules.strategy_lab predict 어쩔수가없다
          python -m src.modules.strategy_lab model
          python -m src.modules.strategy_lab breakeven --type "SHOP 상품 직접 판매" --fixed 5000000 --license 2000000 --price 25000 --var 12000 --qty 800
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import pandas as pd

from src.modules.ip_scout import find_movies, load_summary
from src.modules.market_scan import load_daily
from src.preprocessing.features import calc_decay_rate
from src.prediction import FEATURES, predict_total_30d

FUTURE_DAYS = 23  # 8~30일차


# ---------------- S01 / S02 ----------------
def predictable_movies(summary: pd.DataFrame, daily: pd.DataFrame) -> pd.DataFrame:
    """개봉 2023년 이후, 첫 7일 실적과 양수 상영시간이 확인된 영화 목록을 만든다."""
    first_week = daily[daily.day_index.between(1, 7)].copy()
    first_week["movieCd"] = first_week.movieCd.astype(str)
    counts = first_week.drop_duplicates(["movieCd", "day_index"]).groupby("movieCd").day_index.nunique()
    codes = summary.movieCd.astype(str)
    show_times = pd.to_numeric(summary.showTm, errors="coerce")
    predictable = summary[
        (summary.openDt >= "2023-01-01")
        & codes.map(counts).fillna(0).eq(7)
        & show_times.gt(0)
    ]
    return predictable.sort_values("openDt", ascending=False)


def features_from_first7(g: pd.DataFrame, info: pd.Series) -> dict:
    """영화의 1~7일차 일별 데이터(g) + 상세정보(info) → 모델 입력 10개. 1~7일차가 모두 있어야 한다."""
    g = g.drop_duplicates("day_index").set_index("day_index").sort_index()
    missing = [i for i in range(1, 8) if i not in g.index]
    if missing:
        raise ValueError(f"1~7일차 중 미관측 {missing}일차 — TOP10 밖이라 예측 입력을 만들 수 없습니다(0으로 대체하지 않음).")
    w = g.loc[1:7]
    return {"genre": info.genre, "showTm": float(info.showTm), "open_month": int(info.openDt.month),
            "day1_audi": w.audiCnt.loc[1], "day7_audi": w.audiCnt.loc[7],
            "first7_audi_sum": w.audiCnt.sum(), "daily_avg_audi": w.audiCnt.mean(),
            "decay_rate": calc_decay_rate(w.audiCnt.loc[1], w.audiCnt.loc[7]),
            "avg_scrn": w.scrnCnt.mean(), "avg_show": w.showCnt.mean()}


def forecast(features: dict) -> dict:
    """S01 + S02: 8~30일차 추가 관객, 30일 총관객, 향후 23일 일평균 / 첫 7일 일평균 비율."""
    r = predict_total_30d(features)
    first7_avg = features["first7_audi_sum"] / 7
    future_avg = r["extra_8_30_pred"] / FUTURE_DAYS
    r.update({"first7_daily_avg": first7_avg, "future23_daily_avg_pred": future_avg,
              "sustain_ratio": future_avg / first7_avg if first7_avg > 0 else float("nan")})
    return r


def show_forecast(r: dict) -> None:
    print(f"첫 7일 실제 관객           : {r['first7_actual']:>12,.0f} 명")
    print(f"8~30일차 추가 관객(예측)   : {r['extra_8_30_pred']:>12,.0f} 명")
    print(f"예상 30일 총관객           : {r['total_30d_pred']:>12,.0f} 명")
    print(f"[S02] 첫 7일 일평균 {r['first7_daily_avg']:,.0f}명 → 향후 23일 예상 일평균 {r['future23_daily_avg_pred']:,.0f}명 "
          f"(비율 {r['sustain_ratio']:.2f}배)")
    print("※ 비율이 낮을수록 관객이 빨리 줄어드는 영화. 콘텐츠 공개 시기 검토용 참고 지표. 관객 수를 굿즈/게임 이용자 수로 환산하지 않음.")


# ---------------- S03 ----------------
def load_model_report():
    """시간순 교차검증 비교표와 표본 규모를 반환한다(재학습 없음)."""
    t = pd.read_csv("reports/model_comparison.csv")
    n = len(pd.read_csv("data/processed/training.csv"))
    return t, t[t["선정"] == "★"].iloc[0], n, round(n * 0.2)


LIMITS = [
    "표본이 TOP10 진입 흥행작 위주라 소규모 영화에는 부적합",
    "표본 78편으로 성능 추정에 불확실성이 있음",
    "기존 최종 홀드아웃은 이번 튜닝과 교차검증에 사용하지 않음",
    "잠정 목표 R² 0.80은 아직 달성하지 못함",
]


def model_report() -> pd.DataFrame:
    """선정 모델의 성능과 한계를 출력한다(재학습 없음)."""
    t, sel, n, n_test = load_model_report()
    print(
        f"선정 모델: {sel['모델']} | 표본 {n}편 "
        f"(개발 {n - n_test} / 이번에 사용하지 않은 기존 홀드아웃 {n_test})"
    )
    print(
        f"시간순 CV R²={sel['CV_R2(시간순)']:.3f}  "
        f"MAE={sel['CV_MAE']:,.0f}명  RMSE={sel['CV_RMSE']:,.0f}명"
    )
    print("적용 한계: " + " ".join(f"{'①②③④'[i]} {s}" for i, s in enumerate(LIMITS)))
    return t


# ---------------- S06 손익분기점 ----------------
BUSINESS_TYPES = {  # 사업 유형: (수량 단위, 단가의 의미)
    "SHOP 상품 직접 판매": ("판매량(개)", "판매 단가"),
    "SHOP 거래 중개": ("거래 건수", "거래 1건당 수수료 수익"),
    "PLAY 콘텐츠 제작 계약": ("계약 수", "계약 1건당 금액"),
    "EXPLORE 마케팅 캠페인 계약": ("계약 수", "계약 1건당 금액"),
}


def calc_breakeven(fixed_cost: float, license_cost: float, unit_price: float,
                   unit_var_cost: float, expected_qty: float) -> dict:
    """손익분기점·수익성 계산.

    ★ GitHub Copilot 으로 구현/검수할 핵심 함수 ★ (docs/step04_notes.md 의 프롬프트 참고)
    - 총고정비 = 고정 제작비 + 라이선스 등 고정비용
    - 단위당 공헌이익 = 단가 - 단위당 변동비
    - 손익분기점 = ceil(총고정비 / 단위당 공헌이익)  (공헌이익 <= 0 이면 달성 불가)
    - 예상 매출 = 단가 x 수량, 예상 총비용 = 총고정비 + 변동비 x 수량, 이익 = 매출 - 총비용, 이익률 = 이익 / 매출
    """
    if min(fixed_cost, license_cost, unit_price, unit_var_cost, expected_qty) < 0:
        raise ValueError("입력값은 0 이상이어야 합니다.")
    total_fixed = fixed_cost + license_cost
    contribution = unit_price - unit_var_cost
    if contribution <= 0:
        bep = None  # 달성 불가
    else:
        bep = max(0, math.ceil(round(total_fixed / contribution, 9)))  # 부동소수 오차 방어 후 올림
    revenue = unit_price * expected_qty
    total_cost = total_fixed + unit_var_cost * expected_qty
    profit = revenue - total_cost
    return {"총고정비": total_fixed, "단위당 공헌이익": contribution,
            "손익분기점": bep if bep is not None else "달성 불가(단위당 공헌이익 0 이하)",
            "예상 매출액": revenue, "예상 총비용": total_cost, "예상 이익": profit,
            "이익률(%)": round(profit / revenue * 100, 2) if revenue > 0 else "매출 0 — 계산 불가"}


def breakeven_audience_ratio(
    breakeven_qty: int | str, predicted_total: float
) -> float | None:
    """손익분기 수량을 예상 관객으로 나눈 참고 비율(%)을 계산한다."""
    if (
        not isinstance(breakeven_qty, int)
        or isinstance(breakeven_qty, bool)
        or not math.isfinite(predicted_total)
        or predicted_total <= 0
    ):
        return None
    return breakeven_qty / predicted_total * 100


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("predict")
    p.add_argument("name", nargs="?")
    for k in FEATURES:  # 직접 입력 모드: --genre 드라마 --showTm 120 ...
        p.add_argument(f"--{k}")
    sub.add_parser("model")
    b = sub.add_parser("breakeven")
    b.add_argument("--type", required=True, choices=list(BUSINESS_TYPES))
    for k in ["fixed", "license", "price", "var", "qty"]:
        b.add_argument(f"--{k}", type=float, required=True)
    a = ap.parse_args(argv)

    if a.cmd == "model":
        model_report()
    elif a.cmd == "predict":
        if a.name:
            m = find_movies(load_summary(), a.name)
            if m.empty:
                print("영화를 찾을 수 없습니다.")
                return
            row = m.iloc[0]
            print(f"대상: {row.movieNm} ({row.openDt.date()}) — 1~7일차 실적을 입력으로 사용")
            daily = load_daily()
            feats = features_from_first7(daily[daily.movieCd == row.movieCd], row)
        else:
            feats = {k: getattr(a, k) for k in FEATURES}
            if None in feats.values():
                raise SystemExit("영화명 또는 10개 입력값(--genre --showTm ...)을 모두 지정하세요.")
            for k in FEATURES[1:]:
                feats[k] = float(feats[k])
        show_forecast(forecast(feats))
    else:
        unit_label, price_label = BUSINESS_TYPES[a.type]
        r = calc_breakeven(a.fixed, a.license, a.price, a.var, a.qty)
        print(f"[{a.type}] 수량 단위: {unit_label}, 단가: {price_label}")
        for k, v in r.items():
            print(f"- {k}: {v:,.2f}" if isinstance(v, float) else f"- {k}: {v}")
        print("※ 판매량/계약 수는 사용자 입력값이며 극장 관객 수에서 환산한 값이 아닙니다.")


if __name__ == "__main__":
    main()
