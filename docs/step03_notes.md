# STEP 03 기록: 회귀 모델

실행: `python train.py` → `models/best_model.joblib`, `reports/model_comparison.csv`, `reports/actual_vs_pred.png`
예측: `from src.prediction import predict_total_30d` (STRATEGY LAB 에서 재사용)

## 결과 (학습 62편 2023-01~2025-06 / 최종 테스트 16편 2025-06~2025-12, 개봉일 기준 분할)
| 모델 | CV R² (학습 내부) | Test R² | Test MAE | Test RMSE |
|---|---|---|---|---|
| Baseline(평균) | -0.170 | -0.238 | 992,131 | 1,424,178 |
| Ridge 선형회귀 | **0.543** | 0.497 | 654,494 | 907,748 |
| Random Forest | 0.450 | 0.665 | 534,266 | 741,082 |
| Gradient Boosting | 0.403 | 0.499 | 622,923 | 906,088 |

- 선정: 학습 내부 교차검증 R² 가 가장 높은 Ridge. (Random Forest 의 테스트 R² 가 더 높지만, 테스트 결과로 모델을 고르면 누출이므로 선정 기준을 바꾸지 않음. 16편 테스트라 순위 차이는 우연일 수 있음.)
- **잠정 목표 R² 0.80 미달** (최종 테스트 0.50). 적용한 개선: 타깃 log 변환, 관객·스크린 변수 log 변환, 스케일링, 규제 강도 튜닝. 이후 추가 최적화는 하지 않음.
- 약점: 큰 흥행작(실제 8~30일차 250만 이상)을 과소예측하는 경향(그래프 참고).

## 한계
- 78편(학습 62편)의 상위권 흥행작 위주 표본 → 소규모 영화 예측 부적합, 테스트 16편의 R² 는 불안정.
- 최종 모델은 학습 62편만으로 학습(테스트를 학습에 재투입하지 않음).
- `models/best_model.joblib` 은 데이터 재배포 조건 미확인으로 Git 제외 → `python train.py` 로 재생성.
- 예측은 극장 관객 수 보조 지표이며 굿즈/게임 이용자 수로 환산하지 않음.

## GitHub Copilot 실습 과제
- 파일: `src/evaluation.py` 의 `evaluate_regression()` (현재 기본 구현 포함)
- 프롬프트(함수 본문을 지우고 주석으로 입력):
  > `# y_true, y_pred 를 받아 음수 예측은 0으로 제한한 뒤 R2, MAE, RMSE 를 dict 로 반환. sklearn.metrics 사용. y_true 가 비어 있으면 ValueError.`
- 수정 후 `python train.py` 를 다시 실행해 표가 같은지 확인하고, 사용한 프롬프트를 여기에 기록.
