# STEP 02 기록: 학습 데이터 생성

## 실행
```
.venv\Scripts\python.exe -m src.preprocessing.build_training --collect
```
2023-01-01 ~ 2026-01-30 일별 박스오피스 수집(캐시 재사용) → 개봉일 2023~2025 & 1~30일차 모두 관측된 영화만 선별 → `data/processed/training.csv`.

## 결과 (실행 근거)
- 일별 원본 1,126일, 신규 호출 약 960회, 실패 0.
- 1~30일차 완전 확보 영화 **78편** (목표 100편 미달). 컬럼: genre, showTm, open_month, day1_audi, day7_audi, first7_audi_sum, daily_avg_audi, decay_rate, avg_scrn, avg_show → 정답 y_audi_8_30.
- 입력 X는 1~7일차 정보만 사용(8일차 이후 미사용). 미관측 일자는 0으로 채우지 않고 해당 영화를 제외함.

## 한계점 (간단 기록)
- 일별 API가 상위 10편만 제공 → 10위 밖으로 밀린 영화는 제외됨. 표본이 **흥행/상위권 영화에 편향**(최소 8~30일차 합 약 6.5만, 중앙값 약 108만). 소규모 영화 예측에는 부적합.
- 78편은 모델 학습에 적은 편(과적합 주의, 교차검증 필요). 장르 14종 중 다수가 1~3편.
- 장르는 첫 번째 장르만 사용. decay_rate는 개봉 요일(7일차가 주말이면 음수) 영향을 받아 12편이 음수.
- 1일차 관객에는 시사 관객이 포함되지 않음(일별 값 기준), 누적과 다를 수 있음.
- data/는 재배포 조건 미확인으로 Git 제외 → 위 명령으로 재생성.

## GitHub Copilot 실습 과제
- 파일: `src/preprocessing/features.py` 의 `calc_decay_rate()`
- 역할: 개봉 1일차와 7일차 관객으로 "관객 감소율"을 계산 (지금은 기본 구현이 있고, Copilot 으로 개선).
- VS Code 에서 해당 함수 본문을 지우고 주석에 아래 프롬프트를 적은 뒤 Copilot 제안을 받아 Tab:
  > `# 개봉 1일차 관객(day1)과 7일차 관객(day7)을 받아 감소율 (day1-day7)/day1 을 반환. day1이 0 이하거나 결측이면 0이 아닌 NaN 반환. 요일 효과를 줄이려면 1~3일차 평균과 5~7일차 평균을 비교하는 방식도 고려.`
- 바꾼 뒤 `python -m src.preprocessing.build_training` 으로 재생성하고, 사용한 프롬프트/수정 내용을 이 문서에 기록(과제 증빙).
