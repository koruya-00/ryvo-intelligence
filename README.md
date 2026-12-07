# RYVO Intelligence
영화 IP 기반 사업 의사결정 지원 웹서비스 (Streamlit). 모듈: **MARKET SCAN · IP SCOUT · STRATEGY LAB** (12개 기능).
데이터는 KOBIS(영화진흥위원회) Open API 기반이며, 일별 TOP10 수집 표본(2023-01~2026-01)을 분석합니다(전체 시장 아님).

## 1. 설치 (Windows, 개발 환경: Python 3.15)
```
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## 바로 실행해 보기 (API 키·데이터 수집 불필요)
저장소에 학습된 모델(`models/best_model.joblib`)이 포함되어 있어, 설치 후 아래 한 줄로 예측할 수 있습니다.
입력값(장르, 상영시간, 개봉 월, 1~7일차 실적)은 원하는 값으로 바꿔 보세요. 아래 숫자는 예시이며 실제 영화가 아닙니다.
```
.venv\Scripts\python.exe -m src.modules.strategy_lab predict --genre 드라마 --showTm 120 --open_month 10 --day1_audi 80000 --day7_audi 60000 --first7_audi_sum 485000 --daily_avg_audi 69286 --decay_rate 0.25 --avg_scrn 1200 --avg_show 4500
```
영화명 검색과 웹 화면은 아래 2번의 데이터 준비가 필요합니다.

## 2. 데이터·모델 준비 (처음 1회, 저장소에는 수집 데이터가 없습니다)
```
copy .env.example .env          # .env 에 KOBIS_API_KEY=발급키 입력 (https://www.kobis.or.kr/kobisopenapi)
.venv\Scripts\python.exe -m src.preprocessing.build_training --collect   # 일별 수집 + training.csv (약 20분, 캐시 재사용/중단 후 재개 가능)
.venv\Scripts\python.exe -m src.preprocessing.build_summary              # 영화 상세 수집 + movie_summary.csv (약 15분)
.venv\Scripts\python.exe train.py                                        # 모델 학습 → models/best_model.joblib, reports/
```
필요한 파일이 없으면 웹 화면에서도 생성 명령을 안내합니다.

## 3. 웹서비스 실행
```
.venv\Scripts\python.exe -m streamlit run app.py
```
브라우저에서 **http://localhost:8501** 접속 (로컬 전용). 종료는 터미널에서 Ctrl+C.

## 4. 화면 구성
- **MARKET SCAN**: 연도별 시장 규모(표본), 성장률, 장르별 매력도, 첫 7일 실적을 사용한 모델 기반 30일 예상 관객과 같은 장르 완전 관측 표본의 중앙값 비교
- **IP SCOUT**: 영화 IP 분석(검색·프로필·일별 추이·지속성·첫 7일 기반 30일 흥행 전망) / IP 확장 평가(PLAY·SHOP·EXPLORE, 전망값은 점수에 미반영) / 배급사 분석
- **STRATEGY LAB**: 흥행 예측(8~30일차, 30일 총관객, 지속성) / 수익성 분석(손익분기점 및 선택 영화의 30일 예상 관객 참고·손익분기 필요 비율) / 모델 성능(8~30일차 CV와 30일 총관객 CV·fold별 중앙비율 기준선 비교)

## 5. 리포트 다운로드
각 분석 화면 하단의 버튼으로 **현재 화면의 분석 결과**를 내려받을 수 있습니다.
- Markdown 리포트: 분석 대상 · 분석 기간 · 핵심 수치 · 자동 해석 · 데이터 한계 포함 (MARKET SCAN / 영화 IP / IP 확장 평가 / 배급사 / 흥행 예측 / 수익성 / 모델 성능)
- CSV: 장르별 표, 배급 작품 목록

## 6. 기타
- 테스트: `.venv\Scripts\python.exe -m pytest -q`
- 구조: `app.py`(웹 진입점) · `src/ui/`(화면) · `src/modules/`(분석 로직) · `src/collectors/`(KOBIS 수집) · `src/preprocessing/`(전처리) · `train.py`(학습) · `docs/`(단계별 기록)
- 모델 성능: `python train.py`가 78편 중 개발 표본 62편에서 시간순 교차검증을 수행하고 `reports/model_comparison.csv`와 `reports/total_30d_evaluation.csv`를 생성합니다. 개선 Ridge의 기존 8~30일차 추가 관객 CV R²는 0.49 / MAE 약 341천 명 / RMSE 약 516천 명입니다. 30일 총관객 CV는 동일한 fold·OOF 예측을 사용하며, 각 fold 학습 영화의 (30일 총관객 ÷ 첫 7일 관객) 중앙값 기준선과 비교합니다. 총관객에는 이미 알려진 첫 7일 실적이 포함되어 점수가 높아질 수 있으므로 기준선과 함께 해석해야 합니다. 기존 홀드아웃 16편은 모델 선택·학습·평가에 사용하지 않으며, 독립적인 새 영화 표본 검증은 아직 없습니다. 표본이 TOP10 진입 흥행작 위주이므로 소규모 영화에 일반화하기 어렵고, 잠정 목표 R² 0.80은 미달성 상태입니다. 극장 관객 수를 굿즈/게임 이용자 수로 환산하지 않습니다.
- API 키(.env)와 수집 데이터(data/)는 저장소에 포함하지 않습니다(데이터는 재배포 조건 미확인). 학습된 모델 파일 `models/best_model.joblib` 은 실행 확인용으로 포함합니다.
