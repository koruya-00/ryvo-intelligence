# RYVO Intelligence
영화산업 시장조사 및 흥행 예측 CLI (MARKET SCAN · IP SCOUT · STRATEGY LAB). 현재: **STEP 01 — 프로젝트 기반 + KOBIS 수집기**.

## 설치
```
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
copy .env.example .env      # 후 .env 에 KOBIS_API_KEY 입력 (https://www.kobis.or.kr/kobisopenapi)
```
## 수집 실행
```
.venv\Scripts\python.exe -m src.collectors.cli pilot
.venv\Scripts\python.exe -m src.collectors.cli daily --start 20240222 --end 20240331
.venv\Scripts\python.exe -m pytest -q
```
## 구조
`src/collectors/` 수집기 · `data/raw` 원본 JSON · `data/processed` CSV · `reports/` 리포트 · `docs/` 출처·기록.
데이터는 KOBIS(영화진흥위원회) 공개 API 출처이며, 재배포 조건 확인 전까지 원본/CSV는 저장소에 포함하지 않습니다.
