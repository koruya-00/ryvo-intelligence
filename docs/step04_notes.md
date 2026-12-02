# STEP 04 기록: 3개 모듈

실행(프로젝트 루트, 공통 요약 생성은 1회: `python -m src.preprocessing.build_summary`)
- MARKET SCAN: `python -m src.modules.market_scan`
- IP SCOUT: `... ip_scout profile|persistence|distributor <이름>` / `... ip_scout expand [--demo]`
- STRATEGY LAB: `... strategy_lab predict <영화명>` / `predict --genre ... (10개 입력)` / `model` / `breakeven --type ... --fixed .. --license .. --price .. --var .. --qty ..`

## 데이터 한계
- 일별 API 는 TOP10 만 제공 → M01/M02 는 **전체 시장이 아닌 '분석 표본(TOP10 합계)'**. 공식 전체 통계 파일이 있으면 `data/external/official_yearly.csv`(year,audience,sales)에 넣으면 함께 비교(자동 다운로드 안 함, 미확보).
- 누적 관객/매출은 TOP10 마지막 진입일 기준(과소 가능). 장르는 첫 번째 장르. 사극 등 일부 장르는 표본 1~5편.
- 배급사 분석은 분석 범위(개봉 2023년~, TOP10 진입작)만. 협업 방향은 장르 규칙 기반 참고이며 협업 의사·IP 권리는 알 수 없음.
- I06 점수는 기획자 입력 기반 적합성 지표(구매 확률/수익 예측 아님). 구현 난이도·제작 용이성 항목은 5=쉬움.
- S01 은 모델 한계(R² 0.50, 흥행작 편향) 그대로 적용. 1~7일차가 TOP10 밖인 영화는 예측 불가(0으로 대체하지 않음).

## GitHub Copilot 실습 과제 (손익분기점)
- 파일: `src/modules/strategy_lab.py` 의 `calc_breakeven()` (동작하는 구현 포함 → Copilot 으로 재구현 또는 검수)
- 재구현: 함수 본문을 지우고 아래 프롬프트를 주석으로 입력
  > `# 고정 제작비, 라이선스비, 단가, 단위당 변동비, 예상 수량을 받아 dict 로 반환. 총고정비=제작비+라이선스비, 단위당 공헌이익=단가-변동비, 손익분기점=ceil(총고정비/공헌이익), 공헌이익<=0 이면 '달성 불가', 예상 매출/총비용/이익/이익률(%) 계산. 매출 0이면 이익률 계산 불가, 음수 입력은 ValueError.`
- 검수용 프롬프트(Copilot Chat): `calc_breakeven 의 엣지 케이스(공헌이익 0, 매출 0, 부동소수 오차로 인한 올림 오류)를 점검하고 tests/test_breakeven.py 에 부족한 테스트를 제안해줘.`
- 확인: `.venv\Scripts\python.exe -m pytest -q` 통과 여부. 사용한 프롬프트를 이 문서에 기록(과제 증빙).
