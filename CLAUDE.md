# RYVO Intelligence — 개발 지침

영화산업 시장조사·흥행 예측 Python CLI. 모듈: MARKET SCAN / IP SCOUT / STRATEGY LAB (총 12개 기능, 단계별 구현).

## 규칙
- Windows + VS Code + Python(.venv). 사용자는 프로그래밍 초심자 → 설명·주석은 한국어, 핵심 코드의 역할/실행법/데이터 흐름을 설명한다.
- 필요한 라이브러리만 사용(Docker/DB/웹 프레임워크 금지). 새 의존성은 requirements.txt 에 반영.
- 학습 코드(train.py)와 응용 코드(app.py, src/modules)를 분리. 모델은 joblib 으로 models/ 에 저장/로드.
- 3개 모듈은 독립적으로 개발하고 각각 별도 commit & push.
- API 키는 .env 의 KOBIS_API_KEY 로만 사용. 코드·로그·커밋에 키를 넣지 않는다.
- KOBIS 일별 박스오피스는 하루 최대 10편: 목록에 없는 영화는 관객 0이 아니라 **결측**. 가상 데이터로 수집 성공을 가장하지 않는다.
- 외부 예제 코드를 참고하면 docs/ 에 출처를 기록한다. 접근 제한을 우회하지 않는다.
- 테스트: `.venv\Scripts\python.exe -m pytest -q`
