# Copilot 지침 — RYVO Intelligence
- Python 3.12 / pandas / requests / python-dotenv / scikit-learn(후속) 사용. 웹 프레임워크·DB·Docker 제안 금지.
- 주석과 docstring 은 한국어, 초심자가 이해하기 쉽게 작성.
- API 키는 os.getenv("KOBIS_API_KEY") 로만; 로그/예외에 키 출력 금지.
- KOBIS 박스오피스 미관측 일자는 0이 아닌 결측으로 처리.
- 학습 코드(train.py)와 앱 코드(app.py, src/modules/)를 분리하고 joblib 으로 모델 저장/로드.
