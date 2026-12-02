"""KOBIS Open API 저수준 클라이언트.

역할: HTTP 호출 1건을 안전하게 수행한다.
  - 타임아웃, 제한된 재시도(지수 백오프), 호출 간 최소 간격(rate limit)
  - API 키는 환경변수 KOBIS_API_KEY 에서만 읽고, 로그/예외 문자열에서 항상 가려진다(마스킹)
  - 실패는 errors.jsonl 에 기록한다

공식 문서: https://www.kobis.or.kr/kobisopenapi/homepg/apiservice/searchServiceInfo.do
"""
from __future__ import annotations

import json
import os
import time
from datetime import datetime
from pathlib import Path

import requests
from dotenv import load_dotenv

BASE_URL = "https://www.kobis.or.kr/kobisopenapi/webservice/rest"
ENDPOINTS = {
    "daily_boxoffice": "boxoffice/searchDailyBoxOfficeList.json",
    "movie_list": "movie/searchMovieList.json",
    "movie_info": "movie/searchMovieInfo.json",
}


class KobisError(RuntimeError):
    """KOBIS 호출 실패. 메시지에는 API 키가 포함되지 않는다."""


class MissingApiKey(KobisError):
    pass


def load_api_key() -> str:
    load_dotenv()
    key = os.getenv("KOBIS_API_KEY", "").strip()
    if not key or key.startswith("여기에"):
        raise MissingApiKey(
            "KOBIS_API_KEY 가 없습니다. .env.example 을 .env 로 복사한 뒤 발급받은 키를 입력하세요."
        )
    return key


class KobisClient:
    def __init__(self, api_key: str | None = None, error_log: Path | None = None,
                 timeout: float = 10.0, max_retries: int = 3,
                 min_interval: float = 0.25, session: requests.Session | None = None):
        self._key = api_key or load_api_key()
        self.timeout = timeout
        self.max_retries = max_retries
        self.min_interval = min_interval
        self.error_log = Path(error_log) if error_log else None
        self.session = session or requests.Session()
        self._last_call = 0.0
        self.call_count = 0

    def _mask(self, text: str) -> str:
        return text.replace(self._key, "***")

    def _log_error(self, endpoint: str, params: dict, message: str) -> None:
        if not self.error_log:
            return
        self.error_log.parent.mkdir(parents=True, exist_ok=True)
        rec = {"time": datetime.now().isoformat(timespec="seconds"), "endpoint": endpoint,
               "params": params, "error": self._mask(message)}
        with self.error_log.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def get(self, name: str, **params) -> dict:
        """엔드포인트 이름(ENDPOINTS 키)과 파라미터로 JSON 응답(dict)을 반환."""
        url = f"{BASE_URL}/{ENDPOINTS[name]}"
        query = {"key": self._key, **params}
        last_msg = ""
        for attempt in range(1, self.max_retries + 1):
            wait = self.min_interval - (time.monotonic() - self._last_call)
            if wait > 0:
                time.sleep(wait)
            self._last_call = time.monotonic()
            self.call_count += 1
            try:
                resp = self.session.get(url, params=query, timeout=self.timeout)
                if resp.status_code >= 500:
                    last_msg = f"HTTP {resp.status_code}"
                elif resp.status_code != 200:
                    # 4xx 는 재시도해도 소용없으므로 즉시 실패
                    msg = f"HTTP {resp.status_code}"
                    self._log_error(name, params, msg)
                    raise KobisError(f"{name} 실패: {msg}")
                else:
                    data = resp.json()
                    # KOBIS 는 오류를 200 + faultInfo 로 돌려준다
                    if "faultInfo" in data:
                        msg = self._mask(json.dumps(data["faultInfo"], ensure_ascii=False))
                        self._log_error(name, params, msg)
                        raise KobisError(f"{name} API 오류: {msg}")
                    return data
            except (requests.Timeout, requests.ConnectionError, ValueError) as e:
                last_msg = f"{type(e).__name__}: {self._mask(str(e))}"
            time.sleep(min(2 ** attempt, 10))
        self._log_error(name, params, f"재시도 {self.max_retries}회 실패: {last_msg}")
        raise KobisError(f"{name} 재시도 {self.max_retries}회 후 실패: {last_msg}")
