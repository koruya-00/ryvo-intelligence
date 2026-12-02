"""네트워크 없이 동작하는 단위 테스트(가짜 응답 사용)."""
from datetime import date
import json
import pytest
from src.collectors.kobis_client import KobisClient, KobisError
from src.collectors.kobis_collector import KobisCollector


class FakeResp:
    def __init__(self, code=200, data=None): self.status_code, self._d = code, data or {}
    def json(self): return self._d


class FakeSession:
    def __init__(self, resps): self.resps, self.calls = list(resps), 0
    def get(self, url, params=None, timeout=None):
        self.calls += 1
        r = self.resps.pop(0)
        if isinstance(r, Exception): raise r
        return r


def daily_payload(cd="1", day_open="20240222", aud="100"):
    return {"boxOfficeResult": {"dailyBoxOfficeList": [{
        "movieCd": cd, "movieNm": "T", "openDt": day_open, "rank": "1", "salesAmt": "1000",
        "salesAcc": "1000", "audiCnt": aud, "audiAcc": aud, "scrnCnt": "10", "showCnt": "50"}]}}


def mk(tmp_path, resps):
    s = FakeSession(resps)
    c = KobisClient(api_key="SECRETKEY", session=s, min_interval=0, max_retries=3)
    return KobisCollector(c, raw_dir=tmp_path), s


def test_retry_then_success(tmp_path, monkeypatch):
    monkeypatch.setattr("time.sleep", lambda s: None)
    col, s = mk(tmp_path, [FakeResp(500), FakeResp(200, daily_payload())])
    assert col.fetch_daily(date(2024, 2, 22))["boxOfficeResult"]
    assert s.calls == 2


def test_cache_reuse_no_second_call(tmp_path):
    col, s = mk(tmp_path, [FakeResp(200, daily_payload())])
    col.fetch_daily(date(2024, 2, 22)); col.fetch_daily(date(2024, 2, 22))
    assert s.calls == 1


def test_key_never_in_error_log(tmp_path, monkeypatch):
    import requests
    monkeypatch.setattr("time.sleep", lambda s: None)
    col, _ = mk(tmp_path, [requests.ConnectionError("url ?key=SECRETKEY failed")] * 3)
    with pytest.raises(KobisError) as e:
        col.fetch_daily(date(2024, 2, 22))
    assert "SECRETKEY" not in str(e.value)
    assert "SECRETKEY" not in (tmp_path / "errors.jsonl").read_text(encoding="utf-8")


def test_fault_info_raises(tmp_path):
    col, _ = mk(tmp_path, [FakeResp(200, {"faultInfo": {"message": "bad", "errorCode": "320011"}})])
    with pytest.raises(KobisError):
        col.fetch_daily(date(2024, 2, 22))


def test_missing_days_not_zero(tmp_path):
    col, _ = mk(tmp_path, [FakeResp(200, daily_payload()), FakeResp(200, daily_payload())])
    col.fetch_daily(date(2024, 2, 22)); col.fetch_daily(date(2024, 2, 24))
    df = col.build_daily_table(date(2024, 2, 22), date(2024, 2, 24))
    assert list(df.day_index) == [1, 3]          # 2일차는 행 자체가 없음(0으로 채우지 않음)
    cov = col.coverage(df, "1", 3)
    assert cov["missing_day_index"] == [2] and cov["observed_days"] == 2
