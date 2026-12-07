import pandas as pd
import pytest

from src.modules import strategy_lab as sl
from src.modules.ip_scout import (
    CONTENT_FEATURES,
    CRITERIA,
    evaluate_content_features,
    evaluate_services,
)
from src.ui import reports


def test_content_features_score_only_confirmed_existing_criteria():
    features = {key: "미확인" for key in CONTENT_FEATURES}
    features.update(
        {
            "worldview": "뚜렷함",
            "merch_object": "뚜렷함",
            "game_scene": "보통",
            "short_video": "보통",
        }
    )

    result = evaluate_content_features(features, None)

    assert result["서비스"]["PLAY"]["점수(100점)"] == 80.0
    assert result["서비스"]["PLAY"]["정보량"] == "2/4"
    assert result["서비스"]["SHOP"]["점수(100점)"] == 100.0
    assert result["서비스"]["EXPLORE"]["점수(100점)"] == 60.0
    assert result["우선 검토"] == ["SHOP"]
    assert result["IP 권리 확인"] == "미입력"
    assert any("미확인 콘텐츠 특징" in item for item in result["추가 확인"])
    assert "실제 소비자 수요" in result["주의"]


def test_unknown_features_do_not_create_low_scores_or_priority():
    features = {key: "미확인" for key in CONTENT_FEATURES}

    result = evaluate_content_features(features, False)

    assert all(
        service["점수(100점)"] is None
        for service in result["서비스"].values()
    )
    assert result["우선 검토"] == []
    assert all(
        service["부족"] == [] for service in result["서비스"].values()
    )
    assert result["IP 권리 확인"].startswith("미확인")
    assert "제안을 보류합니다" in result["기획 방향"][0]


def test_invalid_features_fail_and_manual_scores_remain_supported():
    features = {key: "미확인" for key in CONTENT_FEATURES}
    features["worldview"] = "매우 높음"
    with pytest.raises(ValueError):
        evaluate_content_features(features, None)

    scores = {
        key: 3
        for criteria in CRITERIA.values()
        for key in criteria
    }
    result = evaluate_services(scores, True)

    assert all(
        service["점수(100점)"] == 60.0
        for service in result["서비스"].values()
    )
    assert result["IP 권리 확인"] == "확인됨"


def test_movie_report_includes_30_day_forecast_values_and_disclaimer():
    profile = {
        "영화코드": "123",
        "영화명": "예시 영화",
        "개봉일": "2024-01-01",
        "장르": "드라마",
        "상영시간(분)": 100,
        "배급사": "예시 배급사",
        "확보 누적 관객(명)": 1000,
        "확보 누적 매출(원)": 10000,
        "관측일수": 7,
        "마지막 관측일": "2024-01-07",
    }
    outlook = {
        "extra_8_30_pred": 123456,
        "total_30d_pred": 234567,
        "sustain_ratio": 0.45,
    }

    report = reports.movie_report(profile, pd.DataFrame(), None, outlook)

    assert "8~30일차 추가 예상 관객**: 123,456명" in report
    assert "30일 예상 총관객**: 234,567명" in report
    assert "흥행 지속성 비율**: 0.45배" in report
    assert "콘텐츠 공개 시기를 판단하기 위한 보조 지표" in report


def test_movie_report_explains_when_forecast_is_unavailable():
    profile = {
        "영화코드": "123",
        "영화명": "예시 영화",
        "개봉일": "2024-01-01",
        "장르": "드라마",
        "상영시간(분)": 100,
        "배급사": "예시 배급사",
        "확보 누적 관객(명)": 1000,
        "확보 누적 매출(원)": 10000,
        "관측일수": 7,
        "마지막 관측일": "2024-01-07",
    }

    report = reports.movie_report(
        profile,
        pd.DataFrame(),
        None,
        outlook_reason="1~7일차 중 미관측 [7]일차",
    )

    assert "예측할 수 없습니다: 1~7일차 중 미관측 [7]일차" in report


def test_first_seven_day_features_reject_incomplete_observations():
    daily = pd.DataFrame({"day_index": range(1, 7)})
    info = pd.Series(
        {
            "genre": "드라마",
            "showTm": 100,
            "openDt": pd.Timestamp("2024-01-01"),
        }
    )

    with pytest.raises(ValueError, match="미관측"):
        sl.features_from_first7(daily, info)
