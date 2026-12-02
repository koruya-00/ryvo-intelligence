import pytest

from src.modules.ip_scout import (
    CONTENT_FEATURES,
    CRITERIA,
    evaluate_content_features,
    evaluate_services,
)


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
