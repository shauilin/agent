import pytest
from unittest.mock import patch, MagicMock
from novel2video.analyzer.scene_analyzer import analyze_scene
from novel2video.models import Chapter, SceneData


MOCK_LLM_RESPONSE = """{
  "scene_description": "少年剑客站在山巅，与神秘白衣老者对峙",
  "characters": [
    {"name": "林风", "description": "少年剑客，握青铜剑"},
    {"name": "白衣老者", "description": "须发皆白，气度不凡"}
  ],
  "emotion_tone": "epic",
  "key_visual": "少年站在云海之上的山巅，晨光中剑光闪烁"
}"""


def test_analyze_scene_returns_scene_data(sample_chapter):
    with patch("novel2video.analyzer.scene_analyzer._call_llm", return_value=MOCK_LLM_RESPONSE):
        result = analyze_scene(sample_chapter)
    assert isinstance(result, SceneData)
    assert result.chapter_index == 1
    assert result.emotion_tone == "epic"
    assert len(result.characters) == 2
    assert result.characters[0].name == "林风"


def test_analyze_scene_invalid_json_retries(sample_chapter):
    responses = ["invalid json", "still bad", MOCK_LLM_RESPONSE]
    with patch("novel2video.analyzer.scene_analyzer._call_llm", side_effect=responses):
        result = analyze_scene(sample_chapter)
    assert isinstance(result, SceneData)


def test_analyze_scene_all_retries_fail(sample_chapter):
    with patch("novel2video.analyzer.scene_analyzer._call_llm", return_value="bad json"):
        with pytest.raises(ValueError, match="LLM分析失败"):
            analyze_scene(sample_chapter, max_retries=2)
