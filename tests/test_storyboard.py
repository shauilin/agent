import pytest
from unittest.mock import patch
from novel2video.storyboard.storyboard_gen import generate_shots
from novel2video.models import SceneData, Shot


MOCK_SHOTS_RESPONSE = """[
  {
    "image_prompt_en": "young swordsman on mountain peak, sea of clouds, golden light, ink painting style",
    "narration_zh": "少年林风站在山巅，望着脚下云海翻涌，心中豪情万丈。",
    "duration_seconds": 4.0
  },
  {
    "image_prompt_en": "old man in white robe, white beard, mysterious smile, ancient mountain",
    "narration_zh": "白衣老者从天际掠来，须发皆白，气度超凡。",
    "duration_seconds": 3.5
  }
]"""


def test_generate_shots_returns_shot_list(sample_scene_data):
    with patch("novel2video.storyboard.storyboard_gen._call_llm", return_value=MOCK_SHOTS_RESPONSE):
        shots = generate_shots(sample_scene_data)
    assert len(shots) == 2
    assert all(isinstance(s, Shot) for s in shots)
    assert shots[0].chapter_index == 1
    assert shots[0].shot_index == 0
    assert shots[1].shot_index == 1
    assert "mountain" in shots[0].image_prompt_en
    assert shots[0].duration_seconds == 4.0


def test_generate_shots_indices_are_sequential(sample_scene_data):
    with patch("novel2video.storyboard.storyboard_gen._call_llm", return_value=MOCK_SHOTS_RESPONSE):
        shots = generate_shots(sample_scene_data)
    for i, shot in enumerate(shots):
        assert shot.shot_index == i


def test_generate_shots_invalid_json_raises(sample_scene_data):
    with patch("novel2video.storyboard.storyboard_gen._call_llm", return_value="not json"):
        with pytest.raises(ValueError, match="分镜生成失败"):
            generate_shots(sample_scene_data, max_retries=1)
