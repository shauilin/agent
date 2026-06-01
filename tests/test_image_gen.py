import pytest
from unittest.mock import patch, MagicMock
from pathlib import Path
from novel2video.image_gen.comfyui_client import generate_image
from novel2video.models import Shot


MOCK_PROMPT_RESPONSE = {"prompt_id": "abc123"}
MOCK_HISTORY_RESPONSE = {
    "abc123": {
        "outputs": {
            "9": {
                "images": [{"filename": "ComfyUI_00001_.png", "subfolder": "", "type": "output"}]
            }
        }
    }
}
MOCK_IMAGE_BYTES = b"\x89PNG\r\n\x1a\n" + b"\x00" * 100


def test_generate_image_returns_path(sample_shots, output_dir):
    shot = sample_shots[0]

    with patch("httpx.post") as mock_post, patch("httpx.get") as mock_get, patch("time.sleep"):
        mock_post.return_value = MagicMock(json=lambda: MOCK_PROMPT_RESPONSE, raise_for_status=lambda: None)
        history_mock = MagicMock(json=lambda: MOCK_HISTORY_RESPONSE, raise_for_status=lambda: None)
        image_mock = MagicMock(content=MOCK_IMAGE_BYTES, raise_for_status=lambda: None)
        mock_get.side_effect = [
            MagicMock(json=lambda: {}, raise_for_status=lambda: None),
            history_mock,
            image_mock,
        ]
        result = generate_image(shot, output_dir, comfyui_url="http://127.0.0.1:8188")

    assert result.exists()
    assert result.suffix == ".png"


def test_generate_image_filename(sample_shots, output_dir):
    shot = sample_shots[0]

    with patch("httpx.post") as mock_post, patch("httpx.get") as mock_get:
        mock_post.return_value = MagicMock(json=lambda: MOCK_PROMPT_RESPONSE, raise_for_status=lambda: None)
        history_mock = MagicMock(json=lambda: MOCK_HISTORY_RESPONSE, raise_for_status=lambda: None)
        image_mock = MagicMock(content=MOCK_IMAGE_BYTES, raise_for_status=lambda: None)
        mock_get.side_effect = [history_mock, image_mock]
        result = generate_image(shot, output_dir, comfyui_url="http://127.0.0.1:8188")

    assert f"ch{shot.chapter_index:03d}_shot{shot.shot_index:03d}" in result.name
