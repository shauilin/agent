import pytest
from unittest.mock import patch, MagicMock
from pathlib import Path
from novel2video.composer.video_composer import compose_video
from novel2video.models import GeneratedShot, Shot


@pytest.fixture
def generated_shots(tmp_path):
    shots = []
    for i in range(2):
        img = tmp_path / f"shot_{i}.png"
        audio = tmp_path / f"shot_{i}.mp3"
        img.write_bytes(b"fake_png")
        audio.write_bytes(b"fake_mp3")
        shot = Shot(chapter_index=1, shot_index=i,
                    image_prompt_en="test", narration_zh="测试", duration_seconds=3.0)
        shots.append(GeneratedShot(shot=shot, image_path=img, audio_path=audio))
    return shots


def test_compose_video_calls_ffmpeg(generated_shots, tmp_path):
    srt_path = tmp_path / "sub.srt"
    srt_path.write_text("1\n00:00:00,000 --> 00:00:03,000\n测试\n", encoding="utf-8")
    output_path = tmp_path / "output.mp4"

    with patch("subprocess.run") as mock_run:
        mock_run.return_value = MagicMock(returncode=0)
        compose_video(generated_shots, srt_path, output_path, format="horizontal")

    assert mock_run.called
    cmd = mock_run.call_args[0][0]
    assert "ffmpeg" in cmd[0]
    assert str(output_path) in cmd


def test_compose_video_vertical_uses_portrait_size(generated_shots, tmp_path):
    srt_path = tmp_path / "sub.srt"
    srt_path.write_text("", encoding="utf-8")
    output_path = tmp_path / "output.mp4"

    with patch("subprocess.run") as mock_run:
        mock_run.return_value = MagicMock(returncode=0)
        compose_video(generated_shots, srt_path, output_path, format="vertical")

    cmd = " ".join(mock_run.call_args[0][0])
    assert "1080:1920" in cmd or "1080x1920" in cmd
