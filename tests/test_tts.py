import pytest
from unittest.mock import patch, AsyncMock
from pathlib import Path
from novel2video.tts.tts_client import synthesize_speech
from novel2video.models import Shot


def test_synthesize_creates_audio_file(sample_shots, output_dir):
    shot = sample_shots[0]

    async def fake_save(path):
        Path(path).write_bytes(b"fake_audio_data")

    with patch("edge_tts.Communicate") as mock_comm:
        instance = mock_comm.return_value
        instance.save = AsyncMock(side_effect=fake_save)
        result = synthesize_speech(shot, output_dir)

    assert result.exists()
    assert result.suffix == ".mp3"
    assert result.stat().st_size > 0


def test_synthesize_filename_matches_shot(sample_shots, output_dir):
    shot = sample_shots[0]

    async def fake_save(path):
        Path(path).write_bytes(b"fake")

    with patch("edge_tts.Communicate") as mock_comm:
        instance = mock_comm.return_value
        instance.save = AsyncMock(side_effect=fake_save)
        result = synthesize_speech(shot, output_dir)

    assert f"ch{shot.chapter_index:03d}_shot{shot.shot_index:03d}" in result.name
