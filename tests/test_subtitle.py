import pytest
from novel2video.subtitle.srt_gen import generate_srt
from novel2video.models import Shot


def test_generate_srt_format(sample_shots):
    srt = generate_srt(sample_shots)
    lines = srt.strip().split("\n")
    assert lines[0] == "1"
    assert "-->" in lines[1]
    assert sample_shots[0].narration_zh in lines[2]
    assert lines[3] == ""
    assert lines[4] == "2"


def test_generate_srt_timing(sample_shots):
    srt = generate_srt(sample_shots)
    lines = srt.strip().split("\n")
    assert "00:00:00,000" in lines[1]
    assert "00:00:04,000" in lines[1]
    assert "00:00:04,000" in lines[5]


def test_generate_srt_empty_shots():
    srt = generate_srt([])
    assert srt == ""
