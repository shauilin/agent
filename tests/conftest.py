import pytest
from novel2video.models import Chapter, SceneData, CharacterMention, Shot, VideoConfig
from pathlib import Path


@pytest.fixture
def sample_chapter():
    return Chapter(
        index=1,
        title="第一章 初入江湖",
        content="少年林风站在山巅，望着脚下云海翻涌，心中涌起无限豪情。他握紧手中的青铜剑，剑身在晨光中闪烁着寒芒。突然，一道黑影从远处掠来，速度之快令人咋舌。黑影落定，是一名白衣老者，须发皆白，气度不凡。"
    )


@pytest.fixture
def sample_scene_data():
    return SceneData(
        chapter_index=1,
        scene_description="少年剑客站在山巅，与神秘白衣老者对峙",
        characters=[
            CharacterMention(name="林风", description="少年剑客，握青铜剑"),
            CharacterMention(name="白衣老者", description="须发皆白，气度不凡"),
        ],
        emotion_tone="epic",
        key_visual="少年站在云海之上的山巅，晨光中剑光闪烁"
    )


@pytest.fixture
def sample_shots():
    return [
        Shot(
            chapter_index=1,
            shot_index=0,
            image_prompt_en="young swordsman standing on mountain peak, sea of clouds below, golden morning light, ancient chinese fantasy, ink painting style",
            narration_zh="少年林风站在山巅，望着脚下云海翻涌，心中涌起无限豪情。",
            duration_seconds=4.0
        ),
        Shot(
            chapter_index=1,
            shot_index=1,
            image_prompt_en="old man in white robe with white beard, mysterious smile, ancient chinese mountain background, ink painting style",
            narration_zh="突然，一名白衣老者从远处掠来，须发皆白，气度不凡。",
            duration_seconds=3.5
        ),
    ]


@pytest.fixture
def sample_config():
    return VideoConfig()


@pytest.fixture
def output_dir(tmp_path):
    d = tmp_path / "output"
    d.mkdir()
    return d
