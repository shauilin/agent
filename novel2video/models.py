from pydantic import BaseModel, ConfigDict, Field
from typing import Literal
from pathlib import Path


class Chapter(BaseModel):
    index: int
    title: str
    content: str


class CharacterMention(BaseModel):
    name: str
    description: str


class SceneData(BaseModel):
    chapter_index: int
    scene_description: str
    characters: list[CharacterMention]
    emotion_tone: str
    key_visual: str


class Shot(BaseModel):
    chapter_index: int
    shot_index: int
    image_prompt_en: str
    narration_zh: str
    duration_seconds: float = Field(default=3.0, gt=0)


class GeneratedShot(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    shot: Shot
    image_path: Path
    audio_path: Path


class VideoConfig(BaseModel):
    style: Literal["xianxia", "dushi", "yanqing"] = "xianxia"
    format: Literal["horizontal", "vertical", "both"] = "both"
    fps: int = 8
    tts_voice: str = "zh-CN-YunxiNeural"
    tts_speed: float = 1.0
    style_prompt: str = "ancient chinese fantasy, ink painting style"
    negative_prompt: str = "modern, realistic photo, blurry"
    comfyui_url: str = "http://127.0.0.1:8188"
