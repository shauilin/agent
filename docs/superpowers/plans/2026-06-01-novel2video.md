# novel2video Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 构建一个将中文网络小说自动转换为横/竖屏视频的端到端开源 Pipeline。

**Architecture:** 线性 Pipeline，分为 parser → analyzer → storyboard → image_gen → tts → subtitle → composer 七个模块，每个模块独立可测，通过标准 dataclass 传递数据。LLM 负责场景分析与分镜生成，ComfyUI 负责图片生成，edge-tts 负责中文配音，FFmpeg 负责最终合成。

**Tech Stack:** Python 3.10+, LangChain, OpenAI/Claude API, ComfyUI (HTTP API), edge-tts, FFmpeg, Click, pytest, PyYAML, pydantic

---

## 文件结构

```
novel2video/
├── novel2video/
│   ├── __init__.py
│   ├── models.py              # 所有共享 dataclass（Chapter, SceneData, Shot, etc.）
│   ├── parser/
│   │   ├── __init__.py
│   │   └── chapter_parser.py  # 章节切割逻辑
│   ├── analyzer/
│   │   ├── __init__.py
│   │   └── scene_analyzer.py  # LLM 场景分析
│   ├── storyboard/
│   │   ├── __init__.py
│   │   └── storyboard_gen.py  # LLM 分镜生成
│   ├── image_gen/
│   │   ├── __init__.py
│   │   └── comfyui_client.py  # ComfyUI HTTP API 封装
│   ├── tts/
│   │   ├── __init__.py
│   │   └── tts_client.py      # edge-tts 封装
│   ├── subtitle/
│   │   ├── __init__.py
│   │   └── srt_gen.py         # SRT 字幕生成
│   └── composer/
│       ├── __init__.py
│       └── video_composer.py  # FFmpeg 合成
├── configs/
│   ├── style_xianxia.yaml
│   ├── style_dushi.yaml
│   └── style_yanqing.yaml
├── examples/
│   └── sample_xianxia.txt     # 500字测试小说片段
├── tests/
│   ├── conftest.py
│   ├── test_parser.py
│   ├── test_analyzer.py
│   ├── test_storyboard.py
│   ├── test_tts.py
│   ├── test_subtitle.py
│   └── test_composer.py
├── cli.py
├── pyproject.toml
└── README.md
```

---

## Task 1: 项目初始化与共享数据模型

**Files:**
- Create: `novel2video/__init__.py`
- Create: `novel2video/models.py`
- Create: `pyproject.toml`
- Create: `examples/sample_xianxia.txt`
- Create: `tests/conftest.py`

- [ ] **Step 1: 初始化项目目录结构**

```bash
cd /Users/mac/novel2video
mkdir -p novel2video/{parser,analyzer,storyboard,image_gen,tts,subtitle,composer}
mkdir -p tests configs examples docs/superpowers/plans
touch novel2video/__init__.py
touch novel2video/{parser,analyzer,storyboard,image_gen,tts,subtitle,composer}/__init__.py
```

- [ ] **Step 2: 创建 pyproject.toml**

```toml
[build-system]
requires = ["setuptools>=68"]
build-backend = "setuptools.backends.legacy:build"

[project]
name = "novel2video"
version = "0.1.0"
description = "Convert Chinese novels to videos using LLM + ComfyUI + TTS"
requires-python = ">=3.10"
dependencies = [
    "langchain>=0.2",
    "langchain-openai>=0.1",
    "openai>=1.0",
    "pydantic>=2.0",
    "edge-tts>=6.1",
    "click>=8.0",
    "pyyaml>=6.0",
    "pytest>=7.0",
    "pytest-asyncio>=0.23",
    "httpx>=0.25",
]

[project.scripts]
novel2video = "cli:cli"
```

- [ ] **Step 3: 安装依赖**

```bash
cd /Users/mac/novel2video
pip install -e ".[dev]" 2>/dev/null || pip install langchain langchain-openai openai pydantic edge-tts click pyyaml pytest pytest-asyncio httpx
```

- [ ] **Step 4: 创建共享数据模型 novel2video/models.py**

```python
from pydantic import BaseModel, Field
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
    emotion_tone: str  # "epic", "romantic", "tense", "calm"
    key_visual: str    # 最重要的一个画面描述（中文）


class Shot(BaseModel):
    chapter_index: int
    shot_index: int
    image_prompt_en: str   # 英文图片提示词（给ComfyUI用）
    narration_zh: str      # 中文旁白文本（给TTS用）
    duration_seconds: float = 3.0


class GeneratedShot(BaseModel):
    shot: Shot
    image_path: Path
    audio_path: Path


class VideoConfig(BaseModel):
    style: str = "xianxia"
    format: str = "both"   # "horizontal", "vertical", "both"
    fps: int = 8
    tts_voice: str = "zh-CN-YunxiNeural"
    tts_speed: float = 1.0
    style_prompt: str = "ancient chinese fantasy, ink painting style"
    negative_prompt: str = "modern, realistic photo, blurry"
    comfyui_url: str = "http://127.0.0.1:8188"
```

- [ ] **Step 5: 创建测试 fixture 文件 tests/conftest.py**

```python
import pytest
from novel2video.models import Chapter, SceneData, CharacterMention, Shot, VideoConfig
from pathlib import Path


@pytest.fixture
def sample_chapter():
    return Chapter(
        index=1,
        title="第一章 初入江湖",
        content="""
        少年林风站在山巅，望着脚下云海翻涌，心中涌起无限豪情。
        他握紧手中的青铜剑，剑身在晨光中闪烁着寒芒。
        "终于到了！"他低声说道，声音因激动而微微颤抖。
        突然，一道黑影从远处掠来，速度之快令人咋舌。
        "来者何人？"林风厉声喝道，摆出戒备姿势。
        黑影落定，是一名白衣老者，须发皆白，气度不凡。
        "小子，你可知此处是何地？"老者捋须而笑。
        """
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
    return tmp_path / "output"
```

- [ ] **Step 6: 创建示例小说文件 examples/sample_xianxia.txt**

```
第一章 初入江湖

少年林风站在山巅，望着脚下云海翻涌，心中涌起无限豪情。
他握紧手中的青铜剑，剑身在晨光中闪烁着寒芒。
"终于到了！"他低声说道，声音因激动而微微颤抖。
突然，一道黑影从远处掠来，速度之快令人咋舌。
"来者何人？"林风厉声喝道，摆出戒备姿势。
黑影落定，是一名白衣老者，须发皆白，气度不凡。
"小子，你可知此处是何地？"老者捋须而笑。

第二章 剑诀传承

老者自称剑圣，云游四海已逾百年。
他见林风骨骼清奇，慧眼识出其非凡资质。
"我有一套剑诀，传你如何？"老者从袖中取出一本泛黄古册。
林风双眼发光，连忙跪地行礼。
册中所载剑法共九式，每式皆蕴含天地至理。
林风苦练三日三夜，终于领悟第一式之精髓。
```

- [ ] **Step 7: 验证目录结构**

```bash
cd /Users/mac/novel2video && find . -name "*.py" | sort
```
期望输出包含所有 `__init__.py` 和 `models.py`、`conftest.py`

- [ ] **Step 8: Commit**

```bash
cd /Users/mac/novel2video
git init
git add .
git commit -m "feat: project scaffold and shared data models"
```

---

## Task 2: 章节解析器（parser）

**Files:**
- Create: `novel2video/parser/chapter_parser.py`
- Create: `tests/test_parser.py`

- [ ] **Step 1: 写失败测试 tests/test_parser.py**

```python
import pytest
from novel2video.parser.chapter_parser import parse_chapters
from novel2video.models import Chapter


def test_parse_two_chapters(tmp_path):
    novel_file = tmp_path / "novel.txt"
    novel_file.write_text(
        "第一章 初入江湖\n\n正文第一章内容。\n\n第二章 剑诀传承\n\n正文第二章内容。\n",
        encoding="utf-8"
    )
    chapters = parse_chapters(novel_file)
    assert len(chapters) == 2
    assert chapters[0].index == 1
    assert chapters[0].title == "第一章 初入江湖"
    assert "正文第一章内容" in chapters[0].content
    assert chapters[1].index == 2
    assert chapters[1].title == "第二章 剑诀传承"


def test_parse_cleans_whitespace(tmp_path):
    novel_file = tmp_path / "novel.txt"
    novel_file.write_text(
        "第一章 测试\n\n  有很多空格   \n\n内容继续。\n",
        encoding="utf-8"
    )
    chapters = parse_chapters(novel_file)
    assert len(chapters) == 1
    assert "  " not in chapters[0].content


def test_parse_single_chapter(tmp_path):
    novel_file = tmp_path / "novel.txt"
    novel_file.write_text("第一章 单章\n\n只有一章的内容。\n", encoding="utf-8")
    chapters = parse_chapters(novel_file)
    assert len(chapters) == 1


def test_parse_empty_file(tmp_path):
    novel_file = tmp_path / "empty.txt"
    novel_file.write_text("", encoding="utf-8")
    chapters = parse_chapters(novel_file)
    assert chapters == []
```

- [ ] **Step 2: 运行测试确认失败**

```bash
cd /Users/mac/novel2video && pytest tests/test_parser.py -v
```
期望：`ImportError` 或 `ModuleNotFoundError`

- [ ] **Step 3: 实现 novel2video/parser/chapter_parser.py**

```python
import re
from pathlib import Path
from novel2video.models import Chapter

CHAPTER_PATTERN = re.compile(r"^第[零一二三四五六七八九十百千\d]+章\s+.+$", re.MULTILINE)


def parse_chapters(file_path: Path) -> list[Chapter]:
    text = file_path.read_text(encoding="utf-8").strip()
    if not text:
        return []

    matches = list(CHAPTER_PATTERN.finditer(text))
    if not matches:
        return []

    chapters = []
    for i, match in enumerate(matches):
        title = match.group().strip()
        start = match.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        content = text[start:end].strip()
        content = re.sub(r"\s+", " ", content).strip()
        chapters.append(Chapter(index=i + 1, title=title, content=content))

    return chapters
```

- [ ] **Step 4: 运行测试确认通过**

```bash
cd /Users/mac/novel2video && pytest tests/test_parser.py -v
```
期望：4个测试全部 PASS

- [ ] **Step 5: Commit**

```bash
cd /Users/mac/novel2video
git add novel2video/parser/chapter_parser.py tests/test_parser.py
git commit -m "feat: chapter parser with regex-based splitting"
```

---

## Task 3: LLM 场景分析器（analyzer）

**Files:**
- Create: `novel2video/analyzer/scene_analyzer.py`
- Create: `tests/test_analyzer.py`

- [ ] **Step 1: 写失败测试 tests/test_analyzer.py**

```python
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
```

- [ ] **Step 2: 运行测试确认失败**

```bash
cd /Users/mac/novel2video && pytest tests/test_analyzer.py -v
```
期望：`ImportError`

- [ ] **Step 3: 实现 novel2video/analyzer/scene_analyzer.py**

```python
import json
import os
from novel2video.models import Chapter, SceneData, CharacterMention

ANALYZE_PROMPT = """分析以下小说章节，以JSON格式返回场景信息。

章节标题：{title}
章节内容：{content}

返回格式（只返回JSON，不要有其他文字）：
{{
  "scene_description": "场景的简短描述（20字以内）",
  "characters": [
    {{"name": "角色名", "description": "外貌/特征描述"}}
  ],
  "emotion_tone": "epic或romantic或tense或calm之一",
  "key_visual": "最有画面感的一句描述（30字以内）"
}}"""


def _call_llm(prompt: str) -> str:
    from openai import OpenAI
    client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3,
    )
    return response.choices[0].message.content


def analyze_scene(chapter: Chapter, max_retries: int = 3) -> SceneData:
    prompt = ANALYZE_PROMPT.format(title=chapter.title, content=chapter.content[:800])
    for attempt in range(max_retries):
        raw = _call_llm(prompt)
        try:
            data = json.loads(raw.strip().strip("```json").strip("```").strip())
            return SceneData(
                chapter_index=chapter.index,
                scene_description=data["scene_description"],
                characters=[CharacterMention(**c) for c in data.get("characters", [])],
                emotion_tone=data.get("emotion_tone", "calm"),
                key_visual=data["key_visual"],
            )
        except (json.JSONDecodeError, KeyError):
            if attempt == max_retries - 1:
                raise ValueError(f"LLM分析失败，已重试{max_retries}次")
    raise ValueError(f"LLM分析失败，已重试{max_retries}次")
```

- [ ] **Step 4: 运行测试确认通过**

```bash
cd /Users/mac/novel2video && pytest tests/test_analyzer.py -v
```
期望：3个测试全部 PASS

- [ ] **Step 5: Commit**

```bash
cd /Users/mac/novel2video
git add novel2video/analyzer/scene_analyzer.py tests/test_analyzer.py
git commit -m "feat: LLM scene analyzer with retry logic"
```

---

## Task 4: 分镜生成器（storyboard）

**Files:**
- Create: `novel2video/storyboard/storyboard_gen.py`
- Create: `tests/test_storyboard.py`

- [ ] **Step 1: 写失败测试 tests/test_storyboard.py**

```python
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
```

- [ ] **Step 2: 运行测试确认失败**

```bash
cd /Users/mac/novel2video && pytest tests/test_storyboard.py -v
```
期望：`ImportError`

- [ ] **Step 3: 实现 novel2video/storyboard/storyboard_gen.py**

```python
import json
import os
from novel2video.models import SceneData, Shot

STORYBOARD_PROMPT = """根据以下场景信息，生成2-4个分镜画面。

场景描述：{scene_description}
情绪基调：{emotion_tone}
关键画面：{key_visual}
角色：{characters}

返回JSON数组（只返回JSON）：
[
  {{
    "image_prompt_en": "英文图片提示词，包含风格词 ink painting style",
    "narration_zh": "该画面的中文旁白（30字以内）",
    "duration_seconds": 3.0
  }}
]"""


def _call_llm(prompt: str) -> str:
    from openai import OpenAI
    client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.5,
    )
    return response.choices[0].message.content


def generate_shots(scene: SceneData, max_retries: int = 3) -> list[Shot]:
    characters_str = ", ".join(f"{c.name}（{c.description}）" for c in scene.characters)
    prompt = STORYBOARD_PROMPT.format(
        scene_description=scene.scene_description,
        emotion_tone=scene.emotion_tone,
        key_visual=scene.key_visual,
        characters=characters_str,
    )
    for attempt in range(max_retries):
        raw = _call_llm(prompt)
        try:
            items = json.loads(raw.strip().strip("```json").strip("```").strip())
            return [
                Shot(
                    chapter_index=scene.chapter_index,
                    shot_index=i,
                    image_prompt_en=item["image_prompt_en"],
                    narration_zh=item["narration_zh"],
                    duration_seconds=float(item.get("duration_seconds", 3.0)),
                )
                for i, item in enumerate(items)
            ]
        except (json.JSONDecodeError, KeyError):
            if attempt == max_retries - 1:
                raise ValueError(f"分镜生成失败，已重试{max_retries}次")
    raise ValueError(f"分镜生成失败，已重试{max_retries}次")
```

- [ ] **Step 4: 运行测试确认通过**

```bash
cd /Users/mac/novel2video && pytest tests/test_storyboard.py -v
```
期望：3个测试全部 PASS

- [ ] **Step 5: Commit**

```bash
cd /Users/mac/novel2video
git add novel2video/storyboard/storyboard_gen.py tests/test_storyboard.py
git commit -m "feat: storyboard generator with LLM shot planning"
```

---

## Task 5: TTS 配音模块

**Files:**
- Create: `novel2video/tts/tts_client.py`
- Create: `tests/test_tts.py`

- [ ] **Step 1: 写失败测试 tests/test_tts.py**

```python
import pytest
from unittest.mock import patch, AsyncMock
from pathlib import Path
from novel2video.tts.tts_client import synthesize_speech
from novel2video.models import Shot


def test_synthesize_creates_audio_file(sample_shots, output_dir, tmp_path):
    output_dir.mkdir()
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
    output_dir.mkdir()
    shot = sample_shots[0]

    async def fake_save(path):
        Path(path).write_bytes(b"fake")

    with patch("edge_tts.Communicate") as mock_comm:
        instance = mock_comm.return_value
        instance.save = AsyncMock(side_effect=fake_save)
        result = synthesize_speech(shot, output_dir)

    assert f"ch{shot.chapter_index:03d}_shot{shot.shot_index:03d}" in result.name
```

- [ ] **Step 2: 运行测试确认失败**

```bash
cd /Users/mac/novel2video && pytest tests/test_tts.py -v
```
期望：`ImportError`

- [ ] **Step 3: 实现 novel2video/tts/tts_client.py**

```python
import asyncio
from pathlib import Path
from novel2video.models import Shot


def synthesize_speech(
    shot: Shot,
    output_dir: Path,
    voice: str = "zh-CN-YunxiNeural",
    speed: float = 1.0,
) -> Path:
    import edge_tts
    output_dir.mkdir(parents=True, exist_ok=True)
    filename = f"ch{shot.chapter_index:03d}_shot{shot.shot_index:03d}.mp3"
    output_path = output_dir / filename

    rate = f"+{int((speed - 1) * 100)}%" if speed >= 1 else f"{int((speed - 1) * 100)}%"

    async def _run():
        communicate = edge_tts.Communicate(shot.narration_zh, voice, rate=rate)
        await communicate.save(str(output_path))

    asyncio.run(_run())
    return output_path
```

- [ ] **Step 4: 运行测试确认通过**

```bash
cd /Users/mac/novel2video && pytest tests/test_tts.py -v
```
期望：2个测试全部 PASS

- [ ] **Step 5: Commit**

```bash
cd /Users/mac/novel2video
git add novel2video/tts/tts_client.py tests/test_tts.py
git commit -m "feat: edge-tts speech synthesis module"
```

---

## Task 6: 字幕生成模块

**Files:**
- Create: `novel2video/subtitle/srt_gen.py`
- Create: `tests/test_subtitle.py`

- [ ] **Step 1: 写失败测试 tests/test_subtitle.py**

```python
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
    # 第一条：00:00:00,000 --> 00:00:04,000
    assert "00:00:00,000" in lines[1]
    assert "00:00:04,000" in lines[1]
    # 第二条从4秒开始
    assert "00:00:04,000" in lines[5]


def test_generate_srt_empty_shots():
    srt = generate_srt([])
    assert srt == ""
```

- [ ] **Step 2: 运行测试确认失败**

```bash
cd /Users/mac/novel2video && pytest tests/test_subtitle.py -v
```
期望：`ImportError`

- [ ] **Step 3: 实现 novel2video/subtitle/srt_gen.py**

```python
from novel2video.models import Shot


def _format_time(seconds: float) -> str:
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    ms = int((seconds % 1) * 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def generate_srt(shots: list[Shot]) -> str:
    if not shots:
        return ""
    entries = []
    current_time = 0.0
    for i, shot in enumerate(shots, start=1):
        start = _format_time(current_time)
        end = _format_time(current_time + shot.duration_seconds)
        entries.append(f"{i}\n{start} --> {end}\n{shot.narration_zh}\n")
        current_time += shot.duration_seconds
    return "\n".join(entries)
```

- [ ] **Step 4: 运行测试确认通过**

```bash
cd /Users/mac/novel2video && pytest tests/test_subtitle.py -v
```
期望：3个测试全部 PASS

- [ ] **Step 5: Commit**

```bash
cd /Users/mac/novel2video
git add novel2video/subtitle/srt_gen.py tests/test_subtitle.py
git commit -m "feat: SRT subtitle generator"
```

---

## Task 7: ComfyUI 图片生成客户端

**Files:**
- Create: `novel2video/image_gen/comfyui_client.py`
- Create: `tests/test_image_gen.py`

- [ ] **Step 1: 写失败测试 tests/test_image_gen.py**

```python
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


def test_generate_image_returns_path(sample_shots, output_dir, tmp_path):
    output_dir.mkdir()
    shot = sample_shots[0]

    with patch("httpx.post") as mock_post, patch("httpx.get") as mock_get:
        mock_post.return_value = MagicMock(json=lambda: MOCK_PROMPT_RESPONSE, raise_for_status=lambda: None)
        history_mock = MagicMock(json=lambda: MOCK_HISTORY_RESPONSE, raise_for_status=lambda: None)
        image_mock = MagicMock(content=MOCK_IMAGE_BYTES, raise_for_status=lambda: None)
        mock_get.side_effect = [
            MagicMock(json=lambda: {}, raise_for_status=lambda: None),  # 第一次轮询未完成
            history_mock,  # 第二次轮询完成
            image_mock,    # 下载图片
        ]

        result = generate_image(shot, output_dir, comfyui_url="http://127.0.0.1:8188")

    assert result.exists()
    assert result.suffix == ".png"


def test_generate_image_filename(sample_shots, output_dir):
    output_dir.mkdir()
    shot = sample_shots[0]

    with patch("httpx.post") as mock_post, patch("httpx.get") as mock_get:
        mock_post.return_value = MagicMock(json=lambda: MOCK_PROMPT_RESPONSE, raise_for_status=lambda: None)
        history_mock = MagicMock(json=lambda: MOCK_HISTORY_RESPONSE, raise_for_status=lambda: None)
        image_mock = MagicMock(content=MOCK_IMAGE_BYTES, raise_for_status=lambda: None)
        mock_get.side_effect = [history_mock, image_mock]

        result = generate_image(shot, output_dir, comfyui_url="http://127.0.0.1:8188")

    assert f"ch{shot.chapter_index:03d}_shot{shot.shot_index:03d}" in result.name
```

- [ ] **Step 2: 运行测试确认失败**

```bash
cd /Users/mac/novel2video && pytest tests/test_image_gen.py -v
```
期望：`ImportError`

- [ ] **Step 3: 实现 novel2video/image_gen/comfyui_client.py**

```python
import time
import json
import httpx
from pathlib import Path
from novel2video.models import Shot

WORKFLOW_TEMPLATE = {
    "3": {"class_type": "KSampler", "inputs": {
        "cfg": 7, "denoise": 1, "model": ["4", 0],
        "negative": ["7", 0], "positive": ["6", 0],
        "latent_image": ["5", 0], "sampler_name": "euler",
        "scheduler": "normal", "seed": 42, "steps": 20
    }},
    "4": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "v1-5-pruned-emaonly.ckpt"}},
    "5": {"class_type": "EmptyLatentImage", "inputs": {"batch_size": 1, "height": 512, "width": 512}},
    "6": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["4", 1], "text": "POSITIVE_PROMPT"}},
    "7": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["4", 1], "text": "NEGATIVE_PROMPT"}},
    "8": {"class_type": "VAEDecode", "inputs": {"samples": ["3", 0], "vae": ["4", 2]}},
    "9": {"class_type": "SaveImage", "inputs": {"filename_prefix": "ComfyUI", "images": ["8", 0]}},
}


def generate_image(
    shot: Shot,
    output_dir: Path,
    comfyui_url: str = "http://127.0.0.1:8188",
    negative_prompt: str = "modern, realistic photo, blurry",
    poll_interval: float = 1.0,
    max_polls: int = 60,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    workflow = json.loads(json.dumps(WORKFLOW_TEMPLATE))
    workflow["6"]["inputs"]["text"] = shot.image_prompt_en
    workflow["7"]["inputs"]["text"] = negative_prompt

    resp = httpx.post(f"{comfyui_url}/prompt", json={"prompt": workflow}, timeout=30)
    resp.raise_for_status()
    prompt_id = resp.json()["prompt_id"]

    for _ in range(max_polls):
        history_resp = httpx.get(f"{comfyui_url}/history/{prompt_id}", timeout=10)
        history_resp.raise_for_status()
        history = history_resp.json()
        if prompt_id in history:
            outputs = history[prompt_id]["outputs"]
            image_info = next(iter(outputs.values()))["images"][0]
            params = {"filename": image_info["filename"], "subfolder": image_info["subfolder"], "type": image_info["type"]}
            img_resp = httpx.get(f"{comfyui_url}/view", params=params, timeout=30)
            img_resp.raise_for_status()
            filename = f"ch{shot.chapter_index:03d}_shot{shot.shot_index:03d}.png"
            output_path = output_dir / filename
            output_path.write_bytes(img_resp.content)
            return output_path
        time.sleep(poll_interval)

    raise TimeoutError(f"ComfyUI 生成超时，prompt_id={prompt_id}")
```

- [ ] **Step 4: 运行测试确认通过**

```bash
cd /Users/mac/novel2video && pytest tests/test_image_gen.py -v
```
期望：2个测试全部 PASS

- [ ] **Step 5: Commit**

```bash
cd /Users/mac/novel2video
git add novel2video/image_gen/comfyui_client.py tests/test_image_gen.py
git commit -m "feat: ComfyUI image generation client with polling"
```

---

## Task 8: 视频合成模块（composer）

**Files:**
- Create: `novel2video/composer/video_composer.py`
- Create: `tests/test_composer.py`

- [ ] **Step 1: 写失败测试 tests/test_composer.py**

```python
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
```

- [ ] **Step 2: 运行测试确认失败**

```bash
cd /Users/mac/novel2video && pytest tests/test_composer.py -v
```
期望：`ImportError`

- [ ] **Step 3: 实现 novel2video/composer/video_composer.py**

```python
import subprocess
import tempfile
from pathlib import Path
from novel2video.models import GeneratedShot

HORIZONTAL = "1920:1080"
VERTICAL = "1080:1920"


def compose_video(
    shots: list[GeneratedShot],
    srt_path: Path,
    output_path: Path,
    format: str = "horizontal",
    fps: int = 8,
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    resolution = VERTICAL if format == "vertical" else HORIZONTAL
    w, h = resolution.split(":")

    with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False, encoding="utf-8") as f:
        concat_file = Path(f.name)
        for gs in shots:
            # 每张图片重复 fps * duration 帧
            f.write(f"file '{gs.image_path.absolute()}'\n")
            f.write(f"duration {gs.shot.duration_seconds}\n")

    # 合并音频
    audio_inputs = []
    for gs in shots:
        audio_inputs += ["-i", str(gs.audio_path.absolute())]

    n = len(shots)
    filter_complex = "".join(f"[{i+1}:a]" for i in range(n)) + f"concat=n={n}:v=0:a=1[aout]"

    cmd = [
        "ffmpeg", "-y",
        "-f", "concat", "-safe", "0", "-i", str(concat_file),
        *audio_inputs,
        "-filter_complex", filter_complex,
        "-map", "0:v",
        "-map", "[aout]",
        "-vf", f"scale={w}:{h}:force_original_aspect_ratio=decrease,pad={w}:{h}:(ow-iw)/2:(oh-ih)/2,subtitles={srt_path.absolute()}",
        "-r", str(fps),
        "-c:v", "libx264",
        "-c:a", "aac",
        "-shortest",
        str(output_path),
    ]

    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"FFmpeg 失败:\n{result.stderr}")

    concat_file.unlink(missing_ok=True)
    return output_path
```

- [ ] **Step 4: 运行测试确认通过**

```bash
cd /Users/mac/novel2video && pytest tests/test_composer.py -v
```
期望：2个测试全部 PASS

- [ ] **Step 5: Commit**

```bash
cd /Users/mac/novel2video
git add novel2video/composer/video_composer.py tests/test_composer.py
git commit -m "feat: FFmpeg video composer with subtitle support"
```

---

## Task 9: 风格配置文件

**Files:**
- Create: `configs/style_xianxia.yaml`
- Create: `configs/style_dushi.yaml`
- Create: `configs/style_yanqing.yaml`

- [ ] **Step 1: 创建三套风格配置**

`configs/style_xianxia.yaml`:
```yaml
style: xianxia
image:
  style_prompt: "ancient chinese fantasy, xianxia, ink painting style, dramatic lighting"
  negative_prompt: "modern, realistic photo, blurry, western style"
  steps: 20
  cfg: 7
tts:
  voice: "zh-CN-YunxiNeural"
  speed: 1.0
video:
  fps: 8
  transition: fade
```

`configs/style_dushi.yaml`:
```yaml
style: dushi
image:
  style_prompt: "modern chinese city, urban lifestyle, cinematic, realistic"
  negative_prompt: "ancient, fantasy, blurry"
  steps: 20
  cfg: 7
tts:
  voice: "zh-CN-XiaoxiaoNeural"
  speed: 1.05
video:
  fps: 24
  transition: cut
```

`configs/style_yanqing.yaml`:
```yaml
style: yanqing
image:
  style_prompt: "romantic chinese drama, soft lighting, warm colors, elegant"
  negative_prompt: "dark, gloomy, violent, blurry"
  steps: 20
  cfg: 6
tts:
  voice: "zh-CN-XiaoxiaoNeural"
  speed: 0.95
video:
  fps: 8
  transition: fade
```

- [ ] **Step 2: Commit**

```bash
cd /Users/mac/novel2video
git add configs/
git commit -m "feat: style presets for xianxia/dushi/yanqing"
```

---

## Task 10: CLI 入口与完整 Pipeline

**Files:**
- Create: `cli.py`
- Create: `novel2video/pipeline.py`

- [ ] **Step 1: 创建 Pipeline 编排 novel2video/pipeline.py**

```python
from pathlib import Path
from novel2video.models import VideoConfig, GeneratedShot
from novel2video.parser.chapter_parser import parse_chapters
from novel2video.analyzer.scene_analyzer import analyze_scene
from novel2video.storyboard.storyboard_gen import generate_shots
from novel2video.image_gen.comfyui_client import generate_image
from novel2video.tts.tts_client import synthesize_speech
from novel2video.subtitle.srt_gen import generate_srt
from novel2video.composer.video_composer import compose_video


def run_pipeline(
    input_path: Path,
    output_dir: Path,
    config: VideoConfig,
    chapter_range: tuple[int, int] | None = None,
) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    chapters = parse_chapters(input_path)

    if chapter_range:
        start, end = chapter_range
        chapters = [c for c in chapters if start <= c.index <= end]

    output_videos = []
    for chapter in chapters:
        print(f"[{chapter.index}/{len(chapters)}] 处理章节：{chapter.title}")
        cache_dir = output_dir / "cache" / f"ch{chapter.index:03d}"
        cache_dir.mkdir(parents=True, exist_ok=True)

        scene = analyze_scene(chapter)
        shots = generate_shots(scene)

        generated = []
        for shot in shots:
            img_path = generate_image(shot, cache_dir / "images", comfyui_url=config.comfyui_url)
            audio_path = synthesize_speech(shot, cache_dir / "audio",
                                           voice=config.tts_voice, speed=config.tts_speed)
            generated.append(GeneratedShot(shot=shot, image_path=img_path, audio_path=audio_path))

        srt_content = generate_srt(shots)
        srt_path = cache_dir / "subtitles.srt"
        srt_path.write_text(srt_content, encoding="utf-8")

        formats = ["horizontal", "vertical"] if config.format == "both" else [config.format]
        for fmt in formats:
            video_path = output_dir / f"ch{chapter.index:03d}_{fmt}.mp4"
            compose_video(generated, srt_path, video_path, format=fmt)
            output_videos.append(video_path)
            print(f"  ✓ 生成：{video_path.name}")

    return output_videos
```

- [ ] **Step 2: 创建 CLI 入口 cli.py**

```python
import click
from pathlib import Path
from novel2video.models import VideoConfig
from novel2video.pipeline import run_pipeline


@click.group()
def cli():
    """novel2video — 将中文小说转换为视频"""


@cli.command()
@click.option("--input", "input_path", required=True, type=click.Path(exists=True, path_type=Path), help="小说txt文件路径")
@click.option("--output", "output_dir", default="output", type=click.Path(path_type=Path), help="输出目录")
@click.option("--style", default="xianxia", type=click.Choice(["xianxia", "dushi", "yanqing"]), help="画面风格")
@click.option("--format", "fmt", default="both", type=click.Choice(["horizontal", "vertical", "both"]), help="视频格式")
@click.option("--chapters", "chapter_range", default=None, help="章节范围，如 1-3")
@click.option("--comfyui-url", default="http://127.0.0.1:8188", help="ComfyUI 服务地址")
def run(input_path, output_dir, style, fmt, chapter_range, comfyui_url):
    """将小说文件转换为视频"""
    config = VideoConfig(style=style, format=fmt, comfyui_url=comfyui_url)

    parsed_range = None
    if chapter_range:
        parts = chapter_range.split("-")
        parsed_range = (int(parts[0]), int(parts[1]) if len(parts) > 1 else int(parts[0]))

    videos = run_pipeline(input_path, output_dir, config, chapter_range=parsed_range)
    click.echo(f"\n完成！共生成 {len(videos)} 个视频文件。")


if __name__ == "__main__":
    cli()
```

- [ ] **Step 3: 验证 CLI 帮助信息**

```bash
cd /Users/mac/novel2video && python cli.py --help
```
期望输出包含 `run` 命令说明

```bash
python cli.py run --help
```
期望输出包含所有选项

- [ ] **Step 4: 运行全量测试**

```bash
cd /Users/mac/novel2video && pytest tests/ -v
```
期望：所有测试 PASS，无 FAILED

- [ ] **Step 5: Commit**

```bash
cd /Users/mac/novel2video
git add cli.py novel2video/pipeline.py
git commit -m "feat: CLI entrypoint and full pipeline orchestration"
```

---

## Task 11: README 与 GitHub 上传

**Files:**
- Create: `README.md`

- [ ] **Step 1: 创建 README.md**

```markdown
# novel2video

将中文网络小说自动转换为横/竖屏视频的开源 Pipeline。

## 功能

- 自动切割小说章节
- LLM 智能分析场景、角色、情绪
- AI 生成分镜图片（ComfyUI）
- 中文 TTS 配音（edge-tts）
- 自动生成 SRT 字幕
- FFmpeg 合成横屏（1920x1080）或竖屏（1080x1920）视频
- 内置玄幻、都市、言情三套风格预设

## 快速开始

### 依赖

- Python 3.10+
- [ComfyUI](https://github.com/comfyanonymous/ComfyUI)（本地运行）
- FFmpeg（`brew install ffmpeg`）
- OpenAI API Key

### 安装

```bash
git clone https://github.com/shauilin/novel2video
cd novel2video
pip install -e .
```

### 使用

```bash
# 设置 API Key
export OPENAI_API_KEY=your_key_here

# 转换小说（默认生成玄幻风格横/竖屏视频）
novel2video run --input examples/sample_xianxia.txt

# 指定章节范围和风格
novel2video run --input my_novel.txt --style yanqing --format vertical --chapters 1-5
```

## 架构

```
小说文本 → 章节解析 → LLM场景分析 → LLM分镜生成
→ ComfyUI图片生成 → TTS配音 → SRT字幕 → FFmpeg合成 → 视频
```

## 贡献

欢迎 PR！每个模块（parser/analyzer/storyboard/image_gen/tts/subtitle/composer）独立可替换。
```

- [ ] **Step 2: 最终全量测试**

```bash
cd /Users/mac/novel2video && pytest tests/ -v --tb=short
```
期望：全部通过

- [ ] **Step 3: 推送到 GitHub**

```bash
cd /Users/mac/novel2video
git add README.md
git commit -m "docs: add README with quickstart guide"
git remote add origin https://github.com/shauilin/agent.git
git branch -M main
git push -u origin main
```

---

## 完成标准

- [ ] `pytest tests/ -v` 全部通过
- [ ] `python cli.py --help` 正常输出
- [ ] `python cli.py run --help` 显示所有参数
- [ ] GitHub 仓库有 README、代码结构、示例文件
