# novel2video

将中文网络小说自动转换为横/竖屏视频的开源 Pipeline。

## 功能

- 自动切割小说章节
- LLM 智能分析场景、角色、情绪
- AI 生成分镜图片（ComfyUI）
- 中文 TTS 配音（edge-tts，免费无需 API Key）
- 自动生成 SRT 字幕
- FFmpeg 合成横屏（1920x1080）或竖屏（1080x1920）视频
- 内置玄幻、都市、言情三套风格预设
- 支持断点续跑（已生成章节自动跳过）

## 架构

```
小说文本(.txt)
    ↓ parser
章节列表 [Chapter]
    ↓ analyzer (LLM)
场景数据 [SceneData]
    ↓ storyboard (LLM)
分镜脚本 [Shot]
    ↓ image_gen (ComfyUI) + tts (edge-tts) + subtitle
图片/音频/字幕
    ↓ composer (FFmpeg)
视频文件(.mp4)
```

## 快速开始

### 依赖

- Python 3.10+
- [ComfyUI](https://github.com/comfyanonymous/ComfyUI)（本地运行，默认 http://127.0.0.1:8188）
- FFmpeg（`brew install ffmpeg`）
- OpenAI API Key（用于 LLM 场景分析和分镜生成）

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

# 使用都市风格，仅生成横屏
novel2video run --input my_novel.txt --style dushi --format horizontal
```

## 模块说明

| 模块 | 文件 | 职责 |
|------|------|------|
| parser | `novel2video/parser/chapter_parser.py` | 按"第X章"正则切割章节 |
| analyzer | `novel2video/analyzer/scene_analyzer.py` | LLM 提取场景、角色、情绪 |
| storyboard | `novel2video/storyboard/storyboard_gen.py` | LLM 生成分镜脚本 |
| image_gen | `novel2video/image_gen/comfyui_client.py` | ComfyUI HTTP API 封装 |
| tts | `novel2video/tts/tts_client.py` | edge-tts 中文配音 |
| subtitle | `novel2video/subtitle/srt_gen.py` | SRT 字幕生成 |
| composer | `novel2video/composer/video_composer.py` | FFmpeg 视频合成 |

每个模块独立可替换，通过 `novel2video/models.py` 中的 Pydantic 模型传递数据。

## 风格预设

| 预设 | 适用场景 | 配音 |
|------|----------|------|
| `xianxia` | 玄幻/仙侠 | 男声（YunxiNeural） |
| `dushi` | 都市/现代 | 女声（XiaoxiaoNeural） |
| `yanqing` | 言情/古风 | 女声（XiaoxiaoNeural） |

自定义风格：复制 `configs/style_xianxia.yaml` 并修改参数。

## 开发

```bash
# 安装开发依赖
pip install -e ".[dev]"

# 运行测试
pytest tests/ -v
```

## 贡献

欢迎 PR！每个模块独立可替换，接口定义在 `novel2video/models.py`。
