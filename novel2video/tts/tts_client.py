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
