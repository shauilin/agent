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
            audio_path = synthesize_speech(
                shot, cache_dir / "audio",
                voice=config.tts_voice, speed=config.tts_speed
            )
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
