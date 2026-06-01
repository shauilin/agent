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
            f.write(f"file '{gs.image_path.absolute()}'\n")
            f.write(f"duration {gs.shot.duration_seconds}\n")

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
        "-vf", (
            f"scale={w}:{h}:force_original_aspect_ratio=decrease,"
            f"pad={w}:{h}:(ow-iw)/2:(oh-ih)/2,"
            f"subtitles={srt_path.absolute()}"
        ),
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
