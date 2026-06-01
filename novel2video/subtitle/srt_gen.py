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
