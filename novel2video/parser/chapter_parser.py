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
