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
