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
