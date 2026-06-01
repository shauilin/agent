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
