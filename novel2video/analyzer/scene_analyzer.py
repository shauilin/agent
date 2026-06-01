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
