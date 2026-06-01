import time
import json
import httpx
from pathlib import Path
from novel2video.models import Shot

WORKFLOW_TEMPLATE = {
    "3": {"class_type": "KSampler", "inputs": {
        "cfg": 7, "denoise": 1, "model": ["4", 0],
        "negative": ["7", 0], "positive": ["6", 0],
        "latent_image": ["5", 0], "sampler_name": "euler",
        "scheduler": "normal", "seed": 42, "steps": 20
    }},
    "4": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "v1-5-pruned-emaonly.ckpt"}},
    "5": {"class_type": "EmptyLatentImage", "inputs": {"batch_size": 1, "height": 512, "width": 512}},
    "6": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["4", 1], "text": "POSITIVE_PROMPT"}},
    "7": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["4", 1], "text": "NEGATIVE_PROMPT"}},
    "8": {"class_type": "VAEDecode", "inputs": {"samples": ["3", 0], "vae": ["4", 2]}},
    "9": {"class_type": "SaveImage", "inputs": {"filename_prefix": "ComfyUI", "images": ["8", 0]}},
}


def generate_image(
    shot: Shot,
    output_dir: Path,
    comfyui_url: str = "http://127.0.0.1:8188",
    negative_prompt: str = "modern, realistic photo, blurry",
    poll_interval: float = 1.0,
    max_polls: int = 60,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    workflow = json.loads(json.dumps(WORKFLOW_TEMPLATE))
    workflow["6"]["inputs"]["text"] = shot.image_prompt_en
    workflow["7"]["inputs"]["text"] = negative_prompt

    resp = httpx.post(f"{comfyui_url}/prompt", json={"prompt": workflow}, timeout=30)
    resp.raise_for_status()
    prompt_id = resp.json()["prompt_id"]

    for _ in range(max_polls):
        history_resp = httpx.get(f"{comfyui_url}/history/{prompt_id}", timeout=10)
        history_resp.raise_for_status()
        history = history_resp.json()
        if prompt_id in history:
            outputs = history[prompt_id]["outputs"]
            image_info = next(iter(outputs.values()))["images"][0]
            params = {
                "filename": image_info["filename"],
                "subfolder": image_info["subfolder"],
                "type": image_info["type"],
            }
            img_resp = httpx.get(f"{comfyui_url}/view", params=params, timeout=30)
            img_resp.raise_for_status()
            filename = f"ch{shot.chapter_index:03d}_shot{shot.shot_index:03d}.png"
            output_path = output_dir / filename
            output_path.write_bytes(img_resp.content)
            return output_path
        time.sleep(poll_interval)

    raise TimeoutError(f"ComfyUI 生成超时，prompt_id={prompt_id}")
