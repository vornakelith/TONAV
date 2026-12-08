#!/usr/bin/env python3
"""Generate a navigation instruction with the Qwen3.7 Max API."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any

import dashscope
from requests import RequestException
from dashscope.common.error import UploadFileException


DEFAULT_MODEL = "qwen3.7-max-2026-06-08"
DEFAULT_BASE_URL = "https://dashscope.aliyuncs.com/api/v1"

def perception_prompt(task: str) -> str:
    return f"""You are performing the perception stage of an indoor robot navigation task.

High-level task: {task}

The camera is mounted at the front of the robot. The bottom center of the image is the robot's
current position, and the image centerline is its forward direction. The robot is near the
entrance of the visible passage, approximately centered between obstacles, and faces its far end.

Using only clearly visible information:
1. Identify the action-specific target object or component.

   For close-type tasks, locate the task-relevant parent object and identify
   its visibly open movable component that needs to be closed. Use the open
   state only to select the target; do not mention it in the final phrase.

   Describe the component by its type and relative position within its parent:
   "<relative position> <component type> of the <task-specified attributes>
   <parent object>"

   Use only necessary relative positions such as top, middle, bottom, left,
   or right. For a drawer on a cabinet, use:
   "<vertical position> drawer of the <color> cabinet"

   Retain only attributes specified by the task, and do not add scene
   locations, nearby objects, or other descriptions. If the target cannot be
   uniquely identified, report it as not visible.

2. Identify distinctive and stationary objects near likely turning points as candidate landmarks.
   Each landmark must be visible before the turn and relevant to the route. Never use the target
   or objects unrelated to a turn. If none exists, report no reliable landmarks.
3. Identify major obstacles, boundaries, and open passages that affect movement from the robot's
   starting position. Ignore irrelevant scene details.
For each object, provide a short visual description that distinguishes it from other objects
of the same category.

Do not generate navigation actions or infer anything outside the image.
Return exactly one English sentence in this format:
The target object is <target name and distinguishing visual description, or not visible>; the
candidate landmarks are <object names and distinguishing visual descriptions, or no reliable
landmarks>; and the area around the robot's starting position contains <visible obstacles,
boundaries, and open passages>.
"""


def planning_prompt(task: str, perception: str) -> str:
    return f"""Generate the final robot navigation instruction from this image and perception.

High-level task: {task}
Perception result: {perception}

The perception result provides the target, candidate landmarks, and the local surroundings
of the robot. Use this information together with the image to understand the visible space.

The bottom center of the image is the robot's current position, and the image centerline is
its forward direction.

Reason internally in this order:
1. Determine a continuous and visibly unobstructed route from the robot to the target, using
   obstacles and boundaries as constraints and open passages as possible paths.
2. Divide the route into straight movements and turns.
3. Associate each turn with one visible candidate landmark near the turning point.
4. Convert the ordered movements into one short navigation instruction.

Rules:
1. If the target is not clearly visible, return TARGET_NOT_VISIBLE.
2. If a reliable visible route cannot be inferred, return ROUTE_UNCLEAR.
3. Otherwise, use only go straight, turn left, turn right, and stop.
4. Every turn must name one clearly visible landmark near the turning point.
5. Never use the target as a turning landmark.
6. Do not invent objects, passages, or route segments outside the image.
7. End by stopping in front of the target.

Use the exact short target phrase from perception without expanding it or adding scene details.
End with: "Approach the <target phrase>. Stop in front of the <target phrase>."

Return only the final instruction."""

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Call Qwen3.7 Max with one image and one high-level task."
    )
    parser.add_argument("--image", required=True)
    parser.add_argument("--instruction", "--task", dest="instruction", required=True)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument(
        "--base-url",
        default=os.getenv("DASHSCOPE_BASE_URL", DEFAULT_BASE_URL),
        help="DashScope API endpoint matching the API key's region and plan.",
    )
    parser.add_argument(
        "--thinking",
        action="store_true",
        help="Enable deeper reasoning; slower and more expensive.",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=120,
        help="Timeout in seconds for each API stage.",
    )
    return parser.parse_args()


def response_text(content: Any) -> str:
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = [
            str(item.get("text", "")).strip()
            for item in content
            if isinstance(item, dict) and item.get("text")
        ]
        return " ".join(parts)
    return ""


def call_model(
    *,
    api_key: str,
    model: str,
    image_uri: str,
    prompt: str,
    thinking: bool,
    timeout: int,
) -> str:
    messages = [
        {
            "role": "user",
            "content": [{"image": image_uri}, {"text": prompt}],
        }
    ]
    try:
        response = dashscope.MultiModalConversation.call(
            api_key=api_key,
            model=model,
            messages=messages,
            enable_thinking=thinking,
            max_tokens=256,
            timeout=timeout,
        )
    except UploadFileException as error:
        if "InvalidApiKey" in str(error):
            raise RuntimeError(
                "DashScope rejected the API key. Check that the key is enabled "
                "and that --base-url matches its region and billing plan."
            ) from error
        raise RuntimeError(f"Image upload failed: {error}") from error
    except RequestException as error:
        raise RuntimeError(
            f"DashScope network request failed or timed out: {error}"
        ) from error

    if response.status_code != 200:
        raise RuntimeError(
            f"DashScope error {response.status_code}: "
            f"{response.code} - {response.message}"
        )
    return response_text(response.output.choices[0].message.content)


def main() -> None:
    args = parse_args()
    image_path = Path(args.image).expanduser().resolve()
    task = " ".join(args.instruction.split())
    api_key = os.getenv("DASHSCOPE_API_KEY")

    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")
    if not task:
        raise ValueError("--instruction cannot be empty")
    if not api_key:
        raise RuntimeError("Set DASHSCOPE_API_KEY before running this script")
    if api_key != api_key.strip():
        raise RuntimeError("DASHSCOPE_API_KEY contains leading or trailing spaces")
    if api_key.startswith("sk-sp-") and args.base_url == DEFAULT_BASE_URL:
        raise RuntimeError(
            "This is a Token/Coding Plan key (sk-sp-), but the script is using "
            "the pay-as-you-go Beijing endpoint. Create a pay-as-you-go Model "
            "Studio key, or use the exact endpoint shown with your subscription."
        )
    if args.timeout <= 0:
        raise ValueError("--timeout must be greater than zero")

    dashscope.base_http_api_url = args.base_url
    image_uri = image_path.as_uri()

    print("[1/2] Running perception...", file=sys.stderr, flush=True)
    perception = call_model(
        api_key=api_key,
        model=args.model,
        image_uri=image_uri,
        prompt=perception_prompt(task),
        thinking=args.thinking,
        timeout=args.timeout,
    )
    perception = " ".join(perception.split())

    print("Perception result:")
    print(perception or "ROUTE_UNCLEAR", flush=True)

    if not perception:
        print("Navigation instruction:")
        print("ROUTE_UNCLEAR")
        return

    print("[2/2] Running planning...", file=sys.stderr, flush=True)
    instruction = call_model(
        api_key=api_key,
        model=args.model,
        image_uri=image_uri,
        prompt=planning_prompt(task, perception),
        thinking=args.thinking,
        timeout=args.timeout,
    )
    instruction = " ".join(instruction.split())

    print("Navigation instruction:")
    print(instruction or "ROUTE_UNCLEAR")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nCancelled by user.", file=sys.stderr)
        raise SystemExit(130)
    except (FileNotFoundError, ValueError, RuntimeError) as error:
        print(f"Error: {error}", file=sys.stderr)
        raise SystemExit(1)

# python -u qwen_api_generate.py --image /path/to/image.jpg --instruction "Please open the lamb" --thinking --timeout 300
