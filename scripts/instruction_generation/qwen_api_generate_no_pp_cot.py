#!/usr/bin/env python3
"""Generate a navigation instruction in one call for the w/o PP-CoT ablation."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import dashscope

from qwen_api_generate import DEFAULT_BASE_URL, DEFAULT_MODEL, call_model


def direct_prompt(task: str) -> str:
    return f"""Given the robot's current image and the task below, generate a short,
executable English navigation instruction.

Task: {task}

The camera faces forward. The bottom center represents the robot's position.
Use only visible objects and passages. Name a visible landmark for each turn.
End by instructing the robot to stop in front of the target object specified in the task.
If the target is not visible, return TARGET_NOT_VISIBLE.
If the route cannot be determined, return ROUTE_UNCLEAR.
Return only the final navigation instruction."""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate a navigation instruction without the PP-CoT stages."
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
        help="Enable model reasoning, without adding PP-CoT stages to the prompt.",
    )
    parser.add_argument("--timeout", type=int, default=120, help="API timeout in seconds.")
    return parser.parse_args()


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
    print("[1/1] Generating instruction without PP-CoT...", file=sys.stderr, flush=True)
    instruction = call_model(
        api_key=api_key,
        model=args.model,
        image_uri=image_path.as_uri(),
        prompt=direct_prompt(task),
        thinking=args.thinking,
        timeout=args.timeout,
    )
    instruction = " ".join(instruction.split())
    print("Navigation instruction:")
    print(instruction or "ROUTE_UNCLEAR", flush=True)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nCancelled by user.", file=sys.stderr)
        raise SystemExit(130)
    except (FileNotFoundError, ValueError, RuntimeError) as error:
        print(f"Error: {error}", file=sys.stderr)
        raise SystemExit(1)
