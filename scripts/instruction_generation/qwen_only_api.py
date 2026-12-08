#!/usr/bin/env python3
"""Call Qwen3.7 Max once with an image and an instruction."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any

import dashscope
from dashscope.common.error import UploadFileException
from requests import RequestException


DEFAULT_MODEL = "qwen3.7-max-2026-06-08"
DEFAULT_BASE_URL = "https://dashscope.aliyuncs.com/api/v1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Call Qwen3.7 Max once with one image and one instruction."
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
        help="Enable deeper reasoning; disabled by default for lower latency.",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=1024,
        help="Maximum number of generated tokens.",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=120,
        help="API timeout in seconds.",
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


def main() -> None:
    args = parse_args()
    image_path = Path(args.image).expanduser().resolve()
    api_key = os.getenv("DASHSCOPE_API_KEY")

    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")
    if not args.instruction.strip():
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
    if args.max_tokens <= 0:
        raise ValueError("--max-tokens must be greater than zero")

    dashscope.base_http_api_url = args.base_url
    messages = [
        {
            "role": "user",
            "content": [
                {"image": image_path.as_uri()},
                {"text": args.instruction},
            ],
        }
    ]

    try:
        response = dashscope.MultiModalConversation.call(
            api_key=api_key,
            model=args.model,
            messages=messages,
            enable_thinking=args.thinking,
            max_tokens=args.max_tokens,
            timeout=args.timeout,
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

    instruction = response_text(response.output.choices[0].message.content)
    if not instruction:
        raise RuntimeError("DashScope returned no text")
    print(instruction)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nCancelled by user.", file=sys.stderr)
        raise SystemExit(130)
    except (FileNotFoundError, ValueError, RuntimeError) as error:
        print(f"Error: {error}", file=sys.stderr)
        raise SystemExit(1)


# python -u qwen_only_api.py \
#   --image /path/to/image.jpg \
#   --instruction "Please close the brown drawer" \
#   --timeout 120
