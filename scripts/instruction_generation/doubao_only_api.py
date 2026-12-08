#!/usr/bin/env python3
"""Call Doubao Seed 2.1 Pro once with an image and an instruction."""

from __future__ import annotations

import argparse
import base64
import mimetypes
import os
import sys
from pathlib import Path
from typing import Any

from openai import OpenAI, OpenAIError


DEFAULT_MODEL = "doubao-seed-2-1-pro-260628"
DEFAULT_BASE_URL = "https://ark.cn-beijing.volces.com/api/v3"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Call Doubao Seed 2.1 Pro once with one image and one instruction."
    )
    parser.add_argument("--image", required=True)
    parser.add_argument("--instruction", "--task", dest="instruction", required=True)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument(
        "--base-url",
        default=os.getenv("ARK_BASE_URL", DEFAULT_BASE_URL),
        help="Volcano Ark OpenAI-compatible API base URL.",
    )
    parser.add_argument(
        "--thinking",
        action="store_true",
        help="Enable deep thinking; disabled by default for lower latency.",
    )
    parser.add_argument(
        "--max-output-tokens",
        type=int,
        default=1024,
        help="Maximum output tokens, including thinking tokens.",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=120,
        help="API timeout in seconds.",
    )
    return parser.parse_args()


def image_to_data_url(image_path: Path) -> str:
    mime_type, _ = mimetypes.guess_type(image_path.name)
    if not mime_type or not mime_type.startswith("image/"):
        raise ValueError(f"Unsupported image type: {image_path.suffix or 'unknown'}")
    encoded = base64.b64encode(image_path.read_bytes()).decode("ascii")
    return f"data:{mime_type};base64,{encoded}"


def response_text(response: Any) -> str:
    output_text = getattr(response, "output_text", None)
    if isinstance(output_text, str):
        return output_text.strip()

    parts: list[str] = []
    for output_item in getattr(response, "output", None) or []:
        for content_item in getattr(output_item, "content", None) or []:
            text = getattr(content_item, "text", None)
            if isinstance(text, str) and text.strip():
                parts.append(text.strip())
    return " ".join(parts)


def incomplete_reason(response: Any) -> str:
    details = getattr(response, "incomplete_details", None)
    reason = getattr(details, "reason", None)
    if reason:
        return str(reason)
    if details is not None:
        return str(details)
    return "unknown"


def main() -> None:
    args = parse_args()
    image_path = Path(args.image).expanduser().resolve()
    api_key = os.getenv("ARK_API_KEY")

    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")
    if not args.instruction.strip():
        raise ValueError("--instruction cannot be empty")
    if not api_key:
        raise RuntimeError("Set ARK_API_KEY before running this script")
    if api_key != api_key.strip():
        raise RuntimeError("ARK_API_KEY contains leading or trailing spaces")
    if args.timeout <= 0:
        raise ValueError("--timeout must be greater than zero")
    if args.max_output_tokens <= 0:
        raise ValueError("--max-output-tokens must be greater than zero")

    client = OpenAI(base_url=args.base_url, api_key=api_key)
    try:
        response = client.with_options(timeout=args.timeout).responses.create(
            model=args.model,
            input=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "input_image",
                            "image_url": image_to_data_url(image_path),
                        },
                        {"type": "input_text", "text": args.instruction},
                    ],
                }
            ],
            max_output_tokens=args.max_output_tokens,
            extra_body={
                "thinking": {
                    "type": "enabled" if args.thinking else "disabled"
                }
            },
        )
    except OpenAIError as error:
        raise RuntimeError(f"Volcano Ark API request failed: {error}") from error

    instruction = response_text(response)
    if not instruction:
        status = getattr(response, "status", "unknown")
        reason = incomplete_reason(response)
        raise RuntimeError(
            f"Volcano Ark returned no text (status: {status}, reason: {reason})"
        )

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


# python -u doubao_only_api.py \
#   --image /path/to/image.jpg \
#   --instruction "Please close the brown drawer" \
#   --timeout 120
