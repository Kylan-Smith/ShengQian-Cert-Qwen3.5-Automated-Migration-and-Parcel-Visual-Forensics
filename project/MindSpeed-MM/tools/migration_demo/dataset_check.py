"""Validate the competition multimodal JSON and all referenced images."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


def validate_dataset(path: Path) -> dict:
    result = {
        "path": str(path.resolve()),
        "valid": False,
        "samples": 0,
        "messages": 0,
        "image_references": 0,
        "roles": {},
        "invalid_samples": [],
        "missing_images": [],
    }
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        result["error"] = str(exc)
        return result
    if not isinstance(data, list) or not data:
        result["error"] = "top-level JSON must be a non-empty list"
        return result

    base = path.parent.resolve()
    roles: Counter[str] = Counter()
    missing: list[str] = []
    invalid: list[int] = []
    message_count = 0
    image_count = 0
    for index, sample in enumerate(data):
        if not isinstance(sample, dict):
            invalid.append(index)
            continue
        images = sample.get("images")
        messages = sample.get("messages")
        if not isinstance(images, list) or not images or not isinstance(messages, list) or not messages:
            invalid.append(index)
            continue
        image_count += len(images)
        message_count += len(messages)
        for relative in images:
            if not isinstance(relative, str):
                invalid.append(index)
                continue
            image_path = (base / relative).resolve()
            if not image_path.is_relative_to(base) or not image_path.is_file():
                missing.append(relative)
        for message in messages:
            if not isinstance(message, dict) or not isinstance(message.get("role"), str) or not isinstance(message.get("content"), str):
                invalid.append(index)
                continue
            roles[message["role"]] += 1

    result.update(
        {
            "samples": len(data),
            "messages": message_count,
            "image_references": image_count,
            "roles": dict(sorted(roles.items())),
            "invalid_samples": sorted(set(invalid))[:20],
            "missing_images": sorted(set(missing))[:20],
        }
    )
    result["valid"] = not invalid and not missing and image_count > 0 and roles["user"] > 0 and roles["assistant"] > 0
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = validate_dataset(args.dataset)
    content = json.dumps(result, indent=2, ensure_ascii=False) + "\n"
    print(content, end="")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(content, encoding="utf-8")
    return 0 if result["valid"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
