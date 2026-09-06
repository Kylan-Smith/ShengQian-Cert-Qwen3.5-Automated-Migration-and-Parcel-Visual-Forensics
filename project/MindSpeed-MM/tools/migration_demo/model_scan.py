"""Statically scan Qwen3.5 assets and the FSDP2 migration adapter."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


def _load_json(path: Path) -> tuple[dict, str | None]:
    try:
        return json.loads(path.read_text(encoding="utf-8")), None
    except (OSError, json.JSONDecodeError) as exc:
        return {}, str(exc)


def _yaml_lists(text: str) -> dict[tuple[str, ...], list[str]]:
    """Extract simple YAML lists by indentation for static reporting only."""
    stack: list[tuple[int, str]] = []
    lists: dict[tuple[str, ...], list[str]] = {}
    for line in text.splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        indent = len(line) - len(line.lstrip())
        mapping = re.match(r"\s*([A-Za-z_][\w-]*):(?:\s+.*)?$", line)
        if mapping:
            while stack and stack[-1][0] >= indent:
                stack.pop()
            stack.append((indent, mapping.group(1)))
            continue
        item = re.match(r"\s*-\s+([^#]+?)\s*(?:#.*)?$", line)
        if item:
            path = tuple(key for _, key in stack)
            lists.setdefault(path, []).append(item.group(1).strip())
    return lists


def scan(root: Path, model_path: Path | None, config_path: Path) -> dict:
    plugin_path = root / "mindspeed_mm/fsdp/models/qwen3_5/__init__.py"
    result: dict = {
        "model_id": "qwen3_5",
        "plugin": {"path": str(plugin_path), "exists": plugin_path.is_file()},
        "runtime_model_source": "transformers==5.2.0",
        "training_config": str(config_path),
        "hf_model": str(model_path) if model_path else None,
        "findings": [],
    }
    if plugin_path.is_file():
        source = plugin_path.read_text(encoding="utf-8")
        result["plugin"]["registers_model"] = 'register("qwen3_5")' in source
        result["plugin"]["uses_transformers_qwen3_5"] = "Qwen3_5ForConditionalGeneration" in source
    else:
        result["findings"].append({"severity": "error", "message": "Qwen3.5 plugin is missing"})

    if config_path.is_file():
        config_text = config_path.read_text(encoding="utf-8")
        yaml_lists = _yaml_lists(config_text)
        result["fsdp_apply_modules"] = yaml_lists.get(("parallel", "fsdp_plan", "apply_modules"), [])
        result["recompute_apply_modules"] = yaml_lists.get(("features", "recompute_plan", "apply_modules"), [])
        train_iters = re.search(r"(?m)^\s*train_iters:\s*(\d+)", config_text)
        result["train_iters"] = int(train_iters.group(1)) if train_iters else None
        result["global_batch_size_formula"] = "micro_batch_size(1) * gradient_accumulation_steps(8) * data_parallel_size(1) = 8"
    else:
        result["findings"].append({"severity": "error", "message": "training config is missing"})

    if model_path:
        model_config, error = _load_json(model_path / "config.json")
        if error:
            result["findings"].append({"severity": "error", "message": f"cannot load HF config.json: {error}"})
        else:
            text_cfg = model_config.get("text_config", {})
            vision_cfg = model_config.get("vision_config", {})
            result["architecture"] = {
                "architectures": model_config.get("architectures", []),
                "model_type": model_config.get("model_type"),
                "hidden_size": text_cfg.get("hidden_size"),
                "text_layers": text_cfg.get("num_hidden_layers"),
                "vision_layers": vision_cfg.get("depth") or vision_cfg.get("num_hidden_layers"),
                "layer_types": text_cfg.get("layer_types"),
            }
            weight_files = list(model_path.glob("*.safetensors")) + list(model_path.glob("*.bin"))
            result["weight_files"] = [str(path.name) for path in weight_files]
    else:
        result["findings"].append({"severity": "warning", "message": "HF model path not supplied; architecture scan skipped"})

    result["ready_for_runtime"] = not any(item["severity"] == "error" for item in result["findings"])
    return result


def render_markdown(result: dict) -> str:
    architecture = result.get("architecture", {})
    findings = result.get("findings", [])
    lines = [
        "# Qwen3.5 Migration Scan",
        "",
        f"- Model ID: `{result['model_id']}`",
        f"- Runtime source: `{result['runtime_model_source']}`",
        f"- Plugin present: `{result['plugin']['exists']}`",
        f"- Train iterations: `{result.get('train_iters', 'unknown')}`",
        f"- Global batch size: `{result.get('global_batch_size_formula', 'unknown')}`",
        f"- Architecture: `{architecture.get('architectures', 'not scanned')}`",
        f"- Text layers: `{architecture.get('text_layers', 'not scanned')}`",
        "",
        "## FSDP2 Modules",
        "",
    ]
    lines.extend(f"- `{module}`" for module in result.get("fsdp_apply_modules", []))
    lines.extend(["", "## Findings", ""])
    lines.extend(f"- {item['severity'].upper()}: {item['message']}" for item in findings)
    if not findings:
        lines.append("- No static blockers found.")
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--model", type=Path)
    parser.add_argument("--config", type=Path, default=Path("examples/qwen3_5/qwen3_5_0.8B_config.yaml"))
    parser.add_argument("--json", type=Path)
    parser.add_argument("--markdown", type=Path)
    args = parser.parse_args()
    result = scan(args.root.resolve(), args.model, args.config)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    for output, content in ((args.json, json.dumps(result, indent=2, ensure_ascii=False) + "\n"), (args.markdown, render_markdown(result))):
        if output:
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(content, encoding="utf-8")
    return 0 if result["ready_for_runtime"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
