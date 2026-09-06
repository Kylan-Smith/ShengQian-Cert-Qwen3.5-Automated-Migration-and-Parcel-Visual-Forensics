"""Prepare the fixed competition configuration without requiring PyYAML."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


REQUIRED_SCALARS = {
    "micro_batch_size": "1",
    "gradient_accumulation_steps": "8",
    "train_iters": "100",
    "clip_grad": "0.0",
}


class ConfigError(ValueError):
    pass


def _scalar(text: str, key: str) -> str | None:
    matches = re.findall(rf"(?m)^\s*{re.escape(key)}:\s*([^#\n]+?)\s*(?:#.*)?$", text)
    if len(matches) > 1:
        raise ConfigError(f"field {key!r} occurs {len(matches)} times")
    return matches[0].strip() if matches else None


def validate_competition_config(text: str) -> list[str]:
    """Return validation errors for fields that affect official acceptance."""
    errors: list[str] = []
    for key, expected in REQUIRED_SCALARS.items():
        actual = _scalar(text, key)
        if actual is None:
            errors.append(f"missing required field: training.{key}")
        elif actual != expected:
            errors.append(f"training.{key} must be {expected}, got {actual}")

    explicit_gbs = _scalar(text, "global_batch_size")
    if explicit_gbs not in (None, "8"):
        errors.append(f"global_batch_size must remain 8, got {explicit_gbs}")

    loss_type = _scalar(text, "loss_type")
    if loss_type not in (None, "raw", '"raw"', "'raw'"):
        errors.append(f"loss_type must remain raw/default, got {loss_type}")

    log_interval = _scalar(text, "log_interval")
    if log_interval not in (None, "1"):
        errors.append(f"log_interval must remain 1/default, got {log_interval}")

    required_plugins = (
        "mindspeed_mm/fsdp/models/qwen3_5",
        "mindspeed_mm/fsdp/data/datasets/huggingface",
    )
    for plugin in required_plugins:
        if plugin not in text:
            errors.append(f"missing training plugin: {plugin}")
    return errors


def _replace_unique(text: str, pattern: str, replacement: str, field: str) -> str:
    updated, count = re.subn(pattern, replacement, text, count=1, flags=re.MULTILINE)
    if count != 1:
        raise ConfigError(f"could not uniquely replace {field}")
    return updated


def _portable_path(path: Path) -> str:
    """Resolve local paths while preserving POSIX paths prepared on Windows."""
    posix_path = path.as_posix()
    if posix_path.startswith("/"):
        return posix_path
    return str(path.resolve())


def _quoted_path(path: Path) -> str:
    return json.dumps(_portable_path(path), ensure_ascii=True)


def prepare_config(
    base_path: Path,
    output_path: Path,
    model_path: Path,
    dataset_path: Path,
    dcp_path: Path,
) -> dict[str, str]:
    text = base_path.read_text(encoding="utf-8")
    errors = validate_competition_config(text)
    if errors:
        raise ConfigError("base config violates competition invariants: " + "; ".join(errors))

    text = _replace_unique(
        text,
        r"^(\s*model_name_or_path:\s*)&HF_MODEL_LOAD_PATH\s+[^#\n]+?(\s+#.*)?$",
        rf"\g<1>&HF_MODEL_LOAD_PATH {_quoted_path(model_path)}\g<2>",
        "data.dataset_param.preprocess_parameters.model_name_or_path",
    )
    text = _replace_unique(
        text,
        r"^(\s*dataset_dir:\s*)[^#\n]+?(\s+#.*)?$",
        rf"\g<1>{_quoted_path(dataset_path.parent)}\g<2>",
        "data.dataset_param.basic_parameters.dataset_dir",
    )
    text = _replace_unique(
        text,
        r"^(\s*dataset:\s*)&DATASET_PATH\s+[^#\n]+?(\s+#.*)?$",
        rf"\g<1>&DATASET_PATH {_quoted_path(dataset_path)}\g<2>",
        "data.dataset_param.basic_parameters.dataset",
    )
    text = _replace_unique(
        text,
        r"^(\s*load:\s*)[^#\n]+?(\s+#.*)?$",
        rf"\g<1>{_quoted_path(dcp_path)}\g<2>",
        "training.load",
    )

    errors = validate_competition_config(text)
    if errors:
        raise ConfigError("generated config violates competition invariants: " + "; ".join(errors))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(text, encoding="utf-8")
    return {
        "base_config": str(base_path.resolve()),
        "output_config": str(output_path.resolve()),
        "model_path": _portable_path(model_path),
        "dataset_path": _portable_path(dataset_path),
        "dcp_path": _portable_path(dcp_path),
        "global_batch_size": "8",
        "train_iters": "100",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--dcp", type=Path, required=True)
    args = parser.parse_args()
    try:
        manifest = prepare_config(args.base, args.output, args.model, args.dataset, args.dcp)
    except (OSError, ConfigError) as exc:
        parser.error(str(exc))
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
