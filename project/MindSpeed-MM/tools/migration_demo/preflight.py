"""Runtime and asset preflight checks for the Qwen3.5 migration demo."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import shutil
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

from config_tools import validate_competition_config
from dataset_check import validate_dataset


@dataclass
class Check:
    name: str
    status: str
    detail: str
    required: bool = True


def _package(name: str, expected: str | None = None) -> Check:
    try:
        version = importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return Check(name, "fail", "not installed")
    # PyTorch wheels commonly carry a local build suffix (for example
    # ``2.7.1+cpu``).  The suffix identifies the distribution build and does
    # not change the upstream compatibility version required by this check.
    # Keep displaying the complete installed version while comparing the
    # public release segment to the pinned requirement.
    comparable = version.split("+", 1)[0]
    if expected and comparable != expected:
        return Check(name, "fail", f"version {version}; expected {expected}")
    return Check(name, "pass", f"version {version}")


def _asset(name: str, path: Path | None, kind: str) -> Check:
    if path is None:
        return Check(name, "skip", "path not supplied", required=False)
    if not path.exists():
        return Check(name, "fail", f"missing: {path}")
    if kind == "file" and not path.is_file():
        return Check(name, "fail", f"not a file: {path}")
    if kind == "dir" and not path.is_dir():
        return Check(name, "fail", f"not a directory: {path}")
    return Check(name, "pass", str(path.resolve()))


def run_checks(root: Path, config: Path, model: Path | None, dataset: Path | None, dcp: Path | None) -> list[Check]:
    py_ok = (3, 10) <= sys.version_info[:2] <= (3, 11)
    checks = [
        Check("python", "pass" if py_ok else "fail", f"{sys.version.split()[0]}; expected 3.10 or 3.11"),
        _package("torch", "2.7.1"),
        _package("torch-npu"),
        _package("transformers", "5.2.0"),
        _package("accelerate", "1.2.0"),
        _package("triton-ascend", "3.2.0"),
        Check("torchrun", "pass" if shutil.which("torchrun") else "fail", shutil.which("torchrun") or "not found"),
        Check("npu-smi", "pass" if shutil.which("npu-smi") else "fail", shutil.which("npu-smi") or "not found"),
    ]
    cann_home = os.environ.get("ASCEND_HOME_PATH") or os.environ.get("ASCEND_TOOLKIT_HOME")
    checks.append(Check("CANN environment", "pass" if cann_home else "fail", cann_home or "ASCEND_HOME_PATH is unset"))
    checks.extend(
        [
            _asset("base config", config, "file"),
            _asset("HF model", model, "dir"),
            _asset("dataset", dataset, "file"),
            _asset("DCP checkpoint", dcp, "dir"),
        ]
    )
    plugin = root / "mindspeed_mm/fsdp/models/qwen3_5/__init__.py"
    checks.append(_asset("Qwen3.5 plugin", plugin, "file"))

    if config.is_file():
        try:
            errors = validate_competition_config(config.read_text(encoding="utf-8"))
            checks.append(Check("competition invariants", "fail" if errors else "pass", "; ".join(errors) or "100 steps, GBS 8, raw loss, log interval 1"))
        except OSError as exc:
            checks.append(Check("competition invariants", "fail", str(exc)))
    if model and model.is_dir():
        config_json = model / "config.json"
        weights = list(model.glob("*.safetensors")) + list(model.glob("*.bin"))
        checks.append(Check("HF model files", "pass" if config_json.is_file() and weights else "fail", f"config.json={config_json.is_file()}, weight_files={len(weights)}"))
    if dataset and dataset.is_file():
        dataset_result = validate_dataset(dataset)
        detail = (
            f"samples={dataset_result['samples']}, images={dataset_result['image_references']}, "
            f"missing={len(dataset_result['missing_images'])}, invalid={len(dataset_result['invalid_samples'])}"
        )
        checks.append(Check("dataset contents", "pass" if dataset_result["valid"] else "fail", detail))
    if dcp and dcp.is_dir():
        entries = list(dcp.iterdir())
        checks.append(Check("DCP files", "pass" if entries else "fail", f"entries={len(entries)}"))
    return checks


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--config", type=Path, default=Path("examples/qwen3_5/qwen3_5_0.8B_config.yaml"))
    parser.add_argument("--model", type=Path)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--dcp", type=Path)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    checks = run_checks(args.root.resolve(), args.config, args.model, args.dataset, args.dcp)
    payload = {"ready": all(c.status == "pass" for c in checks if c.required), "checks": [asdict(c) for c in checks]}
    for check in checks:
        print(f"[{check.status.upper():4}] {check.name}: {check.detail}")
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0 if payload["ready"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
