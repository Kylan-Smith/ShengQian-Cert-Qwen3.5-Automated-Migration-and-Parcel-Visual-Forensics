"""One-command orchestration for the Qwen3.5 competition migration workflow."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from config_tools import ConfigError, prepare_config
from log_parser import build_report, parse_log, render_markdown, render_precision_csv
from model_scan import render_markdown as render_scan_markdown
from model_scan import scan
from preflight import run_checks


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "examples/qwen3_5/qwen3_5_0.8B_config.yaml"


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _command_text(command: list[str]) -> str:
    return shlex.join(command)


def _run(command: list[str], execute: bool, log_path: Path | None = None, env: dict | None = None) -> int:
    print(f"$ {_command_text(command)}")
    if not execute:
        print("DRY RUN: add --execute to run this command")
        return 0
    if log_path:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("w", encoding="utf-8") as stream:
            process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            assert process.stdout is not None
            for line in process.stdout:
                print(line, end="")
                stream.write(line)
            return process.wait()
    return subprocess.run(command, cwd=ROOT, env=env, check=False).returncode


def convert_command(model: Path, dcp: Path) -> list[str]:
    return [
        sys.executable,
        "checkpoint/convert_cli.py",
        "GenericDCPConverter",
        "hf_to_dcp",
        "--hf_dir",
        str(model.resolve()),
        "--dcp_dir",
        str(dcp.resolve()),
    ]


def train_command(config: Path, nproc: int, master_port: int) -> list[str]:
    if nproc != 1:
        raise ConfigError(
            "competition precision baseline requires --nproc-per-node 1 "
            "so micro_batch_size=1 and gradient_accumulation_steps=8 keep GBS 8"
        )
    return [
        "torchrun",
        "--nproc_per_node",
        str(nproc),
        "--nnodes",
        "1",
        "--node_rank",
        "0",
        "--master_addr",
        "127.0.0.1",
        "--master_port",
        str(master_port),
        "mindspeed_mm/fsdp/train/trainer.py",
        str(config.resolve()),
    ]


def inference_command(model: Path, prompt: str, image: Path | None, output: Path | None) -> list[str]:
    command = [
        sys.executable,
        "tools/migration_demo/inference_smoke.py",
        "--model",
        str(model.resolve()),
        "--prompt",
        prompt,
    ]
    if image:
        command.extend(["--image", str(image.resolve())])
    if output:
        command.extend(["--output", str(output.resolve())])
    return command


def training_env() -> dict[str, str]:
    env = os.environ.copy()
    env.update(
        {
            "NON_MEGATRON": "true",
            "MULTI_STREAM_MEMORY_REUSE": "2",
            "TASK_QUEUE_ENABLE": "2",
            "ASCEND_LAUNCH_BLOCKING": "0",
            "ACLNN_CACHE_LIMIT": "100000",
            "CPU_AFFINITY_CONF": "1",
            "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True",
        }
    )
    return env


def command_check(args: argparse.Namespace) -> int:
    checks = run_checks(ROOT, args.config, args.model, args.dataset, args.dcp)
    payload = {"ready": all(item.status == "pass" for item in checks if item.required), "checks": [asdict(item) for item in checks]}
    for item in checks:
        print(f"[{item.status.upper():4}] {item.name}: {item.detail}")
    if args.output:
        _write_json(args.output, payload)
    return 0 if payload["ready"] else 2


def command_prepare(args: argparse.Namespace) -> int:
    try:
        payload = prepare_config(args.base, args.output, args.model, args.dataset, args.dcp)
    except (OSError, ConfigError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0


def command_scan(args: argparse.Namespace) -> int:
    payload = scan(ROOT, args.model, args.config)
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    if args.output:
        _write_json(args.output.with_suffix(".json"), payload)
        args.output.with_suffix(".md").write_text(render_scan_markdown(payload), encoding="utf-8")
    return 0 if payload["ready_for_runtime"] else 2


def command_report(args: argparse.Namespace) -> int:
    candidate, warnings = parse_log(args.log)
    reference = None
    if args.reference:
        reference, extra = parse_log(args.reference)
        warnings.extend(f"reference: {item}" for item in extra)
    payload = build_report(candidate, reference)
    _write_json(args.output.with_suffix(".json"), payload)
    args.output.with_suffix(".md").write_text(render_markdown(payload, warnings), encoding="utf-8")
    if "precision" in payload:
        args.output.with_suffix(".csv").write_text(render_precision_csv(payload), encoding="utf-8")
    print(render_markdown(payload, warnings))
    passed = payload["candidate"]["complete_100_steps"] and payload["performance"]["valid"]
    passed = passed and payload.get("precision", {}).get("passed", True)
    return 0 if passed else 2


def command_all(args: argparse.Namespace) -> int:
    run_dir = args.output / datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=False)
    config = run_dir / "qwen3_5_0.8B_runtime.yaml"
    manifest = prepare_config(DEFAULT_CONFIG, config, args.model, args.dataset, args.dcp)
    checks = run_checks(ROOT, config, args.model, args.dataset, args.dcp if args.skip_convert else None)
    check_payload = {"ready": all(item.status == "pass" for item in checks if item.required), "checks": [asdict(item) for item in checks]}
    scan_payload = scan(ROOT, args.model, config)
    convert = convert_command(args.model, args.dcp)
    train = train_command(config, args.nproc_per_node, args.master_port)
    inference = inference_command(args.model, args.inference_prompt, args.inference_image, run_dir / "inference.json")
    manifest.update(
        {
            "created_at": datetime.now().astimezone().isoformat(),
            "execute": args.execute,
            "convert_command": _command_text(convert),
            "train_command": _command_text(train),
            "inference_command": _command_text(inference),
            "reference_log": str(args.reference.resolve()),
        }
    )
    _write_json(run_dir / "manifest.json", manifest)
    _write_json(run_dir / "preflight.json", check_payload)
    _write_json(run_dir / "model_scan.json", scan_payload)
    (run_dir / "model_scan.md").write_text(render_scan_markdown(scan_payload), encoding="utf-8")
    print(f"Run directory: {run_dir}")
    if args.execute and not check_payload["ready"]:
        print("ERROR: preflight failed; refusing to start NPU work", file=sys.stderr)
        return 2
    if not args.skip_convert:
        status = _run(convert, args.execute)
        if status:
            return status
    log_path = run_dir / "train.log"
    status = _run(train, args.execute, log_path=log_path, env=training_env())
    if status or not args.execute:
        if not args.skip_inference:
            _run(inference, False)
        return status
    report_args = argparse.Namespace(log=log_path, reference=args.reference, output=run_dir / "competition_report")
    report_status = command_report(report_args)
    inference_status = 0 if args.skip_inference else _run(inference, True, env=training_env())
    return report_status or inference_status


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    check = commands.add_parser("check", help="validate environment, assets, and fixed competition settings")
    check.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    check.add_argument("--model", type=Path)
    check.add_argument("--dataset", type=Path)
    check.add_argument("--dcp", type=Path)
    check.add_argument("--output", type=Path)
    check.set_defaults(handler=command_check)

    prepare = commands.add_parser("prepare", help="generate a path-specific runtime YAML")
    prepare.add_argument("--base", type=Path, default=DEFAULT_CONFIG)
    prepare.add_argument("--output", type=Path, required=True)
    prepare.add_argument("--model", type=Path, required=True)
    prepare.add_argument("--dataset", type=Path, required=True)
    prepare.add_argument("--dcp", type=Path, required=True)
    prepare.set_defaults(handler=command_prepare)

    scan_parser = commands.add_parser("scan", help="statically inspect the migration")
    scan_parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    scan_parser.add_argument("--model", type=Path)
    scan_parser.add_argument("--output", type=Path)
    scan_parser.set_defaults(handler=command_scan)

    convert = commands.add_parser("convert", help="convert HF weights to DCP")
    convert.add_argument("--model", type=Path, required=True)
    convert.add_argument("--dcp", type=Path, required=True)
    convert.add_argument("--execute", action="store_true")
    convert.set_defaults(handler=lambda args: _run(convert_command(args.model, args.dcp), args.execute))

    train = commands.add_parser("train", help="launch the fixed 100-step NPU training job")
    train.add_argument("--config", type=Path, required=True)
    train.add_argument("--log", type=Path, default=Path("logs/qwen3_5_demo.log"))
    train.add_argument("--nproc-per-node", type=int, default=1)
    train.add_argument("--master-port", type=int, default=6000)
    train.add_argument("--execute", action="store_true")
    train.set_defaults(handler=lambda args: _run(train_command(args.config, args.nproc_per_node, args.master_port), args.execute, args.log, training_env()))

    inference = commands.add_parser("infer", help="run a text or image inference smoke test on NPU")
    inference.add_argument("--model", type=Path, required=True)
    inference.add_argument("--prompt", default="请用一句话说明你可以处理哪些视觉信息。")
    inference.add_argument("--image", type=Path)
    inference.add_argument("--output", type=Path)
    inference.add_argument("--execute", action="store_true")
    inference.set_defaults(handler=lambda args: _run(inference_command(args.model, args.prompt, args.image, args.output), args.execute, env=training_env()))

    report = commands.add_parser("report", help="create precision and performance reports")
    report.add_argument("--log", type=Path, required=True)
    report.add_argument("--reference", type=Path)
    report.add_argument("--output", type=Path, required=True)
    report.set_defaults(handler=command_report)

    all_parser = commands.add_parser("all", help="prepare, check, scan, convert, train, and report")
    all_parser.add_argument("--model", type=Path, required=True)
    all_parser.add_argument("--dataset", type=Path, required=True)
    all_parser.add_argument("--dcp", type=Path, required=True)
    all_parser.add_argument("--reference", type=Path, required=True)
    all_parser.add_argument("--output", type=Path, default=ROOT / "migration_demo_outputs")
    all_parser.add_argument("--nproc-per-node", type=int, default=1)
    all_parser.add_argument("--master-port", type=int, default=6000)
    all_parser.add_argument("--skip-convert", action="store_true")
    all_parser.add_argument("--skip-inference", action="store_true")
    all_parser.add_argument("--inference-image", type=Path)
    all_parser.add_argument("--inference-prompt", default="请用一句话说明你可以处理哪些视觉信息。")
    all_parser.add_argument("--execute", action="store_true")
    all_parser.set_defaults(handler=command_all)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    try:
        return args.handler(args)
    except (OSError, ConfigError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
