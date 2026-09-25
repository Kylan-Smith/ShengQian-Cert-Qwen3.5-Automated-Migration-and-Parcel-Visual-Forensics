"""Local, dependency-free HTTP workbench for the Qwen3.5 migration demo."""

from __future__ import annotations

import argparse
import base64
import binascii
import json
import mimetypes
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.parse
import zipfile
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WORKSPACE = ROOT.parents[1]
STATIC = Path(__file__).resolve().parent / "static"
MIGRATION_DEMO = ROOT / "tools/migration_demo"
sys.path.insert(0, str(MIGRATION_DEMO))

from config_tools import ConfigError, prepare_config  # noqa: E402
from dataset_check import validate_dataset  # noqa: E402
from demo import convert_command, inference_command, train_command  # noqa: E402
from log_parser import build_report, parse_log_text, render_markdown  # noqa: E402
from model_scan import render_markdown as render_scan_markdown  # noqa: E402
from model_scan import scan  # noqa: E402
from preflight import run_checks  # noqa: E402

DEFAULT_CONFIG = ROOT / "examples/qwen3_5/qwen3_5_0.8B_config.yaml"
DEFAULT_DATASET = WORKSPACE / "dataset/annotations_slim.json"
DEFAULT_MODEL = WORKSPACE / "project/Qwen3.5-0.8B"
DEFAULT_REFERENCE = WORKSPACE / "prompt/精度测试日志.txt"
CORRUGATED_ROOT = WORKSPACE / "dataset/Corrugated_Cardboard_Boxes_Dataset/dataset3_resize"
DEFAULT_DCP = WORKSPACE / "project/Qwen3.5-0.8B-dcp"
RUNS = ROOT / "workbench_runs"
BATCH_HISTORY = RUNS / "batch_history"
CUDA_ENV = "qwen35-demo"
MAX_REQUEST_BYTES = 128 * 1024 * 1024  # 批量保存会携带全部样本的 base64 图片数据
MAX_IMAGE_BYTES = 10 * 1024 * 1024
EVIDENCE_PROMPT_FILE = MIGRATION_DEMO / "evidence_prompt.txt"

# 第 1 步 BRISQUE 预筛判定图像模糊时，直接归类补拍方向的固定理由。
BLURRED_REASON = "补拍建议：BRISQUE 预筛判定图像模糊，无法完成损伤判断，请重新拍摄一张清晰、无失焦的包裹照片后再次检测。"


def _evidence_prompt() -> str:
    return EVIDENCE_PROMPT_FILE.read_text(encoding="utf-8").strip()

DEMO_SAMPLES = {
    "puncture-26": {
        "name": "穿刺破洞样例",
        "file": "26_2_5.jpg",
        "note": "明显穿刺孔；已人工筛查，未见个人面单",
    },
}


def _path(raw: str | None, fallback: Path | None = None) -> Path | None:
    return Path(raw).expanduser() if raw else fallback


def _json_bytes(payload: object) -> bytes:
    return (json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def _dataset_sample_image(dataset: Path) -> Path:
    data = json.loads(dataset.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("dataset must be a JSON list")
    base = dataset.parent.resolve()
    for sample in data:
        if not isinstance(sample, dict) or not isinstance(sample.get("images"), list):
            continue
        for relative in sample["images"]:
            if not isinstance(relative, str):
                continue
            image = (base / relative).resolve()
            if image.is_relative_to(base) and image.is_file():
                return image
    raise ValueError("dataset has no readable image reference")


def _sanitize_batch_id(raw: object) -> str:
    value = "".join(character for character in str(raw or "") if character.isalnum() or character in "-_")[:80]
    return value or f"BATCH-{time.strftime('%Y%m%d-%H%M%S')}"


def _batch_dir(batch_id: str) -> Path:
    safe = _sanitize_batch_id(batch_id)
    directory = BATCH_HISTORY / safe
    if not directory.resolve().is_relative_to(BATCH_HISTORY.resolve()):
        raise ValueError("invalid batch id")
    return directory


def _batch_list() -> dict:
    records = []
    if BATCH_HISTORY.is_dir():
        for path in BATCH_HISTORY.glob("*/record.json"):
            try:
                record = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            samples = record.get("samples") or []
            records.append({
                "batch_id": record.get("batch_id", path.parent.name),
                "finished_at": record.get("finished_at"),
                "total": len(samples),
                "completed": sum(1 for sample in samples if sample.get("status") == "done"),
                "failed": sum(1 for sample in samples if sample.get("status") == "failed"),
            })
    records.sort(key=lambda item: item.get("finished_at") or "", reverse=True)
    return {"ok": True, "records": records}


def _batch_record(batch_id: str) -> dict:
    path = _batch_dir(batch_id) / "record.json"
    if not path.is_file():
        raise ValueError("batch record not found")
    return json.loads(path.read_text(encoding="utf-8"))


def _batch_delete(batch_id: str) -> None:
    directory = _batch_dir(batch_id)
    if not directory.is_dir():
        raise ValueError("batch record not found")
    shutil.rmtree(directory)


def _batch_clear_all() -> None:
    if BATCH_HISTORY.is_dir():
        for child in BATCH_HISTORY.iterdir():
            if child.is_dir():
                shutil.rmtree(child)


def _batch_pending() -> dict:
    """异常处理（补拍队列）数据源：扫描 batch_history 下所有批量记录，
    把其中已完成检测的样本摊平成待办条目返回。是否真的"需补拍"由前端统一
    的 refireReason() 口径判定，服务端不重复实现分类规则。"""
    items = []
    if BATCH_HISTORY.is_dir():
        for path in sorted(BATCH_HISTORY.glob("*/record.json")):
            try:
                record = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            batch_id = record.get("batch_id") or path.parent.name
            for index, sample in enumerate(record.get("samples") or []):
                if sample.get("status") != "done":
                    continue
                items.append({
                    "batch_id": batch_id,
                    "index": index,
                    "name": sample.get("name"),
                    "case_id": sample.get("case_id"),
                    "image_url": sample.get("image_url"),
                    "elapsed_seconds": sample.get("elapsed_seconds"),
                    "structured": sample.get("structured"),
                    "recheck": sample.get("recheck"),
                    "finished_at": record.get("finished_at"),
                })
    items.sort(key=lambda item: item.get("finished_at") or "", reverse=True)
    return {"ok": True, "items": items}


def _batch_recheck_save(payload: dict) -> dict:
    """补拍复检结果就地写回对应的 batch_history/record.json。
    初检 structured 永久保留，复检结果累积在 samples[index].recheck，
    复检次数由服务端累加，前端刷新后读到的即为最新有效结果。"""
    batch_id = _sanitize_batch_id(payload.get("batch_id"))
    record_path = _batch_dir(batch_id) / "record.json"
    if not record_path.is_file():
        raise ValueError("batch record not found")
    try:
        index = int(payload.get("index"))
    except (TypeError, ValueError) as exc:
        raise ValueError("sample index is required") from exc

    record = json.loads(record_path.read_text(encoding="utf-8"))
    samples = record.get("samples") or []
    if index < 0 or index >= len(samples):
        raise ValueError("sample index out of range")

    sample = samples[index]
    previous = sample.get("recheck") if isinstance(sample.get("recheck"), dict) else {}

    # 补拍照片与初检图片同目录存放（{index}_recheck.jpg），刷新后仍可回看。
    recheck_image_url = previous.get("image_url")
    decoded = _decode_image_data(payload.get("image_data"))
    if decoded:
        raw, suffix = decoded
        images_dir = _batch_dir(batch_id) / "images"
        images_dir.mkdir(parents=True, exist_ok=True)
        for stale in sorted(images_dir.glob(f"{index}_recheck.*")):
            stale.unlink()
        (images_dir / f"{index}_recheck{suffix}").write_bytes(raw)
        recheck_image_url = f"/api/batch/image?id={batch_id}&idx={index}&recheck=1"

    sample["recheck"] = {
        "count": int(previous.get("count") or 0) + 1,
        "structured": payload.get("structured"),
        "elapsed_seconds": payload.get("elapsed_seconds"),
        "image_url": recheck_image_url,
    }
    record_path.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {"ok": True, "batch_id": batch_id, "index": index, "recheck": sample["recheck"]}


def _batch_image(batch_id: str, index: str, recheck: bool = False) -> tuple[bytes, str]:
    directory = _batch_dir(batch_id) / "images"
    try:
        ordinal = int(index)
    except ValueError:
        ordinal = -1
    if ordinal < 0 or not directory.is_dir():
        raise ValueError("batch image not found")
    pattern = f"{ordinal}_recheck.*" if recheck else f"{ordinal}.*"
    candidates = sorted(directory.glob(pattern))
    if not candidates:
        raise ValueError("batch image not found")
    image = candidates[0]
    return image.read_bytes(), mimetypes.guess_type(image.name)[0] or "application/octet-stream"


def _clean_recheck(value) -> dict | None:
    """只持久化补拍复检的结构化结果与耗时，丢弃本地文件/预览等临时字段。"""
    if not isinstance(value, dict):
        return None
    structured = value.get("structured")
    if structured is None and not value.get("count"):
        return None
    return {
        "count": int(value.get("count") or 0),
        "structured": structured,
        "elapsed_seconds": value.get("elapsed_seconds"),
        "image_url": value.get("image_url"),
    }


def _decode_image_data(value: str) -> tuple[bytes, str] | None:
    """解码 dataURL 图片；空值返回 None。"""
    value = str(value or "")
    if not value.startswith("data:image/") or ";base64," not in value:
        return None
    header, encoded = value.split(",", 1)
    mime = header.removeprefix("data:").split(";", 1)[0]
    suffix = {"image/jpeg": ".jpg", "image/png": ".png", "image/webp": ".webp"}.get(mime, ".jpg")
    try:
        raw = base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError):
        return None
    return (raw, suffix) if raw else None


def _batch_save(payload: dict) -> dict:
    batch_id = _sanitize_batch_id(payload.get("batch_id"))
    directory = _batch_dir(batch_id)
    images_dir = directory / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    record_samples = []
    for index, sample in enumerate(payload.get("samples") or []):
        # 图片直接来自请求携带的 base64 数据；历史任务重存时无图数据，保留磁盘已有图片。
        existing = sorted(images_dir.glob(f"{index}.*"))
        image_url = f"/api/batch/image?id={batch_id}&idx={index}" if existing else None
        decoded = _decode_image_data(sample.get("image_data"))
        if decoded:
            raw, suffix = decoded
            for stale in existing:
                stale.unlink()
            (images_dir / f"{index}{suffix}").write_bytes(raw)
            image_url = f"/api/batch/image?id={batch_id}&idx={index}"
        record_samples.append({
            "name": str(sample.get("name") or f"sample-{index}"),
            "status": str(sample.get("status") or "failed"),
            "case_id": sample.get("case_id"),
            "elapsed_seconds": sample.get("elapsed_seconds"),
            "structured": sample.get("structured"),
            "error": sample.get("error"),
            "image_url": image_url,
            "recheck": _clean_recheck(sample.get("recheck")),
        })

    record = {
        "batch_id": batch_id,
        "finished_at": str(payload.get("finished_at") or time.strftime("%Y-%m-%d %H:%M:%S")),
        "total_elapsed_seconds": payload.get("total_elapsed_seconds"),
        "average_latency_seconds": payload.get("average_latency_seconds"),
        "runtime": "local_cuda_smoke_test",
        "npu_verified": False,
        "human_review": True,
        "samples": record_samples,
    }
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "record.json").write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {"ok": True, "batch_id": batch_id, "record_dir": str(directory)}


class Handler(BaseHTTPRequestHandler):
    server_version = "ShengqianWorkbench/0.1"

    def log_message(self, format: str, *args) -> None:
        print(f"[workbench] {self.address_string()} {format % args}")

    def _send(self, status: int, body: bytes, content_type: str = "application/json; charset=utf-8", extra: dict[str, str] | None = None) -> None:
        try:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            for key, value in (extra or {}).items():
                self.send_header(key, value)
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _json(self, status: int, payload: object) -> None:
        self._send(status, _json_bytes(payload))

    def _error(self, message: str, status: int = HTTPStatus.BAD_REQUEST) -> None:
        self._json(status, {"ok": False, "error": message})

    def _body(self) -> dict:
        length = int(self.headers.get("Content-Length", "0"))
        if length > MAX_REQUEST_BYTES:
            raise ValueError("request body is too large")
        value = json.loads(self.rfile.read(length) or b"{}")
        if not isinstance(value, dict):
            raise ValueError("request body must be a JSON object")
        return value

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        query = urllib.parse.parse_qs(parsed.query)
        try:
            if parsed.path == "/":
                return self._static("index.html")
            if parsed.path.startswith("/static/"):
                return self._static(parsed.path.removeprefix("/static/"))
            if parsed.path == "/api/defaults":
                return self._json(HTTPStatus.OK, {
                    "model": str(DEFAULT_MODEL),
                    "dataset": str(DEFAULT_DATASET),
                    "dcp": str(DEFAULT_DCP),
                })
            if parsed.path == "/api/status":
                config = _path(query.get("config", [None])[0], DEFAULT_CONFIG)
                model = _path(query.get("model", [None])[0])
                dataset = _path(query.get("dataset", [None])[0], DEFAULT_DATASET)
                dcp = _path(query.get("dcp", [None])[0])
                checks = run_checks(ROOT, config, model, dataset, dcp)
                return self._json(HTTPStatus.OK, {"ready": all(c.status == "pass" for c in checks if c.required), "checks": [c.__dict__ for c in checks]})
            if parsed.path == "/api/scan":
                config = _path(query.get("config", [None])[0], DEFAULT_CONFIG)
                return self._json(HTTPStatus.OK, scan(ROOT, _path(query.get("model", [None])[0]), config))
            if parsed.path == "/api/dataset":
                return self._json(HTTPStatus.OK, validate_dataset(_path(query.get("path", [None])[0], DEFAULT_DATASET)))
            if parsed.path == "/api/dataset-image":
                image = _dataset_sample_image(_path(query.get("path", [None])[0], DEFAULT_DATASET))
                return self._send(HTTPStatus.OK, image.read_bytes(), mimetypes.guess_type(image.name)[0] or "application/octet-stream")
            if parsed.path == "/api/reference":
                return self._send(HTTPStatus.OK, DEFAULT_REFERENCE.read_bytes(), "text/plain; charset=utf-8")
            if parsed.path == "/api/demo-samples":
                samples = [
                    {"id": sample_id, "name": item["name"], "note": item["note"], "url": f"/api/demo-image?id={sample_id}"}
                    for sample_id, item in DEMO_SAMPLES.items()
                    if (CORRUGATED_ROOT / item["file"]).is_file()
                ]
                return self._json(HTTPStatus.OK, {"samples": samples, "attribution_required": True})
            if parsed.path == "/api/demo-image":
                sample_id = query.get("id", [""])[0]
                sample = DEMO_SAMPLES.get(sample_id)
                if sample is None:
                    return self._error("demo sample not found", HTTPStatus.NOT_FOUND)
                image = CORRUGATED_ROOT / sample["file"]
                if not image.is_file():
                    return self._error("demo sample file is unavailable", HTTPStatus.NOT_FOUND)
                return self._send(HTTPStatus.OK, image.read_bytes(), "image/jpeg")
            if parsed.path == "/api/image":
                image = _path(query.get("path", [None])[0])
                if image is None or not image.is_file() or not image.resolve().is_relative_to(WORKSPACE.resolve()):
                    return self._error("image not found", HTTPStatus.NOT_FOUND)
                return self._send(HTTPStatus.OK, image.read_bytes(), mimetypes.guess_type(image.name)[0] or "application/octet-stream")
            if parsed.path == "/api/batch/list":
                return self._json(HTTPStatus.OK, _batch_list())
            if parsed.path == "/api/batch/get":
                return self._json(HTTPStatus.OK, _batch_record(query.get("id", [""])[0]))
            if parsed.path == "/api/batch/pending":
                return self._json(HTTPStatus.OK, _batch_pending())
            if parsed.path == "/api/batch/image":
                body, content_type = _batch_image(
                    query.get("id", [""])[0],
                    query.get("idx", [""])[0],
                    recheck=query.get("recheck", [""])[0] == "1",
                )
                return self._send(HTTPStatus.OK, body, content_type)
            return self._error("not found", HTTPStatus.NOT_FOUND)
        except (OSError, ValueError, ConfigError) as exc:
            self._error(str(exc), HTTPStatus.INTERNAL_SERVER_ERROR)

    def do_POST(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        try:
            payload = self._body()
            if parsed.path == "/api/prepare":
                return self._json(HTTPStatus.OK, self._prepare(payload))
            if parsed.path == "/api/report":
                candidate, candidate_warnings = parse_log_text(str(payload.get("candidate", "")))
                reference_text = payload.get("reference")
                reference, reference_warnings = parse_log_text(str(reference_text)) if reference_text else (None, [])
                report = build_report(candidate, reference)
                warnings = candidate_warnings + [f"reference: {item}" for item in reference_warnings]
                return self._json(HTTPStatus.OK, {"report": report, "markdown": render_markdown(report, warnings), "warnings": warnings})
            if parsed.path == "/api/commands":
                model = Path(str(payload.get("model", ""))).expanduser()
                config = Path(str(payload.get("config", DEFAULT_CONFIG))).expanduser()
                dcp = Path(str(payload.get("dcp", ""))).expanduser()
                return self._json(HTTPStatus.OK, {"convert": " ".join(convert_command(model, dcp)), "train": " ".join(train_command(config, int(payload.get("nproc", 1)), int(payload.get("port", 6000)))), "inference": " ".join(inference_command(model, str(payload.get("prompt", "")), None, None))})
            if parsed.path == "/api/export":
                return self._export(payload)
            if parsed.path == "/api/infer-local":
                return self._json(HTTPStatus.OK, self._infer_local(payload))
            if parsed.path == "/api/batch/save":
                return self._json(HTTPStatus.OK, _batch_save(payload))
            if parsed.path == "/api/batch/recheck-save":
                return self._json(HTTPStatus.OK, _batch_recheck_save(payload))
            if parsed.path == "/api/batch/delete":
                _batch_delete(_sanitize_batch_id(payload.get("id")))
                return self._json(HTTPStatus.OK, {"ok": True})
            if parsed.path == "/api/batch/clear-all":
                _batch_clear_all()
                return self._json(HTTPStatus.OK, {"ok": True})
            return self._error("not found", HTTPStatus.NOT_FOUND)
        except (OSError, RuntimeError, ValueError, ConfigError) as exc:
            self._error(str(exc), HTTPStatus.INTERNAL_SERVER_ERROR)

    def _static(self, name: str) -> None:
        path = (STATIC / name).resolve()
        if not path.is_file() or not path.is_relative_to(STATIC.resolve()):
            return self._error("static asset not found", HTTPStatus.NOT_FOUND)
        content_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        self._send(HTTPStatus.OK, path.read_bytes(), content_type + ("; charset=utf-8" if content_type.startswith("text/") else ""))

    def _prepare(self, payload: dict) -> dict:
        model = Path(str(payload.get("model", ""))).expanduser()
        dataset = Path(str(payload.get("dataset", DEFAULT_DATASET))).expanduser()
        dcp = Path(str(payload.get("dcp", ""))).expanduser()
        if not model or not dataset or not dcp:
            raise ValueError("model, dataset and dcp paths are required")
        # 运行配置固定写入单一目录，避免每次生成时间戳目录堆积 yaml 占用空间。
        run_dir = RUNS / "runtime"
        run_dir.mkdir(parents=True, exist_ok=True)
        config = run_dir / "qwen3_5_runtime.yaml"
        manifest = prepare_config(DEFAULT_CONFIG, config, model, dataset, dcp)
        return {"manifest": manifest, "config": config.read_text(encoding="utf-8"), "run_dir": str(run_dir)}

    def _export(self, payload: dict) -> None:
        model = Path(str(payload.get("model", ""))).expanduser()
        dataset = Path(str(payload.get("dataset", DEFAULT_DATASET))).expanduser()
        dcp = Path(str(payload.get("dcp", ""))).expanduser()
        if not model or not dataset or not dcp:
            raise ValueError("model, dataset and dcp paths are required")
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "qwen3_5_runtime.yaml"
            manifest = prepare_config(DEFAULT_CONFIG, output, model, dataset, dcp)
            scan_result = scan(ROOT, model, output)
            dataset_result = validate_dataset(dataset)
            commands = {"convert": " ".join(convert_command(model, dcp)), "train": " ".join(train_command(output, 1, 6000)), "inference": " ".join(inference_command(model, "请检查包裹图片中的可见异常。", None, None))}
            archive = Path(directory) / "shengqian_migration_bundle.zip"
            with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as bundle:
                bundle.writestr("manifest.json", json.dumps({**manifest, "commands": commands}, ensure_ascii=False, indent=2))
                bundle.writestr("runtime.yaml", output.read_text(encoding="utf-8"))
                bundle.writestr("model_scan.json", json.dumps(scan_result, ensure_ascii=False, indent=2))
                bundle.writestr("model_scan.md", render_scan_markdown(scan_result))
                bundle.writestr("dataset_check.json", json.dumps(dataset_result, ensure_ascii=False, indent=2))
            self._send(HTTPStatus.OK, archive.read_bytes(), "application/zip", {"Content-Disposition": "attachment; filename=shengqian_migration_bundle.zip"})

    def _infer_local(self, payload: dict) -> dict:
        model = Path(str(payload.get("model", DEFAULT_MODEL))).expanduser().resolve()
        if not model.is_dir() or not (model / "config.json").is_file():
            raise ValueError("Qwen3.5 model directory is incomplete")

        image_data = str(payload.get("image_data", ""))
        if not image_data.startswith("data:image/") or ";base64," not in image_data:
            raise ValueError("a base64 encoded image is required")
        header, encoded = image_data.split(",", 1)
        mime = header.removeprefix("data:").split(";", 1)[0]
        suffix = {"image/jpeg": ".jpg", "image/png": ".png", "image/webp": ".webp"}.get(mime)
        if suffix is None:
            raise ValueError("only JPEG, PNG and WebP images are supported")
        try:
            image_bytes = base64.b64decode(encoded, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise ValueError("invalid base64 image") from exc
        if not image_bytes or len(image_bytes) > MAX_IMAGE_BYTES:
            raise ValueError("image must be between 1 byte and 10 MB")

        requested_case = str(payload.get("case_id", "")).strip()
        case_id = "".join(character for character in requested_case if character.isalnum() or character in "-_")[:64]
        case_id = case_id or f"CASE-{time.strftime('%Y%m%d-%H%M%S')}"

        # ---- 第 1 步：BRISQUE 图像质量预筛（本地零模型，速度快，CPU 即可） ----
        # 先判定图像"清晰 / 模糊"。模糊图像直接归类到补拍方向，跳过千问视觉大模型；
        # 清晰图像才继续调用千问模型做遮挡 / 证据充分性 / 损伤 / 是否补拍的分类。
        import io
        import time as _time

        from PIL import Image
        import brisque

        bq_elapsed = 0.0
        bq = None
        try:
            bq_start = _time.perf_counter()
            bq = brisque.quality_score(Image.open(io.BytesIO(image_bytes)))
            bq_elapsed = _time.perf_counter() - bq_start
        except Exception as exc:  # BRISQUE 预筛失败不阻断主流程，回退到直接走模型
            bq = {"score": None, "blurred": False, "error": str(exc)}

        if bq and bq.get("blurred"):
            # 图像模糊：不调用千问模型，直接以"图片质量模糊"为由归类到补拍方向。
            structured = {
                "image_quality": "blurred",
                "package_status": "unassessable",
                "visible_findings": [],
                "normal_observations": [],
                "evidence_location": [],
                "follow_up_shots": [BLURRED_REASON],
                "human_review": True,
            }
            inference = {
                "status": "pass",
                "device": "brisque",
                "dtype": "n/a",
                "model_path": None,
                "image": None,
                "prompt": "BRISQUE 预筛判定图像模糊，跳过视觉大模型推理。",
                "output": None,
                "new_tokens": 0,
                "elapsed_seconds": bq_elapsed,
                "brisque": bq,
            }
            return {
                "ok": True,
                "case_id": case_id,
                "runtime": "brisque_prescreen",
                "npu_verified": False,
                "inference": inference,
                "structured": structured,
                "run_dir": None,
            }

        # ---- 第 2 步：图像清晰，调用千问视觉模型做完整检测（遮挡 / 证据 / 损伤 / 补拍） ----
        # 推理输入图与中间结果写入临时目录，函数返回时自动删除，不在 workbench_runs 留存任何文件。
        with tempfile.TemporaryDirectory(prefix="infer_") as temp_dir:
            run_dir = Path(temp_dir)
            image = run_dir / f"input{suffix}"
            result_path = run_dir / "result.json"
            image.write_bytes(image_bytes)

            command = [
                "conda", "run", "-n", CUDA_ENV, "python",
                str(MIGRATION_DEMO / "inference_smoke.py"),
                "--device", "auto",
                "--model", str(model),
                "--image", str(image),
                "--prompt", _evidence_prompt(),
                "--max-new-tokens", "192",
                "--output", str(result_path),
            ]
            try:
                completed = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=600, check=False)
            except subprocess.TimeoutExpired as exc:
                raise RuntimeError("local inference timed out after 600 seconds") from exc
            if completed.returncode != 0 or not result_path.is_file():
                detail = (completed.stderr or completed.stdout or "unknown inference error").strip()
                raise RuntimeError(detail[-1000:])

            inference = json.loads(result_path.read_text(encoding="utf-8"))

        raw_output = str(inference.get("output", "")).strip()
        structured = None
        try:
            structured = json.loads(raw_output.removeprefix("```json").removesuffix("```").strip())
        except json.JSONDecodeError:
            pass
        return {
            "ok": True,
            "case_id": case_id,
            "runtime": "local_cuda_smoke_test",
            "npu_verified": False,
            "inference": inference,
            "structured": structured,
            "run_dir": None,
        }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"Shengqian Workbench: http://{args.host}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
