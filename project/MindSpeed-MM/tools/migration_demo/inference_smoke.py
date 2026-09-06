"""Run a minimal Qwen3.5 text or image inference smoke test."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path


def _select_device(torch, requested: str, device_index: int) -> tuple[str, object]:
    if requested in {"auto", "cuda"} and torch.cuda.is_available():
        return f"cuda:{device_index}", torch.bfloat16

    if requested in {"auto", "npu"}:
        try:
            import torch_npu  # noqa: F401
        except ImportError:
            if requested == "npu":
                raise RuntimeError("torch_npu is not installed")
        else:
            if torch.npu.is_available():
                return f"npu:{device_index}", torch.bfloat16
            if requested == "npu":
                raise RuntimeError("torch_npu is installed but no Ascend NPU is available")

    if requested == "mps" or (requested == "auto" and getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()):
        return "mps", torch.float32

    if requested == "cuda":
        raise RuntimeError("CUDA was requested but no CUDA GPU is available")
    if requested == "auto":
        return "cpu", torch.float32
    return "cpu", torch.float32


def _synchronize(torch, device: str) -> None:
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    elif device.startswith("npu"):
        torch.npu.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def run(
    model_path: Path,
    prompt: str,
    image: Path | None,
    max_new_tokens: int,
    device_index: int,
    device_type: str,
) -> dict:
    try:
        import torch
        from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration
        from transformers.utils import logging as transformers_logging
    except ImportError as exc:
        raise RuntimeError(f"missing inference dependency: {exc}") from exc

    transformers_logging.disable_progress_bar()
    device, dtype = _select_device(torch, device_type, device_index)
    if device.startswith("cuda"):
        torch.cuda.set_device(device)
    elif device.startswith("npu"):
        torch.npu.set_device(device)
    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        model_path,
        dtype=dtype,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    ).to(device)
    model.eval()

    content: list[dict[str, str]] = []
    if image:
        if not image.is_file():
            raise FileNotFoundError(image)
        content.append({"type": "image", "url": str(image.resolve())})
    content.append({"type": "text", "text": prompt})
    messages = [{"role": "user", "content": content}]
    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    ).to(device)

    _synchronize(torch, device)
    started = time.perf_counter()
    with torch.inference_mode():
        generated = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    _synchronize(torch, device)
    elapsed = time.perf_counter() - started
    prompt_tokens = inputs["input_ids"].shape[-1]
    new_tokens = generated[:, prompt_tokens:]
    output = processor.batch_decode(new_tokens, skip_special_tokens=True)[0]
    return {
        "status": "pass",
        "device": device,
        "dtype": str(dtype),
        "model_path": str(model_path.resolve()),
        "image": str(image.resolve()) if image else None,
        "prompt": prompt,
        "output": output,
        "new_tokens": int(new_tokens.shape[-1]),
        "elapsed_seconds": elapsed,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--prompt", default="请用一句话说明你可以处理哪些视觉信息。")
    parser.add_argument("--prompt-file", type=Path, help="从文件读取 prompt，优先级高于 --prompt")
    parser.add_argument("--image", type=Path)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--device-index", type=int, default=0)
    parser.add_argument("--device", choices=("auto", "cuda", "npu", "mps", "cpu"), default="auto")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    prompt = args.prompt_file.read_text(encoding="utf-8").strip() if args.prompt_file else args.prompt
    try:
        result = run(args.model, prompt, args.image, args.max_new_tokens, args.device_index, args.device)
    except (OSError, RuntimeError, ValueError) as exc:
        result = {"status": "fail", "error": str(exc)}
    content = json.dumps(result, indent=2, ensure_ascii=False) + "\n"
    print(content, end="")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(content, encoding="utf-8")
    return 0 if result["status"] == "pass" else 2


if __name__ == "__main__":
    raise SystemExit(main())
