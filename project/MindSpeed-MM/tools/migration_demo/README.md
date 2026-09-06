# Qwen3.5 Migration Demo

This directory turns the initial-round migration into a reproducible workflow without changing MindSpeed MM's loss or logging code.

The browser-facing version is in `tools/migration_workbench/`. It uses this directory as its local backend and is the recommended presentation entry point while Ascend hardware is unavailable.

## Scope

- Registers the Transformers 5.2.0 `Qwen3_5ForConditionalGeneration` class with the plugin-style FSDP2 `ModelHub`.
- Checks the Ascend runtime, pinned Python packages, model/data/checkpoint assets, and competition invariants.
- Validates the competition JSON structure and every referenced image before training.
- Generates a runtime YAML by changing paths only.
- Produces deterministic weight-conversion and 100-step training commands.
- Provides a text or image inference smoke-test entry point that uses CUDA locally and Ascend NPU on the competition platform.
- Parses all training iterations, compares loss and grad norm against the reference, and averages performance over steps 50-100 inclusive.

The CLI remains focused on migration and acceptance. The browser workbench also runs real local CUDA inference with Qwen3.5-0.8B and an allowlisted, authorized parcel image. Every local result is marked `local_cuda_smoke_test` and `npu_verified=false`; it is not an NPU result or an application-accuracy claim.

## NPU Execution Runtime

- Python 3.10 or 3.11
- CANN environment sourced before invocation
- `torch==2.7.1` and matching `torch-npu`
- `transformers==5.2.0`
- `accelerate==1.2.0`
- `triton-ascend==3.2.0`
- Qwen3.5-0.8B Hugging Face weights
- competition COCO JSON/images and a writable DCP output path or existing DCP checkpoint

## Usage

Start the local workbench:

```bash
tools/migration_workbench/run_workbench.sh --host 127.0.0.1 --port 8765
```

Open `http://127.0.0.1:8765`. The workbench exposes model scanning, dataset acceptance, config generation, report generation, migration bundle export, and local CUDA logistics inference with an explicit NPU-pending state.

The current competition presentation and recording instructions are maintained in:

- `../../../../初赛/自动迁移NPU-Skill技术方案.md`
- `../../../../初赛/初赛Demo-展示方案.md`
- `../../../../初赛/初赛Demo-录制指南.md`
- `../../../../初赛/物流包裹异常取证-数据集方案.md`

Run an environment check:

```bash
tools/migration_demo/run_demo.sh check \
  --model /path/to/Qwen3.5-0.8B \
  --dataset /path/to/annotations_slim.json \
  --dcp /path/to/Qwen3.5-0.8B-dcp
```

Preview the complete workflow without running conversion or training:

```bash
tools/migration_demo/run_demo.sh all \
  --model /path/to/Qwen3.5-0.8B \
  --dataset /path/to/annotations_slim.json \
  --dcp /path/to/Qwen3.5-0.8B-dcp \
  --reference ../../prompt/精度测试日志.txt
```

Add `--execute` only inside a prepared Ascend runtime. Use `--skip-convert` when the DCP checkpoint already exists, or `--skip-inference` when validating training only. Each run writes a manifest, generated YAML, preflight result, model scan, raw log, competition report, and inference result under `migration_demo_outputs/`.

Generate a report from an existing NPU log:

```bash
tools/migration_demo/run_demo.sh report \
  --log /path/to/npu_train.log \
  --reference ../../prompt/精度测试日志.txt \
  --output migration_demo_outputs/report
```

Preview an image inference smoke test, then add `--execute` on the NPU host:

```bash
tools/migration_demo/run_demo.sh infer \
  --model /path/to/Qwen3.5-0.8B \
  --image /path/to/parcel.jpg \
  --prompt "判断包裹是否有明显破损，并指出证据位置。"
```

For a local CUDA smoke test, run the inference script in the prepared Python environment:

```bash
conda run -n qwen35-demo python tools/migration_demo/inference_smoke.py \
  --device cuda \
  --model ../Qwen3.5-0.8B \
  --image ../../dataset/COCO2017/train2017/000000394640.jpg \
  --prompt "请客观描述图片中的可见内容。"
```

Run dependency-free offline tests:

```bash
python3 -m unittest discover -s tools/migration_demo/tests -v
```

The competition cloud platform is now available. Run preflight there before conversion or training; local CUDA results remain separate from NPU evidence. The report command writes JSON and Markdown summaries plus a 100-row precision CSV when a reference log is supplied. Only a report with every aligned loss and grad-norm error strictly below 2% may advance to performance optimization.
