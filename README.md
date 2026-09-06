# 昇迁智证：昇腾自动迁移与物流异常取证

## 队员入口

准备加入复赛开发的队员，先阅读[团队协作快速开始](./TEAM_QUICKSTART.md)，再从[复赛任务分工与看板](./复赛/复赛任务分工与看板.md)认领任务。最短克隆命令：

```bash
git clone https://github.com/Tuom24/Huawei-ShengTeng-game.git
cd Huawei-ShengTeng-game
```

官方云平台上的单 NPU 100 步精度对齐已经通过。当前先冻结并下载环境、日志、报告、checkpoint 和推理证据，完成队内独立复核与官方规则确认；之后再开始正式性能优化。物流工程和 Adapter 接口设计可以并行。

本项目由两部分组成：以 Qwen3.5-0.8B 为首个端到端验证样板的昇腾迁移工作流，以及物流包裹异常取证烟测。当前代码支持模型静态扫描、运行配置生成、官方数据验收、训练日志分析、迁移包导出和本地 CUDA 视觉推理。

长期目标是构建面向多架构模型的昇腾自动迁移工具，通过插件化模型画像、Model Adapter、权重映射、FSDP 切分、数据模板、算子探针和验收策略复用通用迁移流程，并为模型特有差异生成适配任务。该目标是后续演进方向；当前提交不宣称任意模型零适配迁移。

当前状态（2026-09-01）：

- 本地迁移编排：已完成
- 官方云平台：Ascend910、CANN 9.1.0 与 torch-npu 环境已验证
- NPU 精度：两次单卡、GBS 8、100 步训练均严格通过 `<2%` 门禁
- NPU 性能：已有第 50–100 步安全基线，尚未开始正式优化候选
- 权重闭环：HF→DCP 与初始 DCP→HF 往返推理正常；step-100 checkpoint 可加载但生成质量异常
- 物流应用：原始 HF 已完成 NPU 图像推理，完整多图取证与工单闭环尚未完成

本地 CUDA 结果不会作为 NPU 成绩。参考日志自对齐只用于验证报告程序，不代表团队训练结果。

## 目录

```text
project/MindSpeed-MM/        MindSpeed MM 源码及迁移工具
prompt/精度测试日志.txt        赛方参考日志
dataset/README.md            外部数据放置说明
docs/                        技术说明和第三方署名
```

模型权重、COCO 原始数据、物流原图和运行产物未包含在本包中。

## 快速准备模型和数据

完整步骤、固定版本、SHA-256 和离线拷贝方式见 [模型与数据下载说明](./docs/RESOURCES.md)。最短流程如下：

```bash
python -m pip install -U huggingface_hub
hf download Qwen/Qwen3.5-0.8B --revision 2fc06364715b967f1860aea9cf38778875588b17 --local-dir project/Qwen3.5-0.8B
```

随后从赛方材料或团队内部原始副本取得 `dataset.rar`，解压到仓库根目录，使 `dataset/annotations_slim.json` 和 `dataset/COCO2017/train2017/` 就位。赛题数据和授权物流图片不得重新上传到公开仓库。

## 方案文档

- [团队协作快速开始](./TEAM_QUICKSTART.md)
- [复赛任务分工与看板](./复赛/复赛任务分工与看板.md)
- [复赛阶段实施规划](./复赛/复赛阶段实施规划.md)
- [复赛要求与验收矩阵](./复赛/复赛要求与验收矩阵.md)
- [云平台进度备份与恢复](./复赛/云平台进度备份与恢复.md)
- [选定方案：昇迁智证](./初赛/选定方案-昇迁智证.md)
- [自动迁移 NPU Skill 技术方案](./初赛/自动迁移NPU-Skill技术方案.md)
- [物流包裹异常取证数据集方案](./初赛/物流包裹异常取证-数据集方案.md)
- [初赛 Demo 展示方案](./初赛/初赛Demo-展示方案.md)
- [代码提交官方要求核查](./docs/代码提交官方要求核查.md)

## 本地工作台

准备 Python 3.10 或 3.11 环境，并按照 `docs/RESOURCES.md` 放置模型和数据。进入框架目录后启动服务：

```bash
cd project/MindSpeed-MM
tools/migration_workbench/run_workbench.sh --host 127.0.0.1 --port 8765
```

浏览器访问 `http://127.0.0.1:8765/?view=migration`。

Windows PowerShell 可直接执行：

```powershell
cd project/MindSpeed-MM
python tools/migration_workbench/server.py --host 127.0.0.1 --port 8765
```

模型静态扫描、配置生成和报告工具只依赖 Python 标准库。本地视觉烟测还需要 CUDA、PyTorch 2.7.1 和 Transformers 5.2.0。昇腾执行环境需要与赛方平台匹配的 CANN 和 torch-npu。

## 物流取证功能说明

工作台 `04 物流取证` 视图提供两种检测模式，右上角胶囊开关切换，刷新后默认进入批量模式。

### 单包裹-单图检测

输入案件编号与单张包裹图片（本地上传或选用已筛查样例），点击 `运行本地视觉烟测` 后输出结构化证据契约：

- 四步证据流：图片质量（清晰/模糊/遮挡/证据不足）、可见异常、补拍建议、人工确认
- 异常详情：VISIBLE FINDING（可见异常描述）、EVIDENCE LOCATION（证据位置）、推理时延
- 底部 JSON 契约：与后端返回完全一致的原始检测记录

![单包裹-单图检测：上传包裹图片后输出结构化证据契约](docs/assets/single-package-detection.png)

### 批量-多包裹检测

- 批量任务编号自动生成（`BATCH-日期-序号`，可编辑），支持分批追加多张图片，逐张串行推理并实时刷新进度
- 左侧专区：样本列表（缩略图与状态）、损伤样本专区、需补拍样本专区、正常包裹专区、批量任务历史记录（点击恢复为只读任务，可删除或清空）
- 右侧批量汇总看板：任务编号、样本总数、完成/失败数、累计耗时、平均时延；图片质量分布、异常损伤检出、补拍需求三项统计均以饼图加表格联动呈现；失败样本列表与原始 JSON 契约
- 包裹详情页（点击样本卡片进入）：样本头部信息、四步证据流、异常详情、初检补拍建议提示框

![批量-多包裹检测：批量推理完成后看板统计与左侧样本分区实时联动](docs/assets/batch-detection-report.gif)

### 补拍复检分析

仅当初检给出补拍建议时，详情页会出现「补拍复检分析」板块：

1. 点击上传区选择一张补拍照片（整个虚线区域可点击），点击 `运行补拍复检` 执行二次推理
2. 复检结果独立展示：复检图片质量、复检可见异常、复检补拍建议、复检推理耗时、初检复检对比小结
3. 数据隔离：初检结果永久保留，复检结果独立追加存放，支持多次复检（仅最新一次参与统计）
4. 统计联动：复检完成后，看板统计、损伤/补拍/正常专区立即按最新复检结果刷新并持久化到历史记录；复检通过时样本自动移出需补拍专区

### 判定与归档口径

- 正常现象（封箱胶带褶皱/起翘/气泡/反光、印刷字迹、瓦楞纹理、光影亮斑阴影、轻微压痕等）不计入破损
- 损伤判定以过滤后的可见损伤证据为准，与详情页 VISIBLE FINDING 展示保持一致；`package_status` 仅为模型总述，当 visible_findings 全部为正常现象时不判损
- 推理过程零落盘（临时目录自动清理）；批量任务完成后归档到 `project/MindSpeed-MM/workbench_runs/batch_history/<批次编号>/`，含 `record.json`（任务汇总与全部样本初检/复检结果）和 `images/`（样本图片存档，供缩略图接口读取）

## 推理设备适配（Mac MPS / CUDA / NPU）

本地视觉推理的设备由 `tools/migration_demo/inference_smoke.py` 的 `--device` 参数决定，工作台后端 `tools/migration_workbench/server.py` 的 `_infer_local` 函数固定传 `auto`：

```python
# tools/migration_workbench/server.py -> Handler._infer_local
command = [
    "conda", "run", "-n", CUDA_ENV, "python",
    str(MIGRATION_DEMO / "inference_smoke.py"),
    "--device", "auto",
    ...
]
```

`auto` 的选择优先级定义在 `tools/migration_demo/inference_smoke.py` 的 `_select_device` 函数：

| 优先级 | 设备 | 条件 | 精度 |
| --- | --- | --- | --- |
| 1 | `cuda` | NVIDIA GPU 且 PyTorch 为 CUDA 版 | bfloat16 |
| 2 | `npu` | 昇腾 NPU 且已安装 torch_npu | bfloat16 |
| 3 | `mps` | Apple Silicon macOS | float32 |
| 4 | `cpu` | 兜底 | float32 |

切换方式：

- **有 NVIDIA GPU 的机器无需改代码**：`auto` 会自动优先选中 `cuda`。当前开发机为 Mac（无 CUDA），因此自动落到 `mps`
- **显式指定**：把 `server.py` 中 `"--device", "auto"` 改为 `"--device", "cuda"`（或 `"npu"`、`"mps"`、`"cpu"`），工作台所有推理即固定使用该设备；命令行直接运行时用 `--device cuda` 即可
- **切换 conda 环境**：`server.py` 顶部的 `CUDA_ENV = "qwen35-demo"` 写死了推理使用的 conda 环境名，若目标机器的环境名不同需同步修改；该环境需预装与目标设备匹配的 PyTorch（CUDA 版或 arm64 版）与 Transformers 5.2.0
- **环境要求**：CUDA 模式需要安装 CUDA 版 PyTorch 与 Transformers 5.2.0；Mac 模式需要 Apple Silicon（M 系列芯片）与 arm64 版 PyTorch，macOS 会自动启用 MPS 加速，无需额外配置

## 命令行

检查迁移资产：

```bash
tools/migration_demo/run_demo.sh check \
  --model ../Qwen3.5-0.8B \
  --dataset ../../dataset/annotations_slim.json \
  --dcp ../Qwen3.5-0.8B-dcp
```

只生成迁移计划，不执行训练：

```bash
tools/migration_demo/run_demo.sh all \
  --model ../Qwen3.5-0.8B \
  --dataset ../../dataset/annotations_slim.json \
  --dcp ../Qwen3.5-0.8B-dcp \
  --reference ../../prompt/精度测试日志.txt
```

`--execute` 仅用于已经配置好 CANN、torch-npu 和 NPU 设备的环境。

## 测试

```bash
cd project/MindSpeed-MM
python -m unittest discover -s tools/migration_demo/tests -v
python -m py_compile tools/migration_workbench/server.py tools/migration_demo/*.py
node --check tools/migration_workbench/static/app.js
```

未放置官方数据时，数据完整性用例会跳过，其余离线测试仍可运行。

## 许可

MindSpeed MM 的许可证和第三方软件声明位于 `project/MindSpeed-MM/`。物流数据署名及使用边界见 `docs/ATTRIBUTION.md`。
