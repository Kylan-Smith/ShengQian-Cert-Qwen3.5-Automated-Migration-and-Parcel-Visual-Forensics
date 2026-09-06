# 自动迁移 NPU Skill 技术方案

> 项目：昇迁智证  
> 版本：2026-07-26  
> 当前目标：以 Qwen3.5-0.8B 完成从 Hugging Face 权重到 MindSpeed-MM FSDP2 昇腾训练、精度对齐、性能统计和视觉推理的首个端到端验证样板  
> 长期目标：构建面向多架构模型的昇腾自动迁移工具  
> 当前状态：离线迁移编排和 CUDA 应用烟测已完成；真实 NPU 分支等待赛方平台开放

## 一、目标与边界

### 1. Skill 目标

自动迁移 NPU Skill 面向 AI 平台工程师，把容易出错的人工迁移步骤变成带门禁、证据和失败诊断的可重复流程：

```text
模型与赛题输入
  -> 环境/资产发现
  -> 模型结构与插件检查
  -> 竞赛不变量冻结
  -> HF 权重转 DCP
  -> FSDP2 单 NPU 100 步训练
  -> GPU/NPU 精度对齐
  -> 第 50-100 步性能统计
  -> 原始 HF 权重 NPU 视觉兼容烟测
  -> 第 100 步训练检查点 NPU 推理
  -> 可复现迁移证据包
```

Skill 的价值不是“生成一段迁移建议”，而是对每个阶段给出机器可检查的输入、命令、状态、产物和验收结论，并在前置条件不满足时停止执行。

### 2. 当前支持范围

| 维度 | 当前范围 |
|---|---|
| 模型 | Qwen3.5-0.8B，`Qwen3_5ForConditionalGeneration` |
| 框架 | MindSpeed-MM 的非 Megatron FSDP2 路线 |
| 模型实现 | 竞赛固定的 `transformers==5.2.0` |
| 权重输入 | Hugging Face `safetensors` 目录 |
| 训练权重 | PyTorch Distributed Checkpoint（DCP） |
| 数据 | 赛题指定的 2000 条多模态 JSON/COCO 图片；配置按赛方基线最多取 1000 条 |
| 并行规模 | 初赛配置固定单 NPU，避免改变 global batch size 8 |
| 精度验收 | 1-100 步逐步比较 `loss`、`grad norm`，每项相对绝对误差严格小于 2% |
| 性能验收 | 第 50-100 步，包含首尾共 51 步的平均单步耗时 |
| 推理 | 本地 CUDA 应用烟测已通过；原始 HF 权重 NPU 兼容烟测和第 100 步训练检查点 NPU 推理均待平台 |

当前不是“任意 Hugging Face 模型一键迁移器”。新增模型必须先提供明确的模型类注册、FSDP 切分、数据模板、权重映射和推理适配。初赛对外表述应为“以 Qwen3.5-0.8B 为首个验证样板、面向多架构演进的昇腾自动迁移 Skill”。

### 3. 明确不做

- 不自动修改赛方 loss、日志、global batch size 或训练步数以换取通过。
- 不在精度通过前进行性能结论对比。
- 不把静态结构扫描称为真实 NPU 算子兼容性验证。
- 不把生成的命令称为已经执行成功。
- 不把本地 CUDA 推理结果计入 NPU 验收。
- 不把“原始 HF 权重能在 NPU 推理”表述为“100 步训练产物已完成推理”。
- 不默认支持 Qwen3.5 MoE、大参数版本或任意第三方 remote code。

### 4. 长期产品目标

长期形态不是把模型名称写进更多条件分支，而是把迁移拆成可组合、可版本化和可验收的通用能力。模型接入后先生成架构画像，再由适配器注册表选择 Model Adapter；若没有匹配项，则输出缺失能力、风险算子和验证用例清单，进入适配开发流程，不自动执行未知路径。

多架构能力的完成标准是：至少覆盖结构不同的稠密语言模型、视觉语言模型和 MoE 模型；每种架构均能复用统一的发现、规划、执行、诊断和证据协议；模型特有代码被限制在适配器内；任何迁移成功结论都绑定该模型、框架版本、设备环境和验收证据。

## 二、Qwen3.5-0.8B 技术画像

Skill 从本地 `config.json` 提取并冻结以下模型画像：

| 项目 | 当前模型值 | 迁移影响 |
|---|---:|---|
| 文本隐藏维度 | 1024 | 决定语言层参数与通信规模 |
| 文本层数 | 24 | FSDP 和重计算按层匹配 |
| 注意力类型 | 18 层 linear attention + 6 层 full attention | NPU 必须分别验证线性注意力和全注意力执行路径 |
| full attention 周期 | 每 4 层 1 次 | 算子探针需覆盖两类 block |
| 视觉层数 | 12 | `model.visual.blocks.{*}` 独立切分和重计算 |
| 视觉隐藏维度 | 768，输出 1024 | 视觉编码到语言侧投影必须做图像前向验证 |
| 参数精度 | BF16 | FSDP 参数 BF16、规约 FP32 |
| MTP | 1 层 | `mtp` 纳入 FSDP 计划和权重键检查 |
| 词嵌入 | `tie_word_embeddings=true` | 转换后需核验共享权重语义和键集合 |
| 最大位置 | 262144 | 初赛训练实际由 `cutoff_len=1024` 限制，不按最大长度压测 |

本地 CUDA 会在缺少 FLA 和 `causal-conv1d` 扩展时回退到标准 PyTorch 实现。NPU 环境不能安装 CUDA 专用扩展；应优先验证 Transformers 的 PyTorch 回退能否被 `torch-npu` 正确执行，再评估昇腾兼容的融合实现。回退可运行不代表性能可接受。

## 三、总体架构

### 1. 控制面

控制面不直接修改训练框架核心逻辑，负责：

- 接收模型、数据、参考日志、基础配置和输出目录。
- 构建模型画像与兼容性清单。
- 冻结竞赛不变量并生成路径化 runtime YAML。
- 生成转换、训练、报告和推理命令。
- 按门禁决定继续、停止或进入诊断。
- 汇总环境、命令、哈希、日志和报告到单次运行目录。

现有实现位于 `tools/migration_demo/`，浏览器控制面位于 `tools/migration_workbench/`。

### 2. 执行面

执行面运行真实框架命令：

- `checkpoint/convert_cli.py`：HF → DCP。
- `mindspeed_mm/fsdp/train/trainer.py`：FSDP2 训练。
- `tools/migration_demo/inference_smoke.py`：文本/图片推理烟测。
- CANN、`torch-npu`、HCCL 和 NPU 驱动：真实硬件运行时。

控制面默认 dry-run。当前 `all --execute` 会在前置检查失败时拒绝启动 NPU 工作；独立的 `convert/train/infer --execute` 子命令尚未接入统一状态机门禁，正式 Skill 必须通过受控入口调用，不能把这些底层子命令直接暴露为自动执行接口。

当前控制面和执行面运行在同一主机，不包含 SSH 或平台 API 远程调度。实际使用有两种部署方式：直接在赛方 NPU 主机运行同一 Skill；或在本地导出迁移包，人工传到 NPU 主机后由 runner 执行。远程作业提交属于后续扩展，不能在当前 Demo 中宣称已经实现。

### 3. 证据面

每次运行使用独立目录，至少保存：

```text
run_YYYYMMDD_HHMMSS/
  manifest.json
  preflight.json
  model_scan.json
  model_scan.md
  qwen3_5_runtime.yaml
  conversion_report.json       # 平台阶段补充
  train.log
  competition_report.json
  competition_report.md
  inference_hf_runtime.json
  inference_trained_checkpoint.json  # 训练产物推理闭环补充
  environment.json             # 平台阶段补充
  failure.json                 # 失败时生成
```

原始模型和数据不复制进证据包。manifest 只记录路径、哈希、版本、命令和产物摘要。

### 4. 面向多架构的演进架构

长期工具在现有控制面、执行面和证据面之间增加模型适配层：

```text
模型目录/仓库
  -> 架构发现与分类
  -> Adapter Registry 匹配
  -> Model Adapter 生成迁移计划
  -> 通用执行器按状态机运行
  -> 模型专属探针 + 通用验收门禁
  -> 版本化证据包与适配器回归样例
```

| 能力模块 | 通用职责 | 模型特有输出 |
|---|---|---|
| 架构发现 | 解析 config、模型类、参数树、forward 签名和自定义代码依赖 | 架构族、模态、稠密/MoE、风险模块和置信度 |
| Adapter Registry | 按架构、框架版本和目标后端选择适配器 | 精确匹配、兼容匹配或 `ADAPTER_REQUIRED` |
| Model Adapter | 提供模型构建、输入样例、模块语义和推理入口 | 注册代码、依赖约束和最小烟测 |
| 权重映射 | 统一描述 HF、DCP 与目标实现之间的键和张量变换 | rename、reshape、permute、分片及共享权重规则 |
| 并行策略 | 生成 FSDP 切分、重计算和精度策略并检查命中 | block 边界、忽略模块、混合精度例外和显存预算 |
| 数据契约 | 把原始样本映射为模型 processor/template 所需输入 | 文本、图像、视频或音频字段与 collator |
| 算子探针 | 从模型图和风险清单生成最小前向/反向用例 | 动态 shape、dtype、fallback 与替代实现检查 |
| 验收策略 | 统一精度、性能、推理、产物和证据状态 | 模型专属容差、任务指标及必测样例 |

适配器包含声明式 manifest 和少量模型专属实现，至少声明 `model_family`、支持的 Transformers/MindSpeed MM 版本、权重规则、FSDP/重计算规则、数据模板、算子探针与验收策略。通用执行器只消费这一契约，不通过猜测修改训练代码。

未知模型的输出是 `adapter_gap.json`：列出已识别架构、可复用模块、缺失适配项、风险算子、建议测试和证据要求。该文件既是开发任务清单，也是新增适配器的验收入口；生成清单不等于模型已经支持。

## 四、Skill 能力接口

### 1. 用户意图

| 意图 | 对应动作 | 现有命令 |
|---|---|---|
| 检查能否迁移 | 环境、模型、数据、DCP 和赛题参数预检 | `check` |
| 理解模型 | 解析 HF 架构、插件和 FSDP/重计算计划 | `scan` |
| 生成迁移方案 | 只替换路径并生成 runtime YAML | `prepare` |
| 转换权重 | 生成或执行 HF → DCP | `convert` |
| 启动训练 | 注入运行环境并启动固定 100 步 `torchrun` | `train` |
| 验收精度性能 | 解析候选日志并与参考日志对齐 | `report` |
| 验证推理 | 执行文本或图片烟测 | `infer` |
| 执行完整流程 | 串联准备、预检、扫描、转换、训练、报告和推理 | `all` |

### 2. 迁移请求契约

规划中的结构化请求如下；当前 CLI 已覆盖核心字段，尚未提供统一 JSON 请求入口：

```json
{
  "request_id": "MIG-20260725-001",
  "model": {
    "family": "qwen3_5",
    "hf_path": "/path/to/Qwen3.5-0.8B",
    "expected_architecture": "Qwen3_5ForConditionalGeneration"
  },
  "dataset": {
    "path": "/path/to/annotations_slim.json",
    "purpose": "competition_alignment"
  },
  "runtime": {
    "target": "ascend_npu",
    "nproc_per_node": 1,
    "master_port": 6000
  },
  "acceptance": {
    "train_steps": 100,
    "global_batch_size": 8,
    "precision_threshold_percent": 2.0,
    "performance_window": [50, 100]
  },
  "execute": false
}
```

### 3. 状态响应契约

```json
{
  "request_id": "MIG-20260725-001",
  "state": "PLAN_READY",
  "current_gate": "NPU_PREFLIGHT",
  "verified": {
    "static_scan": true,
    "dataset": true,
    "npu_training": false,
    "npu_hf_inference": false,
    "trained_checkpoint_inference": false
  },
  "blockers": [
    "torch-npu is unavailable",
    "CANN environment is not sourced",
    "npu-smi is unavailable"
  ],
  "artifacts": {
    "runtime_config": "/path/to/qwen3_5_runtime.yaml",
    "manifest": "/path/to/manifest.json"
  },
  "next_action": "Run the exported bundle on the competition NPU host"
}
```

所有结果必须分别标记 `generated`、`executed` 和 `verified`，避免把已生成命令、已启动进程和已通过验收混为同一状态。

### 4. Agent 工具层

完整 Skill 在现有 CLI 之上提供六个窄接口。资产检查和计划生成可直接封装；执行、验收、诊断和证据导出仍需补充统一契约与状态机约束：

| Tool | 关键输入 | 输出 | 权限与状态 |
|---|---|---|---|
| `inspect_migration_assets` | 模型、数据、配置、DCP 路径 | 环境/资产检查、模型画像、blocker | 只读，可随时调用 |
| `build_migration_plan` | 已通过的资产结果、目标设备 | runtime YAML、命令、manifest | 只写单次运行目录，不执行 NPU |
| `execute_migration_stage` | `request_id`、阶段、显式执行许可 | 退出码、日志、产物 | 仅允许执行状态机的下一合法阶段 |
| `evaluate_migration_run` | 候选日志、参考日志、环境 | 精度/性能报告、是否通过 | 只读分析；缺步时不得给通过结论 |
| `diagnose_migration_failure` | 失败阶段、日志、配置差异 | 错误码、首个异常、建议动作 | 不自动修改赛题不变量 |
| `export_migration_evidence` | 已完成的运行目录 | 脱敏证据包和清单 | 排除模型权重和原始数据 |

`execute_migration_stage` 不接受任意 shell 字符串，只接受枚举阶段并由后端构造参数数组。这样既保留自动执行能力，也避免 Agent 将自然语言直接拼接为高权限命令。

### 5. Agent 决策策略

用户只需表达目标，例如“把这个 Qwen3.5 模型迁移到昇腾并检查精度”。Agent 按以下策略工作：

1. 从对话和默认工作区收集模型、数据、配置、参考日志和目标设备；缺少非危险信息时先执行只读发现。
2. 识别本机没有 NPU 时，只生成迁移计划和证据包，不尝试用 CUDA 结果替代。
3. 发现模型不是当前支持的 Qwen3.5-0.8B 时，完成只读架构发现并返回 `adapter_gap.json` 所需的插件、权重映射、并行策略、数据模板、算子探针和验收项，不套用现有成功结论。
4. 环境与资产通过后生成计划，向用户明确“尚未执行”。
5. 只有收到显式执行许可且状态机允许时，才执行当前阶段；转换、训练和推理分别留痕。
6. 任一阶段失败后先诊断，不自动改变 loss、GBS、训练步数或数据顺序重试。
7. 精度门禁未通过时，不进入性能优化推荐。
8. 结束时用自然语言总结结论，同时返回机器可读状态和证据路径。

### 6. 典型对话结果

当前无 NPU 主机上的合理响应应类似：

```text
已识别 Qwen3.5-0.8B，模型插件、FSDP2 计划、官方数据和竞赛不变量通过。
已生成 HF→DCP、单 NPU 100 步训练和推理命令。
由于 CANN、torch-npu 和 NPU 设备不可用，状态停在 PLAN_READY，未执行转换与训练。
下一步：将迁移证据包放到赛方 NPU 主机，先运行环境预检和算子探针。
```

这类响应比笼统的“迁移失败”更可操作，也避免错误声称已经完成 NPU 迁移。

## 五、迁移状态机与门禁

```text
NEW
 -> ASSETS_DISCOVERED
 -> STATIC_SCAN_PASS
 -> PLAN_READY
 -> NPU_PREFLIGHT_PASS
 -> DCP_READY
 -> TRAIN_100_PASS
 -> PRECISION_PASS
 -> PERFORMANCE_RECORDED
 -> NPU_INFERENCE_PASS
 -> TRAINED_CHECKPOINT_INFERENCE_PASS
 -> COMPLETE

任一阶段 -> BLOCKED 或 FAILED -> DIAGNOSED -> 从最近可恢复阶段重试
```

| 门禁 | 通过条件 | 失败时行为 | 当前状态 |
|---|---|---|---|
| 资产门禁 | 模型配置和权重、数据、基础配置、参考日志存在 | 列出缺失路径，不生成执行命令 | 模型、数据和配置已通过；参考日志由 `report/all` 接口读取，尚未纳入统一 `preflight` |
| 模型门禁 | 架构为 Qwen3.5、插件已注册、FSDP 列表可解析 | 停止并要求适配插件 | 已通过静态检查 |
| 数据门禁 | 2000 样本结构合法、2000 图片引用存在 | 输出样本索引和缺失路径 | 已通过 |
| 配置门禁 | 100 步、GBS 8、raw loss、逐步日志未改变 | 拒绝生成 runtime YAML | 已通过 |
| NPU 环境门禁 | Python/CANN/PyTorch/torch-npu/Transformers/Accelerate/Triton 版本匹配 | 标记 BLOCKED，不尝试训练 | 待平台 |
| 转换门禁 | DCP 非空且权重键、形状、dtype、抽样数值核验通过 | 删除不了原产物；写失败报告后停止 | 目录非空检查已实现，深度核验待补 |
| 训练门禁 | 正常完成 1-100 步且 GBS/LR/样本数符合基线 | 保存日志并进入诊断，不进入性能结论 | 待平台 |
| 精度门禁 | 每个对齐值相对绝对误差 `<2%` | 禁止宣称优化成功，先定位首个偏差步 | 报告器已实现，真实数据待平台 |
| 性能门禁 | 50-100 共 51 步完整且精度门禁通过 | 不生成可比较性能结论 | 统计器已实现，真实数据待平台 |
| 原始 HF NPU 推理门禁 | 原始 HF 权重在 NPU 接受文本和图片并返回非空结果 | 记录模型、设备和错误类型 | 本地 CUDA 已通过，NPU 待平台 |
| 训练产物推理门禁 | 第 100 步 DCP 可加载并完成图文推理 | 区分保存、导出、加载或推理失败 | 尚未实现 |

当前总体状态是 `PLAN_READY`；本地 CUDA 应用烟测属于旁路证据，不能把主状态推进到 `NPU_INFERENCE_PASS`。只有第 100 步训练产物完成推理后，才可进入 `TRAINED_CHECKPOINT_INFERENCE_PASS`。

## 六、模型接入与 FSDP2 设计

### 1. 插件注册

`mindspeed_mm/fsdp/models/qwen3_5/__init__.py` 将 Transformers 5.2.0 的 `Qwen3_5ForConditionalGeneration` 注册为 `model_id=qwen3_5`。训练配置通过 plugin 列表导入模型和 Hugging Face 数据插件，再由 `ModelHub`：

1. 从 HF 目录加载 `AutoConfig`。
2. 根据 `model_id` 从注册表取得模型类。
3. 使用 meta device 初始化空模型，降低构建阶段内存峰值。
4. 由训练引擎从 DCP 加载权重。

当前插件是“已知模型适配器”，不负责自动生成新模型实现。Skill 的静态扫描应验证注册项、Transformers 类名和配置架构三者一致。

### 2. FSDP 切分

当前 `fsdp_plan.apply_modules`：

```text
model.visual
model.visual.blocks.{*}
model.language_model
model.language_model.embed_tokens
model.language_model.layers.{*}
lm_head
mtp
```

设计意图：视觉塔和语言塔形成顶层边界，具体 block 按层分片；嵌入、输出头和 MTP 显式纳入，避免大参数落在根模块而未按计划管理。

参数使用 BF16，梯度规约使用 FP32。平台执行后必须从日志或运行时摘要确认实际 FSDP 匹配数量，静态列表存在并不等于所有表达式均命中。

### 3. 激活重计算

当前只对以下计算密集 block 开启重计算：

```text
model.visual.blocks.{*}
model.language_model.layers.{*}
```

重计算用于降低激活显存，代价是额外前向计算。它属于性能/内存权衡项，但初始精度基线必须与赛方参考配置保持一致；不能为了速度直接关闭后再与原参考日志比较。

### 4. 单 NPU 约束

当前公式为：

```text
micro_batch_size(1) * gradient_accumulation_steps(8) * data_parallel_size(1) = global_batch_size(8)
```

因此初赛执行器默认且应限制 `nproc_per_node=1`。直接把进程数改为 2 或 8 可能扩大数据并行规模并破坏 GBS 8。若后续必须多卡，需要先确认框架并行组含义，再在赛题允许范围内重新计算梯度累积并建立新的 GPU/NPU共同基线；不能只修改启动参数。

## 七、数据与训练等价性

### 1. 数据契约

赛题 JSON 每条样本必须具有非空 `images` 和 `messages`；消息必须包含字符串 `role/content`，图片路径必须位于数据根目录且真实存在。当前核验结果：

- 2000 条样本。
- 2000 个图片引用。
- 缺失图片 0。
- 结构异常 0。
- 同时包含 user 和 assistant 消息。

训练配置的 `max_samples=1000`、`shuffle=false`、`drop_last=true`、`cutoff_len=1024` 和图像像素上下限属于基线的一部分。Skill 需要记录训练实际选取的样本 ID 或数据指纹，避免 GPU/NPU 因数据顺序不同出现伪精度偏差。

### 2. 固定训练参数

| 参数 | 固定值 |
|---|---:|
| `micro_batch_size` | 1 |
| `gradient_accumulation_steps` | 8 |
| `train_iters` | 100 |
| `seed` | 42 |
| `lr` | 1e-5 |
| `lr_decay_style` | cosine |
| `lr_warmup_ratio` | 0.1 |
| `weight_decay` | 0 |
| `clip_grad` | 0.0 |
| `optimizer` | adamw，fused |
| `loss_type` | raw/default，不注入替代 loss |
| `log_interval` | 1 |

路径字段可以替换；影响训练数学语义、样本顺序和日志口径的字段默认禁止自动修改。

当前 `config_tools.py` 使用唯一匹配的标量检查实现零依赖离线校验，适合 Demo，但不是完整 YAML 语义比较。平台执行前应使用框架实际配置解析结果生成规范化 JSON，并对基础配置和 runtime 配置做 allowlist diff：除模型、数据、DCP 输入和运行输出路径外，出现其他差异即阻断。

## 八、权重转换与核验

### 1. 当前转换路径

Qwen3.5-0.8B 是稠密模型，当前使用 `GenericDCPConverter hf_to_dcp` 将 HF 权重按原键名写入 DCP。仓库同时提供 `Qwen35Converter`，它额外处理 MoE expert 权重 reshape/permute；0.8B 不包含该类 expert 参数，当前主流程不启用这段专用逻辑。

如果未来切换 Qwen3.5 MoE 版本，必须显式选择专用转换器并建立双向转换测试，不能沿用 0.8B 的通用映射结论。

### 2. 转换后验收

当前工具只检查 DCP 目录是否非空，平台开放前后应补充：

1. HF 与 DCP 参数键集合差异。
2. 每个参数的 shape、dtype 和元素数量。
3. 总参数量和总字节数。
4. `embed_tokens/lm_head` 的共享权重语义。
5. 视觉塔、线性注意力、全注意力、MLP、MTP 各抽取至少一个张量，记录均值、标准差、最小值、最大值和有限值比例。
6. DCP 加载后的单批前向 loss 与 HF 基线对比。
7. 可选 DCP → HF 回转后抽样张量哈希对比。

仅凭文件存在或目录非空不能证明权重转换正确。

### 3. 训练后权重闭环

当前基础配置设置了 `save_interval=100`，但只配置 `training.load`，`training.save` 仍为注释状态；当前 `infer` 命令也读取原始 HF 模型目录。因此现有推理入口只能证明“原始模型在目标设备的运行兼容性”，不能证明第 100 步训练产物可部署。

完整闭环需要：

1. 在 runtime YAML 中增加独立的 DCP 保存目录，并将其列为允许变化的路径字段。
2. 第 100 步保存模型 DCP；优化器和 RNG 可按赛题需要继续不保存。
3. 核验保存检查点的参数键、shape、dtype 和来源 step。
4. 二选一实现推理：训练框架原生加载 DCP；或使用 `GenericDCPConverter dcp_to_hf` 导出 HF 目录后推理。
5. 导出 HF 时复制原始 processor/tokenizer/config 资产，并核验模型权重来自训练后 DCP。
6. 分别保存“原始 HF NPU 兼容烟测”和“训练后检查点 NPU 推理”结果，不复用文件名。

若赛题只要求独立推理正常运行，第一类烟测可作为最低验收；项目自身的完整迁移定义仍以训练后检查点推理通过为准。

## 九、NPU 环境与算子验证

### 1. 运行时要求

- Python 3.10 或 3.11。
- 赛方指定 CANN，并正确 source 环境。
- `torch==2.7.1` 与匹配的 `torch-npu`。
- `transformers==5.2.0`、`accelerate==1.2.0`、`triton-ascend==3.2.0`。
- `torchrun`、`npu-smi`、可写 DCP/日志目录。

版本必须写入 `environment.json`，不能只记录“已安装”。同时保存 NPU 型号、驱动、固件、CANN、操作系统、CPU、内存和可用磁盘。

### 2. 当前环境变量

| 变量 | 用途 | 管理原则 |
|---|---|---|
| `NON_MEGATRON=true` | 选择 FSDP 路线 | 固定 |
| `MULTI_STREAM_MEMORY_REUSE=2` | 多流内存复用 | 作为基线记录，变更后重跑精度 |
| `TASK_QUEUE_ENABLE=2` | 任务下发队列 | 性能变量，单变量 A/B |
| `ASCEND_LAUNCH_BLOCKING=0` | 异步执行 | 调试错误时临时设 1，不用于正式性能 |
| `ACLNN_CACHE_LIMIT=100000` | ACLNN 缓存上限 | 记录实际值 |
| `CPU_AFFINITY_CONF=1` | CPU 亲和配置 | 记录宿主拓扑 |
| `PYTORCH_NPU_ALLOC_CONF=expandable_segments:True` | 降低显存碎片 | 内存变量，变更后重测 |

### 3. 算子探针顺序

静态扫描之后、完整训练之前执行最小探针：

1. 纯文本单 batch 前向。
2. 图文单 batch 前向。
3. loss backward。
4. optimizer step 和 zero grad。
5. 线性注意力 block 前后向。
6. 全注意力 block 前后向。
7. 视觉 block 前后向。
8. MTP 分支是否参与当前 loss；若不参与也要确认权重加载无缺失。

每个探针记录输入 shape、dtype、设备、耗时、峰值显存和完整异常。发现 CPU fallback 时必须标记，不得把含 CPU 回退的结果作为 NPU 性能成绩。

## 十、精度对齐闭环

### 1. 计算口径

对于每个训练步和指标：

```text
relative_absolute_error(%) = abs(npu - gpu) / abs(gpu) * 100
```

GPU 参考值为 0 时，NPU 同为 0 才记为 0，否则判失败。当前报告器要求：

- 候选日志完整包含 1-100 步。
- 每步 GBS 和学习率与参考一致。
- 每个 `loss` 误差严格 `<2%`。
- 每个 `grad norm` 误差严格 `<2%`。
- 任一值等于 2% 也判失败。

### 2. 偏差诊断顺序

出现偏差时按成本从低到高定位：

1. 对比首个失败步，不先看 100 步最终值。
2. 核对 batch 样本 ID、图片预处理尺寸、token 数和 label mask。
3. 核对初始权重键、shape、dtype 和抽样统计。
4. 核对 seed、学习率、GBS、梯度累积和 optimizer 配置。
5. 比较失败步之前的 forward loss；区分前向偏差和 backward/optimizer 偏差。
6. 针对 linear attention、full attention、视觉塔逐模块挂钩采样中间张量。
7. 检查 BF16、FP32 reduction、融合优化器和异步执行差异。
8. 关闭单个性能开关复现，禁止一次修改多个变量。

诊断输出应包含首个失败步、失败指标、最大误差、相关配置差异和下一条可执行建议，而不仅是“精度不通过”。

## 十一、性能优化闭环

### 1. 准入条件

只有基础 NPU 运行的精度门禁通过后，才建立性能基线。所有优化候选都必须重新跑 100 步并再次通过精度门禁。

### 2. 统计口径

- 只统计第 50-100 步，共 51 步。
- 平均单步耗时来自框架原生日志。
- 吞吐为 `GBS * 1000 / average_elapsed_ms`。
- 同时报告峰值 NPU 显存、是否 OOM、是否出现 CPU fallback。
- 对比实验固定模型、数据顺序、进程数、GBS、日志口径和宿主机负载。

相对 GPU 参考的指标应显式计算：

```text
speedup = gpu_average_elapsed_ms / npu_average_elapsed_ms
latency_reduction(%) = (gpu_average_elapsed_ms - npu_average_elapsed_ms)
                       / gpu_average_elapsed_ms * 100
```

当前报告器已计算候选平均耗时和吞吐，但尚未输出 GPU/NPU 加速比；最终报告需补充该字段，并明确 GPU/NPU 硬件型号和软件环境，避免只给百分比不提供基线。

### 3. 优化优先级

| 顺序 | 优化项 | 目的 | 风险 |
|---:|---|---|---|
| 1 | 数据加载 worker、pin memory、缓存预处理 | 降低输入等待 | 可能改变数据时序，需核对样本顺序 |
| 2 | task queue、异步下发、CPU affinity | 降低 host/device 空闲 | 调试难度提高 |
| 3 | allocator 与多流内存复用 | 降低碎片和峰值 | 可能影响稳定性 |
| 4 | FSDP 切分边界 | 平衡通信、峰值内存和计算 | 可能改变执行与规约顺序 |
| 5 | 激活重计算范围 | 内存换计算 | 直接影响耗时 |
| 6 | 昇腾兼容融合算子 | 提升 attention/MLP 热点 | 精度和兼容风险最高 |

每轮只改变一个主要变量，输出基线值、候选值、变化百分比、精度结论和环境差异。失败实验也保留记录，避免重复试错。

## 十二、失败分类与恢复

| 错误码 | 类型 | 例子 | 恢复点 |
|---|---|---|---|
| `ENV_MISSING` | 环境 | CANN 未 source、`torch-npu` 缺失 | NPU 预检 |
| `VERSION_MISMATCH` | 版本 | torch 与 torch-npu 不匹配 | NPU 预检 |
| `ASSET_INVALID` | 资产 | 权重缺失、JSON 图片断链 | 资产发现 |
| `PLUGIN_MISMATCH` | 模型接入 | model_id 未注册、类名不一致 | 静态扫描 |
| `CONFIG_DRIFT` | 配置 | 训练步数或 GBS 被改动 | 迁移规划 |
| `CONVERT_INVALID` | 权重 | DCP 缺键、shape 不一致 | 权重转换 |
| `OP_UNSUPPORTED` | 算子 | linear attention NPU 前向失败 | 算子探针 |
| `NPU_OOM` | 内存 | 构建、加载或 backward OOM | 对应探针/训练 |
| `TRAIN_DIVERGED` | 训练 | NaN/Inf、loss 异常 | 最近正常步 |
| `PRECISION_FAIL` | 对齐 | 任一步误差大于等于 2% | 首个失败步 |
| `PERF_INVALID` | 性能 | 50-100 步缺失、CPU fallback | 性能基线 |
| `INFERENCE_FAIL` | 推理 | 空输出、图像处理失败 | 推理烟测 |
| `CHECKPOINT_INFER_FAIL` | 训练产物 | 第 100 步 DCP 无法保存、导出或推理 | 训练检查点 |

失败报告至少包含错误码、阶段、命令、退出码、最后 1000 字符日志、环境摘要、关联产物和建议动作。重试应复用已验证的上游产物，不重复转换或覆盖已有证据。

## 十三、安全性与可复现性

- 默认 dry-run，真实执行必须显式 `--execute`。
- `all --execute` 在 NPU 预检失败时拒绝启动，而不是尝试降级后继续宣称成功；独立执行子命令的统一门禁仍待补充。
- `all` 流程和工作台每次运行使用新目录，不覆盖参考日志和基础配置；独立子命令应由正式 Skill 包装后遵守同一规则。
- runtime YAML 由模板生成，只允许替换模型、数据、DCP 路径。
- 命令使用参数数组构建，不拼接未转义 shell 输入。
- 迁移包不包含原始 COCO、物流数据或模型权重。
- 对日志中的主机路径、用户名和密钥进行提交前检查。
- 记录模型文件哈希、配置哈希、数据 JSON 哈希和代码版本；大文件只保存哈希与清单。
- 所有 `passed` 结论绑定报告文件和运行环境，不能脱离证据单独展示。

## 十四、当前实现与补充任务

### 已实现

- Qwen3.5 模型插件注册和 Transformers 5.2.0 模型类接入。
- HF 模型结构、24 层文本/12 层视觉、FSDP 和重计算列表扫描。
- 赛题 JSON 与全部图片引用验收。
- 路径化 runtime YAML 生成和竞赛不变量校验。
- Generic DCP 转换命令、单 NPU torchrun 命令和环境变量编排。
- 100 步日志解析、严格 `<2%` 精度比较和 50-100 步性能统计。
- dry-run/execute 分离、单次运行 manifest 和报告产物。
- 浏览器工作台与本地 CUDA 图文推理烟测。
- 7 项离线单元测试。

### 平台开放前优先补充

1. 在命令入口强制校验 `nproc_per_node=1`，防止 GBS 漂移。
2. 增加模型、配置、数据和参考日志 SHA-256 manifest。
3. 用框架解析后的规范化配置执行 allowlist diff，替代只依赖文本正则的最终门禁。
4. 增加 HF/DCP 键、shape、dtype、参数量和抽样统计核验。
5. 为失败报告定义统一错误码和 `failure.json`。
6. 报告首个精度失败步及逐步误差 CSV/JSON。
7. 将生成、执行、验证三种状态拆开显示。
8. 增加 GPU/NPU 平均耗时、加速比和延迟下降比例。
9. 为 runtime YAML 生成独立的 `training.save` 路径，保留 `save_interval=100`，并准备 DCP 原生推理或 DCP→HF 回转入口。

### 多架构演进任务

1. 定义 Model Adapter manifest、版本兼容规则和 Adapter Registry，先将现有 Qwen3.5 专属逻辑收敛为首个适配器。
2. 增加参数树、forward 签名、模态、稠密/MoE 和 remote code 依赖发现，生成可审阅的 `adapter_gap.json`。
3. 将权重 rename/reshape/permute、FSDP/重计算和数据模板改为可校验的声明式契约。
4. 选择一个稠密语言模型、一个不同架构的视觉语言模型和一个 MoE 模型作为回归矩阵，逐个完成独立 NPU 门禁。
5. 建立适配器单元测试、微型权重转换测试、算子探针样例和版本化证据包，防止框架升级破坏已支持模型。

### 平台开放后必做

1. 保存完整 NPU 环境快照和 `npu-smi` 输出。
2. 依次执行文本、图文、backward、optimizer 和模块级算子探针。
3. 完成 HF → DCP 深度核验和单 batch 前向对齐。
4. 执行单 NPU 固定 100 步训练。
5. 用真实候选日志完成 GPU/NPU 精度报告。
6. 精度通过后建立性能基线并进行单变量优化。
7. 在同一 NPU 环境完成视觉推理烟测。
8. 保存第 100 步 DCP，并完成训练产物的原生 DCP 或回转 HF 推理。
9. 导出带环境、哈希、命令、日志、报告和两类推理结果的最终证据包。

## 十五、验收定义

自动迁移 NPU Skill 只有同时满足以下条件才能标记 `COMPLETE`：

- 所有必需环境和资产预检通过。
- Qwen3.5 插件、FSDP 和数据契约验证通过。
- HF → DCP 深度核验通过。
- NPU 完整训练 100 步，无缺步、NaN、Inf 或 GBS/LR 漂移。
- 100 个对齐步的 loss 和 grad norm 均严格小于 2%。
- 第 50-100 步 51 个耗时值完整，性能报告可复算。
- NPU 文本和图片推理均返回有效结果。
- 第 100 步训练 DCP 已保存、可追溯，并能原生加载或回转 HF 后完成推理。
- 最终证据包能在相同环境和输入下复现。

当前阶段只能标记为 `PLAN_READY + LOCAL_CUDA_SMOKE_PASS`，不能标记 `COMPLETE`。
