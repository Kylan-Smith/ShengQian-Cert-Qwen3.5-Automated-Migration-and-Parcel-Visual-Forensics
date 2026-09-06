# 团队协作快速开始

> 适用对象：复赛阶段所有队员  
> 仓库：`https://github.com/Tuom24/Huawei-ShengTeng-game`  
> 当前主线：先完成 Qwen3.5-0.8B 单 NPU 100 步精度对齐，再进入正式性能优化。

## 1. 克隆仓库

Windows PowerShell、Ubuntu、其他 Linux 和 macOS 均可执行：

```bash
git clone https://github.com/Tuom24/Huawei-ShengTeng-game.git
cd Huawei-ShengTeng-game
git status
```

看到 `On branch main` 且工作区干净，即表示源码获取完成。本地阅读文档和开发工具不依赖 Ubuntu；真实 NPU 训练必须进入赛方提供的 Linux/CANN 云平台。

如果已经克隆过仓库：

```bash
git switch main
git pull --ff-only origin main
```

## 2. 先阅读这三份文档

按顺序阅读：

1. [复赛任务分工与看板](./复赛/复赛任务分工与看板.md)：选择任务编号并确认依赖和完成定义。
2. [复赛阶段实施规划](./复赛/复赛阶段实施规划.md)：理解阶段门禁和整体交付范围。
3. [NPU 精度对齐执行手册](./复赛/NPU精度对齐执行手册.md)：仅 NPU/训练、工程支持和精度复核成员需要完整执行。

任务前缀：

| 前缀 | 模块 | 建议负责人 |
|---|---|---|
| `ACC` | NPU 精度对齐与训练产物 | NPU/训练负责人 |
| `PERF` | profiling 与性能优化 | 性能/NPU 负责人 |
| `LOGI` | 物流多图、补拍、证据和工单 | 物流/数据/应用负责人 |
| `ARCH` | Model Adapter 与多架构适配 | 工程/架构负责人 |
| `ENG` | 平台、部署、测试、文档和交付 | 队长/QA/DevOps |

正式性能实验等待 `G1/PRECISION_PASS`。`LOGI-001~003`、`ARCH-001~002` 和公共工程可以本地并行，不占首轮 NPU 配额。

### 当前 3 人默认分工

| 成员 | 主责 | 兼任与复核 | 第一目标 |
|---|---|---|---|
| A：NPU/性能 | `ACC-001~006`、`PERF-001~004` | 为 C 的 NPU 物流运行提供环境支持；复核 B 的关键训练工具改动 | 取得首条真实 NPU 100 步日志并达到 G1 |
| B：工程/架构 | `ENG-002~003`、`ARCH-001~002` | 支持 DCP/checkpoint；独立执行 `ACC-007` 和性能数字复核 | DCP 深校验、保存加载、工程门禁和 Adapter 契约 |
| C：物流/交付 | `LOGI-001~005`、`ENG-001/004/006` | 平台联络、数据许可、文档、看板和最终材料 | 冻结物流用例与 Schema，补齐平台参数和提交要求 |

如 A、B、C 对应真实成员不同，只替换姓名，不改变模块边界。A 不能复核自己产出的精度和性能数字；B 的训练工具改动由 A 复核；C 的许可和交付清单由 A、B 共同复核。

## 3. 认领任务

三名队员先分别确认 A/B/C 角色，再在群内发送下面的信息，由 C 写入共享看板或 GitHub Issue：

```text
姓名：
认领任务：<例如 LOGI-001>
复核人：
计划完成时间：
交付物路径：
当前阻塞：无 / 具体问题
```

开始编码前，从最新 `main` 创建独立分支：

```bash
git switch main
git pull --ff-only origin main
git switch -c <任务编号小写>-<简短描述>
```

示例：

```bash
git switch -c logi-002-case-schema
git switch -c arch-001-adapter-contract
git switch -c acc-002-dcp-validation
```

不要直接在 `main` 上开发。一个分支只处理一个任务编号，避免把模型、数据、格式化或其他无关改动混入提交。

## 4. 首次本地自检

模型静态扫描、配置和报告工具只依赖 Python 标准库。无需先下载大模型即可运行公开包测试：

```bash
cd project/MindSpeed-MM
python -m unittest discover -s tools/migration_demo/tests -v
python -m py_compile tools/migration_workbench/server.py tools/migration_demo/*.py
```

公开仓库没有赛题原始数据，因此数据完整性用例显示 `skipped` 属于预期行为。其余测试应通过。

需要模型或数据时，严格按照[模型与数据下载说明](./docs/RESOURCES.md)放置文件。不要自行换模型 revision，也不要把资源传入 Git。

## 5. 提交与交付

提交前执行：

```bash
git status --short
git diff --check
git diff
```

提交信息以任务编号开头：

```bash
git add <本任务涉及的文件>
git commit -m "LOGI-002 Add logistics case schema"
git push -u origin logi-002-case-schema
```

随后在 GitHub 创建 Pull Request，描述中至少写明：

- 任务编号和目标门禁。
- 改动范围及明确未改动的验收口径。
- 测试命令和结果。
- 交付物或实验 `run_id`。
- 风险、失败记录和回退方式。
- 复核人。

代码任务必须经过至少一名队友复核。NPU 实验执行者不能同时作为最终数值复核人。

## 6. 每日同步和更新代码

每日同步格式：

```text
昨日完成：<任务编号 + 证据路径>
当前门禁：G0/G1/G2/G3/G4
今日唯一主任务：
阻塞与首个失败点：
NPU 计划：<时段、run_id、唯一变量>
```

分支开发期间同步 `main`：

```bash
git fetch origin
git rebase origin/main
```

若 rebase 出现冲突且无法确认应该保留哪一侧，停止提交并联系对应模块负责人，不要用强制覆盖解决。

## 7. 禁止提交的内容

以下内容只能通过团队内部受控存储或赛方云平台传递：

- Qwen 模型权重、DCP 检查点和大体积运行产物。
- 赛题原始数据、COCO 图片和未获公开分发许可的数据。
- 物流原图、真实面单、姓名、电话、地址及其他隐私信息。
- 云平台账号、Token、Cookie、密钥和内部下载链接。
- 包含用户名或云平台私有目录的未脱敏配置、日志和截图。

仓库只记录来源、固定版本、SHA-256、复现命令和脱敏后的报告。误提交敏感内容时立即停止推送并联系队长处理。

## 8. 当前第一批任务

| 顺序 | 任务 | 立即产物 |
|---:|---|---|
| 1 | `ENG-001` | 云平台入口、型号、镜像、配额和截止时间登记 |
| 2 | `ACC-001~004` | 环境/资产证据、转换/探针、首条真实 100 步日志 |
| 3 | `ENG-002`、`ACC-002/006` 工具支持 | 工程门禁、DCP 深校验、checkpoint 保存/加载 |
| 4 | `LOGI-001~003` | 冻结功能用例、JSON Schema、本地多图闭环 |
| 5 | `ARCH-001~002` | Adapter 契约、Registry 和回归测试 |

首轮 NPU 运行后，非执行成员立即完成 `ACC-007` 独立复核。若 G1 未通过，全队继续精度诊断，不启动正式性能优化。
