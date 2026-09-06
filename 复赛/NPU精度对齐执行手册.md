# 官方云平台 NPU 精度对齐执行手册

本手册保留精度对齐的固定复现流程。2026-09-01 已在官方云平台完成两次 Qwen3.5-0.8B 单 NPU 100 步训练，每一步 `loss`、`grad norm` 相对绝对误差均严格 `<2%`，`G1 PRECISION_PASS` 已通过。当前应先按[云平台进度备份与恢复](./云平台进度备份与恢复.md)冻结证据并完成独立复核，再进入性能优化。

## 固定约束

- `nproc_per_node=1`
- `micro_batch_size=1`
- `gradient_accumulation_steps=8`
- Global Batch Size = 8
- `train_iters=100`
- `clip_grad=0.0`
- 不修改框架日志和 Loss 计算逻辑

## 最短执行路径

完整命令和故障分流由团队内部同名文档维护。云平台首轮严格按以下顺序执行：

```text
记录环境与资产哈希
→ 运行 preflight
→ 生成固定 runtime YAML
→ HF→DCP
→ 转换后 preflight
→ 单 NPU 100 步训练
→ 与官方参考日志生成 JSON/Markdown/CSV
→ 根据 first_failure 定位首个偏差步
```

训练命令必须显式使用：

```bash
python tools/migration_demo/demo.py train \
  --config /path/to/qwen3_5_0.8B_runtime.yaml \
  --log /path/to/run/train.log \
  --nproc-per-node 1 \
  --execute
```

报告命令：

```bash
python tools/migration_demo/demo.py report \
  --log /path/to/run/train.log \
  --reference /path/to/prompt/精度测试日志.txt \
  --output /path/to/run/precision_report
```

输出包括汇总 JSON、人工可读 Markdown 和 100 步逐项误差 CSV。只有 `precision.passed=true` 才能开始性能优化。
