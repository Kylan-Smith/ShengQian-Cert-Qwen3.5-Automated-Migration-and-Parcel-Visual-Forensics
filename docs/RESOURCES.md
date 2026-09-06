# 模型与数据下载说明

仓库不分发模型权重、赛题官方原始数据和物流原图。队友克隆代码后，按本文补齐外部资源即可复现当前工作台和迁移验收流程。

## 1. 最终目录结构

```text
Huawei-ShengTeng-game/
├── project/
│   ├── MindSpeed-MM/
│   ├── Qwen3.5-0.8B/
│   │   ├── config.json
│   │   ├── model.safetensors-00001-of-00001.safetensors
│   │   ├── model.safetensors.index.json
│   │   ├── tokenizer.json
│   │   └── ...
│   └── Qwen3.5-0.8B-dcp/        # 权重转换后生成，不需要预先下载
└── dataset/
    ├── annotations_slim.json
    ├── COCO2017/
    │   └── train2017/
    │       └── *.jpg
    └── Corrugated_Cardboard_Boxes_Dataset/
        └── dataset3_resize/
            └── 26_2_5.jpg       # 可选的授权物流演示样例
```

所有命令均从仓库根目录执行。

## 2. 下载 Qwen3.5-0.8B

官方模型页面：<https://huggingface.co/Qwen/Qwen3.5-0.8B>

推荐固定到团队已验证的 Hugging Face revision：

```bash
python -m pip install -U huggingface_hub
hf download Qwen/Qwen3.5-0.8B \
  --revision 2fc06364715b967f1860aea9cf38778875588b17 \
  --local-dir project/Qwen3.5-0.8B
```

Windows PowerShell 使用同一条命令时，可写成一行：

```powershell
python -m pip install -U huggingface_hub
hf download Qwen/Qwen3.5-0.8B --revision 2fc06364715b967f1860aea9cf38778875588b17 --local-dir project/Qwen3.5-0.8B
```

如果 `hf` 命令没有进入 PATH，也可以直接调用 Python：

```bash
python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3.5-0.8B', revision='2fc06364715b967f1860aea9cf38778875588b17', local_dir='project/Qwen3.5-0.8B')"
```

网络不便时，可由已下载的队友通过移动硬盘或团队网盘复制整个 `project/Qwen3.5-0.8B/` 目录，不能只复制权重文件；配置、分词器和图像预处理文件也必须保留。

当前团队已验证的主权重文件信息：

| 文件 | 字节数 | SHA-256 |
|---|---:|---|
| `model.safetensors-00001-of-00001.safetensors` | 1,746,942,600 | `04B1C301231DD422B8860DB31311AB2721511346A32CB1E079C4C4E5F1FE4696` |

校验命令：

```powershell
Get-FileHash project\Qwen3.5-0.8B\model.safetensors-00001-of-00001.safetensors -Algorithm SHA256
```

```bash
sha256sum project/Qwen3.5-0.8B/model.safetensors-00001-of-00001.safetensors
```

## 3. 获取赛题官方数据

赛题数据必须从比赛平台发布的材料，或团队内部保存的原始 `dataset.rar` 获取。该数据不由本仓库重新公开分发。

当前团队使用的数据包信息：

| 文件 | 字节数 | SHA-256 |
|---|---:|---|
| `dataset.rar` | 321,333,388 | `C8E3E2B56DE3E96742450710A78703948438BF898639CF9F0EA5B09EB0EA8A2B` |

归档内部已经包含顶层 `dataset/` 目录。将归档放在仓库根目录后解压：

```powershell
# Windows：安装 7-Zip 后执行
7z x dataset.rar -o.
```

```bash
# Linux：使用支持 RAR 的 7z
7z x dataset.rar -o.
```

解压完成后必须存在：

```text
dataset/annotations_slim.json
dataset/COCO2017/train2017/*.jpg
```

当前标注文件应包含 2,000 条样本和 2,000 个图片引用；团队副本的 `annotations_slim.json` 为 4,486,210 字节，SHA-256 为：

```text
774D5F2001448A146BCC9183B1EFAFF43207DAB573920364DDB93BD92903B0ED
```

运行项目自带验收：

```bash
python project/MindSpeed-MM/tools/migration_demo/dataset_check.py dataset/annotations_slim.json
```

输出中的 `valid` 应为 `true`，`samples` 和 `image_references` 均应为 `2000`。如果出现 `missing_images`，通常是归档解压层级错误，或只复制了 JSON 而没有复制图片。

## 4. 获取物流演示样例

Corrugated Cardboard Boxes Dataset 的原始仓库：

<https://github.com/chanllon/corrugated-cardboard-boxes-dataset>

该仓库未声明通用数据许可证。本项目已取得作者团队针对本次竞赛和非商业研究的书面授权，但授权不自动扩展给项目外人员。只有本项目团队成员且用途属于现有授权范围时，才可从队内合规副本取得数据，或按授权记录从原始仓库下载：

```bash
git clone --depth 1 https://github.com/chanllon/corrugated-cardboard-boxes-dataset.git dataset/Corrugated_Cardboard_Boxes_Dataset
```

工作台一键物流烟测只需要以下白名单样例：

```text
dataset/Corrugated_Cardboard_Boxes_Dataset/dataset3_resize/26_2_5.jpg
```

该样例仍须保留来源署名，不得改作商业用途或上传到公开仓库。没有该图片时，工作台仍可运行，队友也可以手动上传自己有权使用的图片。

## 5. 部署前检查

资源补齐后执行：

```bash
cd project/MindSpeed-MM
python tools/migration_demo/demo.py check \
  --model ../Qwen3.5-0.8B \
  --dataset ../../dataset/annotations_slim.json \
  --dcp ../Qwen3.5-0.8B-dcp
```

只生成迁移计划时不要求已经存在 DCP 目录。真实 NPU 执行还必须具备与赛方平台匹配的 Linux、CANN、`torch-npu` 和昇腾设备。

运行生成的 DCP、日志、报告、缓存和临时图片均属于本地产物，不应重新加入公开仓库。
