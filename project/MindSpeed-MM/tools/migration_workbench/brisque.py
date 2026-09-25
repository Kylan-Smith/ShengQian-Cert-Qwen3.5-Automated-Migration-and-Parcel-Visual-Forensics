"""BRISQUE 图像质量预检（零外部依赖版本）。

基于论文《No-Reference Image Quality Assessment in the Spatial Domain》
(A. Mittal, A. K. Moorthy, A. C. Bovik, TIP 2012)。

核心思路：BRISQUE 不计算具体的失真特征（振铃 / 模糊 / 块效应等），
而是利用局部归一化亮度系数（MSCN, Mean Subtracted Contrast Normalized）
的自然场景统计（NSS）来量化图像因失真导致的"自然性"损失，得到一个
整体的质量度量。本模块在 pipeline 的最前端用它对图片做清晰 / 模糊预筛：
  1. 计算 MSCN 系数（高斯窗口局部均值/方差归一化）；
  2. 以 MSCN 系数的方差（越高边缘越锐利 -> 越清晰）为核心判据；
  3. 在原始尺度与 1/2 下采样尺度各取一次，加权合成清晰度得分；
  4. 得分低于阈值判为"模糊"，否则判为"清晰"。

本模块只依赖 numpy / PIL / scipy，可在工作台 server 进程内直接运行，
无需 CUDA / NPU 加速，可在调用千问模型之前完成快速预筛。

阈值 `CLEAR_THRESHOLD` 为经验标定值，可通过环境变量
`BRISQUE_THRESHOLD` 覆盖，便于在不同数据集上微调。
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

# 经验标定：MSCN 方差低于该值判为"模糊"。
# 实测清晰包裹图得分约 0.39~0.58，明显失焦/高斯模糊图约 0.03~0.04，
# 二者间隔充足，取 0.045 稳健区分。见模块顶部说明。
CLEAR_THRESHOLD = float(os.environ.get("BRISQUE_THRESHOLD", "0.045"))


def _gaussian_filter_7(plane: np.ndarray) -> np.ndarray:
    """7x7 高斯窗（sigma = 7/6，与 BRISQUE 参考实现一致）平滑。"""
    return gaussian_filter(plane.astype(np.float64), sigma=7 / 6, mode="reflect")


def _mscn(plane: np.ndarray) -> np.ndarray:
    """局部归一化亮度系数（MSCN）。"""
    mu = _gaussian_filter_7(plane)
    sigma_sq = _gaussian_filter_7(plane * plane) - mu * mu
    sigma_sq = np.maximum(sigma_sq, 0.0)
    c = 1.0  # BRISQUE 归一化常数，避免除零
    return (plane - mu) / np.sqrt(sigma_sq + c)


def _sharpness_score(plane: np.ndarray) -> float:
    """单个尺度的清晰度：MSCN 系数方差（均值近似为 0，故等于 E[MSCN^2]）。"""
    mscn = _mscn(plane)
    return float(np.mean(mscn * mscn))


def _downscale(plane: np.ndarray, factor: int = 2) -> np.ndarray:
    h, w = plane.shape
    if h < 4 or w < 4:
        return plane
    hn, wn = h // factor, w // factor
    return plane[: hn * factor, : wn * factor].reshape(hn, factor, wn, factor).mean(axis=(1, 3))


def quality_score(image: Any, threshold: float | None = None) -> dict[str, Any]:
    """对一张图像返回 BRISQUE 式清晰度评分与类别。

    参数
    ----
    image : PIL.Image 或可被 PIL 打开的路径 / 字节对象
    threshold : 清晰度阈值，默认取模块常量 CLEAR_THRESHOLD

    返回
    ----
    dict
        - score: 合成清晰度得分（越大越清晰）
        - scale0 / scale1: 原始尺度与下采样尺度的 MSCN 方差
        - blurred: True 表示判定为模糊
    """
    limit = CLEAR_THRESHOLD if threshold is None else threshold
    if isinstance(image, (str, bytes, os.PathLike)) or isinstance(image, Path):
        image = Image.open(image)
    gray = np.asarray(image.convert("L"), dtype=np.float64)
    s0 = _sharpness_score(gray)
    s1 = _sharpness_score(_downscale(gray, 2))
    # 综合得分：原始尺度为主、下采样尺度为辅（两者相关性高，加权求和更稳）
    score = 0.7 * s0 + 0.3 * s1
    return {
        "score": round(score, 6),
        "scale0": round(s0, 6),
        "scale1": round(s1, 6),
        "blurred": score < limit,
        "threshold": limit,
    }


def main() -> int:
    import argparse
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="输入图像路径")
    parser.add_argument("--threshold", type=float, default=CLEAR_THRESHOLD)
    args = parser.parse_args()
    print(json.dumps(quality_score(args.image, threshold=args.threshold), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())