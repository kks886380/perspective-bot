"""深度分層：用 Hugging Face 上的 Depth Anything V2 模型估計每個像素的遠近，
再把畫面分成前景、中景、遠景三層上色。

模型第一次使用時會自動從 Hugging Face 下載（約 100 MB），之後都讀本機快取。
"""

from __future__ import annotations

import threading

import numpy as np
from PIL import Image, ImageDraw

from perspective import _font

MODEL_ID = "depth-anything/Depth-Anything-V2-Small-hf"
LAYERS = [  # (名稱, 顏色 RGB)
    ("前景", (255, 140, 60)),
    ("中景", (90, 200, 120)),
    ("遠景", (80, 140, 255)),
]

_pipe = None
_lock = threading.Lock()


def _get_pipe():
    global _pipe
    with _lock:
        if _pipe is None:
            from transformers import pipeline  # 放在這裡才匯入，沒用到深度功能時啟動比較快
            _pipe = pipeline("depth-estimation", model=MODEL_ID)
    return _pipe


def warm_up() -> None:
    """先把模型載入記憶體。bot 啟動時呼叫，第一次分析就不用等載入。"""
    try:
        _get_pipe()
    except Exception as error:  # 載入失敗不影響啟動，分析時會再試一次
        print("深度模型預先載入失敗:", repr(error))


def estimate_depth(image: Image.Image) -> np.ndarray:
    """回傳和原圖一樣大的陣列，數值 0~1，越大代表越近。"""
    small = image.convert("RGB")
    small.thumbnail((768, 768))
    depth = _get_pipe()(small)["depth"].resize(image.size, Image.BILINEAR)
    d = np.asarray(depth, dtype=np.float32)
    lo, hi = float(d.min()), float(d.max())
    return (d - lo) / (hi - lo) if hi > lo else np.zeros_like(d)


def _layer_thresholds(d: np.ndarray) -> tuple[float, float]:
    """用一維 k-means 把深度值分成三群，回傳兩個分界值。

    模型輸出的是「相對近的程度」，直接切三等分會讓大部分畫面都落在遠景；
    讓資料自己分群，分出來的層次比較符合眼睛看到的前、中、遠。
    """
    x = d[::4, ::4].ravel()
    centers = np.quantile(x, [0.15, 0.5, 0.85])
    for _ in range(25):
        label = np.abs(x[:, None] - centers[None, :]).argmin(axis=1)
        new = np.array([x[label == k].mean() if (label == k).any() else centers[k] for k in range(3)])
        if np.allclose(new, centers, atol=1e-4):
            break
        centers = new
    centers.sort()
    return float((centers[0] + centers[1]) / 2), float((centers[1] + centers[2]) / 2)


def depth_layers(image: Image.Image) -> tuple[Image.Image, dict]:
    """回傳（分層上色圖, 各層佔畫面比例）。"""
    d = estimate_depth(image)
    t_far, t_near = _layer_thresholds(d)
    masks = [d >= t_near, (d >= t_far) & (d < t_near), d < t_far]

    gray = np.asarray(image.convert("L"), dtype=np.float32)[..., None].repeat(3, axis=2)
    out = gray.copy()
    for mask, (_, color) in zip(masks, LAYERS):
        out[mask] = gray[mask] * 0.45 + np.array(color, dtype=np.float32) * 0.55
    result = Image.fromarray(out.clip(0, 255).astype(np.uint8))

    # 左下角圖例
    draw = ImageDraw.Draw(result, "RGBA")
    font = _font(max(16, round(max(image.size) / 45)))
    box, gap = font.size, font.size // 2
    stats = {}
    y = image.height - (box + gap) * 3 - gap
    draw.rectangle([0, y - gap, box * 9, image.height], fill=(0, 0, 0, 150))
    for mask, (name, color) in zip(masks, LAYERS):
        ratio = float(mask.mean())
        stats[name] = round(ratio, 2)
        draw.rectangle([gap, y, gap + box, y + box], fill=color + (255,))
        draw.text((gap * 2 + box, y - 2), f"{name} {ratio:.0%}", fill=(255, 255, 255), font=font)
        y += box + gap
    return result, stats
