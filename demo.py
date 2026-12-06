"""不開 Discord，直接在電腦上分析圖片。

用法：
    python demo.py 圖片1.jpg 圖片2.png            # 透視線 + 深度分層
    python demo.py --no-depth 圖片.jpg            # 只做透視線（不載入 AI 模型，比較快）

結果存在 out/ 資料夾。
"""

import argparse
import json
import sys
from pathlib import Path

from PIL import Image, ImageOps

from perspective import analyze, draw_overlay, upscale_small

parser = argparse.ArgumentParser()
parser.add_argument("images", nargs="+")
parser.add_argument("--no-depth", action="store_true")
parser.add_argument("--out", default="out")
args = parser.parse_args()

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
out = Path(args.out)
out.mkdir(exist_ok=True)

for path in args.images:
    image = upscale_small(ImageOps.exif_transpose(Image.open(path)).convert("RGB"))
    result = analyze(image)
    stem = Path(path).stem
    draw_overlay(image, result).save(out / f"{stem}_perspective.jpg", quality=95, subsampling=0)
    print(f"\n== {path}")
    print(json.dumps(result.summary(), ensure_ascii=False, indent=2))
    if not args.no_depth:
        from depth import depth_layers
        layers, stats = depth_layers(image)
        layers.save(out / f"{stem}_depth.jpg", quality=95, subsampling=0)
        print(json.dumps(stats, ensure_ascii=False))
