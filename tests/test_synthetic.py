"""用「已知答案」的合成圖檢查透視分析。執行：python tests/test_synthetic.py"""

import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from perspective import analyze, draw_overlay  # noqa: E402

W, H = 1200, 800
OUT = Path(__file__).resolve().parent / "out"
OUT.mkdir(exist_ok=True)


def scene(vps, parallel_dirs=(), n=9, seed=1):
    """畫一張線稿：每個消失點放 n 條朝它收斂的線，每個平行方向放 n 條平行線。"""
    rng = np.random.default_rng(seed)
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    for vx, vy in vps:
        for _ in range(n):
            px, py = rng.uniform(100, W - 100), rng.uniform(80, H - 80)
            ux, uy = vx - px, vy - py
            L = math.hypot(ux, uy)
            ux, uy = ux / L, uy / L
            a, b = rng.uniform(60, 160), rng.uniform(60, 160)
            a, b = min(a, L * 0.8), b
            d.line([(px - ux * b, py - uy * b), (px + ux * a, py + uy * a)], fill="black", width=3)
    for deg in parallel_dirs:
        ux, uy = math.cos(math.radians(deg)), math.sin(math.radians(deg))
        for _ in range(n):
            px, py = rng.uniform(100, W - 100), rng.uniform(80, H - 80)
            a = rng.uniform(70, 170)
            d.line([(px - ux * a, py - uy * a), (px + ux * a, py + uy * a)], fill="black", width=3)
    return img


CASES = {
    # 名稱: (收斂的消失點, 平行線方向, 預期類型, 預期視平線高度比例)
    "one_point": ([(600, 400)], (0, 90), "一點透視", 0.5),
    "two_point": ([(-400, 300), (1700, 300)], (90,), "兩點透視", 0.375),
    "three_point": ([(-300, 250), (1600, 250), (600, 3000)], (), "三點透視", 0.3125),
}

ok = True
for name, (vps, par, want_type, want_hy) in CASES.items():
    img = scene(vps, par)
    res = analyze(img)
    draw_overlay(img, res).save(OUT / f"{name}.png")
    s = res.summary()
    got_hy = s["horizon"]["y_ratio"] if s["horizon"] else None
    # 每個真正的消失點，離它最近的偵測結果差多遠（以圖寬為單位）
    errs = []
    for vx, vy in vps:
        errs.append(min(math.hypot(v.xy[0] - vx, v.xy[1] - vy) for v in res.vps) / W if res.vps else 9)
    passed = (res.perspective_type == want_type and got_hy is not None
              and abs(got_hy - want_hy) < 0.03 and max(errs) < 0.08)
    ok &= passed
    print(f"{'PASS' if passed else 'FAIL'} {name}: 類型={res.perspective_type} "
          f"視平線={got_hy}（預期 {want_hy}） 消失點誤差={[round(e, 3) for e in errs]} "
          f"線段={res.n_segments} 可信度={res.confidence}")

sys.exit(0 if ok else 1)
