"""透視分析：從一張圖找出線段、消失點、視平線，並畫出標示圖。

流程（都是傳統電腦視覺，沒有用到神經網路）：
  1. 用 LSD 演算法找出圖中的直線線段
  2. 用 RANSAC 找出「很多線段都指向的同一個點」＝消失點，最多找三個
  3. 依消失點是「會收斂」還是「幾乎平行」判斷一點／兩點／三點透視
  4. 由水平方向的消失點決定視平線
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

MAX_SIDE = 1000          # 分析前先把長邊縮到這個大小，速度和結果比較穩定
MIN_LENGTH_RATIO = 0.03  # 短於對角線 3% 的線段多半是雜訊
MAX_SEGMENTS = 500
INLIER_DEG = 2.0         # 線段方向和「指向消失點的方向」差 2 度內，算支持這個消失點
RANSAC_ITERS = 3000
MIN_INLIERS = 8
MIN_SUPPORT = 0.06       # 一個消失點至少要有全部線段長度的 6% 支持
CONVERGE_RADIUS = 4.0    # 消失點離圖中心超過 4 個對角線，就當作平行線（不收斂）
COLORS = [(255, 80, 80), (60, 200, 110), (80, 150, 255)]  # RGB，三組消失點的顏色
HORIZON_COLOR = (255, 210, 0)
EXTEND_LINES = 20        # 每個消失點最多把幾條最長的線延伸過去
MIN_OUTPUT_SIDE = 1600   # 輸入圖太小時先放大到這個長邊，畫上去的線和字才清楚


def vp_name(index: int) -> str:
    """消失點的中文名稱：消失點一、消失點二、消失點三。"""
    return "消失點" + "一二三"[index - 1]


def upscale_small(image: Image.Image) -> Image.Image:
    """小圖先放大再分析和畫圖，回傳的標示圖才不會糊。大圖原樣回傳。"""
    longest = max(image.size)
    if longest >= MIN_OUTPUT_SIDE:
        return image
    k = MIN_OUTPUT_SIDE / longest
    return image.resize((round(image.width * k), round(image.height * k)), Image.LANCZOS)


@dataclass
class VanishingPoint:
    index: int                 # 1、2、3
    xy: tuple[float, float]    # 在原圖上的像素座標（可能在圖外很遠）
    converging: bool           # True＝線條明顯收斂；False＝幾乎平行
    kind: str                  # "vertical"（垂直線那組）或 "horizontal"（水平／縱深那組）
    support: float             # 0~1，有多少比例的線段長度支持它
    n_lines: int
    segments: np.ndarray = field(repr=False, default=None)  # 支持它的線段 (N,4)，原圖座標


@dataclass
class PerspectiveResult:
    width: int
    height: int
    n_segments: int
    vps: list[VanishingPoint]
    perspective_type: str            # "一點透視" 等
    horizon: tuple[float, float, float, float] | None  # 視平線兩端點 (x1,y1,x2,y2)
    confidence: str                  # "高" / "中" / "低"

    def summary(self) -> dict:
        """給 Claude 和報告用的精簡結果（位置都換成佔圖寬高的比例）。"""
        out = {
            "perspective_type": self.perspective_type,
            "confidence": self.confidence,
            "line_segments_used": self.n_segments,
            "vanishing_points": [],
            "horizon": None,
        }
        for vp in self.vps:
            out["vanishing_points"].append({
                "name": vp_name(vp.index),
                "x_ratio": round(vp.xy[0] / self.width, 2),
                "y_ratio": round(vp.xy[1] / self.height, 2),
                "inside_image": 0 <= vp.xy[0] <= self.width and 0 <= vp.xy[1] <= self.height,
                "converging": vp.converging,
                "line_group": "垂直線" if vp.kind == "vertical" else "水平或縱深線",
                "support": round(vp.support, 2),
            })
        if self.horizon:
            x1, y1, x2, y2 = self.horizon
            mid_y = (y1 + y2) / 2
            out["horizon"] = {
                "y_ratio": round(mid_y / self.height, 2),   # 0＝圖頂，1＝圖底
                "tilt_degrees": round(math.degrees(math.atan2(y2 - y1, x2 - x1)), 1),
            }
        return out


# ---------------------------------------------------------------- 線段

def detect_segments(gray: np.ndarray) -> np.ndarray:
    """回傳 (N,4) 的線段陣列 [x1,y1,x2,y2]，依長度由長到短。"""
    lsd = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
    lines = lsd.detect(gray)[0]
    if lines is None:
        return np.zeros((0, 4), dtype=np.float64)
    segs = lines.reshape(-1, 4).astype(np.float64)
    length = np.hypot(segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1])
    diag = math.hypot(*gray.shape[:2])
    keep = length >= MIN_LENGTH_RATIO * diag
    segs, length = segs[keep], length[keep]
    order = np.argsort(-length)[:MAX_SEGMENTS]
    return segs[order]


# ---------------------------------------------------------------- 消失點

def _prepare(segs: np.ndarray, w: int, h: int):
    """把座標移到以圖中心為原點、除以長邊，數值計算才穩定。"""
    scale = max(w, h)
    p1 = (segs[:, :2] - [w / 2, h / 2]) / scale
    p2 = (segs[:, 2:] - [w / 2, h / 2]) / scale
    mid = (p1 + p2) / 2
    d = p2 - p1
    length = np.linalg.norm(d, axis=1)
    d = d / length[:, None]
    ones = np.ones((len(segs), 1))
    lines = np.cross(np.hstack([p1, ones]), np.hstack([p2, ones]))  # 每條線的齊次式
    lines /= np.linalg.norm(lines[:, :2], axis=1, keepdims=True)
    return mid, d, length, lines


def _deviation_deg(vp: np.ndarray, mid: np.ndarray, d: np.ndarray) -> np.ndarray:
    """每條線段的方向，和「從線段中點指向消失點」的方向差幾度。"""
    to_vp = vp[:2][None, :] - vp[2] * mid       # 齊次座標寫法，消失點在無限遠也適用
    norm = np.linalg.norm(to_vp, axis=1)
    norm[norm < 1e-12] = 1e-12
    sin = np.abs(d[:, 0] * to_vp[:, 1] - d[:, 1] * to_vp[:, 0]) / norm
    return np.degrees(np.arcsin(np.clip(sin, 0, 1)))


def _ransac_vp(mid, d, length, lines, rng):
    n = len(mid)
    if n < MIN_INLIERS:
        return None, None
    prob = length / length.sum()
    best_score, best_mask = 0.0, None
    pairs = rng.choice(n, size=(RANSAC_ITERS, 2), p=prob)
    for i, j in pairs:
        if i == j:
            continue
        vp = np.cross(lines[i], lines[j])
        nv = np.linalg.norm(vp)
        if nv < 1e-9:
            continue
        mask = _deviation_deg(vp / nv, mid, d) < INLIER_DEG
        score = length[mask].sum()
        if score > best_score:
            best_score, best_mask = score, mask
    if best_mask is None or best_mask.sum() < MIN_INLIERS:
        return None, None
    # 用所有支持的線段重新算一次最佳交點（最小平方法），再更新支持名單
    for _ in range(2):
        L = lines[best_mask] * length[best_mask][:, None]
        vp = np.linalg.svd(L, full_matrices=False)[2][-1]
        mask = _deviation_deg(vp, mid, d) < INLIER_DEG
        if mask.sum() < MIN_INLIERS:
            break
        best_mask = mask
    return vp, best_mask


def find_vanishing_points(segs: np.ndarray, w: int, h: int, seed: int = 0):
    mid, d, length, lines = _prepare(segs, w, h)
    total = length.sum() if len(length) else 1.0
    rng = np.random.default_rng(seed)
    remaining = np.ones(len(segs), dtype=bool)
    found = []
    for _ in range(3):
        idx = np.flatnonzero(remaining)
        vp, mask = _ransac_vp(mid[idx], d[idx], length[idx], lines[idx], rng)
        if vp is None:
            break
        inliers = idx[mask]
        support = length[inliers].sum() / total
        if support < MIN_SUPPORT:
            break
        found.append((vp, inliers, support))
        remaining[inliers] = False
    return found, d, length


# ---------------------------------------------------------------- 主流程

def analyze(image: Image.Image) -> PerspectiveResult:
    rgb = np.asarray(image.convert("RGB"))
    H, W = rgb.shape[:2]
    s = min(1.0, MAX_SIDE / max(H, W))
    small = cv2.resize(rgb, (round(W * s), round(H * s)), interpolation=cv2.INTER_AREA) if s < 1 else rgb
    h, w = small.shape[:2]
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)

    segs = detect_segments(gray)
    found, d, length = find_vanishing_points(segs, w, h)

    scale = max(w, h)
    diag = math.hypot(w, h)
    vps: list[VanishingPoint] = []
    for vp, inliers, support in found:
        if abs(vp[2]) < 1e-9:
            direction = vp[:2] / np.linalg.norm(vp[:2])
            xy_small = np.array([w / 2, h / 2]) + direction * diag * 1000
        else:
            xy_small = vp[:2] / vp[2] * scale + [w / 2, h / 2]
        dist = np.linalg.norm(xy_small - [w / 2, h / 2]) / diag
        # 這組線段大多接近垂直嗎？（用長度加權的中位數判斷）
        ang = np.degrees(np.arctan2(np.abs(d[inliers, 0]), np.abs(d[inliers, 1])))  # 0＝垂直
        order = np.argsort(ang)
        cum = np.cumsum(length[inliers][order])
        median_ang = ang[order][np.searchsorted(cum, cum[-1] / 2)]
        vps.append(VanishingPoint(
            index=0,
            xy=(float(xy_small[0] / s), float(xy_small[1] / s)),
            converging=bool(dist < CONVERGE_RADIUS),
            kind="vertical" if median_ang < 20 else "horizontal",
            support=float(support),
            n_lines=int(len(inliers)),
            segments=segs[inliers] / s,
        ))

    # 最多只會有一組垂直線；若誤判出兩組，支持度低的改回水平
    verticals = sorted([v for v in vps if v.kind == "vertical"], key=lambda v: -v.support)
    for v in verticals[1:]:
        v.kind = "horizontal"
    # 會收斂的排前面（消失點一、二…一定是真的消失點），同類中垂直那組排最後
    vps.sort(key=lambda v: (not v.converging, v.kind == "vertical", -v.support))
    for i, v in enumerate(vps, 1):
        v.index = i

    n_conv = sum(v.converging for v in vps)
    ptype = {0: "無明顯透視收斂", 1: "一點透視", 2: "兩點透視", 3: "三點透視"}[n_conv]
    if not vps:
        ptype = "找不到足夠的直線"

    # 視平線：通過「水平／縱深」那幾組的消失點
    horizon = None
    hz = [v for v in vps if v.kind == "horizontal" and v.converging]
    if len(hz) >= 2:
        (x1, y1), (x2, y2) = hz[0].xy, hz[1].xy
        if abs(x2 - x1) > 1e-6:
            k = (y2 - y1) / (x2 - x1)
            horizon = (0.0, y1 + k * (0 - x1), float(W), y1 + k * (W - x1))
    elif len(hz) == 1:
        horizon = (0.0, hz[0].xy[1], float(W), hz[0].xy[1])

    total_support = sum(v.support for v in vps)
    conv_support = sum(v.support for v in vps if v.converging)
    if n_conv == 0 or len(segs) < 25:
        confidence = "低"
    elif total_support > 0.6 and conv_support > 0.15 and len(segs) > 60:
        confidence = "高"
    else:
        confidence = "中"
    return PerspectiveResult(W, H, len(segs), vps, ptype, horizon, confidence)


# ---------------------------------------------------------------- 畫圖

def _font(size: int):
    for path in ("C:/Windows/Fonts/msjh.ttc", "C:/Windows/Fonts/msjhbd.ttc",
                 "/System/Library/Fonts/PingFang.ttc",
                 "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"):
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default()


def draw_overlay(image: Image.Image, result: PerspectiveResult) -> Image.Image:
    """把透視線、消失點、視平線畫在圖上。圖的四周會留白，讓圖外的消失點也看得到。"""
    W, H = result.width, result.height
    base_pad, max_pad = 0.07 * max(W, H), 0.6 * max(W, H)
    need = [base_pad] * 4  # 左、上、右、下
    for vp in result.vps:
        if vp.converging:
            x, y = vp.xy
            for i, extra in enumerate((-x, -y, x - W, y - H)):
                if 0 < extra <= max_pad:
                    need[i] = max(need[i], extra + base_pad)
    pl, pt, pr, pb = (int(v) for v in need)
    canvas = Image.new("RGB", (W + pl + pr, H + pt + pb), (24, 24, 28))
    base = image.convert("RGB")
    dimmed = Image.blend(base, Image.new("RGB", base.size, (255, 255, 255)), 0.25)
    canvas.paste(dimmed, (pl, pt))
    draw = ImageDraw.Draw(canvas, "RGBA")
    CW, CH = canvas.size
    lw = max(2, round(max(W, H) / 500))
    ext_w = max(2, round(lw * 0.7))   # 延伸到消失點的線：比線段本身細一點，但要看得清楚
    font = _font(max(16, round(max(W, H) / 45)))

    def to_canvas(x, y):
        return x + pl, y + pt

    if result.horizon:
        x1, y1, x2, y2 = result.horizon
        k = (y2 - y1) / (x2 - x1)
        ya, yb = y1 + k * (-pl - x1), y1 + k * (W + pr - x1)
        draw.line([to_canvas(-pl, ya), to_canvas(W + pr, yb)], fill=HORIZON_COLOR + (230,), width=lw)
        # 標籤放在圖片範圍內的左側、線的上方，避免和畫面外的消失點標籤重疊
        y_at = y1 + k * (0 - x1) + pt
        ly = min(max(y_at - font.size - 8, 4), CH - font.size - 8)
        draw.text((pl + 10, ly), "視平線", fill=HORIZON_COLOR, font=font,
                  stroke_width=2, stroke_fill=(0, 0, 0))

    def label_box(x, y, text, color):
        """有深色底的標籤，壓在線條或亮色背景上也看得清楚。位置會被限制在畫布內。"""
        tw = draw.textlength(text, font=font)
        x = min(max(x, 6), CW - tw - 10)
        y = min(max(y, 6), CH - font.size - 14)
        draw.rectangle([x - 6, y - 2, x + tw + 6, y + font.size + 8], fill=(0, 0, 0, 185))
        draw.text((x, y), text, fill=color, font=font)

    # 第一輪：先畫所有線。會收斂的那幾組排在最後畫，才不會被平行線蓋住
    for vp in sorted(result.vps, key=lambda v: v.converging):
        color = COLORS[(vp.index - 1) % 3]
        vx, vy = vp.xy
        segs = vp.segments
        length = np.hypot(segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1])
        if vp.converging:
            # 最長的幾條線延伸到消失點，才看得出「線都往同一點集中」
            # （平行的那幾組沒有消失點，不畫延伸線，畫面比較乾淨）
            for x1, y1, x2, y2 in segs[np.argsort(-length)[:EXTEND_LINES]]:
                mx, my = (x1 + x2) / 2, (y1 + y2) / 2
                dx, dy = vx - mx, vy - my
                dist = math.hypot(dx, dy)
                reach = min(dist, 3 * max(CW, CH))
                ex, ey = mx + dx / dist * reach, my + dy / dist * reach
                draw.line([to_canvas(mx, my), to_canvas(ex, ey)], fill=color + (215,), width=ext_w)
        seg_alpha = 255 if vp.converging else 150
        for x1, y1, x2, y2 in segs:
            draw.line([to_canvas(x1, y1), to_canvas(x2, y2)], fill=color + (seg_alpha,), width=lw)

    # 第二輪：再畫消失點和標籤，確保它們在所有線的上面
    for vp in result.vps:
        color = COLORS[(vp.index - 1) % 3]
        cx, cy = to_canvas(*vp.xy)
        if vp.converging and 0 <= cx <= CW and 0 <= cy <= CH:
            r = lw * 5
            draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=color + (255,), outline=(255, 255, 255, 255), width=3)
            label_box(cx + r + 10, cy - font.size - r - 6, vp_name(vp.index), color)
            continue
        # 消失點在畫面外，或這組線幾乎平行：在邊緣標一個箭頭說明方向
        ox, oy = CW / 2, CH / 2
        dx, dy = cx - ox, cy - oy
        t = min((CW / 2 - 40) / abs(dx) if dx else 1e9, (CH / 2 - 40) / abs(dy) if dy else 1e9)
        ex, ey = ox + dx * t, oy + dy * t
        ux, uy = dx / math.hypot(dx, dy), dy / math.hypot(dx, dy)
        a = lw * 6
        draw.polygon([(ex + ux * a, ey + uy * a),
                      (ex - uy * a * 0.6, ey + ux * a * 0.6),
                      (ex + uy * a * 0.6, ey - ux * a * 0.6)], fill=color + (255,))
        if vp.converging:
            note = vp_name(vp.index) + "（畫面外）"
        else:
            note = ("垂直線" if vp.kind == "vertical" else "這組線") + "幾乎平行，沒有消失點"
        tw = draw.textlength(note, font=font)
        # 文字放在箭頭「往畫面中心」的那一側，才不會壓到箭頭或超出邊界
        label_box(ex - ux * (a + tw / 2 + 14) - tw / 2,
                  ey - uy * (a + font.size + 8) - font.size * 0.6, note, color)

    title = f"{result.perspective_type}（可信度：{result.confidence}）"
    draw.rectangle([0, 0, draw.textlength(title, font=font) + 20, font.size + 14], fill=(0, 0, 0, 170))
    draw.text((10, 5), title, fill=(255, 255, 255), font=font)
    return canvas
