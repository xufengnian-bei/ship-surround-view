"""Figure captions surround the data so the observation pixels remain inspectable."""

from functools import cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

BG = (17, 28, 37)
TEXT = (236, 242, 243)
MUTED = (177, 196, 200)
ACCENT = (131, 218, 206)
BLIND = (41, 52, 62)
HATCH = (85, 100, 113)
NAMES = {"front": "船艏", "back": "船艉", "left": "左舷", "right": "右舷"}
EN = {"front": "BOW", "back": "STERN", "left": "PORT", "right": "STARBOARD"}
COLORS = {"front": (94, 181, 170), "back": (106, 146, 181), "left": (189, 147, 88), "right": (157, 127, 179)}


@cache
def font(n):
    for f in [
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/System/Library/Fonts/PingFang.ttc",
        "C:/Windows/Fonts/msyh.ttc",
    ]:
        if Path(f).exists():
            return ImageFont.truetype(f, n)
    return ImageFont.truetype("DejaVuSans.ttf", n)


def board(w, h, title, subtitle, frame):
    im = Image.new("RGB", (w, h), BG)
    d = ImageDraw.Draw(im)
    d.text((24, 8), title, fill=TEXT, font=font(31))
    d.text((25, 52), subtitle, fill=MUTED, font=font(17))
    d.text((w - 24, 20), f"WSBEV   /   {frame}", anchor="rt", fill=MUTED, font=font(18))
    return im


def contact_sheet(cams, frame):
    w, h = 640, 480
    img = board(2 * w + 60, 2 * h + 192, "四路船载原图", "同一帧号  /  保留完整视场与画面方向", frame)
    draw = ImageDraw.Draw(img)
    for i, k in enumerate(("front", "back", "left", "right")):
        x, y = 24 + i % 2 * (w + 12), 87 + i // 2 * (h + 46)
        draw.text((x, y), f"{NAMES[k]}   /   {EN[k]}", font=font(18), fill=TEXT)
        plane = Image.fromarray(cams[k].image)
        plane.thumbnail((w, h), Image.Resampling.LANCZOS)
        img.paste(plane, (x + (w - plane.width) // 2, y + 31 + (h - plane.height) // 2))
    return img


def observed(image, valid):
    h, w = valid.shape
    yy, xx = np.ogrid[:h, :w]
    result = image.copy()
    result[~valid] = BLIND
    result[~valid & ((xx + yy) % 12 < 2)] = HATCH
    return result


def pixel(xy, center, span, n):
    xy = np.asarray(xy) - center
    return np.rint(n / 2 - 0.5 - xy[..., ::-1] * n / span).astype(np.int32)


def hull_overlay(photo, hull, center, span):
    n = photo.shape[0]
    uv = pixel(hull, center, span, n)
    cv2.fillPoly(photo, [uv], (28, 49, 58), cv2.LINE_AA)
    cv2.polylines(photo, [uv], True, (222, 234, 228), 2, cv2.LINE_AA)
    arrow = pixel(np.array(center) + np.array([[-0.7, 0], [0.7, 0]]), center, span, n)
    cv2.arrowedLine(photo, tuple(arrow[0]), tuple(arrow[1]), ACCENT, 2, cv2.LINE_AA, tipLength=0.3)


def bev_figure(photo, valid, hull, center, span, water_z, frame):
    n = photo.shape[0]
    img = board(n + 48, n + 160, "二维水面鸟瞰", "船艏朝上  /  左舷在左  /  视觉演示", frame)
    data = observed(photo, valid)
    hull_overlay(data, hull, center, span)
    img.paste(Image.fromarray(data), (24, 88))
    d = ImageDraw.Draw(img)
    y = n + 109
    length = round(2 * n / span)
    d.line((24, y + 14, 24 + length, y + 14), fill=TEXT, width=3)
    for x in [24, 24 + length]:
        d.line((x, y + 6, x, y + 15), fill=TEXT, width=2)
    d.text((34 + length, y - 5), "约 2 m", font=font(19), fill=TEXT)
    d.text(
        (n + 24, y - 5),
        f"斜纹为盲区   ·   船型为示意轮廓   ·   水面 z = {water_z:.2f} m",
        anchor="ra",
        font=font(17),
        fill=MUTED,
    )
    return img


def coverage_figure(layers, hull, center, span, frame):
    n = next(iter(layers.values())).valid.shape[0]
    count = sum(p.valid.astype(np.uint8) for p in layers.values())
    rgb = np.zeros((n, n, 3), np.uint8)
    for k, p in layers.items():
        rgb[p.valid] = COLORS[k]
    rgb[count >= 2] = (218, 223, 209)
    rgb = observed(rgb, count > 0)
    hull_overlay(rgb, hull, center, span)
    img = board(n + 48, n + 158, "有效覆盖", "相机视场、源图遮挡及船体遮罩已生效", frame)
    img.paste(Image.fromarray(rgb), (24, 88))
    d = ImageDraw.Draw(img)
    x = 24
    for k, col in [*((NAMES[k], COLORS[k]) for k in layers), ("重叠区", (218, 223, 209)), ("盲区", HATCH)]:
        d.rectangle((x, n + 119, x + 14, n + 133), fill=col)
        d.text((x + 22, n + 108), k, font=font(18), fill=TEXT)
        x += max(90, n // 6)
    return img


def seam_figure(
    before,
    after,
    after_valid,
    before_valid,
    layers,
    cams_pair,
    marks,
    center,
    span,
    world_xy,
    side_m,
    frame,
    subtitle,
    comparison_label,
):
    n = after.shape[0]
    a, b = cams_pair
    # All four panels use identical bounds in the same body coordinate frame.
    cx, cy = pixel(world_xy, center, span, n)
    half = max(8, int(np.rint(n * side_m / span / 2)))
    half = min(half, n // 2)
    x = int(np.clip(cx - half, 0, n - 2 * half))
    y = int(np.clip(cy - half, 0, n - 2 * half))
    side = 2 * half
    tile = 370
    gap = 16
    img = board(tile * 2 + 64, 2 * tile + 224, "接缝局部对照", subtitle, frame)
    sources = [
        (observed(layers[a].rgb, layers[a].valid), f"{NAMES[a]}独立投影", a),
        (observed(layers[b].rgb, layers[b].valid), f"{NAMES[b]}独立投影", b),
        (observed(before, before_valid), "修正前  /  初始水面与投影", None),
        (observed(after, after_valid), comparison_label, None),
    ]
    d = ImageDraw.Draw(img)
    for i, (p, label, k) in enumerate(sources):
        px = 24 + (i % 2) * (tile + gap)
        py = 86 + (i // 2) * (tile + 44)
        d.text((px, py), label, font=font(19), fill=TEXT)
        part = Image.fromarray(p[y : y + side, x : x + side]).resize((tile, tile), Image.Resampling.BILINEAR)
        img.paste(part, (px, py + 32))
        if k in marks:
            uv = pixel(marks[k], center, span, n)
            sx = px + (uv[0] - x + 0.5) * tile / side
            sy = py + 32 + (uv[1] - y + 0.5) * tile / side
            if px + 8 <= sx < px + tile - 8 and py + 40 <= sy < py + tile + 24:
                d.ellipse((sx - 8, sy - 8, sx + 8, sy + 8), outline=(84, 244, 211), width=2)
    d.text(
        (24, img.height - 38),
        f"同一船体坐标窗口   /   约 {side * span / n:.1f} × {side * span / n:.1f} m   /   斜纹为无有效观测",
        font=font(17),
        fill=MUTED,
    )
    return img, [x, y, side, side]
