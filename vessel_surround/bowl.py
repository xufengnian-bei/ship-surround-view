"""Offline rendering of a calibrated, polar bowl viewed from above the stern.

The flat disc + parabolic rim is adapted from Open-3D-Surround-View's
pipeline/bowl_3d/build_bowl.py (MIT, Nick Pai, f47349ac). The sampler uses
the same direct XYZ-to-camera texture lookup as stitching_bowl.py. Here
the offline virtual camera intersects that continuous surface at every
output pixel; its image and validity thus share exactly the same geometry.
"""

from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# Lengths in bowl radii. Eye-to-centre distance and elevation keep the whole
# inner surface visible, including the near rim when looking from astern.
FLAT_FRACTION = 0.31
RISE_FRACTION = 0.36
ELEVATION_DEG = 44.0
DISTANCE = 2.8
BLIND_FILL = (41, 52, 62)
BLIND_LINE = (85, 100, 113)
BACKGROUND = (17, 28, 37)


def _rise(radial_distance):
    return RISE_FRACTION * (np.maximum(radial_distance - FLAT_FRACTION, 0) / (1 - FLAT_FRACTION)) ** 2


class _BowlView:
    """Perspective virtual camera at (-D cos(e), 0, D sin(e)), aimed at (0,0,0)."""

    def __init__(self, width):
        self.width = width
        self.sine = np.sin(np.deg2rad(ELEVATION_DEG))
        self.cosine = np.cos(np.deg2rad(ELEVATION_DEG))
        theta = np.linspace(0, 2 * np.pi, 721)
        self.rim = np.stack((np.cos(theta), np.sin(theta), np.full_like(theta, RISE_FRACTION)), axis=1)
        uv = self._camera_uv(self.rim)
        self.focal = (width - 3) / np.ptp(uv[:, 0])
        self.height = int(np.ceil(np.ptp(uv[:, 1]) * self.focal)) + 3
        self.principal = np.array([(width - 1) / 2, 1.5 + self.focal * uv[:, 1].max()])

    def _camera_uv(self, xyz):
        x, y, z = np.moveaxis(xyz, -1, 0)
        depth = DISTANCE + x * self.cosine - z * self.sine
        up = x * self.sine + z * self.cosine
        return np.stack((-y / depth, up / depth), axis=-1)

    def project(self, xyz):
        return self.principal + self._camera_uv(xyz) * (self.focal, -self.focal)

    def surface(self):
        """Find each ray's crossing of the surface inside the rim cylinder."""
        u = (np.arange(self.width, dtype=np.float32)[None, :] - self.principal[0]) / self.focal
        v = (self.principal[1] - np.arange(self.height, dtype=np.float32)[:, None]) / self.focal
        dx, dy, dz = self.cosine + v * self.sine, -u, -self.sine + v * self.cosine
        ox, oz = -DISTANCE * self.cosine, DISTANCE * self.sine
        # Quadratic in distance along the ray for the cylinder x²+y²=1.
        a, b = dx**2 + dy**2, ox * dx
        discriminant = b**2 - a * (ox**2 - 1)
        root = np.sqrt(np.maximum(discriminant, 0))
        near, far = (-b - root) / a, (-b + root) / a
        inside = (discriminant >= 0) & (oz + near * dz >= RISE_FRACTION) & (oz + far * dz <= RISE_FRACTION)
        for _ in range(18):
            t = (near + far) * 0.5
            x, y = ox + t * dx, t * dy
            z = _rise(np.hypot(x, y))
            above = oz + t * dz > z
            near = np.where(above, t, near)
            far = np.where(above, far, t)
        xyz = np.stack((x, y, z), axis=-1).astype(np.float32)
        xyz[~inside] = 0
        return xyz, inside


def _font_family():
    for path in (
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/System/Library/Fonts/PingFang.ttc",
        "C:/Windows/Fonts/msyh.ttc",
    ):
        if Path(path).is_file():
            return path, True
    return "DejaVuSans.ttf", False


def render_bowl(sample, water_z, hull_xy, *, radius=10.0, frame="", center_xy=(0.0, 0.0)):
    """Return an RGB image. All physical inputs are in metres, including hull_xy.

    sample accepts an H×W×3 float32 array in the boat frame (+X bow, +Y port,
    +Z up) and returns an RGB uint8 photo and an H×W boolean validity mask.
    """
    if not np.isfinite(radius) or radius <= 0 or not np.isfinite(water_z):
        raise ValueError("Bowl radius must be positive and water height finite")
    hull_xy = np.asarray(hull_xy, dtype=np.float64)
    center_xy = np.asarray(center_xy, dtype=np.float64)
    if (
        hull_xy.ndim != 2
        or hull_xy.shape[1] != 2
        or len(hull_xy) < 3
        or not np.isfinite(hull_xy).all()
        or center_xy.shape != (2,)
        or not np.isfinite(center_xy).all()
    ):
        raise ValueError("Expected a finite XY hull polygon and XY center")

    if np.max(np.linalg.norm(hull_xy - center_xy, axis=1)) > FLAT_FRACTION * radius:
        raise ValueError("Bowl radius is too small for the hull to fit on its flat surface.")
    view = _BowlView(1102)
    width, height = view.width, view.height
    xyz, inside = view.surface()
    xyz *= radius
    xyz += np.array([*center_xy, water_z], dtype=np.float32)
    photo, seen = sample(xyz)
    if photo.shape != (*inside.shape, 3) or photo.dtype != np.uint8 or seen.shape != inside.shape:
        raise ValueError("Sampler must return an RGB uint8 image and a matching mask")

    canvas_w = 1200
    x0, y0 = (canvas_w - width) // 2, 92
    canvas = np.full((y0 + height + 77, canvas_w, 3), BACKGROUND, np.uint8)
    patch = canvas[y0 : y0 + height, x0 : x0 + width]
    rows, cols = np.ogrid[:height, :width]
    patch[inside] = BLIND_FILL
    patch[inside & ((rows + cols) % 12 < 2)] = BLIND_LINE
    valid = inside & np.asarray(seen, dtype=bool)
    patch[valid] = photo[valid]

    def screen(xy):
        local = (np.asarray(xy) - center_xy) / radius
        pixels = view.project(np.column_stack((local, np.zeros(len(local))))) + (x0, y0)
        return np.rint(pixels).astype(np.int32)

    # Hull vertices sit on the flat water reference about the camera mounts.
    rim_uv = np.rint(view.project(view.rim) + (x0, y0)).astype(np.int32)
    cv2.polylines(canvas, [rim_uv], True, (150, 170, 177), 1, cv2.LINE_AA)
    hull_uv = screen(hull_xy)
    cv2.fillPoly(canvas, [hull_uv], (28, 49, 58), cv2.LINE_AA)
    cv2.polylines(canvas, [hull_uv], True, (222, 234, 228), 2, cv2.LINE_AA)
    hull_center = (hull_xy.min(0) + hull_xy.max(0)) / 2
    half_arrow = np.array([np.ptp(hull_xy[:, 0]) * 0.22, 0.0])
    arrow = screen([hull_center - half_arrow, hull_center + half_arrow])
    cv2.arrowedLine(canvas, tuple(arrow[0]), tuple(arrow[1]), (156, 219, 215), 2, cv2.LINE_AA, tipLength=0.32)

    path, chinese = _font_family()
    image = Image.fromarray(canvas)
    draw = ImageDraw.Draw(image)
    try:
        title_font = ImageFont.truetype(path, 31)
        small_font = ImageFont.truetype(path, 19)
    except OSError:
        title_font = ImageFont.load_default(size=31)
        small_font = ImageFont.load_default(size=19)
    title = "船舶 3D 环视" if chinese else "Vessel 3D surround view"
    subtitle = "船艉上方视角   /   船艏朝上" if chinese else "View from astern   /   Bow up"
    meta = f"WSBEV  /  {frame}" if frame else "WSBEV"
    draw.text((49, 9), title, font=title_font, fill=(237, 243, 244))
    draw.text((51, 52), subtitle, font=small_font, fill=(175, 195, 201))
    draw.text((canvas_w - 49, 25), meta, anchor="rt", font=small_font, fill=(175, 195, 201))
    h = canvas.shape[0]
    draw.rectangle((50, h - 49, 82, h - 28), fill=BLIND_FILL, outline=BLIND_LINE)
    for x in (50, 60, 70):
        draw.line((x, h - 28, x + 12, h - 49), fill=BLIND_LINE, width=2)
    legend = "无有效观测" if chinese else "No valid observation"
    draw.text((94, h - 53), legend, font=small_font, fill=(204, 217, 220))
    foot = (
        f"视觉演示   /   碗面半径 {radius:g} m   /   边缘抬高 {RISE_FRACTION * radius:.1f} m"
        if chinese
        else f"Visual demo   /   Radius {radius:g} m   /   Rim rise {RISE_FRACTION * radius:.1f} m"
    )
    draw.text((canvas_w - 49, h - 53), foot, anchor="ra", font=small_font, fill=(175, 195, 201))
    return np.asarray(image)
