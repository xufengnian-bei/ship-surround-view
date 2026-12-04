"""Export synchronized video and calibrated inverse maps for the Pohang omni rig.

Cam0..4 use the actual raw JPEG coordinate system. Source masks were marked in
upright image space on high-mast pohang00 frames 6000..6149. Raw camera previews
include the entire image. Scene units are metres; the hull station and local
waterline are estimates read from Figure 3 of Chung et al., not survey marks.
"""

import argparse
import json
import subprocess
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from vessel_surround.figures import font

ROOT = Path(__file__).resolve().parent
IDS = range(5)
NAMES = ["船艏", "右舷前方", "右舷后方", "左舷后方", "左舷前方"]
CENTER = [1.75, 0.0]
# Positive longitudinal station is toward the bow, transverse coordinate to port.
OUTLINE = (
    np.array(
        [
            [3.95, 0],
            [3.6, 0.88],
            [3.05, 1.22],
            [2.45, 1.30],
            [-3.4, 1.30],
            [-3.88, 1.12],
            [-3.95, 0.78],
            [-3.95, -0.78],
            [-3.88, -1.12],
            [-3.4, -1.30],
            [2.45, -1.30],
            [3.05, -1.22],
            [3.6, -0.88],
        ]
    )
    + CENTER
)
TOP_R = 14.0
RADIUS = 18.0
FLAT_R = 5.0
RIM_H = 8.0
SURFACE_SIZE = 704
MATCH_W, MATCH_H = 1920, 480
PANO_W, PANO_H = 3840, 960
# 2048 x 2464 upright source, preserving the 64:77 ratio exactly in the previews.
CAM_W, CAM_H = 384, 462
# Each tuple marks the visible water/equipment boundary (x,y as fractions of
# the upright full frame). Below these traced lines lie the canopy, antenna
# fairing, radar platform or hull. A three-source-pixel guard is applied.
EQUIPMENT = [
    [
        (0, 0.885),
        (0.065, 0.825),
        (0.16, 0.743),
        (0.28, 0.648),
        (0.39, 0.584),
        (0.48, 0.555),
        (0.55, 0.55),
        (0.64, 0.576),
        (0.73, 0.622),
        (0.82, 0.696),
        (0.91, 0.777),
        (1, 0.842),
    ],
    [
        (0, 0.689),
        (0.15, 0.755),
        (0.29, 0.81),
        (0.40, 0.824),
        (0.375, 0.900),
        (0.403, 0.919),
        (0.604, 0.64),
        (0.88, 0.64),
        (1, 0.774),
    ],
    [(0, 0.805), (0.115, 1.0)],
    [(0.91, 1.0), (1, 0.805)],
    [
        (0, 0.77),
        (0.146, 0.631),
        (0.411, 0.63),
        (0.60, 0.9),
        (0.586, 0.85),
        (0.73, 0.797),
        (0.88, 0.730),
        (1, 0.674),
    ],
]
# Dimensions of atlas rows are independent; leave a moat to protect filtered
# UV samples at tile boundaries. Media clocks always address this single image.
ATLAS_W, ATLAS_H = 3840, 1668
PLANE_RECT = [0, 0, SURFACE_SIZE, SURFACE_SIZE]
BOWL_RECT = [708, 0, SURFACE_SIZE, SURFACE_SIZE]
CAM_RECTS = [[1416 + i * (CAM_W + 4), 0, CAM_W, CAM_H] for i in IDS]
PANO_RECT = [0, 708, PANO_W, PANO_H]


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def rig_models(root):
    ik = read_json(root / "calibration/intrinsics.json")
    ek = read_json(root / "calibration/extrinsics.json")
    rig = []
    for i in IDS:
        intr = ik[f"omni_{i}"]
        ext = ek[f"omni{i}_high"]
        mat = Rotation.from_quat(ext["quaternion"]).as_matrix().astype("f")
        size = (intr["image_width"], intr["image_height"])
        rig.append(
            {
                "K": intr,
                "R": mat,
                "C": np.array(ext["translation"], "f"),
                "size": size,
                "yaw": float(np.degrees(np.arctan2(mat[1, 2], mat[0, 2]))),
            }
        )
    return rig


def source_mask(i, shape):
    # Vertices in source-frame coordinates: clockwise 90° produces upright
    # (U,V)=(h-1-v,u), so u=V and v=1-U for normalized raw coordinates.
    points = EQUIPMENT[i]
    pts = np.array(points + [(points[-1][0], 1.05), (points[0][0], 1.05)])
    h, w = shape
    raw_pts = np.rint(
        np.stack((pts[:, 1] * (w - 1), (1 - pts[:, 0]) * (h - 1)), axis=1)
    ).astype("i")
    mask = np.ones((h, w), np.uint8)
    cv2.fillPoly(mask, [raw_pts], 0)
    mask = cv2.erode(mask, np.ones((5, 5), "B"))
    mask[:2] = mask[-2:] = mask[:, :2] = mask[:, -2:] = 0
    return mask


def grid(n, span):
    tt = (0.5 - (np.arange(n, dtype=np.float32) + 0.5) / n) * span
    port, forward = np.meshgrid(tt, tt)
    return forward + CENTER[0], -port


def median_gravity(root, timestamps):
    nav = np.loadtxt(root / "navigation/ahrs.txt")
    selected = nav[
        (nav[:, 0] >= float(timestamps[0]) - 0.1)
        & (nav[:, 0] <= float(timestamps[-1]) + 0.1)
    ]
    if len(selected) == 0:
        raise ValueError("No overlapping AHRS records for clip")
    rot = Rotation.from_quat(selected[:, 1:5])
    gravity = np.median(rot.as_matrix()[:, 2, :], axis=0)
    return gravity / np.linalg.norm(gravity), np.percentile(
        rot.as_euler("xyz", degrees=True)[:, :2], [0, 50, 100], axis=0
    )


def surface_points(gravity, water_down, bowl):
    fwd, stbd = grid(SURFACE_SIZE, 2 * RADIUS)
    r = np.hypot(fwd - CENTER[0], stbd)
    # AHRS frame x toward bow, y starboard, z down. Fix datum below AHRS and
    # tilt the plane with the local gravity. Clip roll/pitch change is audited.
    down = (water_down * gravity[2] - gravity[0] * fwd - gravity[1] * stbd) / gravity[2]
    if bowl:
        down = down - RIM_H * (np.maximum(0, r - FLAT_R) / (RADIUS - FLAT_R)) ** 2
    return np.stack((fwd, stbd, down), axis=2), r


def pano_rays(w=PANO_W, h=PANO_H):
    yaw = ((np.arange(w, dtype="f") + 0.5) / w - 0.5) * (2 * np.pi)
    el = (0.5 - (np.arange(h, dtype="f") + 0.5) / h) * (np.pi / 2)
    cos = np.cos(el)[:, None]
    return np.stack(
        (
            cos * np.cos(yaw),
            cos * np.sin(yaw),
            np.broadcast_to(-np.sin(el)[:, None], cos.shape[:1] + yaw.shape),
        ),
        axis=2,
    )


@dataclass
class Layer:
    bounds: tuple
    maps: tuple
    weight: np.ndarray
    valid: np.ndarray


class Projection:
    def __init__(self, points, rig, spherical=False):
        self.shape = points.shape[:2]
        layers = []
        for i, cam in enumerate(rig):
            rays = points if spherical else points - cam["C"]
            local = rays @ cam["R"]
            depth = local[..., 2]
            # Reject rear-facing rays and the non-monotonic continuation of the
            # radial polynomial. Rays beyond this cap can fold back into the image.
            safe = np.maximum(depth, 1e-6)
            x = np.clip(local[..., 0] / safe, -2, 2)
            y = np.clip(local[..., 1] / safe, -2, 2)
            rr = x * x + y * y
            intr = cam["K"]
            k1, k2, p1, p2, k3 = intr["distortion_coefficients"]
            radial = 1 + rr * (k1 + rr * (k2 + rr * k3))
            u = (
                intr["focal_length"]
                * (x * radial + 2 * p1 * x * y + p2 * (rr + 2 * x * x))
                + intr["cc_x"]
            )
            v = (
                intr["focal_length"]
                * (y * radial + p1 * (rr + 2 * y * y) + 2 * p2 * x * y)
                + intr["cc_y"]
            )
            w, h = cam["size"]
            bounds = (u > 4) & (v > 4) & (u < w - 5) & (v < h - 5)
            # Evaluate against reduced-JPEG pixel centers, 2 source px/sample.
            u = ((u + 0.5) / 2 - 0.5).astype("f")
            v = ((v + 0.5) / 2 - 0.5).astype("f")
            valid = (depth > 0) & (rr < 2.55) & bounds
            if not spherical:
                mask = source_mask(i, (h // 2, w // 2))
                water = cv2.remap(mask, u, v, cv2.INTER_NEAREST)
                valid &= water.astype(bool)
            dist = np.minimum.reduce([u, v, w / 2 - u - 1, h / 2 - v - 1])
            cos_axis = 1 / np.sqrt(1 + rr)
            weights = np.where(
                valid, cos_axis**14 * np.clip(dist / 22.0, 0.01, 1), 0
            ).astype("f")
            layers.append((u, v, weights))
        total = np.sum([l[2] for l in layers], axis=0)
        self.valid = total > 0
        self.overlap = np.sum([l[2] > 0 for l in layers], axis=0)
        self.layers = []
        for u, v, w in layers:
            ys, xs = np.where(w > 0)
            if not len(ys):
                self.layers.append(None)
                continue
            bounds = (slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1))
            weight = w[bounds] / np.maximum(total[bounds], 1e-12)
            maps = cv2.convertMaps(u[bounds], v[bounds], cv2.CV_16SC2)
            self.layers.append(Layer(bounds, maps, weight, w[bounds] > 0))

    def compose(self, images, gains):
        output = np.zeros((*self.shape, 3), dtype="f")
        for k, layer in enumerate(self.layers):
            if layer is None:
                continue
            sampled = cv2.remap(images[k], *layer.maps, cv2.INTER_LINEAR)
            output[layer.bounds] += sampled * (layer.weight[..., None] * gains[k])
        return np.clip(output, 0, 255).astype("B")

    def warped(self, images):
        result = []
        for k, l in enumerate(self.layers):
            image = np.zeros((*self.shape, 3), dtype="B")
            mask = np.zeros(self.shape, bool)
            if l is not None:
                image[l.bounds] = cv2.remap(images[k], *l.maps, cv2.INTER_LINEAR)
                mask[l.bounds] = l.valid
            result.append((image, mask))
        return result


def panorama_water_reference(rig, gravity, water_down):
    # For each heading sample the five actual lens masks. Find the lower edge of
    # the contiguous usable image below the horizon, including physical occluders.
    yaw_step = 0.5
    yaw = np.deg2rad(np.arange(0, 360, yaw_step, dtype="f"))[None, :]
    # The rendered optical panorama ends at -45 degrees. Its lower extension
    # uses water-plane texels, including the softened unobserved region.
    # Those visual estimates have no effect on this camera's measured visibility.
    elevation_deg = np.arange(0, -45.25, -0.25, dtype="f")
    el = np.deg2rad(elevation_deg)[:, None]
    rays = np.stack(
        np.broadcast_arrays(np.cos(el) * np.cos(yaw), np.cos(el) * np.sin(yaw), -np.sin(el)),
        axis=-1,
    )
    rays_to_cameras = Projection(rays, rig, spherical=True)
    clear_weight = np.zeros(rays.shape[:2], dtype="f")
    for i, layer in enumerate(rays_to_cameras.layers):
        if layer is None:
            continue
        w, h = rig[i]["size"]
        valid_image = source_mask(i, (h // 2, w // 2)).astype("f")
        visibility = cv2.remap(valid_image, *layer.maps, cv2.INTER_LINEAR)
        clear_weight[layer.bounds] += layer.weight * visibility
    # A blended pixel can still show the boat if a second contributing camera
    # sees its mast or roof. Require almost the whole panorama blend to be
    # equipment-free, and reject isolated holes below the first obstruction.
    clear = np.logical_and.accumulate(clear_weight >= 0.995, axis=0)
    lowest = np.maximum(clear.sum(axis=0) - 1, 0)
    # Guard for interpolation at steep hardware edges and small differences
    # between the traced equipment contour and the textile outline. Lift the
    # lower boundary by another 0.75 degrees and take its local upper envelope.
    floor = elevation_deg[lowest]
    floor = np.maximum.reduce([np.roll(floor, i) for i in (-2, -1, 0, 1, 2)]) + 0.75
    return {
        "opticalCenterFRD": np.mean([c["C"] for c in rig], axis=0, dtype=np.float64).tolist(),
        "downNormalFRD": np.asarray(gravity, dtype=np.float64).tolist(),
        "waterDownAtOriginM": float(water_down),
        "minVisibleElevationDeg": np.minimum(floor, 0).tolist(),
    }


def read_images(base, frame, rig):
    imgs = []
    for i in IDS:
        p = base / "omni" / f"cam_{i}" / f"{frame:06d}.jpg"
        if not p.exists():
            raise FileNotFoundError(p)
        im = cv2.imread(
            str(p), cv2.IMREAD_REDUCED_COLOR_2 | cv2.IMREAD_IGNORE_ORIENTATION
        )
        w, h = rig[i]["size"]
        if im is None or im.shape[:2] != (h // 2, w // 2):
            raise ValueError(f"Unreadable or wrongly sized image: {p}")
        imgs.append(im)
    return imgs


def horizon_matches(pano, images):
    # Use shoreline/bridge and sky above the canopy, with the lowest permitted
    # elevation at about -6 degrees. No underwater/canopy features enter the fit.
    warped = pano.warped(images)
    grays = [cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) for bgr, _ in warped]
    band = np.zeros(pano.shape, bool)
    band[int(MATCH_H * 0.26) : int(MATCH_H * 0.565)] = True
    sift = cv2.SIFT_create(nfeatures=900)
    matcher = cv2.BFMatcher()
    result = {}
    for i in IDS:
        j = (i + 1) % 5
        overlap = warped[i][1] & warped[j][1] & band
        a, b = grays[i], grays[j]
        light = overlap & (a > 22) & (b > 22) & (a < 235) & (b < 235)
        ratios = np.log((b[light][::17] + 1.0) / (a[light][::17] + 1.0))
        feat = [
            sift.detectAndCompute(gray, overlap.astype("B") * 255) for gray in (a, b)
        ]
        (ka, da), (kb, db) = feat
        pairs = []
        if da is not None and db is not None and min(len(da), len(db)) >= 2:
            reverse = {
                m.queryIdx: m.trainIdx
                for m, n in matcher.knnMatch(db, da, k=2)
                if m.distance < 0.75 * n.distance
            }
            for m, n in matcher.knnMatch(da, db, k=2):
                p = np.array(ka[m.queryIdx].pt)
                q = np.array(kb[m.trainIdx].pt)
                if (
                    m.distance < 0.75 * n.distance
                    and reverse.get(m.trainIdx) == m.queryIdx
                    and np.linalg.norm(p - q) < 15
                ):
                    pairs.append([p, q])
        result[(i, j)] = (np.asarray(pairs).reshape(-1, 2, 2), ratios)
    return result


def angular_rays(uv):
    yaw = ((uv[:, 0] + 0.5) / MATCH_W - 0.5) * 2 * np.pi
    el = (0.5 - (uv[:, 1] + 0.5) / MATCH_H) * np.pi / 2
    return np.stack(
        (np.cos(el) * np.cos(yaw), np.cos(el) * np.sin(yaw), -np.sin(el)), axis=-1
    )


def distorted_pixels(uv, camera):
    """Convert a matched feature's location on the nominal sphere back to its raw observation."""
    directions = angular_rays(uv) @ camera["R"]
    direction = np.ascontiguousarray(directions, dtype="d").reshape(-1, 1, 3)
    dist = np.array(camera["K"]["distortion_coefficients"])
    pts, _ = cv2.projectPoints(direction, np.zeros(3), np.zeros(3), np.eye(3), dist)
    return pts


def fit_cameras(samples, rig):
    observations = []
    lights = []
    log_ratios = {}
    for i in IDS:
        j = (i + 1) % 5
        pairs = np.concatenate([s[(i, j)][0] for s in samples])
        if len(pairs) < 8:
            raise ValueError(f"Too few matched shore features for optical pair {i}-{j}")
        observations.append(
            (
                i,
                j,
                distorted_pixels(pairs[:, 0], rig[i]),
                distorted_pixels(pairs[:, 1], rig[j]),
            )
        )
        log_ratio = float(np.median(np.concatenate([s[(i, j)][1] for s in samples])))
        log_ratios[f"{i}-{j}"] = log_ratio
        row = np.zeros(5)
        row[i] = 1
        row[j] = -1
        lights.append((row, log_ratio))

    # All five nominal pairs displace shore details horizontally in the same
    # direction around the loop. Adjusting rotations alone cannot close it.
    # Keep positions, principal points, Brown coefficients and bow direction
    # fixed, fitting one common (bounded) fractional focal-scale residual and
    # four small rotations. Use two timestamps; test three excluded stations.
    def residual(x):
        correction = Rotation.from_rotvec(
            np.vstack(([0.0, 0.0, 0.0], x[:12].reshape(4, 3)))
        )
        scale = 1.0 + x[12]
        differences = []
        for i, j, a, b in observations:
            body = []
            for k, points in [(i, a), (j, b)]:
                normalized = getattr(cv2, "undistortPointsIter", cv2.undistortPoints)(
                    points / scale,
                    np.eye(3),
                    np.array(rig[k]["K"]["distortion_coefficients"]),
                    R=None,
                    P=None,
                    criteria=(
                        cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS,
                        40,
                        1e-12,
                    ),
                ).reshape(-1, 2)
                rays = np.column_stack((normalized, np.ones(len(normalized))))
                rays /= np.linalg.norm(rays, axis=1)[:, None]
                body.append(correction[k].apply(rays @ rig[k]["R"].T))
            differences.append((body[0] - body[1]).ravel() * (MATCH_W / (2 * np.pi)))
        return np.concatenate(differences)

    sol = least_squares(
        residual, np.zeros(13), bounds=(-0.06, 0.06), loss="soft_l1", f_scale=0.6
    )
    rotvec = np.vstack((np.zeros(3), sol.x[:12].reshape(4, 3)))
    scale = 1.0 + sol.x[12]
    lights.append((np.ones(5), 0.0))
    A, b = zip(*lights)
    gains = np.clip(np.exp(np.linalg.lstsq(A, b, rcond=None)[0]), 0.78, 1.25)
    return rotvec, scale, gains.astype("f"), log_ratios


def match_stats(samples):
    result = {}
    for i in IDS:
        j = (i + 1) % 5
        pts = np.concatenate([s[(i, j)][0] for s in samples])
        d = np.linalg.norm(pts[:, 0] - pts[:, 1], axis=1)
        result[f"{i}-{j}"] = {
            "matches": len(pts),
            "median_px": float(np.median(d)) if len(pts) else None,
            "p90_px": float(np.percentile(d, 90)) if len(pts) else None,
        }
    return result


class Encoder:
    def __init__(self, path, width, height, fps, cleanup):
        self.destination = path
        with NamedTemporaryFile(dir=path.parent, suffix=".mp4", delete=False) as stream:
            self.path = Path(stream.name)
        cleanup.callback(self.path.unlink, missing_ok=True)
        args = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{width}x{height}",
            "-r",
            str(fps),
            "-i",
            "pipe:0",
            "-an",
            "-vcodec",
            "libx264",
            "-threads",
            "4",
            "-preset",
            "veryfast",
            "-crf",
            "20",
            "-pix_fmt",
            "yuv420p",
            "-bf",
            "0",
            "-g",
            "10",
            "-movflags",
            "+faststart",
            "-metadata",
            "artist=Dongha Chung, Jonghwi Kim, Changyu Lee, Jinwhan Kim (KAIST MORIN)",
            "-metadata",
            "comment=Derived from Pohang Canal Dataset, CC BY-NC 4.0; calibrated remap, feathered seams and exposure balance.",
            str(self.path),
        ]
        self.proc = subprocess.Popen(args, stdin=subprocess.PIPE)

    def push(self, bgr):
        self.proc.stdin.write(memoryview(np.ascontiguousarray(bgr)).cast("B"))

    def close(self):
        self.proc.stdin.close()
        if self.proc.wait():
            raise RuntimeError(f"Video encoding failed: {self.path}")


def attach_tile(atlas, rect, image):
    x, y, w, h = rect
    atlas[y : y + h, x : x + w] = image


def hull_mask(n):
    uv = np.rint(n / 2 - 0.5 - (OUTLINE - CENTER)[:, ::-1] * n / (2 * RADIUS)).astype(
        "i"
    )
    mask = np.zeros((n, n), "B")
    cv2.fillPoly(mask, [uv], 1)
    return mask.astype(bool)


class SoftWater:
    """Extend only low-frequency measured colours into the display's missing area."""

    def __init__(self, observed):
        self.mask = observed.astype("B")
        # Preserve original pixels more than 0.5 m inside the observed region.
        # A short shoulder on the measured side avoids a cutout around the blur.
        distance = cv2.distanceTransform(self.mask, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        ramp = np.clip(distance / (0.5 * SURFACE_SIZE / (2 * RADIUS)), 0, 1)
        self.detail = (ramp * ramp * (3 - 2 * ramp))[..., None]

        # Static support at each colour-pyramid level. The coarsest level has
        # evidence even in the wide patch in front of the bow.
        self.weights = [self.mask.astype("f")]
        while min(self.weights[-1].shape) > 4:
            self.weights.append(cv2.pyrDown(self.weights[-1]))

    def render(self, image):
        # Pool current-frame samples only. A zero-weight texel (including the
        # vessel itself) contributes no colour at any level of the pyramid.
        mass = image.astype("f") * self.mask[..., None]
        colours = []
        for weight in self.weights[1:]:
            mass = cv2.pyrDown(mass)
            colours.append(mass / np.maximum(weight[..., None], 1.e-6))
        fill = colours[-1]
        for level in range(len(colours) - 2, 1, -1):
            weight = self.weights[level + 1]
            coarse = cv2.pyrUp(fill, dstsize=weight.shape[::-1])
            # Thinly supported samples borrow from their broader neighbourhood.
            alpha = np.clip(weight[..., None] / .55, 0, 1)
            fill = coarse + alpha * (colours[level] - coarse)
        # The finest estimated scale is 8 source texels. Even next to an edge,
        # repeated waves, deck markings or other sharp invented detail cannot appear.
        fill = cv2.resize(fill, self.mask.shape[::-1], interpolation=cv2.INTER_CUBIC)
        return np.rint(np.clip(fill + self.detail * (image - fill), 0, 255)).astype("B")


def seam_crop(projection, raw_images):
    warped = projection.warped(raw_images)
    middle = MATCH_W // 2 + int(MATCH_W * 108 / 360)
    region = (slice(150, 273), slice(middle - 44, middle + 44))
    a, b = warped[1][0][region], warped[2][0][region]
    if not np.all(warped[1][1][region] & warped[2][1][region]):
        raise ValueError("Bridge detail must be visible in both source cameras")
    return cv2.addWeighted(a, 0.5, b, 0.5, 0)


def seam_figure(path, before, after, frame):
    scale = 4
    w, h = before.shape[1] * scale, before.shape[0] * scale
    board = Image.new("RGB", (2 * w + 40, h + 120), "#16262d")
    draw = ImageDraw.Draw(board)
    draw.text((14, 8), "桥栏接缝", font=font(25), fill="#f2f6f1")
    draw.text(
        (board.width - 16, 16),
        f"POHANG 00  /  {frame:06d}",
        anchor="rt",
        font=font(16),
        fill="#a4c9c3",
    )
    for i, (tile, label) in enumerate([(before, "原始标定"), (after, "局部校正后")]):
        x = 14 + i * (w + 12)
        draw.text((x, 46), label, font=font(17), fill="#dcebe7")
        image = Image.fromarray(cv2.cvtColor(tile, cv2.COLOR_BGR2RGB)).resize(
            (w, h), Image.Resampling.BICUBIC
        )
        board.paste(image, (x, 76))
    draw.text(
        (14, h + 85),
        "同一像素窗口 · 两路等权叠加 · 4 倍放大 · 该帧未参与拟合",
        font=font(16),
        fill="#c0d2cc",
    )
    board.save(path, quality=94)


def export(args, cleanup):
    cv2.setNumThreads(3)
    base, out, report = args.data, args.out, args.report
    out.mkdir(parents=True, exist_ok=True)
    report.mkdir(parents=True, exist_ok=True)
    frames = list(range(args.start, args.start + args.count))
    paired = {
        int(n): t
        for t, n in (
            s.split()[:2]
            for s in (base / "omni/timestamp.txt").read_text().splitlines()
            if s.strip()
        )
    }
    if paired.get(6000, "").rstrip("0") != "1625124949.160729":
        raise ValueError(
            "The installed equipment mask and calibrated residual belong to pohang00."
        )
    timestamps = [paired[n] for n in frames]
    if np.min(np.diff(np.array(timestamps, float))) <= 0:
        raise ValueError("Non-increasing source timestamps")
    rig = rig_models(base)
    gravity, angles = median_gravity(base, timestamps)
    planes, r = surface_points(gravity, args.water_down, False)
    bowls, _ = surface_points(gravity, args.water_down, True)
    hull = hull_mask(SURFACE_SIZE)
    # Fit once from the fixed training stations, even when re-exporting only a
    # smaller interval. This keeps the same calibrated rig across the full clip.
    fit_frames = [6000, 6075]
    check_frames = [6036, 6111, 6149]
    inputs = {n: read_images(base, n, rig) for n in fit_frames + check_frames}
    sphere = pano_rays(MATCH_W, MATCH_H)
    published_pano = Projection(sphere, rig, True)
    fit_samples = [horizon_matches(published_pano, inputs[n]) for n in fit_frames]
    raw_checks = match_stats(
        [horizon_matches(published_pano, inputs[n]) for n in check_frames]
    )
    rotvec, focal_scale, gains, deltas = fit_cameras(fit_samples, rig)
    # Retain a directly comparable seam crop from each projection of the held-out
    # bridge, before/after applying the residual, in addition to fused panorama.
    chk_frame = check_frames[0]

    before = seam_crop(published_pano, inputs[chk_frame])
    for k in IDS:
        rig[k]["R"] = (
            Rotation.from_rotvec(rotvec[k]).as_matrix() @ rig[k]["R"]
        ).astype("f")
        rig[k]["K"]["focal_length"] *= focal_scale
    plan = Projection(planes, rig)
    bowl = Projection(bowls, rig)
    plan_display = SoftWater(plan.valid & ~hull)
    bowl_display = SoftWater(bowl.valid & ~hull)
    coverage_urls = {}
    for name, display in [("plane", plan_display), ("bowl", bowl_display)]:
        filename = f"coverage-{name}.png"
        if not cv2.imwrite(str(out / filename), display.mask * 255):
            raise OSError(f"Could not write coverage mask: {out / filename}")
        coverage_urls[name] = f"assets/pohang/{filename}"
    pano = Projection(sphere, rig, True)
    del planes, bowls, sphere, published_pano
    features = match_stats([horizon_matches(pano, inputs[n]) for n in check_frames])
    after = seam_crop(pano, inputs[chk_frame])
    seam_figure(report / "bridge-seam-before-after.jpg", before, after, chk_frame)
    del inputs, fit_samples
    del pano
    pano = Projection(pano_rays(), rig, True)
    atlas_video = Encoder(out / "atlas.mp4", ATLAS_W, ATLAS_H, 10, cleanup)
    pano_video = Encoder(report / "pohang-panorama.mp4", PANO_W, PANO_H, 10, cleanup)
    try:
        for ix, n in enumerate(frames):
            source = read_images(base, n, rig)
            atlas = np.full((ATLAS_H, ATLAS_W, 3), 32, "B")
            top = plan_display.render(plan.compose(source, gains))
            b = bowl_display.render(bowl.compose(source, gains))
            p = pano.compose(source, gains)
            attach_tile(atlas, PLANE_RECT, top)
            attach_tile(atlas, BOWL_RECT, b)
            attach_tile(atlas, PANO_RECT, p)
            for k, rect in enumerate(CAM_RECTS):
                preview = cv2.rotate(
                    cv2.resize(source[k], (CAM_H, CAM_W), interpolation=cv2.INTER_AREA),
                    cv2.ROTATE_90_CLOCKWISE,
                )
                attach_tile(atlas, rect, preview)
            atlas_video.push(atlas)
            pano_video.push(p)
            if ix == 0 or ix == len(frames) - 1:
                cv2.imwrite(
                    str(report / f"panorama-{n:06d}.jpg"),
                    p,
                    [cv2.IMWRITE_JPEG_QUALITY, 94],
                )
            if ix == 0:
                cv2.imwrite(
                    str(report / "first-frame-atlas.jpg"),
                    atlas,
                    [cv2.IMWRITE_JPEG_QUALITY, 94],
                )
                for k, img in enumerate(source):
                    m = source_mask(k, img.shape[:2])
                    view = img.copy()
                    view[m == 0] = np.round(view[m == 0] * 0.40 + [28, 10, 65]).astype(
                        "B"
                    )
                    edge = cv2.Canny(m * 255, 10, 40) > 0
                    view[edge] = (15, 145, 255)
                    vis = cv2.resize(
                        cv2.rotate(view, cv2.ROTATE_90_CLOCKWISE),
                        (256, 308),
                        interpolation=cv2.INTER_AREA,
                    )
                    if k == 0:
                        panel = np.empty((308, 256 * 5, 3), "B")
                    panel[:, 256 * k : 256 * (k + 1)] = vis
                cv2.imwrite(
                    str(report / "source-masks.jpg"),
                    panel,
                    [cv2.IMWRITE_JPEG_QUALITY, 94],
                )
            if ix % 25 == 0:
                print(f"encoded {ix + 1}/{len(frames)}", flush=True)
    finally:
        atlas_video.close()
        pano_video.close()
    from vessel_surround.video_clock import restore_capture_timing

    for path in (atlas_video.path, pano_video.path):
        restore_capture_timing(path, timestamps, nominal_fps=10)
    for encoder in (atlas_video, pano_video):
        encoder.path.chmod(0o644)
        encoder.path.replace(encoder.destination)
    cameras = [
        {
            "id": f"camera{k}",
            "label": NAMES[k],
            "rect": CAM_RECTS[k],
            "headingDeg": round(rig[k]["yaw"], 2),
        }
        for k in IDS
    ]
    clip = {
        "id": f"pohang00 · {frames[0]:06d}–{frames[-1]:06d}",
        "src": "assets/pohang/atlas.mp4",
        "fps": 10,
        "frameCount": len(frames),
        "timestamps": timestamps,
        "frameIds": [f"{n:06d}" for n in frames],
        "size": [ATLAS_W, ATLAS_H],
        "plane": PLANE_RECT,
        "bowl": BOWL_RECT,
        "coverage": coverage_urls,
        "panorama": PANO_RECT,
        "panoramaElevationDeg": [-45, 45],
        "waterReference": panorama_water_reference(rig, gravity, args.water_down),
        "cameras": cameras,
    }
    manifest = {
        "dataset": "Pohang Canal Dataset",
        "scaleVerified": False,
        "center_xy": CENTER,
        "hull_xy": OUTLINE.tolist(),
        "topRadiusM": TOP_R,
        "spanM": 2 * RADIUS,
        "bowl": {"radiusM": RADIUS, "flatRadiusM": FLAT_R, "rimHeightM": RIM_H},
        "sourceSize": [2464, 2048],
        "clip": clip,
    }
    write_json(out / "manifest.json", manifest)
    stats = {}
    for name, s, area in [
        ("plane", plan, (r <= TOP_R) & ~hull),
        ("bowl", bowl, (r <= RADIUS) & ~hull),
        ("panorama", pano, np.ones(pano.shape, bool)),
    ]:
        stats[name] = {
            "observed_px": int((s.valid & area).sum()),
            "total_px": int(area.sum()),
            "overlap_px": int(((s.overlap > 1) & area).sum()),
            "observed_fraction": float(s.valid[area].mean()),
        }
    write_json(
        report / "projection-check.json",
        {
            "sequence": "pohang00",
            "first": frames[0],
            "last": frames[-1],
            "trainingFrames": fit_frames,
            "independentCheckFrames": check_frames,
            "coverage": stats,
            "heading_clockwise_deg": [c["headingDeg"] for c in cameras],
            "gains": gains.tolist(),
            "adjacent_horizon_log_intensity_differences": deltas,
            "adjacent_horizon_registration_before_px": raw_checks,
            "adjacent_horizon_registration_after_px": features,
            "per_camera_rotation_vector_AHRS_deg": np.degrees(rotvec).tolist(),
            "shared_focal_scale": focal_scale,
            "match_panorama_width": MATCH_W,
            "seam_crop": {
                "frame": chk_frame,
                "cameras": [1, 2],
                "left": "published",
                "right": "camera_angles_and_shared_focal_scale_refined",
                "magnification": 4,
            },
            "source_body": "AHRS x-forward y-starboard z-down; provided quaternion xyzw maps raw optical frame to AHRS",
            "camera_mount": "high; optical centres ~2.75m above AHRS; imagery looks down onto canopy",
            "rig_to_body_center_xy_m": CENTER,
            "boat_length_beam_m": [7.9, 2.6],
            "water_down_at_ahrs_m": args.water_down,
            "ahrs_median_down": gravity.tolist(),
            "roll_pitch_min_median_max_deg": angles.tolist(),
            "panorama": "Cyclic distant-direction equirectangular, 360x90 degrees, centered on bow, positive yaw starboard. Raw canopy retained.",
            "source_mask_profile": "pohang00 high mast 006000–006149 only; near hull and equipment excluded from plane/bowl",
            "qualifications": "Figure 3 hull station and waterline are estimates. Subject to heave, local depth, parallax and vessel occlusion. No measured berth clearance.",
        },
    )
    print(json.dumps(stats), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/pohang/pohang00")
    parser.add_argument("--start", type=int, default=6000)
    parser.add_argument("--count", type=int, default=150)
    parser.add_argument("--water-down", type=float, default=0.45)
    parser.add_argument("--out", type=Path, default=ROOT / "viewer/assets/pohang")
    parser.add_argument("--report", type=Path, default=ROOT / "results/pohang")
    opts = parser.parse_args()
    if opts.count < 2 or opts.start < 6000 or opts.start + opts.count > 6150:
        parser.error(
            "The traced high-mast equipment mask is verified only for pohang00 frames 6000–6149."
        )
    with ExitStack() as cleanup:
        export(opts, cleanup)
