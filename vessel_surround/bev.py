"""Inverse-map body coordinates into raw cameras. Adapted from Open-3D-Surround-View
pipeline/bev_2d/stitching_bev.py and render_bev.py (MIT, see third_party).
"""

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Layer:
    rgb: np.ndarray
    valid: np.ndarray
    score: np.ndarray


def hull_from_rig(cameras):
    """Schematic footprint around the four mounts. WSBEV supplies no hull mesh."""
    fore = cameras["front"].centre[0]
    aft = cameras["back"].centre[0]
    port = cameras["left"].centre[1]
    starboard = cameras["right"].centre[1]
    length = fore - aft
    beam = port - starboard
    cx, cy = (fore + aft) / 2, (port + starboard) / 2
    # Taper before the bow and round the stern; mounts stay on or inside hull.
    outline = np.array(
        [
            (0.55, 0),
            (0.44, 0.32),
            (0.27, 0.49),
            (0.10, 0.52),
            (-0.37, 0.52),
            (-0.51, 0.40),
            (-0.53, 0.25),
            (-0.53, -0.25),
            (-0.51, -0.40),
            (-0.37, -0.52),
            (0.10, -0.52),
            (0.27, -0.49),
            (0.44, -0.32),
        ]
    )
    return (cx, cy), outline * (length, beam) + (cx, cy)


def grid(center, span, pixels, water_z):
    """Square BEV pixel centres, +X at the top and +Y at the left."""
    ds = span / pixels
    d = (pixels / 2 - 0.5 - np.arange(pixels, dtype=np.float32)) * ds
    y, x = np.meshgrid(d + center[1], d + center[0])
    return np.stack((x, y, np.full_like(x, water_z)), axis=-1)


def hull_mask(xyz, polygon):
    # Convex outline; each interior point lies on the same side of every edge.
    x, y = xyz[..., 0], xyz[..., 1]
    inside = np.ones(x.shape, bool)
    for a, b in zip(polygon, np.roll(polygon, -1, axis=0)):
        inside &= (b[0] - a[0]) * (y - a[1]) >= (b[1] - a[1]) * (x - a[0])
    return inside


def project_layers(cameras, xyz, polygon):
    hull = hull_mask(xyz, polygon)
    layers = {}
    for name, cam in cameras.items():
        u, v, valid = cam.project(xyz)
        valid &= ~hull
        rgb = cv2.remap(cam.image, u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        rgb[~valid] = 0
        # Fade near a measured/excluded image boundary, but never erase a lone
        # observation. Rank views by incident angle throughout the overlap.
        edge_map = cv2.distanceTransform(cam.footprint.astype(np.uint8), cv2.DIST_L2, 3)
        edge = cv2.remap(edge_map, u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        delta = xyz - cam.centre
        cosine = (delta @ cam.axis) / np.maximum(np.linalg.norm(delta, axis=-1), 1e-8)
        score = np.maximum(0.05, 1 + cosine) * (0.18 + 0.82 * np.clip(edge / 32, 0, 1))
        layers[name] = Layer(rgb, valid, np.where(valid, score, 0).astype(np.float32))
    return layers, hull


def blend(layers, power=6, gains=None):
    """Normalized positive weights ensure coverage exactly equals the mask union."""
    best = np.maximum.reduce([p.score for p in layers.values()])
    total = np.zeros_like(best)
    photo = np.zeros((*best.shape, 3), np.float32)
    for name, p in layers.items():
        w = (p.score / np.maximum(best, 1e-8)) ** power
        gain = gains[name] if gains is not None else 1.0
        photo += p.rgb * (gain * w)[..., None]
        total += w
    rgb = np.rint(np.clip(photo / np.maximum(total[..., None], 1e-8), 0, 255)).astype(np.uint8)
    return rgb, total > 0


def exposure_gains(layers):
    """Bounded scalar exposure per camera, fitted to low-gradient overlap samples.

    Use disjoint tiles to decide whether gains improve the measured mismatch.
    Scalar gains preserve each camera's channel ratios. Specular water and
    vertical edges can remain different in the two views.
    """
    import itertools

    names = list(layers)
    luma = {k: cv2.cvtColor(p.rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) for k, p in layers.items()}
    quiet = {}
    for k, p in layers.items():
        lo = cv2.erode(luma[k], np.ones((5, 5), np.uint8))
        hi = cv2.dilate(luma[k], np.ones((5, 5), np.uint8))
        quiet[k] = p.valid & (hi - lo < 16) & (lo > 25) & (hi < 226)
    h, w = next(iter(quiet.values())).shape
    y, x = np.ogrid[:h, :w]
    fit = ((y // 32 + x // 32) % 2 == 0) & (y % 3 == 0) & (x % 3 == 0)
    check = ((y // 32 + x // 32) % 2 != 0) & (y % 3 == 0) & (x % 3 == 0)
    rows = []
    targets = []
    probes = []
    for i, j in itertools.combinations(range(len(names)), 2):
        a, b = names[i], names[j]
        overlap = quiet[a] & quiet[b]
        mask = overlap & fit
        hold = overlap & check
        if mask.sum() < 40 or hold.sum() < 40:
            continue
        row = np.zeros(len(names))
        row[i], row[j] = 1, -1
        rows.append(row)
        targets.append(float(np.median(np.log(luma[b][mask] / luma[a][mask]))))
        probes.append((i, j, luma[a][hold], luma[b][hold]))
    gain = np.ones(len(names))
    if rows:
        # A small prior favours the original image exposures when evidence conflicts.
        mat = np.vstack([rows, 0.2 * np.eye(len(names))])
        sol = np.linalg.lstsq(mat, np.r_[targets, np.zeros(len(names))], rcond=None)[0]
        gain = np.exp(np.clip(sol, -np.log(1.12), np.log(1.12)))

    def errors(g):
        return {
            names[i] + "+" + names[j]: float(np.median(abs(g[i] * a - g[j] * b))) for i, j, a, b in probes
        }

    before = errors(np.ones(len(names)))
    after = errors(gain)
    if probes and np.mean(list(after.values())) >= np.mean(list(before.values())):
        gain[:] = 1
        after = before.copy()
    return dict(zip(names, map(float, gain))), {
        "holdout_median_abs_luma_before": before,
        "holdout_median_abs_luma_after": after,
    }
