"""Export unlabelled, metric-registered WSBEV textures from completed phase-one runs.

Run from the workspace with python export_viewer.py. The two archived scene frames
share a calibration, hull outline and water level; changing frame changes imagery.
"""

import argparse
import json
import shutil
import zipfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from vessel_surround.bev import blend, grid, project_layers
from vessel_surround.figures import font, observed, pixel
from vessel_surround.wsbev import load_frame

ROOT = Path(__file__).resolve().parent
FRAMES = ("seq2_00001", "seq2_00026")
HULL_BASE = (35, 49, 57)


def read_scene(data, frame, audit):
    size = tuple(audit["cameras"]["front"]["assumed_calibration_size_px"])
    cameras = load_frame(data, frame, size)
    profile = audit["profile"]
    for name, cam in cameras.items():
        if profile:
            cameras[name] = cam = cam.with_residual(**profile["cameras"][name])
        previous = audit["cameras"][name]
        if (
            previous["calibration_sha256"] != cam.audit["calibration_sha256"]
            or not np.allclose(previous["body_to_camera_4x4"], cam.body_to_camera)
            or not np.allclose(previous["K_used_px"], cam.K)
        ):
            raise ValueError(f"Camera geometry differs from phase one: {frame}/{name}")
    return cameras


def copy_original(source, destination):
    if "!/" in source:
        archive, member = source.split("!/", 1)
        with zipfile.ZipFile(archive) as zf, zf.open(member) as src, destination.open("wb") as dst:
            shutil.copyfileobj(src, dst)
    else:
        shutil.copyfile(source, destination)


def bowl_points(xyz, center, shape):
    pts = xyz.copy()
    radius = np.linalg.norm(pts[..., :2] - center, axis=-1)
    flat = shape["flatRadiusM"]
    rise = shape["rimHeightM"] * (np.maximum(0, radius - flat) / (shape["radiusM"] - flat)) ** 2
    pts[..., 2] += rise
    return pts


def display_texture(layers, hull, gains):
    rgb, valid = blend(layers, gains=gains)
    texture = observed(rgb, valid)
    texture[hull] = HULL_BASE
    return texture, valid


def bounds(mask):
    y, x = np.nonzero(mask)
    if not len(x):
        return None
    return [int(x.min()), int(y.min()), int(x.max()), int(y.max())]


def draw_mask_check(path, frame, plane, center, span, hull, inside, raw_count, seen):
    """Full context plus a common crop of the coverage/footprint overlay."""
    n = inside.shape[0]
    outside_blind = (~inside) & (~seen)
    raw_inside = inside & (raw_count > 0)
    raw_dark = inside & (raw_count == 0)
    uv = pixel(hull, center, span, n)
    outlines = plane.copy()
    cv2.polylines(outlines, [uv], True, (246, 244, 221), 2, cv2.LINE_AA)
    overlay = (plane.astype(float) * 0.34).astype(np.uint8)
    has_single = (raw_count == 1) & ~inside
    has_overlap = (raw_count > 1) & ~inside
    overlay[has_single] = (79, 123, 142)
    overlay[has_overlap] = (141, 170, 174)
    overlay[raw_dark] = (30, 43, 55)
    overlay[raw_inside] = (246, 174, 87)
    overlay[outside_blind] = (157, 84, 113)
    yy, xx = np.ogrid[:n, :n]
    overlay[outside_blind & ((xx + yy) % 9 < 2)] = (224, 155, 173)
    cv2.polylines(overlay, [uv], True, (243, 244, 227), 2, cv2.LINE_AA)

    # Crop based on the actual central connected region, with a working margin.
    l, t, r, b = bounds(inside | outside_blind)
    margin = round(n / span * 0.65)
    cx, cy = (l + r) / 2, (t + b) / 2
    half = max(r - l, b - t) / 2 + margin
    crop = tuple(round(v) for v in (cx - half, cy - half, cx + half, cy + half))
    image = Image.new("RGB", (1176, 762), (18, 30, 41))
    draw = ImageDraw.Draw(image)
    draw.text((32, 19), "船体遮罩与四路有效采样", font=font(31), fill=(243, 244, 235))
    draw.text(
        (34, 72),
        f"WSBEV   /   {frame}     ·     同尺度水面局部     ·     船艏朝上",
        font=font(20),
        fill=(177, 198, 207),
    )
    tiles = [(outlines, "实拍投影与船体边界"), (overlay, "船体遮罩前的四路覆盖与边界")]
    for i, (photo, title) in enumerate(tiles):
        x = 32 + i * 572
        draw.text((x, 112), title, font=font(21), fill=(237, 242, 240))
        tile = Image.fromarray(photo).crop(crop).resize((508, 508), Image.Resampling.NEAREST)
        image.paste(tile, (x, 155))
    legend = [
        ((30, 43, 55), "船内原本无采样"),
        ((246, 174, 87), "船内被遮罩剔除"),
        ((157, 84, 113), "船外无有效采样"),
        ((79, 123, 142), "单路覆盖"),
        ((141, 170, 174), "多路重叠"),
    ]
    x = 32
    for color, label in legend:
        draw.rectangle((x, 704, x + 16, 720), fill=color, outline=(180, 192, 196))
        draw.text((x + 25, 694), label, font=font(19), fill=(231, 236, 235))
        x += 27 + round(draw.textlength(label, font=font(19))) + 29
    image.save(path)


def sampling_quality(cameras, center, span, water_z, hull, shape):
    """Dominant-view finite differences along outgoing horizontal radius, not navigation precision."""
    xyz = grid(center, span, 480, water_z)
    d = xyz[..., :2] - center
    r = np.linalg.norm(d, axis=-1)
    step = 0.05
    farther = xyz.copy()
    farther[..., :2] += step * d / np.maximum(r[..., None], 0.01)
    summary = {}
    for key in ("plane", "bowl"):
        p, q = xyz, farther
        if key == "bowl":
            p = bowl_points(xyz, center, shape)
            q = bowl_points(farther, center, shape)
        layers, _ = project_layers(cameras, p, hull)
        scores = np.stack([layer.score for layer in layers.values()])
        selected = np.argmax(scores, axis=0)
        source_density = np.full(r.shape, np.nan)
        distance_to_mask = np.full(r.shape, np.nan)
        for i, (name, cam) in enumerate(cameras.items()):
            u, v, valid = cam.project(p)
            u2, v2, valid2 = cam.project(q)
            ok = (selected == i) & valid & valid2 & layers[name].valid
            line_density = np.hypot(u2[ok] - u[ok], v2[ok] - v[ok]) / step
            source_density[ok] = line_density
            distance = cv2.distanceTransform(cam.footprint.astype(np.uint8), cv2.DIST_L2, 3)
            distance_to_mask[ok] = distance[v[ok].astype(int), u[ok].astype(int)]
        summary[key] = {}
        for low, high in [(2.8, 4.5), (4.5, 6.5), (6.5, 8.0), (8.0, 10.0)]:
            ring = (r >= low) & (r < high) & np.isfinite(source_density)
            summary[key][f"{low:g}–{high:g}"] = {
                "sample_count": int(ring.sum()),
                "median_source_pixels_per_radial_m": float(np.median(source_density[ring])),
                "fraction_within_15_source_pixels_of_validity_edge": float(
                    np.mean(distance_to_mask[ring] < 15)
                ),
            }
    return summary


def export(data, results, viewer, frames):
    assets = viewer / "assets"
    audit_dir = results / "phase2"
    audit_dir.mkdir(exist_ok=True, parents=True)
    exported = []
    audits = {}
    common = None
    for frame in frames:
        phase_one = results / frame
        audit = json.loads((phase_one / "audit.json").read_text())
        if audit["frame"] != frame or not audit["bowl"]:
            raise ValueError(f"Expected a completed phase-one frame and bowl for {frame}")
        cameras = read_scene(data, frame, audit)
        center = np.asarray(audit["center_xy"])
        hull = np.asarray(audit["schematic_hull_xy"])
        span, n, water_z = audit["span"], audit["pixels"], audit["water_z"]
        shape = dict(
            radiusM=audit["bowl"]["radius"],
            flatRadiusM=audit["bowl"]["flat_radius_m"],
            rimHeightM=audit["bowl"]["rim_height_m"],
        )
        geo = dict(
            center_xy=center.tolist(),
            hull_xy=hull.tolist(),
            spanM=span,
            bowl=shape,
            waterZ=water_z,
            scaleVerified=False,
        )
        if common is None:
            common = geo
        elif geo != common:
            raise ValueError("Frames in this viewer must share hull, extent, water level and bowl profile")
        target = assets / frame
        target.mkdir(parents=True, exist_ok=True)
        xyz = grid(center, span, n, water_z)
        layers, inside = project_layers(cameras, xyz, hull)
        gains = audit["exposure"]["gains"]
        plane, seen = display_texture(layers, inside, gains)
        # Compute positive ray / usable-lens / source-bound checks before XY hull clipping.
        raw_count = np.zeros_like(inside, dtype=np.uint8)
        admitted_by_cam = {}
        originals = {}
        for name, cam in cameras.items():
            raw = cam.project(xyz)[2]
            saved = np.asarray(Image.open(phase_one / "projections" / f"{name}_valid.png")) != 0
            if not (np.array_equal(saved, layers[name].valid) and np.array_equal(saved, raw & ~inside)):
                raise ValueError(f"{frame}/{name} does not match the saved phase-one valid area")
            raw_count += raw
            admitted_by_cam[name] = int((inside & raw).sum())
            extension = Path(cam.audit["source"]).suffix.lower()
            file_name = f"{name}{extension}"
            copy_original(cam.audit["source"], target / file_name)
            originals[name] = f"assets/{frame}/{file_name}"

        plane_path = target / "plane.png"
        Image.fromarray(plane).save(plane_path)
        bowl_xyz = grid(center, 2 * shape["radiusM"], n, water_z)
        surface = bowl_points(bowl_xyz, center, shape)
        curved_layers, curved_hull = project_layers(cameras, surface, hull)
        bowl, _ = display_texture(curved_layers, curved_hull, gains)
        # The square atlas covers the circular mesh; the mesh defines the rim.
        Image.fromarray(bowl).save(target / "bowl.jpg", quality=96, subsampling=0)
        exported.append(
            dict(
                id=frame,
                plane=f"assets/{frame}/plane.png",
                bowl=f"assets/{frame}/bowl.jpg",
                originals=originals,
            )
        )

        exterior_blind = ~inside & ~seen
        raw_inside = inside & (raw_count > 0)
        metrics = {
            "pixels": n,
            "span_assumed_m": span,
            "camera_center_midpoint_xy": center.tolist(),
            "water_z_assumed_m": water_z,
            "hull_bounds_xy_m": [hull.min(0).tolist(), hull.max(0).tolist()],
            "hull_length_beam_assumed_m": np.ptp(hull, axis=0).tolist(),
            "hull_bounds_col_row_inclusive": bounds(inside),
            "final_unobserved_bounds": bounds(~seen),
            "hull_pixels": int(inside.sum()),
            "hull_already_unobserved_without_hull_mask": int((inside & ~raw_inside).sum()),
            "otherwise_valid_pixels_removed_by_hull": int(raw_inside.sum()),
            "removed_pixels_per_cam": admitted_by_cam,
            "outside_hull_true_blind": int(exterior_blind.sum()),
            "union_checked_against_phase_one_masks": True,
        }
        if frame == frames[0]:
            metrics["dominant_camera_radial_sampling"] = sampling_quality(
                cameras, center, span, water_z, hull, shape
            )
            draw_mask_check(
                audit_dir / "mask-audit.png", frame, plane, center, span, hull, inside, raw_count, seen
            )
        audits[frame] = metrics
        print(
            frame,
            n,
            "px;",
            metrics["hull_already_unobserved_without_hull_mask"],
            "blind inside hull;",
            metrics["otherwise_valid_pixels_removed_by_hull"],
            "valid removed;",
            int(exterior_blind.sum()),
            "blind outside hull",
        )
    manifest = dict(**common, frames=exported)
    (assets / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    (audit_dir / "mask-audit.json").write_text(json.dumps(audits, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--viewer", type=Path, default=ROOT / "viewer")
    parser.add_argument("--frames", nargs="+", default=FRAMES)
    args = parser.parse_args()
    export(args.data, args.results, args.viewer, args.frames)
