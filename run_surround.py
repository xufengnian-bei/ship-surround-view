"""Offline WSBEV boat surround view. Run from the workspace with --help."""

import argparse
import itertools
import json
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from vessel_surround.bev import blend, exposure_gains, grid, hull_from_rig, project_layers
from vessel_surround.bowl import DISTANCE, ELEVATION_DEG, FLAT_FRACTION, RISE_FRACTION, render_bowl
from vessel_surround.checks import inspect_blend, measure
from vessel_surround.figures import bev_figure, contact_sheet, coverage_figure, observed, pixel, seam_figure
from vessel_surround.wsbev import list_frames, load_frame

ROOT = Path(__file__).resolve().parent


def local_profile(args, frame, cams):
    if args.profile == "nominal":
        return None
    sample = args.profile == "auto"
    path = ROOT / "qa/seq2_profile.json" if sample else Path(args.profile)
    if sample and not frame.startswith("seq2_"):
        return None
    profile = json.loads(path.read_text())
    compatible = (
        frame.startswith(profile["scene"] + "_")
        and list(args.calib_size) == profile["calib_size"]
        and profile["calibration_sha256"] == cams["front"].audit["calibration_sha256"]
    )
    if not compatible:
        if sample:
            return None
        raise ValueError("The specified profile does not match this scene, calibration or reference size.")
    return profile


def choose_roi(cams, layers, xyz, points, center, span):
    n = xyz.shape[0]
    for row in points:
        if "water" not in row["plane"] or "above" in row["plane"]:
            continue
        hits = row["body_xy"]
        if any(h is None for h in hits.values()):
            continue
        world = np.mean(list(hits.values()), axis=0)
        a, b = hits
        if not all(0 <= v < n for v in pixel(world, center, span, n)):
            continue
        # Each ring must refer to a valid observation within the window.
        ok = True
        for k, xy in hits.items():
            x, y = pixel(xy, center, span, n)
            if not (0 <= x < n and 0 <= y < n and layers[k].valid[y, x]):
                ok = False
        if ok and row["gap_assumed_m"] < 1.5:
            return (a, b), hits, world, "圆环标出两路原图中人工辨认的同一水线特征"
    # Generic seam inspection for frames without a matched, in-bounds control.
    best = None
    for a, b in itertools.combinations(cams, 2):
        common = layers[a].valid & layers[b].valid
        if not common.any():
            continue
        gray = cv2.cvtColor(layers[a].rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
        texture = cv2.GaussianBlur(np.abs(cv2.Laplacian(gray, cv2.CV_32F)), (0, 0), 3)
        balance = np.minimum(layers[a].score, layers[b].score) / np.maximum(
            0.001, np.maximum(layers[a].score, layers[b].score)
        )
        merit = np.where(common, texture * balance, -np.inf)
        rc = np.unravel_index(np.argmax(merit), merit.shape)
        candidate = (float(merit[rc]), a, b, rc)
        if best is None or candidate[0] > best[0]:
            best = candidate
    if best is None:
        return None
    _, a, b, rc = best
    return (a, b), {}, xyz[rc][:2], "相邻相机的有效重叠区域"


def render(args, out):
    if not (128 <= args.pixels <= 2400) or not np.isfinite(args.span) or args.span <= 0:
        raise ValueError("Expected 128–2400 pixels and finite positive span.")
    frame = args.frame
    nominal = load_frame(args.data, frame, args.calib_size)
    profile = local_profile(args, frame, nominal)
    cams = {n: c.with_residual(**profile["cameras"][n]) for n, c in nominal.items()} if profile else nominal
    water_z = args.water_z if args.water_z is not None else profile["water_z"] if profile else 0.0
    if not np.isfinite(water_z) or water_z >= min(c.centre[2] for c in cams.values()):
        raise ValueError("Water plane must lie below all camera centres.")
    center, hull = hull_from_rig(cams)
    xyz = grid(center, args.span, args.pixels, water_z)
    layers, hmask = project_layers(cams, xyz, hull)
    # Write the raw independent projections and masks before any blending.
    diag = out / "projections"
    diag.mkdir(parents=True, exist_ok=True)
    for k, p in layers.items():
        Image.fromarray(p.rgb).save(diag / (k + ".png"))
        Image.fromarray(p.valid.astype(np.uint8) * 255).save(diag / (k + "_valid.png"))
        Image.fromarray(cams[k].footprint.astype(np.uint8) * 255).save(diag / (k + "_source_valid.png"))
    coverage_figure(layers, hull, center, args.span, frame).save(out / "coverage.png")
    contact_sheet(cams, frame).save(out / "cameras.png")

    gains, photo_check = exposure_gains(layers)
    rgb, valid = blend(layers, gains=gains)
    checks = inspect_blend(layers, valid, hmask)
    bev_figure(rgb, valid, hull, center, args.span, water_z, frame).save(out / "bev.png")
    base_layers, _ = project_layers(nominal, grid(center, args.span, args.pixels, 0.0), hull)
    before, seen = blend(base_layers, 1)
    Image.fromarray(observed(before, seen)).save(diag / "nominal_bev.png")
    all_labels = json.loads((ROOT / "qa/landmarks.json").read_text())["matched_points"]
    labels = (
        all_labels.get(frame, [])
        if nominal["front"].audit["calibration_sha256"]
        == "26d2eb1d52236086270377a147535320b70519063a76fbf278d3bb66afb909a5"
        else []
    )
    reference = measure(nominal, 0.0, labels)
    pairs = measure(cams, water_z, labels)
    roi = choose_roi(cams, layers, xyz, pairs, center, args.span)
    crop = None
    if roi is not None:
        camera_pair, marks, world, subtitle = roi
        if marks:
            i = next(i for i, row in enumerate(pairs) if row["body_xy"] == marks)
            old_gap = reference[i]["gap_assumed_m"]
            if old_gap is not None:
                subtitle = f"圆环为同一水线点   /   投影间距 {old_gap:.2f} → {pairs[i]['gap_assumed_m']:.2f} m（假定尺度）"
            # Include the camera transition beyond the fiducial. Locate it on the
            # actual maps, keeping the marked contact within the cropped window.
            a, b = camera_pair
            d2 = ((xyz[..., :2] - world) ** 2).sum(axis=-1)
            local = layers[a].valid & layers[b].valid & (d2 < 1.6**2)
            if local.any():
                contrast = np.abs(layers[a].score - layers[b].score) + 0.02 * d2
                idx = np.unravel_index(np.argmin(np.where(local, contrast, np.inf)), d2.shape)
                world = (world + xyz[idx][:2]) / 2
        sheet, crop = seam_figure(
            before,
            rgb,
            valid,
            seen,
            layers,
            camera_pair,
            marks,
            center,
            args.span,
            world,
            min(4.0, args.span),
            frame,
            subtitle,
            "修正后  /  当前投影与融合",
        )
        sheet.save(out / "seam.png")
    summary = {
        "frame": frame,
        "body_axes": ["bow", "port", "up"],
        "profile": profile,
        "length_units": "assumed metres",
        "water_z": water_z,
        "span": args.span,
        "pixels": args.pixels,
        "pixel_centres": "col=(n-1)/2-(Y-centre_y)*n/span, row=(n-1)/2-(X-centre_x)*n/span",
        "center_xy": list(center),
        "schematic_hull_xy": hull.tolist(),
        "cameras": {n: c.audit for n, c in cams.items()},
        "exposure": dict(gains=gains, **photo_check),
        "coverage": checks,
        "seam_crop_xywh_pixels": crop,
        "seam_pair": list(roi[0]) if roi else None,
        "geometry_check": {"nominal_z0": reference, "current": pairs},
        "bowl": None,
    }
    if args.stage == "all":

        def sample(pts):
            bowl_layers, _ = project_layers(cams, pts, hull)
            return blend(bowl_layers, gains=gains)

        bowl = render_bowl(sample, water_z, hull, radius=args.radius, frame=frame, center_xy=center)
        Image.fromarray(bowl).save(out / "bowl.png")
        summary["bowl"] = {
            "radius": args.radius,
            "flat_radius_m": FLAT_FRACTION * args.radius,
            "rim_height_m": RISE_FRACTION * args.radius,
            "virtual_camera_elevation_deg": ELEVATION_DEG,
            "virtual_camera_distance_m": DISTANCE * args.radius,
            "view": "perspective above stern, bow up",
        }
    (out / "audit.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    return checks


@contextmanager
def directory_commit(out):
    """Serialize competing publishers to the same result folder on POSIX."""
    if os.name != "posix":
        yield
        return
    import fcntl

    fd = os.open(out, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


def run(args):
    if args.list_frames:
        print("\n".join(list_frames(args.data)))
        return
    if not args.frame or args.out is None:
        raise ValueError("--frame and --out are required to render")
    out = args.out.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    # Failed computation leaves previously completed images intact.
    with tempfile.TemporaryDirectory(prefix=".wsbev-", dir=out.parent) as temp:
        stage = Path(temp)
        checks = render(args, stage)
        out.mkdir(parents=True, exist_ok=True)
        with directory_commit(out):
            previous = out / "audit.json"
            audit = json.loads(previous.read_text()) if previous.exists() else {}
            for path in sorted(stage.rglob("*")):
                if path.is_file() and path.name != "audit.json":
                    dest = out / path.relative_to(stage)
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    os.replace(path, dest)
            if audit:
                new = json.loads((stage / "audit.json").read_text())
                for filename, key in [("bowl.png", "bowl"), ("seam.png", "seam_pair")]:
                    if audit.get(key) and not new[key]:
                        (out / filename).unlink(missing_ok=True)
            os.replace(stage / "audit.json", previous)
    print(f"{args.frame}  {out}  coverage outside hull {checks['observed_fraction_outside_hull']:.2%}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--data",
        type=Path,
        default=ROOT / "data",
        help="Extracted dataset, scene directory, or official sample ZIP",
    )
    p.add_argument("--list-frames", action="store_true")
    p.add_argument("--frame")
    p.add_argument("--out", type=Path)
    p.add_argument("--stage", choices=["bev", "all"], default="all")
    p.add_argument("--span", type=float, default=20.0, help="Side of square water patch in assumed metres")
    p.add_argument("--pixels", type=int, default=960)
    p.add_argument("--radius", type=float, default=10.0, help="Bowl radius in assumed metres")
    p.add_argument("--water-z", type=float, help="Override profile water level in vessel coordinates")
    p.add_argument("--calib-size", nargs=2, type=int, default=(1280, 960), metavar=("WIDTH", "HEIGHT"))
    p.add_argument("--profile", default="auto", help="auto, nominal, or a local profile JSON")
    args = p.parse_args()
    try:
        run(args)
    except (ValueError, OSError, KeyError) as e:
        p.exit(2, f"Error: {e}\n")
