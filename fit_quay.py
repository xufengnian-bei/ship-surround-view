"""Fit a local WSBEV seq2 visual profile from annotated physical quay edges.

The rot/tran/intrinsics in the dataset remain the reference. Known 3D constraints
are straight horizontal quay edges and a few same-frame contacts on those edges.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares, minimize_scalar

from vessel_surround.wsbev import load_frame

ROOT = Path(__file__).resolve().parent


def bow_radial(cam, uv):
    xy = (np.asarray(uv) - cam.K[:2, 2]) / np.diag(cam.K)[:2]

    def rms(k):
        p = xy * (1 + k * (xy**2).sum(1, keepdims=True)) * np.diag(cam.K)[:2]
        minor = np.linalg.svd(p - p.mean(0), compute_uv=False)[1]
        return minor / np.sqrt(len(p))

    k = float(minimize_scalar(rms, bounds=(0.0, 0.4), method="bounded").x)
    return k, (rms(0), rms(k))


def fit(data, labels):
    first = "seq2_00001"
    cameras = load_frame(data, first)
    k, bow_rms = bow_radial(cameras["front"], labels["quay_waterline_polylines"][first]["front"])
    groups = []
    for frame in [first, "seq2_00002"]:
        groups.append(
            {
                "frame": frame,
                "line": labels["quay_waterline_polylines"][frame],
                "point": labels["matched_points"][frame][0],
                "normal0": [1.0, 0.0],
                "offset0": 7 if frame == first else 13,
            }
        )
    # One line along each bank, seen independently in the bow, stern and side view.
    bank_frame = "seq2_00027"
    for name, line in labels["bank_waterline_polylines"][bank_frame].items():
        side = 1.0 if name == "port_bank" else -1.0
        group = {"frame": bank_frame, "line": line, "normal0": [0.0, side], "offset0": 8.0}
        group["point"] = next(row for row in labels["matched_points"][bank_frame] if row["bank"] == name)
        groups.append(group)
    # Front roll is the gauge reference. Unconstrained cameras keep their nominal pose.
    named_axes = [
        ("front", "tilt_deg"),
        ("left", "tilt_deg"),
        ("left", "roll_deg"),
        ("right", "tilt_deg"),
        ("right", "roll_deg"),
    ]
    if any("back" in g["line"] for g in groups):
        named_axes += [("back", "tilt_deg"), ("back", "roll_deg")]

    def corrections(p):
        opts = {name: {} for name in cameras}
        opts["front"]["inverse_k"] = k
        for (name, key), v in zip(named_axes, p[1:]):
            opts[name][key] = float(v)
        return opts

    def adjusted(p):
        opts = corrections(p)
        return {n: c.with_residual(**opts[n]) for n, c in cameras.items()}

    start = 1 + len(named_axes)
    initial = [0.0] + [0.0] * len(named_axes)
    slices = []
    for group in groups:
        normal = group["normal0"]
        idx = len(initial)
        initial.extend([np.arctan2(normal[1], normal[0]), group["offset0"]])
        if "point" in group:
            initial.append(0.0)
        slices.append(slice(idx, len(initial)))

    def residuals(p):
        cams = adjusted(p)
        residual = []
        for i, group in enumerate(groups):
            angle, offset, *extra = p[slices[i]]
            n = np.array([np.cos(angle), np.sin(angle)])
            direction = np.r_[-n[1], n[0], 0.0]
            origin = np.r_[offset * n, p[0]]
            for name, uv in group["line"].items():
                cam = cams[name]
                plane_normal = np.cross(direction, origin - cam.centre)
                # Pixel-equivalent angular error: use 200 px/rad throughout.
                distance = cam.ray_body(uv) @ plane_normal / np.linalg.norm(plane_normal)
                residual.extend(200 * distance)
            for name, uv in group.get("point", {}).items():
                if name in cams:
                    cam = cams[name]
                    target = origin + extra[0] * direction - cam.centre
                    unit = target / np.linalg.norm(target)
                    residual.extend(200 * (unit - cam.ray_body(uv)))
        # Mild regularization in degrees; preserve nominal poses where unsupported.
        residual.extend(0.6 * p[1:start])
        residual.append(p[0])
        return residual

    low = [-0.35] + [-12.0] * len(named_axes) + [-np.inf] * (len(initial) - start)
    high = [0.35] + [12.0] * len(named_axes) + [np.inf] * (len(initial) - start)
    fit = least_squares(residuals, initial, bounds=(low, high), loss="soft_l1", max_nfev=700)
    if not fit.success:
        raise RuntimeError(fit.message)
    return {
        "scene": "seq2",
        "training_frames": sorted({g["frame"] for g in groups}),
        "training_observations_sha256": hashlib.sha256(
            json.dumps(groups, sort_keys=True).encode()
        ).hexdigest(),
        "assumptions": "local visual fit in assumed metres; water level and mount residuals are not survey measurements",
        "water_z": float(fit.x[0]),
        "cameras": corrections(fit.x),
        "bow_plumb_line_rms_undistorted_px": list(bow_rms),
        "calibration_sha256": "26d2eb1d52236086270377a147535320b70519063a76fbf278d3bb66afb909a5",
        "calib_size": [1280, 960],
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    labels = json.loads((ROOT / "qa/landmarks.json").read_text())
    profile = fit(args.data, labels)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(profile, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(profile, indent=2))
