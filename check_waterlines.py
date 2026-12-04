"""Quantify source landmark agreement on the assumed water plane before blending."""

import argparse
import json
from pathlib import Path

import numpy as np

from vessel_surround.bev import hull_from_rig
from vessel_surround.checks import measure, plane_hit
from vessel_surround.wsbev import load_frame

ROOT = Path(__file__).resolve().parent


def compare_lines(lines, before, after, z):
    # Compare on identical lateral coordinates, only across common, usable samples.
    results = {}
    for side in ["left", "right"]:
        curves = []
        for cams, level in [(before, 0.0), (after, z)]:
            for cam_name in ["front", side]:
                cam = cams[cam_name]
                xy = []
                for uv in lines[cam_name]:
                    hit = plane_hit(cam, uv, level)
                    if hit is not None and cam.project(np.r_[hit, level])[2]:
                        xy.append(hit)
                if len(xy) < 2:
                    break
                curves.append(np.array(sorted(xy, key=lambda pt: pt[1])))
        if len(curves) != 4:
            continue
        lo = max(a[0, 1] for a in curves)
        hi = min(a[-1, 1] for a in curves)
        if lo >= hi:
            continue
        yy = np.linspace(lo, hi, 100)
        xb, xb_side, xa, xa_side = [np.interp(yy, a[:, 1], a[:, 0]) for a in curves]
        results[side] = {
            "body_y_common_interval": [lo, hi],
            "n": 100,
            "median_abs_dx_before_m": float(np.median(abs(xb - xb_side))),
            "median_abs_dx_after_m": float(np.median(abs(xa - xa_side))),
        }
    return results


def audit(data, profile):
    observations = json.loads((ROOT / "qa/landmarks.json").read_text())
    j = json.loads(Path(profile).read_text())
    report = {
        "training_frames": j["training_frames"],
        "pixel_reading_error": "about 2–3 px",
        "units": "assumed metres; differences between projected observations, not absolute accuracy",
        "frame_results": {},
    }
    for frame, rows in observations["matched_points"].items():
        nominal = load_frame(data, frame)
        if nominal["front"].audit["calibration_sha256"] != j["calibration_sha256"]:
            raise ValueError("Validation requires the same WSBEV sample calibration")
        cams = {n: c.with_residual(**j["cameras"][n]) for n, c in nominal.items()}
        z = j["water_z"]
        center, _ = hull_from_rig(cams)
        measured = measure(cams, z, rows)
        for row in measured:
            row["intersections_in_default_20m_patch"] = {
                n: (None if xy is None else bool(np.max(abs(np.array(xy) - center)) <= 10))
                for n, xy in row["body_xy"].items()
            }
        result = {
            "used_for_profile": frame in j["training_frames"],
            "before": measure(nominal, 0, rows),
            "after": measured,
        }
        if frame in observations["quay_waterline_polylines"]:
            result["common_quay_edge"] = compare_lines(
                observations["quay_waterline_polylines"][frame], nominal, cams, z
            )
        report["frame_results"][frame] = result
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--profile", type=Path, default=ROOT / "qa/seq2_profile.json")
    args = p.parse_args()
    report = audit(args.data, args.profile)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    for f, r in report["frame_results"].items():
        print(
            f,
            "fit" if r["used_for_profile"] else "held out",
            [
                round(row["gap_assumed_m"], 3) if row["gap_assumed_m"] is not None else None
                for row in r["after"]
            ],
        )
