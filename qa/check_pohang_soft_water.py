"""Check the delivered coverage PNGs and the softened tiles in the decoded atlas."""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import export_pohang as pohang


def check(before=None):
    cv2.setNumThreads(3)
    viewer = ROOT / "viewer"
    report = ROOT / "results/pohang"
    clip = pohang.read_json(viewer / "assets/pohang/manifest.json")["clip"]
    calibration = pohang.read_json(report / "projection-check.json")
    data = ROOT / "data/pohang/pohang00"
    rig = pohang.rig_models(data)
    for i, cam in enumerate(rig):
        rotation = Rotation.from_rotvec(np.deg2rad(calibration["per_camera_rotation_vector_AHRS_deg"][i]))
        cam["R"] = (rotation.as_matrix() @ cam["R"]).astype("f")
        cam["K"]["focal_length"] *= calibration["shared_focal_scale"]

    hull = pohang.hull_mask(pohang.SURFACE_SIZE)
    provenance = {}
    surfaces = {}
    for name in ("plane", "bowl"):
        points, radius = pohang.surface_points(calibration["ahrs_median_down"],
                                              calibration["water_down_at_ahrs_m"], name == "bowl")
        projection = pohang.Projection(points, rig)
        mask = cv2.imread(str(viewer / clip["coverage"][name]), cv2.IMREAD_UNCHANGED)
        assert np.array_equal(mask, (projection.valid & ~hull).astype("B") * 255), name
        field = (radius <= (pohang.TOP_R if name == "plane" else pohang.RADIUS)) & ~hull
        assert np.count_nonzero(mask[field]) == calibration["coverage"][name]["observed_px"]
        good = cv2.distanceTransform(mask, cv2.DIST_L2, cv2.DIST_MASK_PRECISE) > 12
        hole = cv2.distanceTransform(255-mask, cv2.DIST_L2, cv2.DIST_MASK_PRECISE) > 8
        surfaces[name] = projection, good & field, hole & field
        provenance[name] = {"exact_mask_matches_geometric_support": True,
                            "measured_region_pixels": int((good & field).sum()),
                            "unobserved_region_pixels": int((hole & field).sum())}
    current = cv2.VideoCapture(str(viewer / clip["src"]))
    old = cv2.VideoCapture(str(before)) if before else None
    frames = {}
    try:
        for idx in sorted({0, len(clip["frameIds"]) // 2, 84, len(clip["frameIds"]) - 1}):
            if idx >= len(clip["frameIds"]):
                continue
            frame_id = clip["frameIds"][idx]
            source = pohang.read_images(data, int(frame_id), rig)
            decoded = []
            for capture in [current, old] if before else [current]:
                capture.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ok, atlas = capture.read()
                assert ok, frame_id
                decoded.append(atlas)
            record = {}
            for name, (projection, good, hole) in surfaces.items():
                x, y, w, h = clip[name]
                tiles = [a[y:y+h, x:x+w] for a in decoded]
                raw = projection.compose(source, np.asarray(calibration["gains"], np.float32))
                colour_change = np.abs(tiles[0][good].astype('i') - raw[good].astype('i')).mean()
                high_pass = []
                for tile in tiles:
                    luma = cv2.cvtColor(tile, cv2.COLOR_BGR2GRAY).astype("f")
                    residual = luma - cv2.GaussianBlur(luma, (0, 0), 2)
                    high_pass.append(float(np.sqrt(np.mean(residual[hole] ** 2))))
                assert colour_change < 7 and high_pass[0] < 2.0, (frame_id, name, colour_change, high_pass)
                record[name] = {"observed_vs_source_mean_channel_error": round(float(colour_change), 3),
                                "blind_highpass_rms": round(high_pass[0], 3)}
                if before:
                    record[name]["before_blind_highpass_rms"] = round(high_pass[1], 3)
                    assert high_pass[1] > 5.0
            frames[frame_id] = record
    finally:
        current.release()
        if old is not None:
            old.release()
    audit = {"intensity_scale": "0 to 255", "coverage": provenance, "frames": frames}
    pohang.write_json(report / "qa/soft-water-check.json", audit)
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", type=Path, help="optional older encoded atlas with the diagonal hatch")
    check(parser.parse_args().before)
