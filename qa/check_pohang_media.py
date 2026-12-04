"""Check source camera identity and capture time against *decoded* Pohang MP4s."""
import argparse
import json
import subprocess
from decimal import Decimal
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def track_info(video, times):
    output = subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-of", "json",
        "-show_entries", "stream=width,height,codec_name:frame=best_effort_timestamp_time",
        str(video)
    ])
    probe = json.loads(output)
    actual = [Decimal(f["best_effort_timestamp_time"]) for f in probe["frames"]]
    assert len(actual) == len(times), f"{video.name}: lost video frames"
    error_us = max(abs(a-b) for a, b in zip(actual, times))*1_000_000
    assert error_us <= 1, f"{video.name}: video drift {error_us} microseconds"
    return dict(**probe["streams"][0], decoded=len(actual), max_timestamp_error_us=float(error_us))


def preview_size(image):
    return cv2.resize(image, (48, 56), interpolation=cv2.INTER_AREA).astype(np.int16)


def crop(image, rect):
    x, y, w, h = rect
    return image[y:y+h, x:x+w]


def run(data, viewer, out):
    clip = json.loads((viewer / "assets/pohang/manifest.json").read_text())["clip"]
    ids = clip["frameIds"]
    clock = {n: Decimal(t) for t, n in (s.split() for s in (data / "omni/timestamp.txt").read_text().splitlines())}
    source = [clock[n] for n in ids]
    assert all(s == Decimal(t) for s, t in zip(source, clip["timestamps"], strict=True))
    assert all(int(b) == int(a)+1 for a,b in zip(ids, ids[1:]))
    relative = [s - source[0] for s in source]
    camera_files = [[], [], [], [], []]
    decoded_previews = [[], [], [], [], []]
    video = viewer / clip["src"]
    panorama = out / "pohang-panorama.mp4"
    report = dict(videos={v.name: track_info(v, relative) for v in [video, panorama]})
    report["source_ids"] = [ids[0], ids[-1]]
    report["source_interval_ms_range"] = [float(f(np.diff(relative))) * 1000 for f in (min,max)]

    atlas = cv2.VideoCapture(str(video))
    panoramic_video = cv2.VideoCapture(str(panorama))
    assert atlas.isOpened() and panoramic_video.isOpened()
    panorama_difference = []
    for index, frame_id in enumerate(ids):
        ok, frame = atlas.read()
        ok2, pano = panoramic_video.read()
        assert ok and ok2, f"Decode stopped at {frame_id}"
        pano_small = preview_size(pano)
        panorama_difference.append(np.abs(preview_size(crop(frame, clip["panorama"])) - pano_small).mean())
        for c, camera in enumerate(clip["cameras"]):
            assert camera["id"] == f"camera{c}"
            file = data / f"omni/cam_{c}/{frame_id}.jpg"
            raw = cv2.imread(str(file), cv2.IMREAD_REDUCED_COLOR_4 | cv2.IMREAD_IGNORE_ORIENTATION)
            assert raw is not None, file
            upright = cv2.rotate(raw, cv2.ROTATE_90_CLOCKWISE)
            camera_files[c].append(preview_size(upright))
            decoded_previews[c].append(preview_size(crop(frame, camera["rect"])))
    assert not atlas.read()[0] and not panoramic_video.read()[0]
    atlas.release()
    panoramic_video.release()

    report["atlas_to_panorama_rgb_mae_max"] = round(float(max(panorama_difference)), 3)
    assert max(panorama_difference) < 6, "Panorama video differs from synchronized panorama in atlas"
    report["source_to_preview"] = {}
    for i, camera in enumerate(clip["cameras"]):
        raw, encoded = np.stack(camera_files[i]), np.stack(decoded_previews[i])
        mae = np.abs(raw-encoded).mean(axis=(1,2,3))
        # Compare against a plausible one-second time slip, in both directions.
        shift = min(10, len(raw)//3)
        if not shift:
            raise ValueError("At least three frames are needed for the temporal audit")
        left = np.abs(encoded[shift:] - raw[:-shift]).mean(axis=(1,2,3))
        right = np.abs(encoded[:-shift] - raw[shift:]).mean(axis=(1,2,3))
        own = np.concatenate([mae[shift:], mae[:-shift]])
        other = np.concatenate([left,right])
        count = int((own < other).sum())
        report["source_to_preview"][camera["id"]] = dict(
            frames=len(raw), max_rgb_mae=round(float(mae.max()),3),
            median_rgb_mae=round(float(np.median(mae)),3),
            correct_time_better_than_shifted=count, comparisons=len(own),
            offset_test_frames=shift,
        )
        assert mae.max() < 7 and count > len(own)*.95, camera["id"]
    (out / "media-check.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/pohang/pohang00")
    parser.add_argument("--viewer", type=Path, default=ROOT / "viewer")
    parser.add_argument("--out", type=Path, default=ROOT / "results/pohang")
    args=parser.parse_args()
    run(args.data,args.viewer,args.out)
