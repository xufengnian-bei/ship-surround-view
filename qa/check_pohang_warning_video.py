"""Compare the encoded water warning overlay to the synchronized native panorama."""
import json
from decimal import Decimal
from pathlib import Path

import cv2
import numpy as np

from check_pohang_media import track_info

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/pohang"
# Polygons traced inside the bow canopy and two equipment housings in the
# decoded original at 1600 x 400, independently of calibration and rendering.
FOREGROUND = [
    [(550,398),(590,362),(657,320),(718,275),(760,254),(815,256),
     (851,264),(913,321),(974,364),(1045,388),(1040,399)],
    [(331,282),(417,282),(482,399),(331,399)],
    [(1100,399),(1175,290),(1270,286),(1270,399)],
]
PALETTE = {"red": [97,105,255], "yellow": [88,210,255], "green": [160,227,132]}


def main():
    clip = json.loads((ROOT / "viewer/assets/pohang/manifest.json").read_text())["clip"]
    ids = clip["frameIds"]
    times = [Decimal(t) for t in clip["timestamps"]]
    times = [t-times[0] for t in times]
    paths = [OUT / "pohang-panorama.mp4", OUT / "浦项运河全景警示线.mp4"]
    report = {"videos": {p.name: track_info(p, times) for p in paths},
              "startFrame": ids[0], "lastFrame": ids[-1], "samples": {}}
    captures = [cv2.VideoCapture(str(p)) for p in paths]
    tiles = []
    for index in [0, len(ids)//2, len(ids)-1]:
        frames = []
        for capture in captures:
            capture.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = capture.read()
            assert ok, ids[index]
            frames.append(frame)
        native, marked = [f.astype(np.int16) for f in frames]
        h,w = native.shape[:2]
        masked = np.zeros((h,w), np.uint8)
        for poly in FOREGROUND:
            coords = np.rint(np.array(poly) * [w/1600,h/400]).astype(np.int32)
            cv2.fillPoly(masked,[coords],1)
        strong_change = np.max(np.abs(marked-native), axis=2) > 40
        counts, covered = {}, {}
        for name, bgr in PALETTE.items():
            # Ignore codec noise and similarly colored native scene pixels.
            near_tint = np.max(np.abs(marked-np.array(bgr,np.int16)), axis=2) < 40
            changed_tint = near_tint & strong_change
            counts[name] = int(np.count_nonzero(changed_tint))
            covered[name] = int(np.count_nonzero(changed_tint & masked))
        assert all(n == 0 for n in covered.values()), covered
        assert counts["yellow"] > 500 and counts["green"] > 1000, counts
        report["samples"][ids[index]] = dict(changed_tint_pixels=counts,
            changed_tint_pixels_inside_manual_foreground=covered,
            manual_foreground_pixels=int(masked.sum()))
        # Crop to the lower half for legibility, preserving the full 360° yaw.
        tile = cv2.resize(frames[1][h//2:],(1440,180),interpolation=cv2.INTER_AREA)
        bar = np.full((31,tile.shape[1],3),34,np.uint8)
        cv2.putText(bar, f"Pohang Canal    {ids[index]}    |    Horizon to -45 degrees",
                    (15,22),cv2.FONT_HERSHEY_SIMPLEX,.57,(235,239,235),1,cv2.LINE_AA)
        tiles.extend([bar,tile])
    for capture in captures:
        capture.release()
    qa = OUT / "qa"
    qa.mkdir(exist_ok=True)
    (qa / "panorama-warning-video.json").write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n")
    assert cv2.imwrite(str(qa / "panorama-warning-samples.jpg"),np.vstack(tiles),
                       [cv2.IMWRITE_JPEG_QUALITY,95])
    print(json.dumps(report,indent=2,ensure_ascii=False))


if __name__ == "__main__":
    main()
