"""Independent check of nominal Pohang calibration on the delivered bridge clip."""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from download_pohang import BUCKET, fetch_members

FRAMES = (6000, 6075, 6149)
PPD = 16
SCAN = "lidar_front/points/1625124949163587570.bin"
FIELDS = [("x","<f4"),("y","<f4"),("z","<f4"),("intensity","<f4"),("time","<u4"),
          ("reflectivity","<u2"),("ambient","<u2"),("range","<u4")]
# Image-only trace of the top handrail in clockwise-rotated cam_1, at 1/2 scale.
RAIL = np.array([(570,538), (620,526), (670,513), (720,502), (770,490),
                 (820,479), (870,467), (920,455), (970,442), (1015,429)])
# For each physical section retain the highest return in this narrow 3-D cross-section.
# Coordinates are in the dataset's AHRS frame (+x forward, +y starboard, +z down).
SECTIONS = [(2.1,16.9), (.9,16.5), (.4,16.3), (-.1,16.15),
            (-1.75,15.1), (-5.47,11.30), (-5.98,10.66)]
# One visually identified feature at the upper-left window near the roof of the
# tallest apartment block shared by cam_0 and cam_1, at native JPEG scale.
WINDOW = [(685.,85.), (719.,1586.)]


def read_calibration(root):
    intrinsics = json.loads((root / "calibration/intrinsics.json").read_text())
    extrinsics = json.loads((root / "calibration/extrinsics.json").read_text())
    cameras = []
    for i in range(5):
        v = intrinsics[f"omni_{i}"]
        f = v["focal_length"]
        K = np.array([[f, 0, v["cc_x"]], [0, f, v["cc_y"]], [0, 0, 1.]])
        cameras.append((K, np.array(v["distortion_coefficients"])))
    poses = {name: (Rotation.from_quat(v["quaternion"]).as_matrix(), np.asarray(v["translation"]))
             for name, v in extrinsics.items()}
    return cameras, poses


def angle_between(x, y):
    x = x / np.linalg.norm(x, axis=-1, keepdims=True)
    y = y / np.linalg.norm(y, axis=-1, keepdims=True)
    return np.rad2deg(np.arccos(np.clip((x*y).sum(axis=-1), -1, 1)))


def calibration_maps(a, b, cameras, poses):
    Ra, Rb = [poses[f"omni{c}_high"][0] for c in (a,b)]
    az_a, az_b = [np.rad2deg(np.arctan2(r[1,2], r[0,2])) for r in (Ra,Rb)]
    middle = az_a + ((az_b-az_a+180)%360-180)/2
    cols = np.arange(-26,26,1/PPD)
    rows = np.arange(32,-0.2,-1/PPD)
    az, el = np.meshgrid(np.deg2rad(middle+cols), np.deg2rad(rows))
    rays = np.stack((np.cos(az)*np.cos(el), np.sin(az)*np.cos(el), -np.sin(el)), axis=-1)
    maps = []
    masks = []
    for c, R in ((a, Ra), (b, Rb)):
        K, dist = cameras[c]
        cam = rays @ R
        uv = cv2.projectPoints(cam.reshape(-1,3), np.zeros(3), np.zeros(3), K, dist)[0].reshape(*az.shape,2)
        valid = (cam[:,:,2] > .5) & np.all((uv >= 4) & (uv < [2460,2044]), axis=-1)
        maps.append(uv.astype(np.float32))
        masks.append(valid)
    return middle, maps, masks[0] & masks[1]


def reciprocal_matches(sift, crops, mask):
    valid = cv2.erode(mask.astype("uint8"), np.ones((17,17), np.uint8)) * 255
    ((ka, da),(kb, db)) = [sift.detectAndCompute(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), valid) for crop in crops]
    def match(a, b):
        candidates = cv2.BFMatcher().knnMatch(a,b,k=2)
        return {p.queryIdx:p.trainIdx for p,q in candidates if p.distance < .75*q.distance}
    f, r = match(da,db), match(db,da)
    return np.asarray([(ka[i].pt, kb[j].pt) for i,j in f.items() if r.get(j) == i])


def pano_rays(points, center):
    az = np.deg2rad(center - 26 + points[...,0]/PPD)
    el = np.deg2rad(32 - points[...,1]/PPD)
    return np.stack((np.cos(az)*np.cos(el), np.sin(az)*np.cos(el), -np.sin(el)), axis=-1)


def validate_pairs(root, cameras, poses, out):
    maps = [calibration_maps(a,(a+1)%5,cameras,poses) for a in range(5)]
    checks = []
    sift = cv2.SIFT_create(nfeatures=1000)
    for frame in FRAMES:
        ims = [cv2.imread(str(root/f"omni/cam_{c}/{frame:06d}.jpg")) for c in range(5)]
        for a, (center, uv, mask) in enumerate(maps):
            b = (a+1)%5
            crops = [cv2.remap(ims[c], m, None, cv2.INTER_LINEAR) for c,m in zip((a,b), uv)]
            pts = reciprocal_matches(sift, crops, mask)
            rays = pano_rays(pts, center)
            diff = angle_between(rays[:,0], rays[:,1])
            checks.append(dict(frame=frame,cams=[a,b],candidates=len(pts),median_deg=float(np.median(diff)),
                               p90_deg=float(np.percentile(diff,90)),max_deg=float(max(diff)),
                               above_3deg=int(np.sum(diff > 3))))
            if frame == 6000 and a == 0:
                for crop,m,p in zip(crops,uv,WINDOW):
                    crop[~mask] = (30,35,36)
                    y,x = np.unravel_index(np.argmin(np.sum((m-p)**2, axis=-1)), mask.shape)
                    cv2.drawMarker(crop,(x,y),(55,240,60),cv2.MARKER_CROSS,20,2,cv2.LINE_AA)
                cols = np.nonzero(mask.any(axis=0))[0]
                pair = np.hstack([im[135:,cols[0]:cols[-1]+1] for im in crops])
                save_panels(out/"fixed-feature.jpg", [pair], ["帧 006000  ·  左为相机 0，右为相机 1。绿色十字标出同一栋楼的顶层窗角。"])
    rays = []
    for c, p in enumerate(WINDOW):
        K, d = cameras[c]
        # Default OpenCV undistortion uses five iterations, which can leave
        # appreciable edge error. Solve to convergence at the validated lens radius.
        def residual(xy):
            uv, _ = cv2.projectPoints(np.r_[xy,1.], np.zeros(3), np.zeros(3), K, d)
            return uv.ravel() - p
        uv = least_squares(residual, (np.array(p)-K[:2,2])/K[0,0]).x
        rays.append(poses[f"omni{c}_high"][0] @ np.r_[uv,1.])
    return {"sampling":"All reciprocal 0.75-ratio SIFT matches on common nominal angular grids; 16 px/degree, "
            "elevations -0.19 to 32 degrees. No RANSAC or residual gate. Repeated windows may yield outliers.",
            "checks":checks, "verified_window":{"frame":6000,"cameras":[0,1],"native_xy":WINDOW,
                     "nominal_ray_angle_deg":float(angle_between(*rays))}}


def save_panels(path, panels, labels):
    font_path = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    font = ImageFont.truetype(str(font_path),18) if font_path.exists() else ImageFont.load_default()
    width = max(p.shape[1] for p in panels)
    output = Image.new("RGB", (width,sum(p.shape[0]+42 for p in panels)), "#142e35")
    draw = ImageDraw.Draw(output)
    y = 0
    for panel, text in zip(panels, labels):
        draw.text((14,y+7), text, font=font, fill="white")
        output.paste(Image.fromarray(cv2.cvtColor(panel,cv2.COLOR_BGR2RGB)),(0,y+42))
        y += 42 + panel.shape[0]
    output.save(path,quality=92)


def validate_mast(root, cameras, poses, out):
    lidar = np.fromfile(root/SCAN, dtype=FIELDS)
    laser = np.stack([lidar["x"],lidar["y"],lidar["z"]], axis=1)
    R, t = poses["lidar_front"]
    xyz = laser @ R.T+t
    picks = []
    for x,y in SECTIONS:
        region = np.flatnonzero((abs(xyz[:,0]-x)<.05) & (abs(xyz[:,1]-y)<.35))
        picks.append(int(region[np.argmin(xyz[region,2])]))
    raw = cv2.imread(str(root/"omni/cam_1/006000.jpg"))
    upright = cv2.resize(cv2.rotate(raw,cv2.ROTATE_90_CLOCKWISE),(1024,1232))
    src_crop = np.s_[375:570,550:1024]
    panels, labels = [upright[src_crop]], ["相机 1 原图  ·  帧 006000，桥梁上缘手扶栏杆"]
    results = {}
    K,d = cameras[1]
    for mount in ("high","low"):
        R,t = poses[f"omni1_{mount}"]
        xyz_cam = (xyz[picks]-t) @ R
        uv = cv2.projectPoints(xyz_cam, np.zeros(3), np.zeros(3), K, d)[0][:,0]
        # Half-scale upright display, including both pixel-center conventions.
        xy = (np.stack((2047-uv[:,1],uv[:,0]),axis=-1)+.5)/2-.5
        trace_y = np.interp(xy[:,0], RAIL[:,0], RAIL[:,1])
        delta = xy[:,1]-trace_y
        overlay = upright.copy()
        cv2.polylines(overlay,[RAIL.astype(np.int32)],False,(170,250,200),1,cv2.LINE_AA)
        for x,y in xy:
            cv2.circle(overlay,(round(x),round(y)),4,(0,130,255),2,cv2.LINE_AA)
        panels.append(overlay[src_crop]); labels.append(
            ("高位外参" if mount == "high" else "低位外参")+"   ·   橙圈为同一组激光实测点")
        results[mount] = {"projected_xy_half_upright":xy.tolist(),"vertical_residual_px_half":delta.tolist(),
                          "median_abs_vertical_px_native":float(2*np.median(abs(delta)))}
    save_panels(out/"mast-height.jpg", panels, labels)
    return {"scan":SCAN, "camera_id":1,"frame":6000,"sweep_start_minus_image_s":0.00285857,
            "sweep_span_s":float(lidar["time"].max()-lidar["time"].min())/1e9,"points":len(lidar),
            "picked_indices":picks,"picked_ahrs_xyz_m":xyz[picks].tolist(),"independent_photo_rail_xy_half":RAIL.tolist(),
            "measurement":"7 topmost returns in narrow spatial cross-sections of near bridge handrail. Compared vertical "
            "pixel distance to a manual image trace. Scan has no motion compensation here. This discriminates mounting "
            "position for this scene only; it does not measure water height or clearance.", "comparisons":results}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=Path("data/pohang/pohang00"))
    p.add_argument("--out",type=Path,default=Path("results/pohang/qa"))
    p.add_argument("--fetch-lidar",action="store_true",help="Restore this public reference LiDAR sweep when missing")
    args = p.parse_args()
    if args.fetch_lidar and not (args.data/SCAN).exists():
        fetch_members(f"{BUCKET}/pohang00/lidar/lidar_front.zip",args.data,[SCAN],1)
    args.out.mkdir(parents=True,exist_ok=True)
    cameras,poses = read_calibration(args.data)
    checks = {"mast_check":validate_mast(args.data,cameras,poses,args.out),
              "nominal_overlap":validate_pairs(args.data,cameras,poses,args.out)}
    (args.out/"geometry-check.json").write_text(json.dumps(checks,indent=2,ensure_ascii=False)+"\n")


if __name__ == "__main__":
    main()
