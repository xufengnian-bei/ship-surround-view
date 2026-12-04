"""Read the official WSBEV sample and map vessel XYZ (forward, port, up) to raw pixels.

Calibration is scene-local. The sample does not publish lens coefficients, calibration
image dimensions or units. See Camera.audit for the explicit assumptions.
"""

from __future__ import annotations

import hashlib
import io
import json
import zipfile
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from PIL import Image

DIRECTIONS = ("front", "back", "left", "right")
_AXIS = {"front": (1, 0, 0), "back": (-1, 0, 0), "left": (0, 1, 0), "right": (0, -1, 0)}
_CALIB = "Sensor_calibration/calib.json"


@contextmanager
def _dataset(location):
    """Read individual members of a ZIP in place. Never extract or mix scenes."""
    root = Path(location)
    if root.is_dir():
        scenes = [p.parent.parent for p in root.rglob("Sensor_calibration/calib.json")]
        yield [(scene, str(scene.resolve())) for scene in sorted(scenes)]
    elif root.is_file() and zipfile.is_zipfile(root):
        with zipfile.ZipFile(root) as archive:
            prefixes = sorted(
                {n[: -len(_CALIB)] for n in archive.namelist() if n == _CALIB or n.endswith("/" + _CALIB)}
            )
            yield [(zipfile.Path(archive, at=n), str(root.resolve()) + "!/" + n) for n in prefixes]
    else:
        raise ValueError(f"Expected WSBEV scene, dataset directory, or sample ZIP: {root}")


def _index(scenes):
    """A frame ID belongs to one scene and must have exactly one image per camera."""
    if not scenes:
        raise ValueError("No Sensor_calibration/calib.json found in the dataset.")
    index = {}
    for scene, label in scenes:
        images = {}
        for name in DIRECTIONS:
            directory = scene / "JPEGImages" / (name + "_images")
            if not directory.is_dir():
                images[name] = {}
                continue
            files = {}
            for p in directory.iterdir():
                if not p.name.lower().endswith((".jpg", ".jpeg", ".png")):
                    continue
                key = Path(p.name).stem
                if key in files:
                    raise ValueError(f"Duplicate {name} image for frame {key} in {label}")
                files[key] = p
            images[name] = files
        complete = set.intersection(*(set(files) for files in images.values()))
        for key in complete:
            if key in index:
                raise ValueError(f"Duplicate frame {key} across scenes. Supply one scene directory.")
            index[key] = (scene, label, {n: images[n][key] for n in DIRECTIONS})
    return index


def list_frames(data):
    """Sorted, exact frame stems available in all four views in the same scene."""
    with _dataset(data) as scenes:
        return sorted(_index(scenes))


def _footprint(name, scene, w, h):
    """Conservative masks inspected on sample source JPEGs, in 640×480 pixel space."""
    y, x = np.ogrid[:h, :w]
    x, y = (x + 0.5) * 640 / w - 0.5, (y + 0.5) * 480 / h - 0.5
    valid = (x >= 2) & (x <= 637) & (y >= 2) & (y <= 477)
    if name == "front":
        # Bow, edge fittings and rope enter at the bottom corners.
        deck = np.interp(
            x, [0, 72, 150, 210, 322, 435, 519, 575, 639], [405, 426, 444, 451, 465, 458, 438, 425, 418]
        )
        return valid & (y < deck)
    if name in ("left", "right"):
        # Lens housing and side fenders. The seq5 scene has a narrower clear port.
        radius_x, radius_y = (242, 232) if scene == "seq5" else (284, 281)
        ellipse = ((x - 320) / radius_x) ** 2 + ((y - 231) / radius_y) ** 2 <= 1
        if name == "left" and scene == "seq2":
            ellipse &= ~((y > 255) & ((x < 84) | (x > 569)))
        return valid & ellipse
    return valid


@dataclass
class Camera:
    image: np.ndarray
    K: np.ndarray
    centre: np.ndarray
    axis: np.ndarray
    body_to_camera: np.ndarray
    model: str
    footprint: np.ndarray
    audit: dict
    inverse_k: float = 0.0

    def with_residual(self, inverse_k=0.0, tilt_deg=0.0, roll_deg=0.0):
        """Return a copy with an empirical correction on the original sample calibration.

        Pose composition uses R_effective = R_json @ Rz(roll_deg) @ Rx(-tilt_deg). The
        exact sign in vessel space depends on camera orientation. For pinholes,
        r_undistorted = r_distorted * (1 + inverse_k * r_distorted**2) in
        normalized image coordinates. Extrinsic translation stays at the mount.
        """
        if not np.isfinite([inverse_k, tilt_deg, roll_deg]).all():
            raise ValueError("Nonfinite optical correction")
        if inverse_k and self.model != "pinhole":
            raise ValueError("The inverse radial correction applies only to pinholes")
        h, w = self.image.shape[:2]
        corners = np.array([[0, 0], [0, h - 1], [w - 1, 0], [w - 1, h - 1]])
        radii = np.linalg.norm((corners - self.K[:2, 2]) / np.diag(self.K)[:2], axis=1)
        if 1 + 3 * inverse_k * radii.max() ** 2 <= 0:
            raise ValueError("Inverse radial map folds inside the source image")
        tilt, roll = np.deg2rad([-tilt_deg, roll_deg])
        rx = np.array([[1, 0, 0], [0, np.cos(tilt), -np.sin(tilt)], [0, np.sin(tilt), np.cos(tilt)]])
        rz = np.array([[np.cos(roll), -np.sin(roll), 0], [np.sin(roll), np.cos(roll), 0], [0, 0, 1]])
        pose = np.eye(4)
        pose[:3, :3] = np.asarray(self.audit["raw_rot_camera_to_body"]) @ rz @ rx
        pose[:3, 3] = self.centre
        b2c = np.linalg.inv(pose)
        axis = pose[:3, 2] / np.linalg.norm(pose[:3, 2])
        audit = dict(
            self.audit,
            body_to_camera_4x4=b2c.tolist(),
            optical_axis_body=axis.tolist(),
            empirical_residual={
                "source": "caller-supplied visual profile, separate from WSBEV JSON",
                "inverse_radial_k": float(inverse_k),
                "tilt_deg": float(tilt_deg),
                "roll_deg": float(roll_deg),
                "pose_composition": "R_json @ Rz(roll_deg) @ Rx(-tilt_deg)",
            },
        )
        return replace(self, body_to_camera=b2c, axis=axis, audit=audit, inverse_k=inverse_k)

    def ray_body(self, uv):
        """Raw JPEG pixel(s) -> unit vessel-frame direction(s) from the optical centre."""
        uv = np.asarray(uv, dtype=float)
        norm = (uv - self.K[:2, 2]) / np.diag(self.K)[:2]
        if self.model == "pinhole":
            if self.inverse_k:
                norm = norm * (1 + self.inverse_k * (norm**2).sum(axis=-1, keepdims=True))
            z = np.ones(norm.shape[:-1] + (1,))
        else:
            theta = np.linalg.norm(norm, axis=-1, keepdims=True)
            norm = norm * np.sinc(theta / np.pi)
            z = np.cos(theta)
        ray = np.concatenate((norm, z), axis=-1) @ np.linalg.inv(self.body_to_camera[:3, :3]).T
        return ray / np.linalg.norm(ray, axis=-1, keepdims=True)

    def project(self, xyz):
        """Return u, v, valid in original JPEG coordinates; support bilinear sampling."""
        points = np.asarray(xyz)
        q = (points - self.centre) @ self.body_to_camera[:3, :3].T
        x, y, z = np.moveaxis(q, -1, 0)
        positive = np.isfinite(q).all(axis=-1)
        if self.model == "pinhole":
            positive &= z > 1e-7
            factor = np.divide(1.0, z, where=positive, out=np.zeros_like(z))
            if self.inverse_k:
                # Analytic inverse of ru = rd + k * rd**3 on its monotone branch.
                ru = np.hypot(x, y) * factor
                s = np.sqrt(3 * abs(self.inverse_k))
                arg = 1.5 * s * ru
                if self.inverse_k > 0:
                    rd = 2 / s * np.sinh(np.arcsinh(arg) / 3)
                else:
                    positive &= arg <= 1.0
                    rd = 2 / s * np.sin(np.arcsin(np.clip(arg, 0, 1)) / 3)
                factor *= np.divide(rd, ru, out=np.ones_like(ru), where=ru > 0)
        else:
            # Equidistant (zero KB polynomial corrections); atan2 keeps rays beyond 90° distinct.
            radius = np.hypot(x, y)
            theta = np.arctan2(radius, z)
            factor = np.divide(theta, radius, out=np.zeros_like(radius), where=radius > 0)
            positive &= ((radius > 1e-7) | (z > 1e-7)) & (theta <= np.deg2rad(102.0))
        u = self.K[0, 0] * x * factor + self.K[0, 2]
        v = self.K[1, 1] * y * factor + self.K[1, 2]
        h, w = self.image.shape[:2]
        valid = positive & (u >= 0) & (u < w - 1) & (v >= 0) & (v < h - 1)
        ix = np.where(valid, u, 0).astype(np.intp)
        iy = np.where(valid, v, 0).astype(np.intp)
        valid &= (
            self.footprint[iy, ix]
            & self.footprint[iy + 1, ix]
            & self.footprint[iy, ix + 1]
            & self.footprint[iy + 1, ix + 1]
        )
        return (np.where(valid, u, -1).astype(np.float32), np.where(valid, v, -1).astype(np.float32), valid)


def _camera(name, image, record, scene_name, source, calibration, calib_size):
    K = np.asarray(record["internal_parameters"], dtype=float)
    R = np.asarray(record["rot"], dtype=float)
    C = np.asarray(record["tran"], dtype=float)
    if (
        K.shape != (3, 3)
        or R.shape != (3, 3)
        or C.shape != (3,)
        or not all(np.isfinite(a).all() for a in (K, R, C))
    ):
        raise ValueError(f"{calibration} has invalid matrix dimensions or numbers for {name}")
    if (
        min(K[0, 0], K[1, 1]) <= 0
        or not np.allclose(K[2], (0, 0, 1))
        or not np.allclose([K[0, 1], K[1, 0]], 0.0)
        or not (0.9 < np.linalg.det(R) < 1.1)
    ):
        raise ValueError(f"Unsupported camera intrinsics or rotation for {name} in {calibration}")
    axis = R[:, 2] / np.linalg.norm(R[:, 2])
    if np.dot(axis, _AXIS[name]) < 0.7 or R[2, 1] > -0.7:
        raise ValueError(f"Camera-to-vessel axes inconsistent with {name} view in {calibration}")
    cw, ch = calib_size
    h, w = image.shape[:2]
    if min(cw, ch) <= 0 or not (0 < K[0, 2] < cw and 0 < K[1, 2] < ch):
        raise ValueError(f"Principal point outside declared calibration size {calib_size} for {name}")
    # Half-pixel centres are preserved under a full-frame resize.
    sx, sy = w / cw, h / ch
    resize = np.array([[sx, 0, (sx - 1) / 2], [0, sy, (sy - 1) / 2], [0, 0, 1]])
    effective = resize @ K
    c2b = np.eye(4)
    c2b[:3, :3], c2b[:3, 3] = R, C
    b2c = np.linalg.inv(c2b)  # R in the sample is only approximately orthogonal.
    model = "pinhole" if name in ("front", "back") else "equidistant"
    mask = _footprint(name, scene_name, w, h)
    audit = {
        "source": source,
        "calibration": calibration,
        "direction": name,
        "input_fields": sorted(record),
        "model": model,
        "model_evidence": "WSBEV README states pinhole front/back, fisheye left/right. Equidistant law is an assumption.",
        "distortion_in_json": None,
        "assumed_distortion_coefficients": [0.0] * (4 if model == "equidistant" else 5),
        "K_json_px": K.tolist(),
        "K_used_px": effective.tolist(),
        "jpeg_size_px": [w, h],
        "assumed_calibration_size_px": [cw, ch],
        "calibration_size_in_json": None,
        "image_scale_xy": [sx, sy],
        "raw_rot_camera_to_body": R.tolist(),
        "raw_tran_camera_centre": C.tolist(),
        "body_to_camera_4x4": b2c.tolist(),
        "optical_axis_body": axis.tolist(),
        "extrinsic_evidence": "R[:,2] points outboard in each named direction, R[:,1] points down, translations span the hull.",
        "body_axes": "forward, port, up",
        "translation_units": "metres assumed; units absent in JSON",
        "raw_rotation_orthogonality_error_fro": float(np.linalg.norm(R.T @ R - np.eye(3))),
        "source_mask_fraction_admitted": float(mask.mean()),
        "mask": "2 px source border plus inspected bow deck or side housing/fender masks at 640x480 resolution",
        "max_incident_angle_deg": 102.0 if model == "equidistant" else 90.0,
    }
    return Camera(image, effective, C, axis, b2c, model, mask, audit)


def load_frame(data, frame, calib_size=(1280, 960)):
    """Load four RGB cameras; the sample JPEGs are 640x480 and K is approximately 2x."""
    with _dataset(data) as scenes:
        index = _index(scenes)
        if frame not in index:
            raise ValueError(f"No complete four-view frame {frame!r} in {data}. Use --list-frames.")
        scene, label, paths = index[frame]
        calibration = scene / "Sensor_calibration" / "calib.json"
        raw_calibration = calibration.read_bytes()
        records = json.loads(raw_calibration)
        cameras = {}
        for name, path in paths.items():
            with Image.open(io.BytesIO(path.read_bytes())) as img:
                image = np.asarray(img.convert("RGB"))
            tag = name + "_camera"
            if tag not in records or set(records[tag]) != {"rot", "tran", "internal_parameters"}:
                raise ValueError(
                    f"Unknown WSBEV calibration schema for {tag} in {calibration}. Inspect this release."
                )
            source = label.rstrip("/") + "/JPEGImages/" + name + "_images/" + path.name
            scene_id = frame.partition("_")[0]
            cameras[name] = _camera(
                name, image, records[tag], scene_id, source, label.rstrip("/") + "/" + _CALIB, calib_size
            )
            cameras[name].audit["calibration_sha256"] = hashlib.sha256(raw_calibration).hexdigest()
        return cameras
