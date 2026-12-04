"""Waterline checks on source pixels, before image blending."""

import itertools

import numpy as np


def plane_hit(cam, uv, water_z):
    ray = cam.ray_body(uv)
    if ray[2] >= -1e-7:
        return None
    t = (water_z - cam.centre[2]) / ray[2]
    return cam.centre[:2] + t * ray[:2] if t > 0 else None


def measure(cameras, water_z, labels):
    points = []
    for label in labels:
        coords = {n: label[n] for n in cameras if n in label}
        hits = {n: plane_hit(cameras[n], uv, water_z) for n, uv in coords.items()}
        values = list(hits.values())
        gap = None if any(h is None for h in values) else float(np.linalg.norm(values[0] - values[1]))
        points.append(
            {
                "feature": label["feature"],
                "plane": label["plane"],
                "uv": coords,
                "gap_assumed_m": gap,
                "body_xy": {n: h.tolist() if h is not None else None for n, h in hits.items()},
            }
        )
    return points


def inspect_blend(layers, valid, hull):
    masks = [p.valid for p in layers.values()]
    count = np.sum(masks, axis=0)
    if np.any(valid != (count > 0)) or np.any(valid & hull):
        raise RuntimeError("Coverage union or hull exclusion failed.")
    for n, p in layers.items():
        if not p.valid.any():
            raise ValueError(f"{n} has zero coverage on this grid")
        if (p.score[~p.valid] != 0).any():
            raise RuntimeError("A masked ray contributed to the blend.")
    n = valid.size
    return {
        "hull_pixels": int(np.count_nonzero(hull)),
        "total_pixels": n,
        "observed_pixels": int(valid.sum()),
        "overlap_pixels": int((count > 1).sum()),
        "blind_pixels_outside_hull": int((~valid & ~hull).sum()),
        "observed_fraction_outside_hull": float(valid.sum() / (~hull).sum()),
        "camera_pixels": {k: int(p.valid.sum()) for k, p in layers.items()},
        "pair_overlap_pixels": {
            a + "+" + b: int((layers[a].valid & layers[b].valid).sum())
            for a, b in itertools.combinations(layers, 2)
        },
    }
