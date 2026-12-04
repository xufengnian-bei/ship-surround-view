"""Download and verify a contiguous five-camera Pohang Canal clip from the public S3 ZIPs."""
import argparse
import bisect
import concurrent.futures
import hashlib
import io
import json
import math
import statistics
import struct
import tempfile
import time
import urllib.error
import urllib.request
import zipfile
import zlib
from decimal import Decimal
from pathlib import Path

BUCKET = "https://pohang-canal-dataset.s3.us-west-2.amazonaws.com"
REFERENCE = "https://github.com/dhchung/pohang_canal_dataset"
LICENSE = "https://creativecommons.org/licenses/by-nc/4.0/"


def request(url, *, start=None, end=None, head=False, etag=None):
    headers = {}
    if start is not None:
        headers["Range"] = f"bytes={start}-{end}"
    if etag:
        headers["If-Match"] = etag
    for attempt in range(5):
        try:
            req = urllib.request.Request(url, headers=headers, method="HEAD" if head else "GET")
            with urllib.request.urlopen(req, timeout=60) as response:
                if head:
                    return int(response.headers["Content-Length"]), response.headers["ETag"]
                if start is not None:
                    cr = response.headers.get("Content-Range", "")
                    if response.status != 206 or not cr.startswith(f"bytes {start}-{end}/"):
                        raise ValueError("The server did not honor the requested byte range")
                data = response.read()
                if start is not None and len(data) != end - start + 1:
                    raise IOError("Partial S3 response")
                return data
        except (OSError, urllib.error.URLError):
            if attempt == 4:
                raise
            time.sleep(2 ** attempt)


class RemoteZipIndex(io.RawIOBase):
    """Use zipfile's ZIP64 parser against a range-readable object."""
    def __init__(self, url):
        self.url = url
        self.size, self.etag = request(url, head=True)
        self.pos = 0
        self.tail_start = max(self.size - 65557, 0)
        self.tail = request(url, start=self.tail_start, end=self.size - 1, etag=self.etag)

    def seek(self, offset, whence=0):
        self.pos = (0, self.pos, self.size)[whence] + offset
        return self.pos

    def tell(self):
        return self.pos

    def read(self, size=-1):
        end = self.size if size < 0 else min(self.size, self.pos + size)
        start = self.pos
        if start < 0 or end <= start:
            return b""
        self.pos = end
        if start >= self.tail_start:
            return self.tail[start - self.tail_start:end - self.tail_start]
        return request(self.url, start=start, end=end - 1, etag=self.etag)


def atomic_write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as out:
        tmp = Path(out.name)
        try:
            out.write(data)
            out.flush()
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


def size_crc_matches(path, info):
    return (path.is_file() and path.stat().st_size == info.file_size
            and zlib.crc32(path.read_bytes()) == info.CRC)


def fetch_members(url, root, names, workers):
    remote = RemoteZipIndex(url)
    with zipfile.ZipFile(remote) as archive:
        listing = sorted(archive.infolist(), key=lambda i: i.header_offset)
        select = {archive.getinfo(name).filename for name in names}
        groups = []
        for idx, item in enumerate(listing):
            if item.filename not in select or size_crc_matches(root / item.filename, item):
                continue
            end = listing[idx + 1].header_offset if idx + 1 < len(listing) else archive.start_dir
            # No assumptions about local extra-header lengths or consecutive file ordering.
            if not groups or item.header_offset != groups[-1][-1][1] or end - groups[-1][0][0].header_offset > (8 << 20):
                groups.append([])
            groups[-1].append((item, end))

    def extract_group(group):
        first, last = group[0][0].header_offset, group[-1][1]
        chunk = request(url, start=first, end=last - 1, etag=remote.etag)
        for item, _ in group:
            h = item.header_offset - first
            if chunk[h:h+4] != b"PK\x03\x04":
                raise ValueError(f"Invalid local ZIP header for {item.filename}")
            n, extra = struct.unpack_from("<HH", chunk, h + 26)
            offset = h + 30 + n + extra
            data = chunk[offset:offset + item.compress_size]
            if item.compress_type == zipfile.ZIP_DEFLATED:
                data = zlib.decompress(data, -15)
            elif item.compress_type != zipfile.ZIP_STORED:
                raise ValueError(f"Unsupported compression for {item.filename}")
            if len(data) != item.file_size or zlib.crc32(data) != item.CRC:
                raise ValueError(f"CRC or length mismatch for {item.filename}")
            atomic_write(root / item.filename, data)

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(extract_group, groups))
    return {"url": url, "size": remote.size, "etag": remote.etag}


def extract_navigation(base, root, first, last):
    data = request(f"{base}/navigation.zip")
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        for s in ("ahrs", "gps", "baseline"):
            name = f"navigation/{s}.txt"
            lines = archive.read(name).splitlines(keepends=True)
            times = [Decimal(row.split()[0].decode()) for row in lines]
            i = max(0, bisect.bisect_right(times, first) - 1)
            j = min(len(lines), bisect.bisect_left(times, last) + 1)
            atomic_write(root / name, b"".join(lines[i:j]))
    return {"url": f"{base}/navigation.zip", "sha256": hashlib.sha256(data).hexdigest()}


def verify_images(root, frames):
    from PIL import Image
    cameras = {}
    for camera in range(5):
        directory = root / "omni" / f"cam_{camera}"
        image_hashes, size = [], 0
        for frame in frames:
            path = directory / f"{frame:06d}.jpg"
            data = path.read_bytes()
            image_hashes.append(hashlib.sha256(data).digest())
            size += len(data)
            with Image.open(io.BytesIO(data)) as image:
                if image.format != "JPEG" or image.mode != "RGB" or image.size != (2464, 2048):
                    raise ValueError(f"Unexpected raw image format at {path}")
                image.draft("RGB", (308, 256))
                image.load()
        cameras[f"cam_{camera}"] = {
            "files": len(frames), "bytes": size, "size": [2464, 2048],
            "distinct_inputs": len(set(image_hashes)),
            "sha256_of_ordered_binary_sha256_digests": hashlib.sha256(b"".join(image_hashes)).hexdigest(),
        }
    return cameras


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("data/pohang"))
    parser.add_argument("--sequence", default="pohang00", choices=("pohang00", "pohang02", "pohang03", "pohang04"))
    parser.add_argument("--start", type=int, default=6000)
    parser.add_argument("--count", type=int, default=150)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.count < 2 or args.start < 0 or args.workers < 1:
        parser.error("start >= 0, count >= 2 and workers >= 1 are required")
    root = args.out / args.sequence
    base = f"{BUCKET}/{args.sequence}"
    frames = range(args.start, args.start + args.count)
    image_names = [f"omni/cam_{camera}/{frame:06d}.jpg" for camera in range(5) for frame in frames]
    print(f"Retrieving {len(image_names)} original images and acquisition times", flush=True)
    omni = fetch_members(f"{base}/omni.zip", root, ["omni/timestamp.txt", *image_names], args.workers)
    calib = request(f"{base}/calibration.zip")
    with zipfile.ZipFile(io.BytesIO(calib)) as archive:
        for file in ("calibration/intrinsics.json", "calibration/extrinsics.json"):
            atomic_write(root / file, archive.read(file))
    stamps = {int(frame): Decimal(t) for t, frame in
              (line.split() for line in (root / "omni/timestamp.txt").read_text().splitlines())}
    timestamps = [stamps[i] for i in frames]
    spacing = [float(b - a) for a, b in zip(timestamps, timestamps[1:])]
    if min(spacing) <= 0:
        raise ValueError("Acquisition times are not increasing")
    nav = extract_navigation(base, root, timestamps[0], timestamps[-1])
    poses = [[float(v) for v in line.split()] for line in (root / "navigation/baseline.txt").read_text().splitlines()]
    pose_times = [row[0] for row in poses]
    def xy_at(t):
        j = min(max(bisect.bisect_right(pose_times, t), 1), len(poses) - 1)
        before, after = poses[j-1], poses[j]
        fraction = (t - before[0]) / (after[0] - before[0])
        return [before[k] + fraction * (after[k] - before[k]) for k in (5,6)]
    clip_displacement = math.dist(xy_at(float(timestamps[0])), xy_at(float(timestamps[-1])))
    report = {
        "dataset": "Pohang Canal Dataset", "authors": ["Dongha Chung", "Jonghwi Kim", "Changyu Lee", "Jinwhan Kim"],
        "source": REFERENCE, "license": LICENSE, "sequence": args.sequence,
        "first": frames[0], "last": frames[-1],
        "omni_archive": omni, "navigation_archive": nav,
        "calibration_archive": {"url": f"{base}/calibration.zip", "sha256": hashlib.sha256(calib).hexdigest()},
        "timestamps_unix_s": [str(t) for t in timestamps],
        "timestamp_span_s": float(timestamps[-1] - timestamps[0]),
        "spacing_s": {"min": min(spacing), "median": statistics.median(spacing), "max": max(spacing)},
        "horizontal_displacement_at_first_last_image_times_m": clip_displacement,
        "horizontal_displacement_between_bracketing_baseline_poses_m": math.dist(poses[0][5:7], poses[-1][5:7]),
        "cameras": verify_images(root, frames),
    }
    output = root / f"clip-{frames[0]:06d}-{frames[-1]:06d}.json"
    atomic_write(output, (json.dumps(report, indent=2, ensure_ascii=False) + "\n").encode())
    print(f"{len(image_names)} CRC-checked JPEGs; {report['timestamp_span_s']:.6f} s elapsed; {output}")


if __name__ == "__main__":
    main()
