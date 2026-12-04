"""Give a locally encoded silent H.264 clip its original camera presentation times."""
import json
import os
import subprocess
from decimal import Decimal
from pathlib import Path
from tempfile import NamedTemporaryFile


def _timestamp_expression(values, start, end):
    """Select an integer timestamp by packet number, keeping ffmpeg's parse tree shallow."""
    if end - start == 1:
        return str(values[start])
    middle = (start + end) // 2
    left = _timestamp_expression(values, start, middle)
    right = _timestamp_expression(values, middle, end)
    return f"if(lt(N,{middle}),{left},{right})"


def _packets(path):
    data = subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-of", "json",
        "-show_entries", "packet=pts_time,dts_time,duration_time", str(path)
    ])
    return json.loads(data)["packets"]


def restore_capture_timing(path, timestamps, nominal_fps=10):
    """Losslessly remux a video encoded in display order and verify every output PTS.

    Timestamp strings preserve the precision of the source Unix times. The last
    frame has no successor in the clip, so hold it for one nominal frame period.
    """
    path = Path(path)
    original = [Decimal(str(t)) for t in timestamps]
    if not original or nominal_fps <= 0:
        raise ValueError("A timed clip needs frames and a positive nominal frame rate")
    micros = [round((t - original[0]) * 1_000_000) for t in original]
    if any(b <= a for a, b in zip(micros, micros[1:])):
        raise ValueError("Camera timestamps must increase at microsecond resolution")
    before = _packets(path)
    if len(before) != len(micros) or any(p["pts_time"] != p["dts_time"] for p in before):
        raise ValueError("The timing pass requires one packet per camera frame and -bf 0")
    expression = _timestamp_expression(micros, 0, len(micros)).replace(",", r"\,")
    hold = round(1_000_000 / nominal_fps)
    # MP4 derives all but the last sample's duration from the following DTS.
    bitstream_filter = f"setts=ts={expression}:duration={hold}:time_base=1/1000000"
    with NamedTemporaryFile(dir=path.parent, suffix=".mp4", delete=False) as tmp:
        target = Path(tmp.name)
    try:
        subprocess.run([
            "ffmpeg", "-v", "error", "-y", "-i", str(path), "-map", "0:v:0", "-map_metadata", "0",
            "-c", "copy", "-bsf:v", bitstream_filter, "-video_track_timescale", "1000000",
            "-movflags", "+faststart", str(target)
        ], check=True)
        packets = _packets(target)
        pts = [round(Decimal(p["pts_time"]) * 1_000_000) for p in packets]
        durations = [round(Decimal(p["duration_time"]) * 1_000_000) for p in packets]
        expected_duration = [b-a for a, b in zip(micros, micros[1:])] + [hold]
        if pts != micros or durations != expected_duration:
            raise ValueError("Remuxed MP4 presentation times or durations differ from the camera clock")
        target.chmod(path.stat().st_mode & 0o777)
        os.replace(target, path)
    finally:
        target.unlink(missing_ok=True)
