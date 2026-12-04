"""Read one frozen visual window. Runtime dependencies: ffmpeg and NumPy."""
from bisect import bisect_left
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import random
import subprocess


def digest(path):
    with Path(path).open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def read_rows(path):
    with Path(path).open(encoding="utf-8") as src:
        return [json.loads(line) for line in src if line.strip()]


def load_window(row, media_root, seed):
    """Return uint8 [T,H,W,3] and targets on the 25 Hz window-relative grid."""
    import numpy as np

    path = Path(media_root) / row["video_path"]
    if digest(path) != row["video_sha256"]:
        raise ValueError("video source SHA mismatch: " + row["id"])
    clocks = row["clock"]
    indices = clocks["source_frame_indices"]
    pts = clocks["source_pts_s"]
    delivered = clocks["delivery_pts_s"]
    if not (len(indices) == len(pts) == len(delivered)) or not pts:
        raise ValueError("source and delivery clock length mismatch")
    if any(b <= a for a, b in zip(delivered, delivered[1:])):
        raise ValueError("non-increasing delivery presentation timestamps")
    if any(j < i or t < s or (j == i) != (s == t)
           for i, j, s, t in zip(indices, indices[1:], pts, pts[1:])):
        raise ValueError("inconsistent source frame/PTS mapping")

    width, height = map(int, row["size_wh"])
    span = row.get("random_crop")
    draw = None
    if span is None:
        start, end = row["crop_start_s"], row["crop_end_s"]
    else:
        low, high = span["legal_start_delivery_frames"]
        value = hashlib.sha256(f"{seed}:{row['id']}".encode()).digest()
        draw = random.Random(int.from_bytes(value, "big")).randint(low, high)
        start = delivered[draw]
        end = start + span["duration_s"]
    if not (0 <= start < end <= row["duration_s"] + 1e-8):
        raise ValueError("illegal crop")
    in_crop = lambda t: start - 1e-10 <= t < end - 1e-10
    selected = [i for i, t in enumerate(delivered) if in_crop(t)]
    if not selected:
        raise ValueError("crop has no delivery frames")
    if width * height * len(delivered) * 3 > 384 * 1024**2:
        raise ValueError("decode budget exceeded; stage a bounded source window")
    result = subprocess.run(
        ["ffmpeg", "-v", "error", "-threads", "1", "-i", str(path), "-map", "0:v:0",
         "-an", "-sn", "-dn", "-fps_mode", "passthrough", "-pix_fmt", "rgb24",
         "-c:v", "rawvideo", "-threads", "1", "-f", "rawvideo", "pipe:1"],
        capture_output=True, check=True,
    )
    video = np.frombuffer(result.stdout, np.uint8)
    if video.size != len(delivered) * width * height * 3:
        raise ValueError("actual RGB count/shape does not match timeline")
    frames = video.reshape(len(delivered), height, width, 3)
    native_unique = [i for i in selected if i == selected[0] or indices[i] != indices[i - 1]]
    row_grid = [i / 25 for i in range(round(row["duration_s"] * 25))]
    if any(len(items) != len(row_grid) for items in row["timing"].values()):
        raise ValueError("timing arrays must use the entire declared 25 Hz row grid")
    grid = [j for j, t in enumerate(row_grid) if in_crop(t)]
    if not grid:
        raise ValueError("crop has no target frames")
    grid_to_frame = []
    kept_pts = [delivered[i] for i in native_unique]
    for j in grid:
        t = row_grid[j]
        right = bisect_left(kept_pts, t)
        choices = range(max(0, right - 1), min(len(kept_pts), right + 1))
        grid_to_frame.append(min(choices, key=lambda i: (abs(kept_pts[i] - t), i)))
    source_base = clocks["source_window_origin_pts_s"]
    clock_unit = clocks["source_time_base"]
    unit = float(Fraction(clock_unit))
    ticks = clocks.get("source_pts_ticks", [round(t / unit) for t in pts])
    if len(ticks) != len(pts) or any(abs(k * unit - t)>1e-6 for k, t in zip(ticks, pts)):
        raise ValueError("source presentation timestamps disagree with source time base")
    original_origin = source_base + start
    pairs = [(j,j+1) for j,(a,b) in enumerate(zip(native_unique,native_unique[1:]))
             if indices[b] == indices[a] + 1]
    target = row["timing"]
    peaks = [peak["delivery_s"] for peak in row["onset_events"]
             if peak["timing_eligible"] and in_crop(peak["delivery_s"])]
    counts = len(peaks)
    crop_onset = [max((math.exp(-.5*((row_grid[j]-t)/.030)**2) for t in peaks), default=0.)
                  if target["onset_mask"][j] else 0. for j in grid]
    return {
        "id": row["id"], "rgb": frames[native_unique],
        "source_pts_s": np.asarray([pts[i] for i in native_unique], dtype=np.float64),
        "source_frame_indices": np.asarray([indices[i] for i in native_unique], dtype=np.int64),
        "delivery_pts_s": np.asarray([delivered[i] for i in native_unique], dtype=np.float64),
        "grid_s": np.asarray([row_grid[j] - start for j in grid], dtype=np.float64),
        "grid_to_rgb": np.asarray(grid_to_frame, dtype=np.int64),
        "video_mask": np.ones(len(grid), dtype=np.bool_),
        "onset_mask": np.asarray([target["onset_mask"][i] for i in grid], dtype=np.bool_),
        "activity_mask": np.asarray([target["activity_mask"][i] for i in grid], dtype=np.bool_),
        "onset_targets": np.asarray(crop_onset, dtype=np.float32),
        "activity_targets": np.asarray([target["activity_targets"][i] for i in grid], dtype=np.float32),
        "onset_event_count": counts, "language_task": row["language_task"],
        "target_en": row["target_en"], "focus_s": row["focus_s"],
        "crop_start_s": start, "crop_end_s": end, "source_crop_nominal_start_pts_s": original_origin,
        "draw_delivery_start_frame": draw,
        "delivery_duplicate_source_frame_count": len(selected) - len(native_unique),
        "grid_repeat_rgb_count": len(grid_to_frame) - len(set(grid_to_frame)),
        "native_adjacent_rgb_pairs": pairs,
        "source_time_base": clock_unit,
        "source_pts_ticks": np.asarray([ticks[i] for i in native_unique],dtype=np.int64),
        "source_window_ms": np.asarray([(pts[i]-original_origin)*1000 for i in native_unique],dtype=np.float64),
        "pair_clock_fields": [
            {"rgb_indices":[j,k], "source_frame_ids":[indices[native_unique[j]],indices[native_unique[k]]],
             "source_pts_ticks":[ticks[native_unique[j]],ticks[native_unique[k]]],
             "window_ms":[(pts[native_unique[j]]-original_origin)*1000,
                          (pts[native_unique[k]]-original_origin)*1000],
             "source_time_base":clock_unit}
            for j,k in pairs],
        "grid_to_source_frame": np.asarray([indices[native_unique[j]] for j in grid_to_frame],dtype=np.int64),
    }
