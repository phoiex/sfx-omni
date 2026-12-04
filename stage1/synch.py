"""PTS-selected RGB, dual spatial views, and isolated Synchformer timing features."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch
import torch.nn.functional as F

REPO = Path("models/mmaudio")
WEIGHTS = REPO / "ext_weights/synchformer_state_dict.pth"
GRID = np.arange(125, dtype=np.float64) / 25
VIEWS = ("center_crop", "letterbox")


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def stable_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def load_tower(weight_path=WEIGHTS, repo=REPO):
    sys.path.insert(0, str(repo))
    from mmaudio.ext.synchformer.synchformer import Synchformer

    source = repo / "mmaudio/ext/synchformer"
    sources = {str(p.relative_to(repo)): sha(p) for p in sorted(source.rglob("*"))
               if p.suffix in (".py", ".yaml")}
    model = Synchformer()
    state = torch.load(weight_path, weights_only=True, map_location="cpu")
    model.load_state_dict(state, strict=True)
    model.requires_grad_(False).eval().cuda()
    return model, {"weight_sha256": sha(weight_path), "source_sha256": sources,
                   "checkpoint_bytes": weight_path.stat().st_size,
                   "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad)}


def decode_rgb(path, start, grid=GRID):
    cmd = ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
           "stream=width,height:frame=best_effort_timestamp_time", "-of", "json", str(path)]
    info = json.loads(subprocess.check_output(cmd))
    stream = info["streams"][0]
    w, h = stream["width"], stream["height"]
    pts = np.asarray([float(x["best_effort_timestamp_time"]) for x in info["frames"]])
    if len(pts) < 2 or not np.all(np.diff(pts) > 0):
        raise ValueError(f"Missing or nonmonotone video PTS: {path}")
    desired = pts[0] + start + grid
    i = np.searchsorted(pts, desired).clip(1, len(pts) - 1)
    i = np.where(abs(pts[i] - desired) < abs(pts[i - 1] - desired), i, i - 1)
    # Select once at source decode, then expand repeated indices back to target grid.
    indices, inverse = np.unique(i, return_inverse=True)
    expression = "+".join(f"eq(n\\,{int(n)})" for n in indices)
    pipe = ["ffmpeg", "-threads", "2", "-v", "error", "-i", str(path), "-map", "0:v:0",
            "-an", "-vf", f"select={expression}", "-vsync", "0", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    raw = subprocess.check_output(pipe)
    if len(raw) != len(indices) * w * h * 3:
        raise ValueError(f"Selected RGB count mismatch: {path}")
    rgb = np.frombuffer(raw, dtype=np.uint8).reshape(len(indices), h, w, 3)[inverse].copy()
    # Terminal edge is valid when still in the inferred display interval of the final frame.
    source_end = pts[-1] + np.median(np.diff(pts))
    valid = (desired >= pts[0]) & (desired < source_end)
    return torch.from_numpy(rgb).permute(0, 3, 1, 2), {
        "source_pts_zero": float(pts[0]), "source_pts_end_exclusive": float(source_end),
        "selected_source_indices": i.tolist(), "selected_source_pts_seconds": pts[i].tolist(),
        "requested_source_pts_seconds": desired.tolist(), "relative_grid_seconds": grid.tolist(),
        "decode_valid_mask": valid.tolist(), "source_width": w, "source_height": h,
        "source_duration_clock": "explicit frame PTS, final display duration estimated from median step"}


def space(frames, view):
    h, w = frames.shape[-2:]
    if view == "center_crop":
        factor = 224 / min(h, w)
        nh, nw = int(h * factor + 1e-8), int(w * factor + 1e-8)
    elif view == "letterbox":
        factor = 224 / max(h, w)
        nh, nw = int(round(h * factor)), int(round(w * factor))
    else:
        raise ValueError(view)
    x = F.interpolate(frames.float() / 255, (nh, nw), mode="bicubic", align_corners=False,
                      antialias=True).clamp_(0, 1)
    if view == "center_crop":
        top, left = round((nh - 224) / 2), round((nw - 224) / 2)
        return x[..., top:top+224, left:left+224], {"scaled_hw": [nh, nw], "center_crop_top_left": [top, left]}
    top, left = (224 - nh) // 2, (224 - nw) // 2
    x = F.pad(x, (left, 224 - nw - left, top, 224 - nh - top))
    return x, {"scaled_hw": [nh, nw], "black_padding_top_left": [top, left]}


def rgb_change(x):
    difference = (x[1:] - x[:-1]).abs().mean(dim=(1, 2, 3)).numpy()
    raw = np.r_[0.0, difference]
    smoothed = np.convolve(np.pad(raw, 1, mode="edge"), [0.25, 0.5, 0.25], mode="valid")
    return raw, smoothed


@torch.inference_mode()
def encode(model, x, batch_windows=2):
    target_grid = np.arange(len(x), dtype=np.float64) / 25
    # MMAudio uses 16 RGB frames and start stride 8. Include one final padded window
    # to cover the last five frames that the original floor-only window rule drops.
    starts = list(range(0, len(x) - 15, 8))
    if starts[-1] + 16 < len(x):
        starts.append(starts[-1] + 8)
    p = np.arange(16)[None, :] + np.array(starts)[:, None]
    ids = p.clip(0, len(x)-1)
    y = ((x[ids] - 0.5) / 0.5).cuda()
    z = torch.cat([model(part[:, None]).squeeze(1).float().cpu()
                   for part in y.split(batch_windows)], dim=0).numpy()
    if z.shape != (len(starts), 8, 768) or not np.isfinite(z).all():
        raise ValueError(f"Unexpected official feature layout: {z.shape}")
    # Each native output is a spatial attention CLS summary of one 2-frame patch
    # position. Its contextual receptive window is the entire 16-frame segment.
    native_frame_centers = p[:, ::2] + 0.5
    valid_positions = native_frame_centers < len(x)
    centers = np.unique(native_frame_centers[valid_positions])
    tracks = np.stack([z[(native_frame_centers == t) & valid_positions].mean(axis=0) for t in centers])
    times = centers / 25
    # Feature interpolation is only for the BCE/scoring grid. Endpoints hold the
    # nearest native value. The evaluator receives the original clock separately.
    grid = np.stack([np.interp(target_grid, times, tracks[:, c]) for c in range(tracks.shape[1])], axis=1)
    return z, tracks, grid.astype(np.float32), {
        "tensor": "Synchformer output after MotionFormer norm and spatial CLS attention pooling; temporal Identity",
        "window_start_frame": starts, "window_source_grid_indices": ids.tolist(),
        "window_right_pad_mask": (p >= len(x)).tolist(), "raw_window_tokens_shape": list(z.shape),
        "window_token_center_seconds": (native_frame_centers / 25).tolist(),
        "window_token_pair_inside_grid": (p[:, 1::2] < len(x)).tolist(),
        "feature_pair_centers_seconds": times.tolist(), "native_steps": len(times),
        "native_step_seconds": 0.08, "window_seconds": 0.64, "window_stride_seconds": 0.32,
        "positional_encoding": "Original learned local positions reset in each segment",
        "overlap_rule": "Uniform mean of vectors with the same pair position across windows",
        "resampling_rule": "Componentwise linear interpolation to 25 Hz, endpoint hold",
        "interpolation_endpoint_mask": ((target_grid < times[0]) | (target_grid > times[-1])).tolist(),
        "interpolated_grid_shape": list(grid.shape)}
