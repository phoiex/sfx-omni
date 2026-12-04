"""Project official adjacent-frame video packs and cached dual-view motion."""
import math
from fractions import Fraction
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from native_model import Case, SYNCH_SHA, Visual, tensor_sha


def distribute_pairs(pts, indices, desired, used=()):
    """Fit requested midpoints to distinct consecutive source-frame pairs."""
    candidates = [i for i in range(len(indices) - 1) if int(indices[i+1]) == int(indices[i]) + 1]
    booked = set(used)
    chosen = []
    for time in desired:
        valid = [i for i in candidates if i not in booked and i+1 not in booked]
        if not valid:
            break
        i = min(valid, key=lambda j: (abs(time - (pts[j] + pts[j+1])/2), j))
        booked.update((i, i+1))
        chosen.append(i)
    return sorted(chosen), booked


def pair_plan(pts, indices, duration, focus, config):
    n = config["global_pairs"]
    wish = [0., max(0., duration - 1e-9), *np.linspace(0., duration, n)[1:-1]]
    main, used = distribute_pairs(pts, indices, wish)
    if len(main) < 1:
        raise ValueError("The window has no real adjacent video frame pair")
    local = []
    if focus is not None:
        pad = config["local_pad_s"]
        begin, end = focus
        lower = max(0., begin - pad)
        upper = min(duration, (begin if end is None else end) + pad)
        local, _ = distribute_pairs(pts, indices, np.linspace(lower, upper, config["local_pairs"]), used)
        local = [i for i in local if lower <= (pts[i]+pts[i+1])/2 <= upper]
    return main, local


def source_clock(row, data, pts, indices, source_start):
    """Use locked ticks, or recover them losslessly from the loader's PTS."""
    time_base=data.get("source_time_base",row["clock"]["source_time_base"])
    tick=float(Fraction(time_base))
    ticks=np.asarray(data.get("source_pts_ticks",np.rint(pts/tick)),dtype=np.int64)
    ms=np.asarray(data.get("source_window_ms",(pts-source_start)*1000),dtype=np.float64)
    if not np.allclose(ticks*tick,pts,rtol=0,atol=1e-6) or not np.allclose(
        ms,(pts-source_start)*1000,rtol=0,atol=1e-6):
        raise ValueError("Source ticks or milliseconds disagree with the immutable source PTS")
    pairs=data.get("pair_clock_fields")
    if pairs is None:
        pairs=[{"rgb_indices":[i,j],"source_frame_ids":[int(indices[i]),int(indices[j])],
                "source_pts_ticks":[int(ticks[i]),int(ticks[j])],"window_ms":[float(ms[i]),float(ms[j])],
                "source_time_base":time_base} for i,j in data["native_adjacent_rgb_pairs"]]
    return time_base,ticks,ms,{tuple(item["rgb_indices"]):item for item in pairs}


class FrozenVisual:
    def __init__(self, model, snapshot, synch_repo, synch_weights, config):
        from transformers.dynamic_module_utils import get_class_from_dynamic_module
        from synch import load_tower, space, encode
        self.model = model
        self.cfg = config
        self.space = space
        self.encode = encode
        self.synch, self.synch_receipt = load_tower(synch_weights, synch_repo)
        if self.synch_receipt["weight_sha256"] != SYNCH_SHA:
            raise ValueError("Synchformer actual checkpoint doesn't have the frozen weight SHA")
        proc = get_class_from_dynamic_module("video_processing_lfm3_vl.Lfm3VlVideoProcessor",
                                             str(snapshot), local_files_only=True)
        self.processor = proc.from_pretrained(str(snapshot), local_files_only=True)
        if self.processor.temporal_patch_size != 2 or self.processor.merge_size != 2:
            raise ValueError("Unexpected native temporal patch size or spatial merge")
        self.cache = {}

    @torch.no_grad()
    def slow(self, rgb, pts, delivery, indices, pairs):
        if not pairs:
            return Visual(torch.empty((0,2048), device="cuda", dtype=torch.bfloat16), (), ()), []
        select = [i for a in pairs for i in (a, a+1)]
        clip = rgb[select]
        h, w = clip.shape[-2:]
        factor = self.cfg["slow_longest_side"] / max(h, w)
        nh, nw = max(1, round(h * factor)), max(1, round(w * factor))
        scaled = F.interpolate(clip.float(), (nh, nw), mode="bicubic", align_corners=False, antialias=True)
        ph, pw = (-nh)%32, (-nw)%32
        pixels = F.pad(scaled.round().clamp_(0,255).to(torch.uint8), (pw//2,pw-pw//2,ph//2,ph-ph//2))
        batch = self.processor([pixels], do_resize=False, do_sample_frames=False, return_tensors="pt",
                               input_data_format="channels_first")
        packed = batch["pixel_values_videos"].to("cuda",dtype=torch.bfloat16)
        grid = batch["video_grid_thw"].to("cuda")
        t, gh, gw = map(int, grid[0])
        if t != len(pairs) or len(packed) != t*gh*gw or gh%2 or gw%2:
            raise ValueError("Official video processor changed pair count or native visual layout")
        hidden = self.model.encoder["vision_tower"](packed,grid_thw=grid,return_dict=True).last_hidden_state
        hidden = self.model.encoder["multi_modal_projector"](hidden)
        counts = (gh*gw//4,) * t
        if len(hidden) != sum(counts):
            raise ValueError("Native projector output has the wrong spatial merge")
        stamps = tuple((float(pts[i]), float(pts[i+1])) for i in pairs)
        proof = [{"frame_ids":[int(indices[i]),int(indices[i+1])], "window_pts_s":list(stamp),
                  "delivery_window_pts_s":[float(delivery[i]),float(delivery[i+1])],
                  "span_s":stamp[1]-stamp[0],"native_timestamp":format(sum(stamp)/2,'.1f')} for i,stamp in zip(pairs,stamps)]
        return Visual(hidden,counts,stamps), {"grid_thw":[t,gh,gw], "pack_sha256":tensor_sha(packed),
                                             "rgb_hw_raw":[h,w], "rgb_hw_model":[nh+ph,nw+pw], "pairs":proof}

    def motion(self, rgb, pts, delivery, grid, idx):
        if idx.shape != grid.shape or np.any((idx<0)|(idx>=len(pts))):
            raise ValueError("Official loader grid-to-RGB map is out of bounds")
        errors = np.abs(delivery[idx]-grid)
        available = errors <= self.cfg["max_grid_error_s"]
        if not available.any():
            raise ValueError("The video has no observed 25 Hz grid cells")
        video = rgb[idx]
        n = len(video)
        if n < 16:
            video = torch.cat((video, video[-1:].expand(16-n,-1,-1,-1)))
        features, spatial = [], {}
        for view in ("center_crop","letterbox"):
            image, space_receipt = self.space(video,view)
            _, tracks, _, clock = self.encode(self.synch,image)
            features.append(torch.from_numpy(tracks))
            spatial[view] = space_receipt
        centers = torch.tensor(clock["feature_pair_centers_seconds"], dtype=torch.float32)
        keep = centers < n/25
        centers = centers[keep]
        fast = torch.cat(features, dim=-1)[keep]
        pair_grid = (centers*25-.5).round().long().numpy()
        support = np.clip(pair_grid[:,None] + np.arange(2), 0, n-1)
        source_error=pts[idx]-grid
        delivery_error=delivery[idx]-grid
        source_delivery=pts[idx]-delivery[idx]
        proof = {"window_padding":max(0,16-n),"view_geometry":spatial,
                 "fast_shape":list(fast.shape),"fast_sha256":tensor_sha(fast),"selected_window_pts_s":pts[idx].tolist(),
                 "selected_delivery_window_pts_s":delivery[idx].tolist(),
                 "requested_window_pts_s":grid.tolist(),"actual_motion_pair_source_centers_s":pts[idx[support]].mean(-1).tolist(),
                 "grid_indices":idx.tolist(),"duplicate_grid_mappings":int((np.diff(idx)==0).sum()),
                 "skipped_source_frames_between_grid_cells":int(np.maximum(np.diff(idx)-1,0).sum()),
                 "grid_max_abs_delivery_error_s":float(errors.max()),"grid_unavailable":int((~available).sum()),
                 "grid_max_abs_actual_source_error_s":float(np.abs(source_error).max()),
                 "signed_source_minus_grid_s":source_error.tolist(),
                 "signed_delivery_minus_grid_s":delivery_error.tolist(),
                 "signed_source_minus_delivery_s":source_delivery.tolist(),
                 "max_abs_source_minus_delivery_s":float(np.abs(source_delivery).max()),
                 "counts_over_25ms":{"source_grid":int((np.abs(source_error)>.025).sum()),
                                      "delivery_grid":int((np.abs(delivery_error)>.025).sum()),
                                      "source_delivery":int((np.abs(source_delivery)>.025).sum())},
                 "interpolation_clock":(centers+grid[0]).tolist(),
                 "right_padded_motion_windows":clock["window_right_pad_mask"]}
        return fast.cuda(), (centers+grid[0]).cuda(), torch.from_numpy(available), proof

    def __call__(self, row, data):
        crop_start, crop_end = float(data["crop_start_s"]), float(data["crop_end_s"])
        pts_original = np.asarray(data["source_pts_s"],dtype=np.float64)
        source_start = float(data["source_crop_nominal_start_pts_s"])
        pts = pts_original-source_start
        delivery = np.asarray(data["delivery_pts_s"],dtype=np.float64)-crop_start
        indices = np.asarray(data["source_frame_indices"])
        rgb = torch.as_tensor(data["rgb"])
        if rgb.ndim != 4 or rgb.dtype != torch.uint8:
            raise ValueError("Loader must return decoded 4-D uint8 RGB")
        if rgb.shape[1] != 3 and rgb.shape[-1] == 3:
            rgb = rgb.permute(0,3,1,2)
        if rgb.shape[1] != 3 or len(rgb) != len(pts) or len(indices) != len(pts):
            raise ValueError("RGB rows, native source frame numbers, and actual PTS disagree")
        if len(rgb) < 2 or not np.all(np.diff(indices)>0) or not np.all(np.diff(pts)>0):
            raise ValueError("Native source frame ordering is not strictly increasing")
        steps=np.diff(pts)/np.diff(indices)
        native_40ms=bool(np.allclose(steps, .04, rtol=0, atol=1e-4))
        policy=self.cfg["clock_policy"]
        if policy not in ("audit_native_adjacent","native_adjacent","strict_native_40ms"):
            raise ValueError("Frame-rate policy is undefined")
        if policy=="strict_native_40ms" and not native_40ms:
            raise ValueError(f"{row['id']}: strict-native-40ms excludes this source")
        if not np.all((delivery>=-1e-5)&(delivery<crop_end-crop_start+1e-7)) or not np.all(np.diff(delivery)>0):
            raise ValueError("Delivery frames extend outside the half-open crop or their clock is unordered")
        grid = np.asarray(data["grid_s"],dtype=np.float64)
        if len(grid)<1 or not -1e-6<=grid[0]<.04 or not np.allclose(grid-grid[0],np.arange(len(grid))/25,rtol=0,atol=2e-6):
            raise ValueError("Target timing grid is not elapsed time at 25 Hz")
        end = crop_end-crop_start
        focus_absolute = row.get("focus_s")
        focus = None if focus_absolute is None else (float(focus_absolute[0])-crop_start,
                    None if focus_absolute[1] is None else float(focus_absolute[1])-crop_start)
        if focus is not None and not (0<=focus[0]<end and (focus[1] is None or focus[0]<=focus[1]<=end+1e-6)):
            raise ValueError(f"Requested focus is outside the real crop: {row['id']}")
        global_pairs,local_pairs = pair_plan(delivery,indices,end,focus,self.cfg)
        native_starts={a for a,b in data["native_adjacent_rgb_pairs"] if b==a+1}
        if not set(global_pairs+local_pairs)<=native_starts:
            raise ValueError("Frame plan disagrees with verified adjacent pairs from the loader")
        source_time_base,source_ticks,source_ms,declared_pairs=source_clock(row,data,pts_original,indices,source_start)
        if not np.allclose(source_ms,pts*1000,rtol=0,atol=1e-6):
            raise ValueError("Source millisecond clock differs from the verified loader")
        global_view, global_receipt = self.slow(rgb,pts,delivery,indices,global_pairs)
        local_view, local_receipt = self.slow(rgb,pts,delivery,indices,local_pairs)
        for picked,receipt in ((global_pairs,global_receipt),(local_pairs,local_receipt)):
            if not picked:
                continue
            for i,p in zip(picked,receipt["pairs"],strict=True):
                exact=declared_pairs[(i,i+1)]
                if p["frame_ids"]!=exact["source_frame_ids"] or not np.allclose(
                    np.asarray(p["window_pts_s"])*1000,exact["window_ms"],rtol=0,atol=1e-6):
                    raise ValueError("Packed slow pair differs from the verified source clock")
                p.update(source_pts_ticks=exact["source_pts_ticks"],source_time_base=exact["source_time_base"])
        fast,fast_pts,available,fast_receipt = self.motion(rgb,pts,delivery,grid,np.asarray(data["grid_to_rgb"]))
        video_mask = torch.as_tensor(data["video_mask"],dtype=torch.bool)&available
        onset_mask = torch.as_tensor(data["onset_mask"],dtype=torch.bool)
        activity_mask = torch.as_tensor(data["activity_mask"],dtype=torch.bool)
        onset = torch.as_tensor(data["onset_targets"],dtype=torch.float32)
        activity = torch.as_tensor(data["activity_targets"],dtype=torch.float32)
        if not (onset_mask.shape==activity_mask.shape==onset.shape==activity.shape==video_mask.shape==(len(grid),)):
            raise ValueError("Targets and masks are not bound to the declared grid")
        excluded_known = (onset_mask|activity_mask)&(~video_mask)
        if (onset[excluded_known]>0).any():
            raise ValueError("Positive peak support extends into an unobservable grid cell")
        onset_mask &= video_mask
        activity_mask &= video_mask
        case = Case(row["id"],fast,fast_pts,global_view,local_view,torch.tensor(grid,dtype=torch.float32).cuda(),
                    video_mask.cuda(),onset.cuda(),onset_mask.cuda(),activity.cuda(),activity_mask.cuda(),
                    int(data["onset_event_count"]),row.get("language_task"),row.get("target_en"),focus,end)
        receipt = {"id":row["id"], "video_sha256":row["video_sha256"],"source_pts_s":pts_original.tolist(),
                   "delivery_window_pts_s":delivery.tolist(),"source_crop_nominal_start_pts_s":source_start,
                   "source_time_base":source_time_base,
                   "source_pts_ticks":source_ticks.tolist(),
                   "random_draw_delivery_start_frame":data["draw_delivery_start_frame"],
                   "delivery_duplicate_source_frame_count":data["delivery_duplicate_source_frame_count"],
                   "loader_grid_repeat_rgb_count":data["grid_repeat_rgb_count"],
                   "excluded_unobserved_supervised_cells":int(excluded_known.sum()),
                   "clock_policy":policy,"native_40ms_source":native_40ms,
                   "source_seconds_per_original_frame_minmax":[float(steps.min()),float(steps.max())],
                   "source_frame_indices":indices.tolist(),"crop_source_seconds":[crop_start,crop_end],
                   "focus_source_seconds":focus_absolute,"focus_window_seconds":focus,"global":global_receipt,
                   "local":local_receipt,"motion":fast_receipt,"loader_evidence":data.get("evidence",{})}
        return case, receipt
