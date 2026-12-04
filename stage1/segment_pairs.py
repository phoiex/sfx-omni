"""Plan five native pairs from the unchanged proposal list."""
from statistics import mean

POLICY = {
    "global_pairs": "Keep the exact original beginning, middle and end pairs.",
    "selected_proposals": "No changes to thresholds, NMS, ordering, or the two-proposal cap.",
    "first_mobile": "Highest valid pre-NMS onset inside any selected activity interval; tie: earliest grid cell.",
    "second_mobile": "Prefer the other selected activity interval, else the same interval. Rank by mean activity in a 200 ms neighborhood; use at least 200 ms separation from onset when available; ties by distance to segment center then earliest.",
    "two_segments_without_onset": "One sustained observation per selected segment, in original proposal order.",
    "one_segment_without_onset": "Two separately placed sustained observations, or retain a selected standalone onset for the second slot.",
    "only_points": "Use the original focused-pair policy.",
    "point_and_segment_with_onset": "Use the segment onset and sustained observation. The standalone point remains in the proposal record.",
    "packing": "True neighboring source frames only. Preserve global pairs. Closest available midpoint inside the segment first; if unavailable, pad at most 0.40 s. Fall back to the original plan or uniform fill and record why.",
    "no_proposal": "No automatic query, as in the original arm.",
}


def segment_pairs(pts, indices, duration, proposal, uniform, distribute, old_pairs):
    selected = proposal["proposal"]["selected"]
    segments = [(i, a["interval_s"]) for i, a in enumerate(selected) if a["type"] == "activity"]
    if not selected:
        raise ValueError("A focused plan requires selected proposals")
    prior = old_pairs(pts, indices, duration, [a["interval_s"] for a in selected], uniform, distribute)
    if not segments:
        return [(j, x | {"reason": "original_points_only"}) for j, x in prior]
    grid, valid, onset, activity = [proposal[k] for k in ("grid_s", "video_valid", "onset_p", "activity_p")]
    by_segment = {i: [j for j, t in enumerate(grid) if valid[j] and lo <= t < hi]
                  for i, (lo, hi) in segments}
    peaks = sorted(((-onset[j], grid[j], i, j) for j in proposal["proposal"]["onset_before_nms"]
                    for i, (lo, hi) in segments if valid[j] and lo <= grid[j] < hi),
                   key=lambda x: (x[0], x[1], x[2]))

    def sustained(i, previous):
        cells = by_segment[i]
        separated = [j for j in cells if all(abs(grid[j] - t) >= .20 - 1e-7 for t in previous)]
        lo, hi = selected[i]["interval_s"]
        def score(j):
            neighborhood = [activity[k] for k in cells if abs(grid[k] - grid[j]) <= .100001]
            return (-mean(neighborhood), abs(grid[j] - (lo + hi)/2), grid[j])
        if not cells:
            return (lo + hi)/2, None
        cell = min(separated or cells, key=score)
        return grid[cell], cell

    targeted = []
    if peaks:
        score, t, i, cell = peaks[0]
        targeted.append((i, t, "strongest_valid_in_segment_onset", cell, -score))
        j = next((n for n, _ in segments if n != i), i)
        t, cell = sustained(j, [t])
        targeted.append((j, t, "sustained_activity", cell, activity[cell] if cell is not None else None))
    else:
        for i, item in enumerate(selected):
            if item["type"] == "onset":
                t, _ = item["interval_s"]
                point, = item["onset_peaks"]
                targeted.append((i, t, "retained_standalone_point", point["cell"], point["p"]))
            else:
                t, cell = sustained(i, [])
                targeted.append((i, t, "sustained_no_onset", cell, activity[cell] if cell is not None else None))
        if len(targeted) == 1:
            i, previous, *_ = targeted[0]
            t, cell = sustained(i, [previous])
            targeted.append((i, t, "second_sustained_no_onset", cell, activity[cell] if cell is not None else None))

    global_pairs, used = distribute(pts, indices, (0., duration/2, duration))
    if len(global_pairs) != 3:
        raise ValueError("Three global pairs could not be preserved")
    records = {i: {"origin": "global", "focus_index": None, "reason": "original_global"} for i in global_pairs}
    for n, (focus, t, reason, cell, confidence) in enumerate(targeted):
        lo, hi = selected[focus]["interval_s"]
        hi = lo if hi is None else hi
        available = [(i, (pts[i]+pts[i+1])/2) for i in range(len(pts)-1)
                     if indices[i+1] == indices[i]+1 and i not in used and i+1 not in used]
        nearby = [(i, c) for i,c in available if lo-.40 <= c <= hi+.40]
        choice = min(nearby, key=lambda x: (not lo <= x[1] <= hi, abs(x[1]-t), x[0]), default=None)
        if choice is None:
            fallback = [i for i, _ in prior if i not in used and i+1 not in used]
            fallback += [i for i in uniform if i not in used and i+1 not in used]
            if fallback:
                j = fallback[0]
                choice = j, (pts[j]+pts[j+1])/2
            elif available:
                choice = min(available, key=lambda x:(abs(x[1]-t), x[0]))
            else:
                raise ValueError("Video cannot supply five nonoverlapping true source pairs")
        j, center = choice
        slack = max(lo-center, center-hi, 0.)
        used.update((j, j+1))
        records[j] = {"origin": "focus" if nearby else "uniform_fill", "focus_index": focus,
                      "mobile_slot": n, "reason": reason, "target_s": t, "center_s": center,
                      "proposal_cell": cell, "probability": confidence, "distance_to_focus_s": slack,
                      "placement": "inside" if slack == 0 else ("padding" if nearby else "fallback")}
    if len(records) != 5:
        raise ValueError("Expected five adjacent pairs")
    return sorted(records.items())
