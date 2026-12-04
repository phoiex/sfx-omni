import json
import subprocess
from pathlib import Path
from fractions import Fraction
from data_contract import sha


def bare_media(video):
    probe = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-threads", "1", "-show_entries",
        "stream=codec_type,width,height,time_base,duration_ts:frame=best_effort_timestamp",
        "-of", "json", str(video),
    ]))
    if len(probe["streams"]) != 1 or probe["streams"][0]["codec_type"] != "video":
        raise ValueError("Provide a native silent video stream")
    stream = probe["streams"][0]
    ticks = [int(f["best_effort_timestamp"]) for f in probe["frames"]]
    base = Fraction(stream["time_base"])
    dur = round(float(int(stream["duration_ts"])*base), 6)
    width, height = stream["width"], stream["height"]
    if (len(ticks) < 10 or any(b <= a for a,b in zip(ticks,ticks[1:]))
            or not float((ticks[-1]-ticks[0])*base) < dur <= 16 or len(ticks)*width*height*3 > 384 << 20):
        raise ValueError("Video PTS and size do not allow the supported short native visual window")
    absolute = [float(t*base) for t in ticks]
    relative = [float((t-ticks[0])*base) for t in ticks]
    digest = sha(video)
    return {"id":digest[:16], "video_path":video.name, "video_sha256":digest, "duration_s":dur,
            "size_wh":[width,height],"crop_start_s":0.0,"crop_end_s":dur,
            "clock":{"source_frame_indices":list(range(len(ticks))),"source_pts_ticks":ticks,
                     "source_pts_s":absolute,"source_time_base":str(base),"delivery_pts_s":relative,
                     "source_window_origin_pts_s":absolute[0]}}
