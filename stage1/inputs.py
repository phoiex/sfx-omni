MEDIA_KEYS=("id","video_path","video_sha256","duration_s","size_wh","clock","crop_start_s","crop_end_s")


def geometry_loader(load_window, media, root, seed):
    # The original RGB/PTS loader also expects supervision arrays. Supply neutral
    # placeholders of the declared grid size and discard its supervision output.
    if set(media) != set(MEDIA_KEYS):
        raise ValueError("Unapproved metadata reached the media-only loader")
    n = round(media["duration_s"] * 25)
    return load_window(dict(media, language_task=None, target_en=None, focus_s=None,
                            onset_events=[], timing={"onset_mask": [False] * n,
                            "activity_mask": [False] * n, "activity_targets": [0.] * n}), root, seed)
