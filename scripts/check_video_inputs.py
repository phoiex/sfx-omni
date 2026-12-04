"""Decode a real training, development and same-clock UI example using the production loader on CPU."""
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "stage1"))
from data_contract import release, CROP
from inputs import geometry_loader
from native_window_loader import load_window
from packing import locked_native_offsets


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--assets", type=Path, default=Path("assets"))
    cli.add_argument("--models", type=Path, default=Path("models"))
    args = cli.parse_args()
    root = args.assets.resolve() / "03_video_datasets/scale"
    tokenizer = args.models.resolve() / "lfm3/21d75123f86c1f7ffb4bef1ea202710c4e7ebe67/tokenizer.json"
    _, train, steps, panels, _, _ = release(root / "发布锁.json",
        "a6ba44481f7a0c01b047820440173960d1fb45a3d991d31b5f40f051abdb0dde", tokenizer_path=tokenizer)
    selections = [("train", train[steps[0]["ids"][0]]), ("development", panels["development"][0]),
                  ("ui_matched", panels["ui_matched"][0])]
    for label, row in selections:
        data = geometry_loader(load_window, row["media"], root, row.get("crop_seed", CROP))
        offsets = locked_native_offsets(row, data)
        if len(offsets["global"]) != 5 or offsets["local"] or not data["video_mask"].all():
            raise ValueError(f"Invalid visual input for {label}")
        print(json.dumps({"split": label, "pairs": 5, "valid_25hz_ticks": int(data["video_mask"].sum()),
                          "decoded_rgb_shape": list(data["rgb"].shape), "source_time_base": data["source_time_base"]}))


if __name__ == "__main__":
    main()
