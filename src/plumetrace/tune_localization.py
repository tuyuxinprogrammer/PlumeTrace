"""Compare localization settings on annotated development frames."""

import argparse
from itertools import product
from statistics import mean
import cv2 as cv
from pathlib import Path
from .video_source import config, records, locate, Source, ROOT
from .grid_features import TileStream
from .region_graph import refine
from .verify_results import read_csv
from .main import save_rows


def overlaps(box, ref, w, h):
    x, y, b, d = box
    x0, y0, x1, y1 = x * 320 / w, y * 240 / h, (x + b) * 320 / w, (y + d) * 240 / h
    a, b, c, d = [int(ref[z]) for z in ("left", "top", "right", "bottom")]
    area = (x1 - x0) * (y1 - y0)
    truth = (c - a) * (d - b)
    intersection = max(0, min(c, x1) - max(a, x0)) * max(0, min(d, y1) - max(b, y0))
    return (
        intersection / (area + truth - intersection),
        1 - intersection / area,
        intersection / truth,
    )


def samples(opt):
    labels = read_csv(ROOT / "config/dev_boxes.csv")
    dev = {r["id"]: r for r in records("dev")}
    assert all(x["id"] in dev for x in labels)
    for key in sorted(set(r["id"] for r in labels)):
        frames = read_csv(opt.folder / "frames" / (key + ".csv"))
        refs = {int(r["frame"]): r for r in labels if r["id"] == key}
        src = Source(locate(dev[key], opt.local, opt.smoke))
        stream = TileStream(src.fps, config()["grid"])
        for n, t, im in src:
            m = stream.update(im)
            if n in refs:
                h, w = im.shape[:2]
                q = frames[n - 1]
                assert q["state"] == "5"
                prior = tuple(int(q["prev_" + p]) for p in "xywh")
                yield (
                    key,
                    refs[n],
                    (m, int(q["mode"]), float(q["gray"]), w, h, prior),
                    int(q["cloud"]),
                )
            if n == max(refs):
                break


def search(items):
    rows = []
    for neighbors, bridge, trim, pad in product(
        [3, 4, 5, 6], [1, 3, 5], [0.04, 0.06, 0.08, 0.10], [0, 0.5, 1]
    ):
        params = dict(neighbors=neighbors, bridge=bridge, trim=trim, pad=pad)
        values = [
            overlaps(args[-1] if cloud else refine(*args, params)[0], gt, *args[3:5])
            for key, gt, args, cloud in items
        ]
        iou, spill, coverage = map(mean, zip(*values))
        rows.append(
            dict(**params, score=round(iou - spill, 8), iou=iou, spill=spill, coverage=coverage)
        )
    return sorted(rows, key=lambda r: -r["score"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path, nargs="?", default=Path("runs/batch"))
    p.add_argument("--local", type=Path, default=Path("data/fire"))
    p.add_argument("--smoke", type=Path, default=Path("data/smoke"))
    opt = p.parse_args()
    cv.setNumThreads(1)
    rows = search(list(samples(opt)))
    save_rows(opt.folder / "spatial_grid.csv", rows)
    print("Best localization parameters", {k: rows[0][k] for k in config()["location"]})
    print(
        "Matches deployed settings."
        if all(rows[0][k] == v for k, v in config()["location"].items())
        else "Different configuration. No changes made."
    )
