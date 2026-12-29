"""Evaluate predictions against the reference boxes after inference."""

import argparse
import json
from math import ceil, hypot
from statistics import mean, median

from .video_source import ROOT, config
from .main import save_rows
from .verify_results import read_csv
from pathlib import Path


def geometry(r, q, ref, prefix):
    x, y, w, h = [int(q[prefix + c]) for c in "xywh"]
    a, b, c, d = [int(ref[k]) for k in ["left", "top", "right", "bottom"]]
    x0, x1 = x * 320 / int(r["width"]), (x + w) * 320 / int(r["width"])
    y0, y1 = y * 240 / int(r["height"]), (y + h) * 240 / int(r["height"])
    intersection = max(0, min(c, x1) - max(a, x0)) * max(0, min(d, y1) - max(b, y0))
    union = (x1 - x0) * (y1 - y0) + (c - a) * (d - b) - intersection
    offset = hypot(x0 + x1 - a - c, y0 + y1 - b - d) / 800
    return (
        round(intersection / union, 6),
        round(offset, 6),
        round(1 - intersection / ((x1 - x0) * (y1 - y0)), 6),
        round(intersection / ((c - a) * (d - b)), 6),
    )


def report(folder):
    ref = {x["id"]: x for x in read_csv(ROOT / "config/first_boxes.csv")}
    middle = {x["id"]: x for x in read_csv(ROOT / "config/middle_boxes.csv")}
    extra = []
    inputs = {x["id"]: x for x in read_csv(ROOT / "config/baseline.csv")}
    summary = read_csv(folder / "summary.csv")
    assert len(summary) == len(inputs) == 49
    loc, events, gaps = [], [], []
    for row in summary:
        key = row["id"]
        # Check the input manifest independently of alert reconstruction.
        for k in ("frames", "file", "split", "category", "onset_frame"):
            assert inputs[key][k] == row[k], (key, k)
        data = read_csv(folder / "frames" / (key + ".csv"))
        if key in ref:
            assert row["split"] == "test" and row["hit_frame"] == ref[key]["frame"]
            sustained = [q for q in data if q["state"] == "5"]
            assert sustained[len(sustained) // 2]["frame"] == middle[key]["frame"]
            for target, table in [(ref[key], loc), (middle[key], extra)]:
                frame = data[int(target["frame"]) - 1]
                i, a, u, g = geometry(row, frame, target, "prev_")
                j, b, v, h = geometry(row, frame, target, "loc_")
                table.append(
                    dict(
                        id=key,
                        frame=target["frame"],
                        iou_old=i,
                        iou_new=j,
                        offset_old=a,
                        offset_new=b,
                        spill_old=u,
                        spill_new=v,
                        coverage_old=g,
                        coverage_new=h,
                        support=frame["support"],
                    )
                )
        last = None
        for q in data:
            if q["state"] != "5":
                continue
            now = round(float(q["time_s"]) * 1e6)
            if q["alarm"] == "1":
                if row["split"] == "dev" and last is not None:
                    gaps.append(now - last)
                if q["notify"] == "1":
                    events.append(
                        dict(
                            id=key,
                            split=row["split"],
                            episode=q["episode"],
                            frame=q["frame"],
                            start_s=q["time_s"],
                            end_s=q["time_s"],
                            alarms=0,
                        )
                    )
                assert events[-1]["id"] == key and events[-1]["episode"] == q["episode"]
                events[-1]["alarms"] += 1
            events[-1]["end_s"] = q["time_s"]
            last = now
    assert len(loc) == len(ref) == 11
    gap = config()["episode_gap_s"]
    new_quantile = sorted(gaps)[ceil(0.9 * len(gaps)) - 1] / 1e6 if gaps else None
    save_rows(folder / "localization.csv", loc)
    save_rows(folder / "episodes.csv", events)
    save_rows(folder / "middle.csv", extra)
    result = dict(
        gap_s=gap,
        dev_gaps=len(gaps),
        dev_p90_s=new_quantile,
        improved=sum(x["iou_new"] > x["iou_old"] for x in loc),
    )
    result["middle"] = {}
    for col in [
        "iou_old",
        "iou_new",
        "offset_old",
        "offset_new",
        "spill_old",
        "spill_new",
        "coverage_old",
        "coverage_new",
    ]:
        result["middle"][col] = mean(r[col] for r in extra)
        values = [r[col] for r in loc]
        result[col] = dict(mean=mean(values), median=median(values))
    for group in ("test", "dev", "review"):
        rows = [r for r in summary if r["split"] == group]
        count = sum(int(r["notifications"]) for r in rows)
        assert count == sum(x["split"] == group for x in events)
        result[group] = dict(alarms=sum(int(r["events"]) for r in rows), notifications=count)
    text = json.dumps(result, indent=2)
    (folder / "evaluation.json").write_text(text, encoding="utf8")
    for field, label in [("iou", "IoU"), ("spill", "Spill"), ("coverage", "Coverage")]:
        print(
            f"{label} at first alert: prior {result[field + '_old']['mean']:.2%}, refined {result[field + '_new']['mean']:.2%}"
        )
    print(
        f"Test: {result['test']['alarms']} triggers, {result['test']['notifications']} notifications"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path, nargs="?", default=Path("runs/batch"))
    report(parser.parse_args().folder)
