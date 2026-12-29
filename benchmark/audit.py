"""Cross-check the public tables without loading video or third-party packages."""

import csv
from collections import Counter
from pathlib import Path
from statistics import mean, median

BASE = Path(__file__).resolve().parent


def read(name, split=None):
    with (BASE / f"{name}.csv").open(encoding="utf-8-sig", newline="") as file:
        return [r for r in csv.DictReader(file) if split is None or r["split"] == split]


def check(actual, expected, label):
    if actual != expected:
        raise ValueError(f"{label}: expected {expected}, observed {actual}")


def main():
    videos = read("videos")
    check(Counter(r["split"] for r in videos), {"dev": 23, "test": 20, "review": 6}, "Split")
    check(sum(int(r["frames"]) for r in videos), 39614, "All frames")
    check(len({r["id"] for r in videos}), 49, "Unique IDs")
    test = read("videos", "test")
    check(
        Counter(r["category"] for r in test), {"clear": 3, "interference": 6, "smoke": 11}, "Labels"
    )
    check(sum(int(r["frames"]) for r in test), 14991, "Test frames")
    check(Counter(r["result"] for r in test), {"TP": 11, "TN": 9}, "Video outcomes")
    check(sum(int(r["false_events"]) for r in test), 0, "False or early triggers")
    hits = {r["id"]: r for r in test if r["result"] == "TP"}
    delays = [float(r["first_s"]) - float(r["onset_s"]) for r in hits.values()]
    check(round(mean(delays), 6), 0.450991, "Mean delay")
    check(round(median(delays), 3), 0.400, "Median delay")
    groups = read("episodes", "test")
    for row in test:
        entries = [g for g in groups if g["id"] == row["id"]]
        check(len(entries), int(row["notifications"]), row["id"])
        check(sum(int(g["alarms"]) for g in entries), int(row["events"]), row["id"])
    check((len(groups), sum(int(g["alarms"]) for g in groups)), (27, 212), "Groups and triggers")
    print(
        f"20 clips | 11 hits | 0 false positives | mean {mean(delays):.3f} s | median {median(delays):.3f} s"
    )
    print("212 triggers in 27 groups")
    for linked, mask, expected in [
        (1, 1, (7, 0, 10.698)),
        (0, 15, (11, 1, 0.430)),
        (1, 15, (11, 0, 0.451)),
    ]:
        (row,) = [
            r
            for r in read("ablation", "test")
            if int(r["linked"]) == linked and int(r["mask"]) == mask
        ]
        observed = int(row["TP"]), int(row["FP"]), round(float(row["mean_delay_s"]), 3)
        check(observed, expected, f"Linking {linked}, mask {mask}")
    for features, paths, expected in [
        ("standard", "global", 4.530),
        ("standard", "endpoint", 4.518),
        ("enhanced", "global", 0.463),
        ("enhanced", "endpoint", 0.451),
    ]:
        rows = [
            r
            for r in read("path_controls", "test")
            if r["features"] == features and r["paths"] == paths and r["delay_s"]
        ]
        check({r["id"] for r in rows}, set(hits), "Control hits")
        value = mean(float(r["delay_s"]) for r in rows)
        check(round(value, 3), expected, f"{features}/{paths}")
        print(f"{features}/{paths}: {value:.3f} s")
    for table, expected in [
        ("localization", (49.35, 58.61, 20.16, 19.09)),
        ("middle", (56.75, 58.72, 16.10, 18.65)),
    ]:
        rows = read(table)
        check({r["id"] for r in rows}, set(hits), "Box references")
        fields = ("iou_old", "iou_new", "spill_old", "spill_new")
        scores = tuple(round(100 * mean(float(r[k]) for r in rows), 2) for k in fields)
        check(scores, expected, table)
        print(f"{table}: IoU {scores[0]}% -> {scores[1]}%, spill {scores[2]}% -> {scores[3]}%")


if __name__ == "__main__":
    main()
