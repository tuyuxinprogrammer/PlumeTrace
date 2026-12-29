"""Rebuild paths from logged boxes and validate emitted videos."""

import argparse
import csv
from pathlib import Path

import cv2 as cv

from .video_source import records, config


def read_csv(file):
    with file.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def check(folder, row):
    key = row["id"]
    data = read_csv(folder / "frames" / f"{key}.csv")
    assert len(data) == int(row["frames"]), key
    times, alarms = [], []
    history = []
    last_end = None
    notices = []
    limit_us = round(config()["episode_gap_s"] * 1e6)
    c = config()["grid"]
    for n, frame in enumerate(data, 1):
        t = float(frame["time_s"])
        assert int(frame["frame"]) == n and (t > times[-1] if times else t == 0)
        times.append(t)
        b = str(int(frame["p"] == frame["q"] == frame["r"] == "1"))
        assert b == frame["candidate"]
        early = int(frame.get("early", 0))
        if early and b == "1":
            assert early in range(1, 6) and int(frame["mode"]) == (4 if early == 5 else 2)
            a = c["early"]
            assert int(float(frame["cells"])) == int(frame["joint_cells"]) >= a["min_cells"]
            assert float(frame["change"]) >= a["step"] and float(frame["tv"]) >= a["tv"]
            assert float(frame["edge_diff"]) >= a["texture"]
            cap = c["near_sat"] if early == 5 else a["cool_sat"] if early == 3 else a["soft_sat"]
            assert float(frame["saturation"]) <= cap
        if int(frame.get("cloud", "0")) and b == "1":
            a = int(float(frame["cells"]))
            joint = int(frame["joint_cells"])
            neutral = int(frame["neutral_cells"])
            active = int(frame["moving_cells"])
            assert (
                int(frame["mode"]) == 4
                and 1 <= joint <= min(neutral, active) <= max(neutral, active) <= a
            )
            assert neutral >= c["cloud_neutral"] * a and active >= max(
                c["dark_count"], c["cloud_motion"] * a
            )
            assert float(frame["saturation"]) <= c["near_sat"]
            assert float(frame["change"]) >= c["near_change"]
            assert (
                float(frame["edge_diff"]) >= c["cloud_texture"]
                and float(frame["tv"]) >= c["cloud_tv"]
            )
            assert c["cloud_area"] - 1e-8 <= float(frame["area"]) <= c["cloud_max"] + 1e-8
            assert float(frame["activity"]) <= c["cloud_activity"] + 1e-8
        raw = [tuple(map(int, u.split("/"))) for u in frame["raw_boxes"].split()]
        layer = []
        for mode, x, y, w, h in raw:
            assert 1 <= mode <= 4 and w > 0 and h > 0
            layer.append((x, y, x + w, y + h))
        lens = list(map(int, frame["path_lengths"].split()))
        parents = list(map(int, frame["path_parents"].split()))
        assert len(lens) == len(layer) == len(parents) == len(frame["path_early"].split())
        assert sum(1 << (j - 1) for j in {z[0] for z in raw}) == int(frame["mask"])
        assert bool(layer) == (b == "1")

        def adjacent(a, b):
            return max(a[0], b[0]) < min(a[2], b[2]) and max(a[1], b[1]) < min(a[3], b[3])

        sizes = []
        for j, rect in enumerate(layer):
            front = {rect}
            depth = 1
            for prior, _ in reversed(history):
                front = {v for v in prior if any(adjacent(v, u) for u in front)}
                if not front:
                    break
                depth += 1
            sizes.append(depth)
            assert depth == min(6, lens[j]), (key, n, j)
            edges = (
                [
                    (size, -idx)
                    for idx, (u, size) in enumerate(zip(*history[-1]), 1)
                    if adjacent(rect, u)
                ]
                if history
                else []
            )
            length, neg = max(edges, default=(0, 0))
            assert parents[j] == -neg and lens[j] == length + 1
        history = (history + [(layer, lens)])[-5:]
        expected = 5 in sizes
        assert min(5, max(sizes, default=0)) == int(frame["state"])
        idx = int(frame["selected"])
        if raw:
            assert 1 <= idx <= len(raw)
            assert tuple(int(frame[k]) for k in ("mode", "x", "y", "w", "h")) == raw[idx - 1]
            assert lens[idx - 1] == (5 if expected else max(lens))
        else:
            assert idx == 0
        assert expected == (frame["alarm"] == "1"), (key, n)
        if b == "1":
            for axis, dim, limit in [("x", "w", "width"), ("y", "h", "height")]:
                x = int(frame[axis])
                assert 0 <= x < x + int(frame[dim]) <= int(row[limit])
        if expected:
            alarms.append(n)
        now = round(t * 1e6)
        new = expected and (last_end is None or now > last_end + limit_us)
        if new:
            notices.append(n)
        active = frame["state"] == "5"
        if active:
            last_end = now
        assert int(frame["episode"]) == (len(notices) if active else 0)
        assert int(frame["notify"]) == int(new)
        box = [int(frame["loc_" + k]) for k in "xywh"]
        x, y, w, h = box
        if b == "1":
            assert 0 <= x < x + w <= int(row["width"]) and 0 <= y < y + h <= int(row["height"])
            if frame["support"] == "0":
                assert box == [int(frame["prev_" + k]) for k in "xywh"]
        else:
            assert box == [0] * 4
    assert notices == list(map(int, row["notice_frames"].split()))
    assert len(notices) == int(row["notifications"])
    assert notices[:1] == alarms[:1]
    assert list(map(int, row["event_frames"].split())) == alarms
    assert len(alarms) == int(row["events"])
    first_candidate = next((q["frame"] for q in data if q["candidate"] == "1"), "")
    assert row["first_candidate_frame"] == first_candidate
    if alarms:
        assert (
            int(row["first_frame"]) == alarms[0] and float(row["first_s"]) == times[alarms[0] - 1]
        )
        j = alarms[0] - 5
        assert int(row["acquired_frame"]) == j + 1 and float(row["acquired_s"]) == times[j]
        idx = int(data[j + 4]["selected"])
        for offset in range(4, -1, -1):
            q = data[j + offset]
            assert idx > 0 and int(q["path_lengths"].split()[idx - 1]) == offset + 1
            idx = int(q["path_parents"].split()[idx - 1])
        assert idx == 0
        assert abs(times[j + 4] - times[j] - float(row["confirm_s"])) < 0.000002
    else:
        assert not any(
            row[k] for k in ("acquired_frame", "acquired_s", "confirm_s", "first_s", "first_frame")
        )
    if row["category"] == "smoke":
        start = int(row["onset_frame"])
        valid = [i for i in alarms if i >= start]
        assert row["result"] == ("TP" if valid else "FN")
        assert int(row["false_events"]) == len(alarms) - len(valid)
        if valid:
            assert abs(times[valid[0] - 1] - times[start - 1] - float(row["delay_s"])) < 0.000002
            if valid[0] == alarms[0]:
                assert (
                    abs(
                        float(row["acquisition_delay_s"])
                        + float(row["confirm_s"])
                        - float(row["delay_s"])
                    )
                    < 0.000002
                )
        else:
            assert row["delay_s"] == ""
    elif row["category"] in ("clear", "interference"):
        assert row["result"] == ("FP" if alarms else "TN")
        assert int(row["false_events"]) == len(alarms)
    video = folder / "videos" / f"{key}.mp4"
    if row["output_frames"]:
        assert video.exists(), key
        v = cv.VideoCapture(str(video))
        assert v.isOpened() and abs(v.get(cv.CAP_PROP_FPS) - float(row["fps"])) < 0.02
        n = 0
        while v.grab():
            n += 1
        v.release()
        assert n == int(row["output_frames"]), (key, n, row["output_frames"])
    return int(bool(row["output_frames"]))


def main():
    if not __debug__:
        raise RuntimeError("Run validation without python -O")
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path, nargs="?", default=Path("runs/batch"))
    args = parser.parse_args()
    summary = read_csv(args.folder / "summary.csv")
    manifest = {r["id"]: r for r in records("all")}
    videos = 0
    for row in summary:
        if row["split"] != "single":
            entry = manifest[row["id"]]
            for field in ("split", "category", "onset_frame", "onset_type"):
                assert entry[field] == row[field]
        videos += check(args.folder, row)
    frames = sum(int(r["frames"]) for r in summary)
    alarms = sum(int(r["events"]) for r in summary)
    print(
        f"Verified | traces: {len(summary)} | frames: {frames:,} | "
        f"annotated videos: {videos} | triggers: {alarms}"
    )


if __name__ == "__main__":
    main()
