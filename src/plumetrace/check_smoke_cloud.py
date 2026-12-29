"""Replay development controls without counting them as additional clips."""

import argparse
from pathlib import Path

import cv2 as cv

from .main import save_rows
from .video_source import Source, config
from .smoke_rules import Detector, Paths


def check(video, out):
    src = Source(video)
    cfg = config()
    cv.setNumThreads(1)
    variants = ("original", "mirror", "reduced", "crop_start", "static", "static_upper")
    detectors = {op: (Detector(src.fps, cfg), Paths()) for op in variants}
    log = {op: [] for op in variants}
    count = {op: 0 for op in variants}
    for i, _, img in src:
        if i == 1:
            first = img.copy()
        control = img.copy()
        half = img.shape[0] // 2
        control[:half] = first[:half]
        for name, frame in [
            ("original", img),
            ("mirror", cv.flip(img, 1)),
            ("reduced", cv.resize(img, None, fx=0.75, fy=0.75, interpolation=cv.INTER_AREA)),
            ("crop_start", img if i > round(src.fps) else None),
            ("static", first),
            ("static_upper", control),
        ]:
            if frame is None:
                continue
            detector, paths = detectors[name]
            count[name] += 1
            paths.step(detector.extract(frame), cfg)
            if paths.trigger:
                log[name].append(count[name])
    rows = []
    for name, events in log.items():
        rows.append(
            dict(
                variant=name,
                frames=count[name],
                events=len(events),
                first_frame=events[0] if events else "",
                event_frames=" ".join(map(str, events)),
            )
        )

        result = "alarm frames: " + ", ".join(map(str, events)) if events else "no alerts"
        print(f"{name}: {count[name]} frames, {result}")
    save_rows(out, rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("video", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    check(a.video, a.out)
