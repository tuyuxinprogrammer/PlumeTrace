"""Read decoded frames in order without synthesizing missing observations."""

import csv
import hashlib
import json
import math
from pathlib import Path

import cv2 as cv

ROOT = Path(__file__).resolve().parent


def config():
    return json.loads((ROOT / "config/model.json").read_text(encoding="utf8"))


def records(split):
    with (ROOT / "config/videos.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if len({r["id"] for r in rows}) != len(rows) or len({r["sha256"] for r in rows}) != len(rows):
        raise ValueError("Duplicate video ID or content digest")
    return [r for r in rows if split == "all" or r["split"] == split]


def locate(row, local, smoke):
    path = Path(local if row["source"] == "local" else smoke) / row["file"]
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != row["sha256"]:
        raise ValueError(f"Manifest mismatch for {path}")
    return path


class Source:
    def __init__(self, path):
        self.path = path
        self.cap = cv.VideoCapture(str(path))
        self.fps = self.cap.get(cv.CAP_PROP_FPS)
        self.expected = int(self.cap.get(cv.CAP_PROP_FRAME_COUNT))
        if not self.cap.isOpened() or not math.isfinite(self.fps) or self.fps <= 0:
            self.cap.release()
            raise ValueError(f"Cannot open video or read its frame rate: {path}")

    def __iter__(self):
        n, last = 0, -1.0
        try:
            while True:
                ok, frame = self.cap.read()
                if not ok:
                    break
                n += 1
                stamp = self.cap.get(cv.CAP_PROP_POS_MSEC) / 1000
                if n == 1:
                    origin = stamp
                t = stamp - origin
                if not math.isfinite(t) or t <= last:
                    t = last + 1 / self.fps if n > 1 else 0.0
                last = t
                yield n, t, frame
            if not n:
                raise ValueError(f"No decodable frames in {self.path}")
        finally:
            self.cap.release()
