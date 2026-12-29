"""Build a bounded offline report with video pixels and numeric trace data only."""

import base64
import csv
import json
from pathlib import Path

import cv2 as cv

from .video_source import Source


def write_review(path, out, result):
    """Keep up to 120 decoded frames around the first trigger or candidate."""
    focus = result["first_frame"] or result["first_candidate_frame"] or 1
    start = max(1, min(focus - 30, result["frames"] - 119))
    stop = min(result["frames"], start + 119)
    payload = {
        key: result[key]
        for key in (
            "frames",
            "fps",
            "width",
            "height",
            "first_frame",
            "first_s",
            "events",
            "notifications",
        )
    }
    payload["focus"] = focus
    frames = []
    source = Source(path)
    with (out / "frames" / "input.csv").open(encoding="utf-8-sig", newline="") as file:
        trace = csv.DictReader(file)
        for (number, _, frame), row in zip(source, trace):
            if number < start:
                continue
            if int(row["frame"]) != number:
                raise ValueError("Video and trace are not aligned")
            height, width = frame.shape[:2]
            scale = min(1, 800 / width, 600 / height)
            if scale < 1:
                frame = cv.resize(frame, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)
            ok, encoded = cv.imencode(".jpg", frame, [cv.IMWRITE_JPEG_QUALITY, 88])
            if not ok:
                raise RuntimeError("Failed to encode preview")
            record = {
                k: int(row[k])
                for k in (
                    "frame",
                    "p",
                    "q",
                    "r",
                    "candidate",
                    "state",
                    "alarm",
                    "notify",
                    "episode",
                    "mode",
                )
            }
            record["time"] = float(row["time_s"])
            record["image"] = base64.b64encode(encoded).decode("ascii")
            for name in ("prev", "loc"):
                record[name] = [int(row[name + "_" + k]) for k in ("x", "y", "w", "h")]
            record["boxes"] = [
                list(map(int, box.split("/")[1:])) for box in row["raw_boxes"].split()
            ]
            record["lengths"] = list(map(int, row["path_lengths"].split()))
            frames.append(record)
            if number == stop:
                break
    if len(frames) != stop - start + 1:
        raise ValueError("Video changed between inference and review")
    payload["trace"] = frames
    template = Path(__file__).with_name("review.html").read_text(encoding="utf-8")
    (out / "review.html").write_text(
        template.replace("__TRACE__", json.dumps(payload, separators=(",", ":"), allow_nan=False)),
        encoding="utf-8",
    )
