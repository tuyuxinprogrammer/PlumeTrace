"""Render decision overlays. Only the writer may duplicate frames to fill timestamp gaps."""

import shutil
import subprocess
import sys
import cv2 as cv
import numpy as np


def annotate(frame, region, flags, n, t, state, last, episode=0, notify=False, alarm=False):
    h0, w0 = frame.shape[:2]
    w = min(960, max(640, w0)) // 2 * 2
    h = max(2, 2 * round(h0 * w / w0 / 2))
    canvas = np.zeros((h + 74, w, 3), dtype=np.uint8)
    canvas[:h] = cv.resize(frame, (w, h), interpolation=cv.INTER_AREA)
    canvas[h:] = (34, 26, 18)
    accent = (36, 166, 255) if state == 5 else (130, 231, 109) if state else (208, 208, 189)
    if state:
        x, y, a, b = region
        cv.rectangle(
            canvas,
            (int(x * w / w0), int(y * h / h0)),
            (min(w - 1, round((x + a) * w / w0)), min(h - 1, round((y + b) * h / h0))),
            accent,
            2,
            cv.LINE_AA,
        )

    def text(value, x, y, color=(240, 239, 234), size=0.48):
        cv.putText(canvas, value, (x, h + y), cv.FONT_HERSHEY_SIMPLEX, size, color, 1, cv.LINE_AA)

    status = (
        "Smoke detected"
        if alarm
        else "Alert held"
        if state == 5
        else "Candidate"
        if state
        else "Monitoring"
    )
    text(status, 16, 27, accent, 0.62)
    text(f"Path {state}/5", 215, 26)
    if alarm:
        text(("Notify" if notify else "Repeat") + f"  /  group {episode}", w - 208, 26, accent)
    elif last is not None:
        text(f"Last trigger {last:.3f} s", w - 208, 26)
    text(f"Frame {n}    {t:.3f} s", 16, 56)
    text("    ".join(f"{k} = {int(v)}" for k, v in zip("pqr", flags)), w - 208, 56)
    return canvas


class Writer:
    def __init__(self, file, fps, shape):
        self.fps, self.count = fps, 0
        self.previous = None
        self.pipe = self.cvout = None
        h, w = shape[:2]
        if not getattr(sys, "frozen", False) and shutil.which("ffmpeg"):
            self.pipe = subprocess.Popen(
                [
                    "ffmpeg",
                    "-loglevel",
                    "error",
                    "-y",
                    "-f",
                    "rawvideo",
                    "-pixel_format",
                    "bgr24",
                    "-video_size",
                    f"{w}x{h}",
                    "-framerate",
                    str(fps),
                    "-i",
                    "-",
                    "-an",
                    "-c:v",
                    "libx264",
                    "-threads",
                    "1",
                    "-preset",
                    "veryfast",
                    "-crf",
                    "25",
                    "-pix_fmt",
                    "yuv420p",
                    "-movflags",
                    "+faststart",
                    str(file),
                ],
                stdin=subprocess.PIPE,
            )
        else:
            self.cvout = cv.VideoWriter(str(file), cv.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
            if not self.cvout.isOpened():
                raise RuntimeError(f"Cannot write {file}")

    def _write(self, image):
        if self.pipe:
            self.pipe.stdin.write(image.tobytes())
        else:
            self.cvout.write(image)
        self.count += 1

    def add(self, image, t):
        while self.previous is not None and self.count < round(t * self.fps):
            self._write(self.previous)
        self._write(image)
        self.previous = image

    def close(self):
        if self.pipe:
            self.pipe.stdin.close()
            if self.pipe.wait():
                raise RuntimeError(
                    "FFmpeg encoding failed. Check libx264 support or use --no-video."
                )
        else:
            self.cvout.release()
