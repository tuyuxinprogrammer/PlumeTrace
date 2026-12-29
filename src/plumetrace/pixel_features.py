"""Pixel components, predicates and the single-chain reference counter."""

from collections import deque
from typing import NamedTuple

import cv2 as cv
import numpy as np


class Region(NamedTuple):
    x: int
    y: int
    w: int
    h: int
    area: float  # Component area fraction
    saturation: float
    gray: float
    contrast: float  # Grayscale standard deviation
    edge: float  # Mean gradient magnitude
    loss: float  # Relative edge loss
    change: float  # Mean absolute change over the short window
    desat: float  # Background saturation minus current saturation
    activity: float  # Frame-wide foreground fraction


class Alarm:
    """Latch at five until the first zero."""

    def __init__(self):
        self.state = 0

    def step(self, candidate):
        old = self.state
        self.state = min(5, old + 1) if candidate else 0
        return old == 4 and self.state == 5


def gradient(gray):
    dx = cv.Sobel(gray, cv.CV_32F, 1, 0, ksize=3, scale=1 / 8)
    dy = cv.Sobel(gray, cv.CV_32F, 0, 1, ksize=3, scale=1 / 8)
    return cv.magnitude(dx, dy)


class Extractor:
    def __init__(self, fps, cfg):
        self.cfg = cfg
        self.bg = None
        self.bg_sat = None
        self.history = deque(maxlen=max(1, round(fps * cfg["lag_s"])))
        self.alpha = 1 - np.exp(-1 / (fps * cfg["tau_s"]))
        self.opening = np.ones((3, 3), np.uint8)
        self.closing = np.ones((7, 7), np.uint8)

    def extract(self, frame):
        h0, w0 = frame.shape[:2]
        w = self.cfg["width"]
        h = max(1, round(h0 * w / w0))
        img = cv.resize(frame, (w, h), interpolation=cv.INTER_AREA)
        gray = cv.GaussianBlur(cv.cvtColor(img, cv.COLOR_BGR2GRAY), (5, 5), 0)
        sat = cv.cvtColor(img, cv.COLOR_BGR2HSV)[:, :, 1]
        if self.bg is None:
            self.bg = gray.astype(np.float32)
            self.bg_sat = sat.astype(np.float32)
            self.history.append(gray)
            return []
        # Compare first so the current frame cannot explain itself.
        ref = cv.convertScaleAbs(self.bg)
        sat0 = cv.convertScaleAbs(self.bg_sat)
        prev = self.history[0]
        self.history.append(gray)
        cv.accumulateWeighted(gray, self.bg, self.alpha)
        cv.accumulateWeighted(sat, self.bg_sat, self.alpha)
        mask = cv.compare(cv.absdiff(gray, ref), self.cfg["diff"], cv.CMP_GE)
        activity = cv.countNonZero(mask) / mask.size
        # Exclude saturated and near-black pixels before grouping.
        mask = cv.bitwise_and(mask, cv.compare(sat, self.cfg["pixel_sat"], cv.CMP_LE))
        mask = cv.bitwise_and(mask, cv.compare(gray, self.cfg["pixel_min"], cv.CMP_GE))
        mask = cv.morphologyEx(mask, cv.MORPH_OPEN, self.opening)
        mask = cv.morphologyEx(mask, cv.MORPH_CLOSE, self.closing)
        count, labels, stats, _ = cv.connectedComponentsWithStats(mask, connectivity=8)
        keep = np.flatnonzero(stats[1:, 4] >= self.cfg["min_pixels"]) + 1
        if not len(keep):
            return []
        now, base = gradient(gray), gradient(ref)
        delta = cv.absdiff(gray, prev)
        regions = []
        for j in keep:
            x, y, a, b, size = map(int, stats[j])
            cut = np.s_[y : y + b, x : x + a]
            inside = (labels[cut] == j).astype(np.uint8)
            mu, sd = cv.meanStdDev(gray[cut], mask=inside)
            s, e, e0, d = (cv.mean(z[cut], mask=inside)[0] for z in (sat, now, base, delta))
            fall = cv.mean(sat0[cut], mask=inside)[0] - s
            regions.append(
                Region(
                    x,
                    y,
                    a,
                    b,
                    size / (w * h),
                    s,
                    float(mu[0, 0]),
                    float(sd[0, 0]),
                    e,
                    (e0 - e) / (e0 + 1),
                    d,
                    fall,
                    activity,
                )
            )
        return regions


def predicates(z, c):
    """Apply the same predicates to scalars and search arrays."""
    p = (z.area >= c["area_min"]) & (z.area <= c["area_max"])
    bright = (z.gray >= c["bright"]) & (z.desat >= c["fall_min"])
    neutral = (z.saturation <= c["neutral_sat"]) & (z.gray >= c["neutral_gray"])
    local = (z.activity <= c["activity_max"]) & ((z.desat >= c["local_fall"]) | neutral)
    q = (z.saturation <= c["sat_max"]) & (z.gray <= c["gray_max"]) & (bright | local)
    r = (
        (z.change >= c["change_min"])
        & (z.edge <= c["edge_max"])
        & (abs(z.loss) >= c["texture_min"])
        & (z.contrast <= c["std_max"])
    )
    return p, q, r
