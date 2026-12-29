"""Compute co-located grid features before updating the background."""

from collections import deque
from typing import NamedTuple

import cv2 as cv
import numpy as np


class Maps(NamedTuple):
    gray: np.ndarray
    sat: np.ndarray
    foreground: np.ndarray
    change: np.ndarray
    shift: np.ndarray
    desat: np.ndarray
    edge: np.ndarray
    edge_diff: np.ndarray
    fine: np.ndarray
    tv: np.ndarray
    warm: np.ndarray
    blue_red: np.ndarray
    blue_green: np.ndarray
    warm_red: np.ndarray = None
    warm_gold: np.ndarray = None


def gradient(y):
    x = cv.Sobel(y, cv.CV_32F, 1, 0, ksize=3, scale=1 / 8)
    z = cv.Sobel(y, cv.CV_32F, 0, 1, ksize=3, scale=1 / 8)
    return cv.magnitude(x, z)


class TileStream:
    def __init__(self, fps, c):
        self.c = c
        self.bg = None
        self.alpha = 1 - np.exp(-1 / (fps * c["tau_s"]))
        self.history = deque(maxlen=max(1, round(fps * c["lag_s"])))

    def update(self, frame):
        h0, w0 = frame.shape[:2]
        k = self.c["tile"]
        cols = self.c["width"] // k
        rows = max(1, round(h0 * cols / w0))
        img = cv.resize(frame, (cols * k, rows * k), interpolation=cv.INTER_AREA)
        y = cv.GaussianBlur(cv.cvtColor(img, cv.COLOR_BGR2GRAY), (5, 5), 0).astype(np.float32)
        hue, sat, value = cv.split(cv.cvtColor(img, cv.COLOR_BGR2HSV))

        def pool(arr):
            return cv.resize(
                np.asarray(arr, dtype=np.float32), (cols, rows), interpolation=cv.INTER_AREA
            )

        s = pool(sat)
        if self.bg is None:
            self.bg = y.copy()
            self.bg_sat = s.copy()
            self.history.append(y)
            return None
        dy = y - self.bg
        prev = y - self.history[0]
        edge = gradient(y)
        mean_step = pool(prev)
        spread = cv.sqrt(np.maximum(pool(prev * prev) - mean_step * mean_step, 0))
        bright = (hue <= 32) & (sat >= 125) & (value >= 210)
        warm = pool(bright)
        red, gold = self.c["cloud_hues"]
        # Require both hue bands in one warm component.
        warm_red = pool(bright & (hue <= red))
        warm_gold = pool(bright & (hue >= gold))
        b, g, r = cv.split(
            cv.resize(img.astype(np.float32), (cols, rows), interpolation=cv.INTER_AREA)
        )
        maps = Maps(
            pool(y),
            s,
            pool(np.abs(dy) >= self.c["diff"]),
            pool(np.abs(prev)),
            pool(dy),
            self.bg_sat - s,
            pool(edge),
            pool(cv.absdiff(edge, gradient(self.bg))),
            pool(cv.absdiff(y, cv.GaussianBlur(y, (5, 5), 0))),
            spread,
            warm,
            b - r,
            b - g,
            warm_red,
            warm_gold,
        )
        self.history.append(y)
        cv.accumulateWeighted(y, self.bg, self.alpha)
        cv.accumulateWeighted(s, self.bg_sat, self.alpha)
        return maps
