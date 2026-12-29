"""Causal localization and notification grouping, independent of alarm decisions."""

from collections import deque
import cv2 as cv
import numpy as np


class Plume:
    def __init__(self, broad=25):
        self.broad = broad
        self.window = deque(maxlen=5)

    def step(self, m, state, width, height, fallback, mode=1, cells=0):
        if not state:
            self.window.clear()
            return (0, 0, 0, 0), 0
        # Motion, saturation and gradient change must agree within a cell.
        moving = (m.foreground >= 0.15) & (m.change >= 3) & (m.edge_diff >= 0.4)
        light = (m.gray >= 130) & (m.sat <= 65) & (m.edge <= 4)
        dark = (m.gray >= 35) & (m.sat <= 90) & (m.desat >= 3) & (m.shift <= -7) & (m.edge <= 5)
        self.window.append(((moving & light).astype(np.uint8), (moving & dark).astype(np.uint8)))
        # Vote separately to avoid linking a bright plume to its shadow.
        if mode == 2 and cells >= self.broad:
            return fallback, 0
        votes = sum(pair[int(mode == 4)] for pair in list(self.window)[-state:])
        core = (votes * 2 > min(state, len(self.window))).astype(np.uint8)
        # Closing supplies edges only. Estimate support on original vertices.
        graph = cv.morphologyEx(
            core,
            cv.MORPH_CLOSE,
            np.ones((3, 3), np.uint8),
            borderType=cv.BORDER_CONSTANT,
            borderValue=0,
        )
        graph |= core
        count, labels = cv.connectedComponents(graph, connectivity=8)
        mass = votes * core * (1 + light.astype(float)) * (1 + m.foreground)
        scores = np.bincount(labels.ravel(), weights=mass.ravel(), minlength=count)
        sizes = np.bincount(labels.ravel(), weights=core.ravel(), minlength=count)
        scores[(sizes < 3) | (sizes > core.size * 0.60)] = 0
        scores[0] = 0
        j = int(scores.argmax())
        if not scores[j]:
            return fallback, 0
        region = (labels == j) & (core > 0)
        x, y, w, h = cv.boundingRect(region.astype(np.uint8))
        sx, sy = width / core.shape[1], height / core.shape[0]
        a, b = round(x * sx), round(y * sy)
        right, bottom = round((x + w) * sx), round((y + h) * sy)
        u, v, i, k = fallback
        intersects = max(a, u) < min(right, u + i) and max(b, v) < min(bottom, v + k)
        if (
            right <= a
            or bottom <= b
            or (sizes[j] < self.broad and (not intersects or (right - a) * (bottom - b) < i * k))
        ):
            return fallback, 0
        return (a, b, right - a, bottom - b), int(sizes[j])


class Episodes:
    def __init__(self, gap):
        self.last = None
        self.number = 0
        self.gap = round(gap * 1000000)

    def step(self, t, state, alarm):
        now = round(t * 1000000)
        notify = bool(alarm and (self.last is None or now - self.last > self.gap))
        if notify:
            self.number += 1
        if state == 5:
            self.last = now
        return self.number if state == 5 else 0, notify
