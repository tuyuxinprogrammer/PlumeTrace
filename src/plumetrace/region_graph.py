"""Refine boxes using a spatial graph without frame indices or annotations."""

import cv2 as cv
import numpy as np


def evidence(m, mode, gray):
    y, s, e = m.gray, m.sat, m.edge
    change = (m.foreground >= 0.15) | (m.change >= 3)
    dynamic = change & (m.edge_diff >= 0.4)
    pale = (s <= 55) & (y >= 130) & (e <= 6) & ((m.shift >= 5) | (y >= 160))
    white = (s <= 45) & (y >= 180) & (e <= 4)
    blue = (m.blue_red >= 8) & (m.blue_green >= 2) & (s <= 105) & (e <= 6) & (y >= 60)
    dark = (s <= 100) & (y >= 30) & (y <= 165) & (e <= 6)
    if mode == 4:
        # Near warm pixels, require darkening or loss of saturation.
        potential = dark & ((m.shift <= -2) | (m.desat >= 3)) & change
        seed = potential & dynamic & (m.shift <= -7)
    elif mode == 3:
        hot = (m.warm >= 0.125).astype(np.uint8)
        near_fire = cv.dilate(hot, np.ones((9, 9), np.uint8), anchor=(4, 1)) > 0
        potential = (
            (blue | ((s <= 65) & (y >= 120) & (m.blue_red >= -15) & (e <= 14))) & change & near_fire
        )
        seed = potential & (m.change >= 3) & (y >= 90)
    elif mode == 1 and gray < 100:
        potential = (s <= 140) & (y >= 25) & (y <= 130) & (e <= 6)
        seed = potential & dynamic
    else:
        potential = (pale | white) & dynamic & (m.foreground >= 0.15) & (m.change >= 3)
        potential &= (m.shift >= 3) | (m.gray >= 180) | (m.desat >= 3)
        if mode == 1:
            potential |= blue & dynamic & (m.blue_red >= 15) & (m.foreground >= 0.15)
        seed = potential & dynamic & ((s <= 45) | (m.shift >= 8) | blue)
    return potential, seed


def bounds(weights, trim):
    # Weighted quantiles for half-open bounds.
    c = np.cumsum(weights)
    return int(np.searchsorted(c, trim * c[-1], side="right")), 1 + int(
        np.searchsorted(c, (1 - trim) * c[-1], side="left")
    )


def refine(m, mode, gray, width, height, prior, parameters):
    potential, seed = evidence(m, mode, gray)
    counts = cv.boxFilter(
        potential.astype(np.uint8), -1, (3, 3), normalize=False, borderType=cv.BORDER_CONSTANT
    )
    active = potential & (counts >= parameters["neighbors"])
    if mode == 3:
        active |= potential & (m.gray >= 160)
    if not (active & seed).any():
        return prior, 0
    k = parameters["bridge"]
    mask = active.astype(np.uint8)
    if k > 1 and mode != 3 and not (mode == 1 and gray < 100):
        mask |= cv.morphologyEx(
            mask,
            cv.MORPH_CLOSE,
            np.ones((k, k), np.uint8),
            borderType=cv.BORDER_CONSTANT,
            borderValue=0,
        )
    n, labels = cv.connectedComponents(mask, connectivity=8)
    rows, cols = mask.shape
    sx, sy = width / cols, height / rows
    x, y, w, h = prior
    xx = np.arange(cols) * sx
    yy = np.arange(rows)[:, None] * sy
    near = (xx < x + w) & (xx + sx > x) & (yy < y + h) & (yy + sy > y)
    weight = active * (1.0 + seed) * (1.0 + m.foreground) * (1.0 + near)
    if mode == 3:
        weight *= np.where(m.gray >= 160, 8.0, 1.0)

    def totals(a):
        return np.bincount(labels.ravel(), weights=a.ravel(), minlength=n)

    mass = totals(weight)
    sizes = totals(active)
    mass[(sizes < 3) | (sizes > rows * cols * 0.6) | (totals(active & seed) < 2)] = 0
    mass[totals(active & near) < 1] = 0
    mass[0] = 0
    j = int(mass.argmax())
    if not mass[j]:
        return prior, 0
    region = (labels == j) & active
    values = region * weight
    trim = parameters["trim"]
    a, b = bounds(values.sum(0), trim)
    c, d = bounds(values.sum(1), trim)
    pad = parameters["pad"] if sizes[j] < 25 else 0
    left = max(0, round((a - pad) * sx))
    top = max(0, round((c - pad) * sy))
    right = min(width, round((b + pad) * sx))
    bottom = min(height, round((d + pad) * sy))
    # Reject distant islands and implausible expansion.
    if not (mode == 1 and gray < 100):
        if (right - left) * (bottom - top) > 9 * w * h:
            return prior, 0
        radius = max(w, h)
        left = max(left, x - radius)
        top = max(top, y - radius)
        right = min(right, x + w + radius)
        bottom = min(bottom, y + h + radius)
    if mode == 2 and w * h >= width * height * 0.05:
        # Avoid shrinking a large white plume to its brightest core.
        left, top = min(x, left), min(y, top)
        right, bottom = max(x + w, right), max(y + h, bottom)
    if right <= left or bottom <= top:
        return prior, 0
    return (left, top, right - left, bottom - top), int(region.sum())
