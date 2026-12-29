"""Conjoin evidence within each component and track paths across frames."""

from typing import NamedTuple
from collections import deque

import cv2 as cv
import numpy as np

from .pixel_features import Extractor, predicates as pixel_rule
from .grid_features import TileStream


class Evidence(NamedTuple):
    x: int
    y: int
    w: int
    h: int
    area: float
    saturation: float
    gray: float
    contrast: float
    edge: float
    loss: float
    change: float
    desat: float
    activity: float
    cells: int = 0
    shift: float = 0.0
    edge_diff: float = 0.0
    fine: float = 0.0
    tv: float = 0.0
    sat_std: float = 0.0
    global_change: float = 0.0
    heat: float = 0.0
    flicker: float = 0.0
    cloud: int = 0
    neutral_cells: int = 0
    moving_cells: int = 0
    joint_cells: int = 0
    early: int = 0
    mode: int = 1


def box(x, y, w, h, sx, sy):
    left, top = round(x * sx), round(y * sy)
    return left, top, round((x + w) * sx) - left, round((y + h) * sy) - top


def masks(m, c):
    # Never borrow color from another moving cell.
    y, s, f, d = m.gray, m.sat, m.foreground, m.change
    p = (f >= c["white_fg"]) & (d >= c["white_step"])
    q = (y >= c["white_gray"][0]) & (y <= c["white_gray"][1]) & (s <= c["white_sat"])
    r = (
        (m.edge <= c["white_edge"])
        & (m.fine <= c["white_fine"])
        & (m.tv >= c["white_tv"])
        & (m.edge_diff >= c["white_texture"])
    )
    yield 2, p & q & r
    # Search five cells either side, one above and seven below.
    hot = ((m.warm >= 0.125) & (f >= 0.15)).astype(np.uint8)
    if not hot.any():
        return
    neighbor = cv.dilate(hot, np.ones((9, 11), np.uint8), anchor=(5, 1)) > 0
    common = (
        neighbor
        & (f >= 0.25)
        & (d >= c["near_change"])
        & (s <= c["near_sat"])
        & (y >= 40)
        & (m.tv >= 1)
        & (m.edge_diff >= 0.5)
    )
    yield (
        3,
        common
        & (m.blue_red >= 8)
        & (m.blue_green >= 2)
        & (m.edge >= 1.2)
        & (m.edge <= 10)
        & (d < 65)
        & (y <= 180),
    )
    yield 4, common & (m.shift <= -7) & (m.desat >= 3) & (m.edge <= 4) & (y <= 140)


def dark_clouds(m, c, w0, h0, hot):
    """Find dense clouds above warm regions using joint cell evidence."""
    if m.warm_red is None or m.warm_gold is None or np.count_nonzero(hot) < c["cloud_hot"]:
        return
    rows, cols = hot.shape
    visible = np.zeros_like(hot)
    _, ids, stats, _ = cv.connectedComponentsWithStats(hot.astype(np.uint8), connectivity=8)
    for j, (x, y, w, h, a) in enumerate(stats[1:], 1):
        if a < c["cloud_hot"] or min(w, h) < 2:
            continue
        source = ids == j
        if m.change[source].mean() < c["cloud_flicker"]:
            continue
        total = m.warm[source].sum()
        if min(m.warm_red[source].sum(), m.warm_gold[source].sum()) < c["cloud_band"] * total:
            continue
        # Scale the search area with each moving warm component.
        u = max(w, h)
        mid = int(np.median(np.nonzero(source)[0]))
        visible[max(0, y - 2 * u) : mid, max(0, x - u) : x + w + u] = True
    if not visible.any():
        return
    lo, hi = c["cloud_gray"]
    neutral = m.sat <= c["near_sat"]
    # Permit reflected light but reject flame cores, sharp edges and foliage.
    outer = (
        visible
        & (m.gray >= lo)
        & (m.gray <= hi)
        & (m.edge <= c["cloud_edge"])
        & (m.sat <= c["cloud_outer_sat"])
        & (m.warm < 0.05)
        & (neutral | (m.blue_green - m.blue_red >= -5))
    )
    k = c["cloud_link"]
    graph = outer.astype(np.uint8)
    graph |= cv.morphologyEx(
        graph,
        cv.MORPH_CLOSE,
        np.ones((k, k), np.uint8),
        borderType=cv.BORDER_CONSTANT,
        borderValue=0,
    )
    n, labels = cv.connectedComponents(graph, connectivity=8)
    # Closing supplies connectivity only, never votes.
    counts = np.bincount(labels[outer], minlength=n)
    moving = (m.foreground >= c["cloud_fg"]) & (m.change >= c["near_change"])
    texture = (m.tv >= c["cloud_tv"]) & (m.edge_diff >= c["cloud_texture"])
    for j in np.flatnonzero(
        (counts >= c["cloud_area"] * outer.size) & (counts <= c["cloud_max"] * outer.size)
    ):
        group = (labels == j) & outer
        active = group & moving & texture
        core = active & neutral
        # Low saturation and motion must coincide.
        if not core.any():
            continue
        cells = int(counts[j])
        x, y, w, h = cv.boundingRect(group.astype(np.uint8))

        def avg(field):
            return float(field[core].mean())

        yield Evidence(
            *box(x, y, w, h, w0 / cols, h0 / rows),
            cells / outer.size,
            avg(m.sat),
            avg(m.gray),
            float(m.gray[core].std()),
            avg(m.edge),
            0.0,
            avg(m.change),
            avg(m.desat),
            float(m.foreground.mean()),
            cells,
            avg(m.shift),
            avg(m.edge_diff),
            avg(m.fine),
            avg(m.tv),
            float(m.sat[core].std()),
            float(m.change.mean()),
            float((m.warm * m.foreground).sum()),
            float(m.change[hot].mean()),
            cloud=1,
            neutral_cells=int((group & neutral).sum()),
            moving_cells=int(active.sum()),
            joint_cells=int(core.sum()),
            mode=4,
        )


def faint_regions(m, c, w0, h0, g, global_change):
    """Link faint regions but measure only original cells."""
    a = c["early"]
    rows, cols = m.gray.shape
    signal = (
        (m.foreground >= a["fg"])
        & (m.change >= a["step"])
        & (m.tv >= a["tv"])
        & (m.edge_diff >= a["texture"])
    )
    for cold in (False, True):
        if cold and g > a["cool_quiet"]:
            continue
        kind = "cool_" if cold else "soft_"
        lo, hi = a[kind + "gray"]
        keep = (
            signal
            & (m.gray >= lo)
            & (m.gray <= hi)
            & (m.sat <= a[kind + "sat"])
            & (m.edge <= a[kind + "edge"])
            & (m.fine <= a[kind + "fine"])
        )
        if cold:
            keep &= (m.blue_red >= 8) & (m.blue_green >= 6)
        else:
            keep &= ((m.blue_red >= -8) & (m.blue_green >= 0)) | ((m.gray >= 135) & (m.sat <= 55))
        minimum = a["min_cells"] if cold or g <= a["quiet"] else a["partial_count"]
        if np.count_nonzero(keep) < minimum:
            continue
        graph = keep.astype(np.uint8)
        graph |= cv.morphologyEx(
            graph,
            cv.MORPH_CLOSE,
            np.ones((3, 3), np.uint8),
            borderType=cv.BORDER_CONSTANT,
            borderValue=0,
        )
        n, labels = cv.connectedComponents(graph, connectivity=8)
        counts = np.bincount(labels[keep], minlength=n)
        for j in np.flatnonzero(counts >= minimum):
            mask = (labels == j) & keep
            x, y, w, h = cv.boundingRect(mask.astype(np.uint8))
            if min(w, h) < 2:
                continue
            size = int(counts[j])
            Y, S, F, D, B, L, E, X, G, U = (arr[mask] for arr in m[:10])
            d, u = float(D.mean()), float(U.mean())
            if d > 50 or not 2 <= u <= 18:
                continue
            y0, s, b, saturation_drop, fine = (float(arr.mean()) for arr in (Y, S, B, L, G))
            spread = float(Y.std())
            # Use an outer ring to distinguish local change from sky or water.
            ring = (cv.dilate(mask.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0) & ~mask
            if not ring.any():
                continue
            contrast = y0 - float(m.gray[ring].mean())
            red = float(m.blue_red[mask].mean() - m.blue_red[ring].mean())
            green = float(m.blue_green[mask].mean() - m.blue_green[ring].mean())
            surround = float(m.change[ring].mean())
            if contrast < a["rise"]:
                continue
            blue = float(m.blue_red[mask].mean())
            cyan = float(m.blue_green[mask].mean())
            fg = float(F.mean())
            if cold:
                if not (
                    2 * global_change <= d <= 25
                    and u <= 10
                    and fg >= 0.2
                    and blue <= 50
                    and min(red, green) >= a["cool_tint"]
                    and min(blue, cyan) >= a["cool_tint"]
                ):
                    continue
                branch = 3
            elif (
                g <= a["quiet"]
                and d >= global_change
                and d >= a["ratio"] * surround
                and red >= a["red"]
                and green >= a["green"]
                and spread >= a["quiet_spread"]
                and y0 >= 110
                and s <= 70
                and 0.25 <= fg <= 0.90
                and blue >= -10
                and cyan >= 0
                and fine >= 0.6
                and u <= d <= 30
                and u <= 16
                and X.mean() <= 4
            ):
                branch = 1
            elif (
                global_change <= 20
                and size >= a["partial_count"]
                and s <= 60
                and y0 >= 135
                and red >= 10
                and green >= 8
                and m.sat[ring].mean() - s >= 20
                and b >= 0
                and saturation_drop >= a["partial_loss"]
                and 3 <= u <= 15
                and d >= 0.8 * surround
                and fine >= 0.5
                and F.mean() <= a["partial_fg"]
            ):
                branch = 2
            elif (
                size >= a["bipolar_count"]
                and y0 >= 145
                and s <= 50
                and contrast >= a["bipolar_rise"]
                and spread >= 20
                and u >= 4
                and fg <= 0.8
                and fine >= 0.5
                and g <= 0.70
                and d >= 0.8 * global_change
                and d >= 0.7 * surround
                and blue >= -6
                and cyan >= -12
            ):
                # Require both directions of local color change.
                up, down = B >= 4, B <= -4
                paired = (up & (L >= 3)) | (down & (L <= -3))
                if min(up.sum(), down.sum(), paired.sum()) < a["bipolar_fraction"] * size:
                    continue
                branch = 4
            else:
                continue
            yield Evidence(
                *box(x, y, w, h, w0 / cols, h0 / rows),
                size / keep.size,
                s,
                y0,
                spread,
                float(E.mean()),
                0.0,
                d,
                saturation_drop,
                g,
                size,
                b,
                float(X.mean()),
                fine,
                u,
                float(S.std()),
                global_change,
                neutral_cells=size,
                moving_cells=size,
                joint_cells=size,
                early=branch,
                mode=2,
            )


def grid_regions(m, c, w0, h0, warm_history=None):
    rows, cols = m.gray.shape
    g = float(m.foreground.mean())
    global_change = float(m.change.mean())
    heat = float((m.warm * m.foreground).sum())
    hot = (m.warm >= 0.125) & (m.foreground >= 0.15)
    flicker = float(m.change[hot].mean()) if hot.any() else 0.0
    for mode, mask in masks(m, c):
        if np.count_nonzero(mask) < 2:
            continue
        _, labels, stats, _ = cv.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
        for j in np.flatnonzero(stats[1:, 4] >= 2) + 1:
            x, y, w, h, a = map(int, stats[j])
            if mode == 2 and (w < 2 or h < 2):
                continue
            cut = np.s_[y : y + h, x : x + w]
            inside = labels[cut] == j
            ys = m.gray[cut][inside]
            ss = m.sat[cut][inside]
            d, b, saturation_drop, e, ed, fine, tv = (
                float(arr[cut][inside].mean()) for arr in m[3:10]
            )
            yield Evidence(
                *box(x, y, w, h, w0 / cols, h0 / rows),
                a / (rows * cols),
                float(ss.mean()),
                float(ys.mean()),
                float(ys.std()),
                e,
                0.0,
                d,
                saturation_drop,
                g,
                a,
                b,
                ed,
                fine,
                tv,
                float(ss.std()),
                global_change,
                heat,
                flicker,
                mode=mode,
            )
    yield from dark_clouds(m, c, w0, h0, hot)
    if heat < c["heat_min"]:
        # Reflected light makes outer-ring contrast unreliable.
        yield from faint_regions(m, c, w0, h0, g, global_change)
    if warm_history is None:
        return
    # A small warm neighborhood must persist over four frames.
    small = 0.5 <= heat < c["heat_min"] and 1 <= hot.sum() < c["cloud_hot"]
    warm_history.append(hot if small else None)
    if (
        g <= 0.30
        and flicker >= 8
        and len(warm_history) == warm_history.maxlen
        and all(old is not None for old in warm_history)
    ):
        # The warm region restricts the search. The smoke must supply evidence.
        a = c["early"]
        _, ids, stats, _ = cv.connectedComponentsWithStats(hot.astype(np.uint8), connectivity=8)
        valid = (
            (m.foreground >= 0.10)
            & (m.change >= a["step"])
            & (m.tv >= a["tv"])
            & (m.edge_diff >= a["texture"])
            & (m.edge <= c["cloud_edge"])
            & (m.shift <= -4)
            & (m.desat >= 1)
            & (m.sat <= c["near_sat"])
            & (m.gray >= 40)
            & (m.gray <= 140)
            & (m.warm < 0.05)
        )
        for j in range(1, len(stats)):
            source = (ids == j).astype(np.uint8)
            nearby = cv.dilate(source, np.ones((5, 5), np.uint8)) > 0
            if not all((nearby & old).any() for old in warm_history):
                continue
            neighbor = cv.dilate(source, np.ones((9, 11), np.uint8), anchor=(5, 0)) > 0
            core = valid & neighbor
            count = int(core.sum())
            if count < a["min_cells"]:
                continue
            x, y, w, h = cv.boundingRect(core.astype(np.uint8))
            if min(w, h) < 2:
                continue
            Y, S, F, D, B, L, E, X, G, U = (arr[core] for arr in m[:10])
            yield Evidence(
                *box(x, y, w, h, w0 / cols, h0 / rows),
                count / core.size,
                float(S.mean()),
                float(Y.mean()),
                float(Y.std()),
                float(E.mean()),
                0.0,
                float(D.mean()),
                float(L.mean()),
                g,
                count,
                float(B.mean()),
                float(X.mean()),
                float(G.mean()),
                float(U.mean()),
                float(S.std()),
                global_change,
                heat,
                flicker,
                neutral_cells=count,
                moving_cells=count,
                joint_cells=count,
                early=5,
                mode=4,
            )


def predicates(z, cfg):
    """Return the three predicates for a single component."""
    if z.mode == 1:
        return pixel_rule(z, cfg)
    c = cfg["grid"]
    if z.mode == 2:
        p = (z.cells >= c["small_count"]) & (z.change < 70)
        q = (z.gray <= 234) & (z.saturation <= c["white_sat"])
        local = (
            (z.activity <= c["quiet_max"])
            & (z.change >= 1.5 * z.global_change)
            & (z.change < 45)
            & (z.tv <= 13)
            & (z.contrast >= 5)
            & (z.shift >= 6)
        )
        broad = (
            (z.cells >= c["large_count"])
            & (z.contrast >= c["large_spread"])
            & (z.desat >= 0)
            & (z.fine >= c["large_fine"])
            & (z.shift >= 8)
            & (z.sat_std <= 10)
            & (z.change >= 0.85 * z.global_change)
        )
        dense = (
            (z.cells >= c["dense_count"])
            & (z.gray >= 165)
            & (z.saturation <= 35)
            & (z.contrast >= 9)
            & (z.tv <= 10)
            & (z.fine >= c["dense_fine"])
        )
        r = (z.edge >= 0.8) & (z.w > 0) & (z.h > 0) & (local | broad | dense)
        # Weak components still need all three predicates in one region.
        a = c["early"]
        early = z.early > 0
        return (
            ((z.early == 0) & p)
            | (early & (z.moving_cells >= a["min_cells"]) & (z.change >= a["step"])),
            ((z.early == 0) & q)
            | (
                early
                & (
                    ((z.early == 3) & (z.saturation <= a["cool_sat"]))
                    | ((z.early != 3) & (z.saturation <= a["soft_sat"]))
                )
            ),
            ((z.early == 0) & r)
            | (
                early
                & (z.joint_cells >= a["min_cells"])
                & (z.tv >= a["tv"])
                & (z.edge_diff >= a["texture"])
            ),
        )
    if z.mode == 3:
        p = (z.cells >= c["near_count"]) & (z.activity <= 0.70)
        q = z.saturation <= c["near_sat"]
        r = (z.heat >= c["heat_min"]) & (z.flicker >= c["flicker_min"])
        return p, q, r
    if z.mode == 4:
        broad = z.cloud == 1
        small = z.early == 5
        p = (
            (small & (z.moving_cells >= c["early"]["min_cells"]) & (z.activity <= 0.30))
            | (
                (z.early == 0)
                & (z.cloud == 0)
                & (z.cells >= c["dark_count"])
                & (z.activity <= 0.30)
            )
            | (
                broad
                & (z.area >= c["cloud_area"])
                & (z.activity <= c["cloud_activity"])
                & (z.moving_cells >= c["dark_count"])
                & (z.moving_cells >= c["cloud_motion"] * z.cells)
            )
        )
        q = z.saturation <= c["near_sat"]
        q = q & ((z.cloud == 0) | (z.neutral_cells >= c["cloud_neutral"] * z.cells))
        r = (
            (
                small
                & (z.joint_cells >= c["early"]["min_cells"])
                & (z.flicker >= 8)
                & (z.tv >= c["early"]["tv"])
                & (z.edge_diff >= c["early"]["texture"])
            )
            | ((z.early == 0) & (z.cloud == 0) & (z.heat >= 1) & (z.flicker >= 8))
            | (
                broad
                & (z.joint_cells >= 1)
                & (z.edge_diff >= c["cloud_texture"])
                & (z.tv >= c["cloud_tv"])
            )
        )
        return p, q, r
    return False, False, False


class Detector:
    def __init__(self, fps, cfg):
        self.pixel = Extractor(fps, cfg)
        self.grid = TileStream(fps, cfg["grid"])
        self.cfg = cfg
        self.warm_history = deque(maxlen=cfg["grid"]["early"]["warm_history"])

    def extract(self, frame):
        h, w = frame.shape[:2]
        sx = w / self.cfg["width"]
        sy = h / max(1, round(h / sx))
        regions = [Evidence(*box(*z[:4], sx, sy), *z[4:]) for z in self.pixel.extract(frame)]
        m = self.grid.update(frame)
        self.maps = m
        if m is not None:
            regions.extend(grid_regions(m, self.cfg["grid"], w, h, self.warm_history))
        return regions


def overlap(a, b):
    """Require positive intersection area. Edges and corners do not count."""
    x, y, w, h = a[:4]
    u, v, i, j = b[:4]
    return x < u + i and u < x + w and y < v + j and v < y + h


class Paths:
    """Start every new endpoint at one and inherit the longest prefix at merges."""

    def __init__(self):
        self.ends = []
        self.lengths = []
        self.state = 0
        self.trigger = False

    def step(self, regions, cfg):
        previous = list(zip(self.ends, self.lengths))
        pairs = [(z, predicates(z, cfg)) for z in regions]
        self.ends = [z for z, bits in pairs if all(bits)]
        self.boxes = [(z.mode, *z[:4]) for z in self.ends]
        self.parents, self.lengths = [], []
        for z in self.ends:
            # One-based indices. Zero means no parent. First maximum wins ties.
            longest, parent = 0, 0
            for j, (old, size) in enumerate(previous, 1):
                if size > longest and overlap(z, old):
                    longest, parent = size, j
            self.parents.append(parent)
            self.lengths.append(longest + 1)
        self.trigger = 5 in self.lengths
        self.state = min(5, max(self.lengths, default=0))
        self.selected = 0
        best, bits, modes = choose(pairs)
        if self.ends:
            # Prefer new triggers for display. Every endpoint survives for linking.
            self.selected = (
                max(
                    range(len(self.ends)),
                    key=lambda j: (
                        self.lengths[j] == 5,
                        self.lengths[j],
                        self.ends[j].early == 0,
                        self.ends[j].mode > 1,
                        self.ends[j].area,
                    ),
                )
                + 1
            )
            best = self.ends[self.selected - 1]
            bits = (True, True, True)
        return best, bits, modes


def choose(pairs):
    if not pairs:
        return Evidence(*([0] * 13), mode=0), (False, False, False), 0
    # Four branch bits. Favor local evidence over large backgrounds.
    modes = {z.mode for z, bits in pairs if all(bits)}
    z, bits = max(pairs, key=lambda v: (sum(v[1]), v[0].early == 0, v[0].mode > 1, v[0].area))
    return z, bits, sum(1 << (m - 1) for m in modes)
