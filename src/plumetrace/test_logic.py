"""Exhaustive sequence tests and boundary cases for the detection rules."""

from itertools import product

import numpy as np

from .pixel_features import Alarm
from .smoke_rules import Detector, Evidence, Paths, grid_regions, dark_clouds, predicates, overlap
from .grid_features import Maps
from .video_source import config, records


def run(bits):
    m = Alarm()
    return [i for i, b in enumerate(bits, 1) if m.step(b == "1")]


def oracle(bits):
    # A maximal run starts at i. Its fifth element has one-based index i+5.
    return [
        i + 5
        for i in range(len(bits))
        if (i == 0 or bits[i - 1] == "0") and bits[i : i + 5] == "11111"
    ]


def cloud_controls(cfg):
    """Use identical areas to test which combinations supply enough evidence."""
    m = Maps(*(np.zeros((26, 40), np.float32) for _ in Maps._fields))
    source = np.s_[16:21, 12:22]
    smoke = np.s_[2:12, 8:27]
    m.warm[source] = 0.8
    m.warm_red[source] = 0.35
    m.warm_gold[source] = 0.25
    m.foreground[source] = 0.7
    m.change[source] = 18

    def hit():
        hot = (m.warm >= 0.125) & (m.foreground >= 0.15)
        return any(all(predicates(z, cfg)) for z in dark_clouds(m, cfg["grid"], 400, 260, hot))

    assert not hit()  # Flame only
    m.gray[smoke] = 70
    m.sat[smoke] = 75
    assert not hit()  # Static wall
    m.foreground[smoke] = 0.5
    m.change[smoke] = 7
    assert not hit()  # Uniform illumination change
    m.edge_diff[smoke] = 2
    m.tv[smoke] = 3
    assert hit()
    m.warm_red[source] = 0
    assert not hit()  # Single warm hue
    m.warm_red[source] = 0.35
    m.sat[smoke] = 120
    assert not hit()  # Saturated field
    m.sat[2:6, 8:27] = 60
    m.foreground[2:6, 8:27] = 0
    assert not hit()  # Disjoint motion and neutral sets
    m.foreground[2:6, 8:27] = 0.5
    assert hit()
    print("Dense cloud controls passed.")


def main():
    if not __debug__:
        raise RuntimeError("Run validation without python -O")
    for bits, expected in [
        ("000000", []),
        ("01111110", [6]),
        ("1111011111", [10]),
        ("1111", []),
        ("11111", [5]),
        ("1111111111", [5]),
        ("11111011111", [5, 11]),
        ("", []),
    ]:
        actual = run(bits)
        assert actual == expected

        def show(v):
            return ", ".join(map(str, v)) if v else "none"

        print(f"{bits or 'empty'} | expected {show(expected)} | observed {show(actual)}")
    checked = 0
    for n in range(15):
        for seq in product("01", repeat=n):
            bits = "".join(seq)
            assert run(bits) == oracle(bits), bits
            checked += 1
    print(f"Checked {checked:,} single-chain sequences.")
    cfg = config()
    cloud_controls(cfg)
    z = Evidence(
        1,
        1,
        20,
        20,
        cfg["area_min"],
        cfg["sat_max"],
        cfg["bright"],
        cfg["std_max"],
        cfg["edge_max"],
        cfg["texture_min"],
        cfg["change_min"],
        cfg["fall_min"],
        0.8,
    )
    failed = []
    for bits in product([False, True], repeat=3):
        a, b, c = bits
        r = z._replace(
            area=z.area if a else 0,
            saturation=z.saturation if b else 255,
            change=z.change if c else 0,
        )
        assert predicates(r, cfg) == bits
        if not all(bits):
            failed.append(r)
    assert not all(Paths().step(failed, cfg)[1])
    assert all(Paths().step(failed + [z], cfg)[1])
    assert not any(Paths().step([], cfg)[1])
    print("Truth table, boundaries, empty sets and disjoint regions passed.")
    # Diagonal neighbors connect, the isolated cell drops out.
    m = Maps(*(np.full((5, 5), v, float) for v in [170, 25, 0, 12, 8, 4, 2, 1, 0.6, 3, 0, 0, 0]))
    m.foreground[0, 0] = m.foreground[1, 1] = m.foreground[4, 4] = 1.0
    a = list(grid_regions(m, cfg["grid"], 40, 40))
    assert len(a) == 1 and a[0].cells == 2 and a[0].w == a[0].h == 16
    assert not all(predicates(a[0], cfg))
    m.warm[:] = 1
    m.sat[:] = 220
    assert not list(grid_regions(m, cfg["grid"], 40, 40))
    print("Connectivity tests passed.")
    white = z._replace(
        mode=2,
        cells=9,
        saturation=22,
        gray=160,
        contrast=12,
        shift=8,
        change=12,
        activity=0.13,
        global_change=2,
        tv=3,
    )
    blue = white._replace(mode=3, heat=5, flicker=12)
    dark = blue._replace(mode=4)
    for subset in range(16):
        layer = [v for i, v in enumerate((z, white, blue, dark)) if subset & (1 << i)]
        assert Paths().step(layer, cfg)[2] == subset
    far = z._replace(x=100)
    assert not overlap(z, z._replace(x=21)) and overlap(z, z._replace(x=20))
    path = Paths()
    seq = [[z]] * 3 + [[far]] * 6

    def replay(layers):
        model = Paths()
        hits = []
        for j, layer in enumerate(layers, 1):
            model.step(layer, cfg)
            if model.trigger:
                hits.append(j)
        return hits, model

    assert replay(seq)[0] == [8]  # Independent start at a different position
    hits, path = replay([[z], [z, far], [z, far]] + [[far]] * 6)
    assert hits == [6] and path.ends == [far] and path.lengths == [8]
    assert replay([[z]] + [[z, far]] * 8)[0] == [5, 6]  # Two paths reach five separately
    assert replay([[z, far]] * 8)[0] == [5]  # Simultaneous triggers coalesce
    assert replay([[z], [far]] * 6)[0] == []
    assert replay([[z]] * 4 + [[]] + [[z]] * 5)[0] == [10]
    bridge = z._replace(w=130)
    hits, path = replay([[z], [z, far], [z, far], [bridge], [z, far], [bridge]])
    assert hits == [5] and path.lengths == [6]
    # Compare two independent positions against the single-run oracle.
    for seq in product(range(4), repeat=6):
        layers = [[v for k, v in enumerate((z, far)) if mask & (1 << k)] for mask in seq]
        truth = set()
        for bit in (1, 2):
            truth.update(oracle("".join("1" if x & bit else "0" for x in seq)))
        assert replay(layers)[0] == sorted(truth)
    print("Checked 4,096 paired sequences, independent roots, splits and merges.")
    print("Checked branch subsets and path continuity.")
    img = np.full((240, 320, 3), 80, dtype=np.uint8)
    ext = Detector(25, cfg)
    for _ in range(6):
        assert ext.extract(img) == []
    print("Static controls passed.")
    from .region_graph import bounds, refine
    from .tune_localization import overlaps

    assert bounds(np.array([0, 1, 100, 100, 1, 0]), 0.01) == (2, 4)
    assert bounds(np.array([0, 2, 2, 0]), 0) == (1, 3)
    ref = dict(left=0, top=0, right=100, bottom=100)
    assert overlaps((0, 0, 100, 100), ref, 320, 240) == (1, 0, 1)
    assert overlaps((0, 0, 200, 100), ref, 320, 240) == (0.5, 0.5, 1)
    assert overlaps((0, 0, 50, 100), ref, 320, 240) == (0.5, 0, 0.5)
    assert overlaps((100, 0, 100, 100), ref, 320, 240) == (0, 1, 0)
    empty = Maps(*(np.zeros((10, 10), np.float32) for _ in Maps._fields))
    prior = (8, 8, 16, 16)
    assert refine(empty, 2, 170, 80, 80, prior, cfg["location"]) == (prior, 0)
    for arr, value in [
        (empty.gray, 205),
        (empty.change, 10),
        (empty.foreground, 1),
        (empty.edge_diff, 2),
    ]:
        arr[:3, :3] = value
        arr[9, 9] = value
    box, num = refine(empty, 2, 170, 80, 80, prior, cfg["location"])
    assert num == 9 and box == (0, 0, 32, 32)
    print("Localization tests passed.")
    from .plume_events import Episodes, Plume

    ep = Episodes(3)
    assert ep.step(0, 5, True) == (1, True)
    assert ep.step(1, 5, False) == (1, False)
    assert ep.step(2, 0, False) == (0, False)
    assert ep.step(4, 5, True) == (1, False)
    assert ep.step(7.000001, 5, True) == (2, True)
    loc = Plume()
    m = Maps(*(np.full((8, 8), v, float) for v in [170, 30, 0, 9, 6, 1, 2, 1, 0.5, 3, 0, 0, 0]))
    fallback = (31, 21, 2, 2)
    for step in range(1, 6):
        m.foreground[2:5, 3:6] = float(step in [1, 3, 5])
        box, count = loc.step(m, step, 80, 80, fallback)
    assert box == (30, 20, 30, 30) and count == 9
    assert loc.step(None, 0, 80, 80, fallback) == ((0, 0, 0, 0), 0)
    m.foreground[:] = 0
    assert loc.step(m, 1, 80, 80, fallback) == (fallback, 0)
    print("Voting and notification tests passed.")
    for subset in ("dev", "test"):
        ids = {r["id"] for r in records(subset)}
        assert ids.isdisjoint({r["id"] for r in records("review")})
    assert not {r["id"] for r in records("dev")} & {r["id"] for r in records("test")}
    assert all(
        sum(r["category"] == c for r in records("test")) >= 2
        for c in ("smoke", "clear", "interference")
    )
    print("Video split checks passed.")


if __name__ == "__main__":
    main()
