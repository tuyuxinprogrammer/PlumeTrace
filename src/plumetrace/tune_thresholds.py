"""Search the finite parameter space on development clips only."""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import cv2 as cv
import numpy as np

from .video_source import Source, config, locate, records
from .smoke_rules import Detector, Evidence, predicates, overlap


def extract(args):
    row, local, smoke, cache = args
    cv.setNumThreads(1)
    src = Source(locate(row, local, smoke))
    ext = Detector(src.fps, config())
    values = []
    ts = []
    for n, t, im in src:
        ts.append(t)
        for z in ext.extract(im):
            values.append((n, *z))
    np.savez(
        cache / (row["id"] + ".npz"),
        time=ts,
        data=np.asarray(values).reshape(-1, len(Evidence._fields) + 1),
    )
    print(row["id"], len(ts), "development frames", flush=True)


# Domain order breaks ties deterministically.
DOMAIN = {
    "std_max": [22, 32, 40],
    "change_min": [2.5, 3, 4],
    "area_min": [0.004, 0.002],
    "small_count": [5, 9],
    "quiet_max": [0.45, 0.32],
    "large_count": [25, 40],
    "large_spread": [16, 13],
    "dense_count": [80, 120],
    "near_count": [3, 5],
    "dark_count": [3, 5],
}


def pareto(costs):
    # Minimize all coordinates and compare unique cost vectors.
    unique, idx = np.unique(costs, axis=0, return_inverse=True)
    keep = np.array([not np.any((unique <= v).all(1) & (unique < v).any(1)) for v in unique])
    return keep[idx.reshape(-1)]


def branches(data, n, group, cfg):
    # Evaluate equivalent configurations once per branch.
    names = {
        1: ("std_max", "change_min", "area_min"),
        2: ("small_count", "quiet_max", "large_count", "large_spread", "dense_count"),
        3: ("near_count",),
        4: ("dark_count",),
    }
    # Bit j corresponds to configuration j.
    frames = [[] for _ in range(n + 1)]
    for mode, keys in names.items():
        a = data[data[:, -1] == mode]
        if not len(a):
            continue
        values, idx = np.unique(
            group[:, [list(DOMAIN).index(k) for k in keys]], axis=0, return_inverse=True
        )
        c = {**cfg, "grid": cfg["grid"].copy()}
        target = c if mode == 1 else c["grid"]
        target.update(zip(keys, values.T))
        z = Evidence(*(a[:, j, None] for j in range(1, a.shape[1] - 1)), mode)
        p, q, r = predicates(z, c)
        bits = p & q & r
        valid = bits.any(1)
        packed = np.packbits(bits[valid][:, idx.reshape(-1)], axis=1, bitorder="little")
        for item, raw in zip(a[valid], packed):
            frames[int(item[0])].append((item[1:5], int.from_bytes(raw.tobytes(), "little")))
    previous = []
    # Six length levels distinguish exactly five from six or more.
    length = (len(group) + 7) // 8
    out = bytearray()
    for layer in frames:
        new = []
        events = 0
        for box, raw in layer:
            tags = [raw, 0, 0, 0, 0, 0]
            for old, prior in previous:
                if overlap(old, box):
                    for j in range(1, 6):
                        tags[j] |= raw & prior[j - 1]
            events |= tags[4] & ~tags[5]
            new.append((box, tags))
        out.extend(events.to_bytes(length, "little"))
        previous = new
    arr = np.frombuffer(out, np.uint8).reshape(n + 1, length)
    return np.unpackbits(arr, axis=1, bitorder="little", count=len(group)).view(bool)


def search(rows, cache, output):
    params = list(product(*DOMAIN.values()))
    cfg = config()
    group = np.array(params)
    counts = []
    delays = []
    for row in rows:
        with np.load(cache / (row["id"] + ".npz")) as saved:
            ts = saved["time"]
            b = branches(saved["data"], len(ts), group, cfg)
        evt = b[1:]  # Virtual frame zero is empty.
        if row["category"] == "smoke":
            first = int(row["onset_frame"]) - 1
            assert first == 0, (
                "This sweep assumes smoke at frame one in positive development videos."
            )
            delays.append(np.where(evt.any(0), ts[evt.argmax(0)] - ts[first], 0.0))
        counts.append(evt.sum(0))
    pos = np.array([r["category"] == "smoke" for r in rows])
    a = np.array(counts)
    miss = (a[pos] == 0).sum(0)
    fp = (a[~pos] > 0).sum(0)
    false_events = a[~pos].sum(0)
    total = np.round(np.array(delays).sum(0), 6)
    costs = np.column_stack([miss, fp, false_events, total])
    frontier = pareto(costs)
    # Break ties on total error, false alarms, delay and repeat count.
    rank = np.lexsort((a.sum(0), total, false_events, fp, miss + fp))
    output.parent.mkdir(exist_ok=True, parents=True)
    with output.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                *DOMAIN,
                "FN",
                "FP",
                "false_events",
                "delay_sum_s",
                "pareto",
                "events",
                *[r["id"] for r in rows],
            ]
        )
        for j in rank:
            w.writerow(
                [
                    *params[j],
                    miss[j],
                    fp[j],
                    false_events[j],
                    total[j],
                    int(frontier[j]),
                    a[:, j].sum(),
                    *a[:, j],
                ]
            )
    top = dict(zip(DOMAIN, params[rank[0]]))
    print("First by rank", top, "cost", costs[rank[0]], "non-dominated settings", frontier.sum())
    fixed = params.index(tuple(cfg.get(k, cfg["grid"].get(k)) for k in DOMAIN))
    print(
        "Deployed settings",
        params[fixed],
        "cost",
        costs[fixed],
        "non-dominated" if frontier[fixed] else "dominated",
    )


def support_study(rows, cache, output):
    """Vary the joint support floor on the development split only."""
    assert all(row["split"] == "dev" for row in rows)
    cfg = config()
    group = np.asarray([[cfg.get(k, cfg["grid"].get(k)) for k in DOMAIN]])
    floor = cfg["grid"]["early"]["min_cells"]
    levels = [0, floor, floor + 1, floor + 2, 2 * floor]
    scores = {
        k: dict(support_min=k or "disabled", FN=0, FP=0, false_events=0, events=0, delay_sum_s=0.0)
        for k in levels
    }
    for row in rows:
        with np.load(cache / (row["id"] + ".npz")) as features:
            a, ts = features["data"], features["time"]
        early = a[:, 1 + Evidence._fields.index("early")] != 0
        joint = a[:, 1 + Evidence._fields.index("joint_cells")]
        for k, r in scores.items():
            use = ~early if not k else (~early | (joint >= k))
            bits = branches(a[use], len(ts), group, cfg)[:, 0]
            events = np.flatnonzero(bits[1:])
            r["events"] += len(events)
            if row["category"] == "smoke":
                assert row["onset_frame"] == "1"
                r["FN"] += int(not len(events))
                if len(events):
                    r["delay_sum_s"] += float(ts[events[0]] - ts[0])
            else:
                r["FP"] += int(bool(len(events)))
                r["false_events"] += len(events)
    for r in scores.values():
        r["delay_sum_s"] = round(r["delay_sum_s"], 6)
    with output.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(scores[0]))
        writer.writeheader()
        writer.writerows(scores.values())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--local", type=Path, default=Path("data/fire"))
    parser.add_argument("--smoke", type=Path, default=Path("data/smoke"))
    parser.add_argument("--cache", type=Path, default=Path("runs/cache"))
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--reuse", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("runs/batch") / "grid.csv")
    opt = parser.parse_args()
    opt.output.parent.mkdir(parents=True, exist_ok=True)
    opt.cache.mkdir(parents=True, exist_ok=True)
    rows = records("dev")
    if not opt.reuse:
        with ProcessPoolExecutor(max_workers=opt.jobs) as pool:
            list(pool.map(extract, [(r, opt.local, opt.smoke, opt.cache) for r in rows]))
    search(rows, opt.cache, opt.output)
    support_study(rows, opt.cache, opt.output.with_name("support_grid.csv"))


if __name__ == "__main__":
    main()
