"""Replay branch subsets and temporal linking on a fixed video split."""

import argparse
import json
from pathlib import Path
from statistics import mean

from .main import metrics, save_rows
from .video_source import ROOT, records, config
from .verify_results import read_csv


def replay(layers, times, row, mask, linked):
    last = {}
    events = []
    for i, layer in enumerate(layers, 1):
        vertices = {box for mode, box in layer if (1 << (mode - 1)) & mask}
        current = {}
        for x, y, r, b in vertices:
            current[x, y, r, b] = 1 + max(
                (
                    length
                    for (u, s, v, t), length in last.items()
                    if not linked or (max(x, u) < min(r, v) and max(y, s) < min(b, t))
                ),
                default=0,
            )
        if 5 in current.values():
            events.append(i)
        last = current
    start = int(row["onset_frame"] or 0)
    valid = [i for i in events if start and i >= start]
    result = ("TP" if valid else "FN") if start else ("FP" if events else "TN")
    return dict(
        id=row["id"],
        result=result,
        frames=len(times),
        events=len(events),
        first_frame=events[0] if events else "",
        first_s=times[events[0] - 1] if events else "",
        event_frames=" ".join(map(str, events)),
        false_events=len(events) - len(valid),
        delay_s=times[valid[0] - 1] - times[start - 1] if valid else None,
    )


def single_round(layers):
    """Control that only admits new roots after the active set empties."""
    last = set()
    count = 0
    events = []
    for n, layer in enumerate(layers, 1):
        last = {
            (x, y, r, b)
            for _, (x, y, r, b) in layer
            if not last
            or any(max(x, u) < min(r, v) and max(y, s) < min(b, t) for u, s, v, t in last)
        }
        count = count + 1 if last else 0
        if count == 5:
            events.append(n)
    return events


def baseline(prefix):
    # Historical results are for post hoc checks only.
    rows = read_csv(ROOT / "config/baseline.csv")
    return {
        r["id"]: {
            **{k: v for k, v in r.items() if not k.startswith(("pixel_", "standard_"))},
            **{k[len(prefix) :]: v for k, v in r.items() if k.startswith(prefix)},
        }
        for r in rows
    }


def main(folder):
    old = baseline("pixel_")
    prior = baseline("standard_")
    rows = read_csv(folder / "summary.csv")
    assert (
        set(old)
        == set(prior)
        == {row["id"] for row in rows}
        == {row["id"] for row in records("all")}
    )
    assert (
        json.loads((folder / "metrics.json").read_text(encoding="utf8"))["parameters"] == config()
    )
    runs = {
        (group, linked, mask): []
        for group in ["dev", "test"]
        for linked in (False, True)
        for mask in range(16)
    }
    comparison = []
    controls = []
    for r in rows:
        key = r["id"]
        v, base = old[key], prior[key]
        for col in ("split", "category", "onset_frame", "onset_s", "frames", "file"):
            assert v[col] == base[col] == r[col], (key, col)
        layers, times, plain = [], [], []
        for frame in read_csv(folder / "frames" / (key + ".csv")):
            layer = []
            for item in frame["raw_boxes"].split():
                mode, x, y, w, h = map(int, item.split("/"))
                layer.append((mode, (x, y, x + w, y + h)))
            layers.append(layer)
            plain.append(
                [
                    entry
                    for entry, tag in zip(layer, frame["path_early"].split(), strict=True)
                    if tag == "0"
                ]
            )
            times.append(float(frame["time_s"]))
        # Include cloud candidates in the unlinked control.
        u = replay(layers, times, r, 15, False)
        for label, subset in [("standard", plain), ("enhanced", layers)]:
            for algorithm in ("global", "endpoint"):
                if algorithm == "global":
                    hits = single_round(subset)
                else:
                    hits = list(
                        map(int, replay(subset, times, r, 15, True)["event_frames"].split())
                    )
                start = int(r["onset_frame"] or 0)
                when = next((j for j in hits if j >= start and start), None)
                controls.append(
                    dict(
                        id=key,
                        split=r["split"],
                        features=label,
                        paths=algorithm,
                        first_frame=hits[0] if hits else "",
                        events=len(hits),
                        false_events=sum(1 for j in hits if not start or j < start)
                        if r["split"] != "review"
                        else "",
                        delay_s=round(times[when - 1] - times[start - 1], 6) if when else "",
                    )
                )

        if r["split"] == "review":
            u.update(result="NA", false_events="", delay_s=None)
        if u["delay_s"] is not None:
            u["delay_s"] = round(u["delay_s"], 6)
        comparison.append(
            dict(
                id=key,
                split=r["split"],
                category=r["category"],
                onset_s=r["onset_s"],
                **{
                    label + "_" + col: row[col]
                    for label, row in [
                        ("pixel", v),
                        ("unlinked", u),
                        ("standard", base),
                        ("current", r),
                    ]
                    for col in [
                        "result",
                        "first_frame",
                        "events",
                        "first_s",
                        "delay_s",
                        "false_events",
                    ]
                },
            )
        )
        if r["split"] == "review":
            continue
        for linked in (False, True):
            for mask in range(16):
                item = replay(layers, times, r, mask, linked)
                if mask == 15:
                    if linked:
                        assert item["event_frames"] == r["event_frames"], key
                        item["delay_s"] = float(r["delay_s"]) if r["delay_s"] else None
                    else:
                        item["delay_s"] = u["delay_s"]
                runs[r["split"], linked, mask].append(item)
    save_rows(folder / "comparison.csv", comparison)
    save_rows(folder / "path_controls.csv", controls)
    ablation = []
    for (group, linked, mask), data in runs.items():
        stats = metrics(data)
        stats.pop("notifications")
        ablation.append(
            dict(
                split=group,
                linked=int(linked),
                mask=mask,
                **stats,
                events=sum(r["events"] for r in data),
                hits=" ".join(r["id"] for r in data if r["result"] == "TP"),
                false_positives=" ".join(r["id"] for r in data if r["result"] == "FP"),
            )
        )
    save_rows(folder / "ablation.csv", ablation)
    detail = {}
    for group in ["dev", "test"]:
        both = [
            r for r in rows if r["split"] == group and old[r["id"]]["result"] == r["result"] == "TP"
        ]
        detail[group] = dict(
            paired_ids=[r["id"] for r in both],
            old_mean=mean(float(old[r["id"]]["delay_s"]) for r in both),
            new_mean=mean(float(r["delay_s"]) for r in both),
            new_hits=[
                r["id"]
                for r in rows
                if r["split"] == group and old[r["id"]]["result"] == "FN" and r["result"] == "TP"
            ],
        )
    for group in ("dev", "test"):
        current = [r for r in rows if r["split"] == group and r["result"] == "TP"]
        if current:
            detail[group].update(
                previous_mean=mean(float(prior[r["id"]]["delay_s"]) for r in current),
                acquisition_mean=mean(float(r["acquisition_delay_s"]) for r in current),
                confirmation_mean=mean(float(r["confirm_s"]) for r in current),
                current_mean=mean(float(r["delay_s"]) for r in current),
            )
    good = [
        r["mask"]
        for r in ablation
        if r["linked"] and r["split"] == "dev" and r["FN"] == r["FP"] == r["false_events"] == 0
    ]
    detail["dev_minimum_masks"] = [
        i for i in good if i.bit_count() == min(j.bit_count() for j in good)
    ]
    grid = folder / "grid.csv"
    if grid.exists():
        # Match the deployed configuration exactly, including the support count.
        cfg = config()
        from .tune_thresholds import DOMAIN

        (best,) = [
            r
            for r in read_csv(grid)
            if all(float(r[k]) == cfg.get(k, cfg["grid"].get(k)) for k in DOMAIN)
        ]
        assert int(best["pareto"])
        for r in rows:
            if r["split"] == "dev":
                assert r["events"] == best[r["id"]]
        assert (
            abs(
                float(best["delay_sum_s"])
                - sum(float(r["delay_s"] or 0) for r in rows if r["split"] == "dev")
            )
            < 0.00001
        )
    output = json.dumps(detail, ensure_ascii=False, indent=2)
    (folder / "comparison.json").write_text(output, encoding="utf8")
    for key, title in [("dev", "Development"), ("test", "Test")]:
        row = detail[key]
        if "current_mean" in row:
            print(
                f"{title} mean delay: standard/global {row['previous_mean']:.3f} s, enhanced/per-region {row['current_mean']:.3f} s"
            )
    print("Wrote ablation.csv and path_controls.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Replay a complete 49-clip run")
    parser.add_argument("folder", nargs="?", type=Path, default=Path("runs/batch"))
    main(parser.parse_args().folder)
