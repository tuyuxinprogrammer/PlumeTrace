"""Decompose alert delay from saved predictions, without label feedback."""

import argparse
from pathlib import Path
from statistics import mean, median
from .main import save_rows
from .verify_results import read_csv
from .compare_models import baseline


def report(folder):
    old = baseline("standard_")
    runs = [r for r in read_csv(folder / "summary.csv") if r["split"] in ("dev", "test")]
    detail = []
    for r in runs:
        key = r["id"]
        prev = old[key]
        assert all(
            r[k] == prev[k]
            for k in ("frames", "file", "split", "category", "onset_frame", "onset_s")
        )
        if r["category"] != "smoke":
            assert r["result"] == "TN" and int(r["events"]) == 0, key
            continue
        assert r["result"] == prev["result"] == "TP" and int(r["false_events"]) == 0, key
        data = read_csv(folder / "frames" / (key + ".csv"))
        start = int(r["onset_frame"])
        first = int(r["first_frame"])
        lock = int(r["acquired_frame"])
        assert lock + 4 == first and first >= start, key
        idx = int(data[first - 1]["selected"])
        trace = []
        for step in range(5, 0, -1):
            q = data[lock + step - 2]
            assert idx > 0 and int(q["path_lengths"].split()[idx - 1]) == step
            trace.append(q["path_early"].split()[idx - 1])
            idx = int(q["path_parents"].split()[idx - 1])
        assert idx == 0
        assert not any(int(q["alarm"]) for q in data[: first - 1])
        diff = round(float(prev["delay_s"]) - float(r["delay_s"]), 6)
        detail.append(
            dict(
                id=key,
                split=r["split"],
                onset_frame=start,
                first_candidate_frame=r["first_candidate_frame"],
                acquired_frame=lock,
                first_frame=first,
                previous_first_frame=prev["first_frame"],
                acquisition_delay_s=r["acquisition_delay_s"],
                confirm_s=r["confirm_s"],
                delay_s=r["delay_s"],
                previous_delay_s=prev["delay_s"],
                saved_s=diff,
                early_path=" ".join(reversed(trace)),
            )
        )
    save_rows(folder / "latency.csv", detail)
    for split in ("dev", "test"):
        group = [q for q in detail if q["split"] == split]
        if not group:
            continue
        fields = ["previous_delay_s", "acquisition_delay_s", "confirm_s", "delay_s"]
        values = {k: round(mean(float(q[k]) for q in group), 6) for k in fields}
        title = "Development" if split == "dev" else "Test"
        mid = median(float(q["delay_s"]) for q in group)
        print(
            f"{title} ({len(group)} hits): offset {values['acquisition_delay_s']:.6f} s, "
            f"confirmation {values['confirm_s']:.6f} s, mean {values['delay_s']:.6f} s, median {mid:.3f} s"
        )
        print(
            f"Baseline delay {values['previous_delay_s']:.3f} s, earlier in {sum(q['saved_s'] > 0 for q in group)} videos"
        )
    print(f"Checked {len(runs)} labeled clips for false and early alerts.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path, nargs="?", default=Path("runs/batch"))
    report(parser.parse_args().folder)
