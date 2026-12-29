"""Process a video or evaluate a complete manifest split."""

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path
from statistics import mean, median
from time import perf_counter

import cv2 as cv

from .region_graph import refine
from .plume_events import Plume, Episodes
from .smoke_rules import Detector, Evidence, Paths
from .video_source import Source, config, locate, records
from .video_output import Writer, annotate


def save_rows(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(item):
    row, local, smoke, out, video = item
    cv.setNumThreads(1)
    path = locate(row, local, smoke) if row["source"] != "single" else Path(row["file"])
    cfg = config()
    start = perf_counter()
    key = row["id"]
    source = Source(path)
    ext = Detector(source.fps, cfg)
    from collections import deque

    recent = deque(maxlen=5)
    paths = Paths()
    plume, episodes = Plume(cfg["grid"]["large_count"]), Episodes(cfg["episode_gap_s"])
    notices = []
    events, count = [], 0
    oldest = acquired = None
    encoder = None
    onset = int(row["onset_frame"] or 0)
    onset_s = None
    with (out / "frames" / f"{key}.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "frame",
                "time_s",
                "regions",
                *Evidence._fields,
                "mask",
                "p",
                "q",
                "r",
                "candidate",
                "state",
                "alarm",
                "raw_boxes",
                "loc_x",
                "loc_y",
                "loc_w",
                "loc_h",
                "support",
                "episode",
                "notify",
                "prev_x",
                "prev_y",
                "prev_w",
                "prev_h",
                "prev_support",
                "path_lengths",
                "path_parents",
                "selected",
                "path_early",
            ]
        )
        try:
            for n, t, frame in source:
                if n == onset:
                    onset_s = t
                h, w = frame.shape[:2]
                regions = ext.extract(frame)
                best, flags, modes = paths.step(regions, cfg)
                candidate = all(flags)
                recent.append((n, t))
                if candidate and oldest is None:
                    oldest = (n, t)
                count += int(candidate)
                trigger = paths.trigger
                episode, notify = episodes.step(t, paths.state, trigger)
                if notify:
                    notices.append(n)
                if trigger:
                    if not events:
                        acquired = recent[0]
                    events.append((n, t))
                    print(
                        f"{key} | frame {n} | {t:.3f} s | Smoke detected | {'new notification' if notify else 'repeat trigger'} #{episode}",
                        flush=True,
                    )
                prior, old_count = plume.step(
                    ext.maps, paths.state, w, h, best[:4], best.mode, best.cells
                )
                if candidate and best.cloud:
                    # The cloud already has spatial support above the warm component.
                    prior, old_count = best[:4], best.cells
                    loc, support = prior, old_count
                else:
                    loc, support = (
                        refine(ext.maps, best.mode, best.gray, w, h, prior, cfg["location"])
                        if candidate
                        else (prior, 0)
                    )
                box = best[:4]
                writer.writerow(
                    [
                        n,
                        f"{t:.6f}",
                        len(regions),
                        *box,
                        *(f"{v:.9f}" for v in best[4 : Evidence._fields.index("cloud")]),
                        best.cloud,
                        best.neutral_cells,
                        best.moving_cells,
                        best.joint_cells,
                        best.early,
                        best.mode,
                        modes,
                        *map(int, flags),
                        int(candidate),
                        paths.state,
                        int(trigger),
                        " ".join("/".join(map(str, entry)) for entry in paths.boxes),
                        *loc,
                        support,
                        episode,
                        int(notify),
                        *prior,
                        old_count,
                        " ".join(map(str, paths.lengths)),
                        " ".join(map(str, paths.parents)),
                        paths.selected,
                        " ".join(str(z.early) for z in paths.ends),
                    ]
                )
                capture = (trigger and len(events) == 1) or (
                    n == max(1, source.expected // 2) and not events
                )
                if video or capture:
                    image = annotate(
                        frame,
                        loc,
                        flags,
                        n,
                        t,
                        paths.state,
                        events[-1][1] if events else None,
                        episode,
                        notify,
                        alarm=trigger,
                    )
                    if capture:
                        cv.imencode(".png", image)[1].tofile(str(out / "shots" / f"{key}.png"))
                    if video:
                        if encoder is None:
                            encoder = Writer(out / "videos" / f"{key}.mp4", source.fps, image.shape)
                        encoder.add(image, t)
        finally:
            if encoder:
                encoder.close()
    if not events and n < max(1, source.expected // 2):
        shot = annotate(frame, loc, flags, n, t, paths.state, None)
        cv.imencode(".png", shot)[1].tofile(str(out / "shots" / f"{key}.png"))
    if onset and onset_s is None:
        raise ValueError(f"{key}: onset beyond the end of the video")
    # Annotations are used only below this point.
    pos = row["category"] == "smoke"
    valid = [(j, s) for j, s in events if pos and j >= onset]
    first = valid[0] if valid else None
    unknown = row["category"] in ("unknown", "uncertain")
    label = "NA" if unknown else ("TP" if first else "FN") if pos else ("FP" if events else "TN")
    fp = "" if unknown else len(events) - len(valid)
    result = dict(
        id=key,
        split=row["split"],
        file=path.name,
        category=row["category"],
        width=w,
        height=h,
        fps=round(source.fps, 6),
        header_frames=source.expected,
        frames=n,
        last_s=round(t, 6),
        output_frames=encoder.count if encoder else "",
        candidate_frames=count,
        events=len(events),
        notifications=len(notices),
        notice_frames=" ".join(map(str, notices)),
        event_frames=" ".join(str(j) for j, _ in events),
        first_candidate_frame=oldest[0] if oldest else "",
        acquired_frame=acquired[0] if acquired else "",
        acquired_s=round(acquired[1], 6) if acquired else "",
        confirm_s=round(events[0][1] - acquired[1], 6) if acquired else "",
        first_frame=events[0][0] if events else "",
        first_s=round(events[0][1], 6) if events else "",
        onset_frame=onset or "",
        onset_s=round(onset_s, 6) if pos else "",
        onset_type=row["onset_type"],
        hit_frame=first[0] if first else "",
        acquisition_delay_s=round(acquired[1] - onset_s, 6) if first and first == events[0] else "",
        delay_s=round(first[1] - onset_s, 6) if first else "",
        false_events=fp,
        result=label,
        passed="NA" if unknown else int(label in ("TP", "TN") and fp == 0),
        elapsed_s=round(perf_counter() - start, 3),
    )
    verdict = {
        "TP": "Smoke detected",
        "TN": "Clear",
        "FN": "Miss",
        "FP": "False alert",
        "NA": "Unlabeled",
    }
    print(
        f"{key}: {n} frames | triggers: {len(events)} | notifications: {len(notices)} | {verdict[label]}"
    )
    return result


def metrics(rows):
    tp, fn, tn, fp = [sum(r["result"] == k for r in rows) for k in ("TP", "FN", "TN", "FP")]
    delays = [r["delay_s"] for r in rows if r["result"] == "TP"]
    return dict(
        videos=len(rows),
        notifications=sum(r.get("notifications", 0) for r in rows),
        frames=sum(r["frames"] for r in rows),
        TP=tp,
        FN=fn,
        TN=tn,
        FP=fp,
        recall=tp / (tp + fn) if tp + fn else None,
        false_positive_rate=fp / (fp + tn) if fp + tn else None,
        accuracy=(tp + tn) / (tp + tn + fp + fn) if tp + tn + fp + fn else None,
        false_events=sum(r["false_events"] or 0 for r in rows),
        mean_delay_s=mean(delays) if delays else None,
        median_delay_s=median(delays) if delays else None,
    )


def main():
    p = argparse.ArgumentParser(
        prog="plumetrace", description="Trace smoke candidates across video frames."
    )
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--input", type=Path, help="A local video to analyze")
    group.add_argument(
        "--split", choices=["dev", "test", "review", "all"], help="Run a manifest split"
    )
    p.add_argument("--local", type=Path, default=Path("data/fire"))
    p.add_argument("--smoke", type=Path, default=Path("data/smoke"))
    p.add_argument("--out", type=Path, default=Path("runs/batch"))
    p.add_argument("--jobs", type=int, default=3)
    p.add_argument("--no-video", action="store_true")
    p.add_argument(
        "--review",
        action="store_true",
        help="Write an offline interactive frame review for one clip",
    )
    args = p.parse_args()
    if args.review and not args.input:
        p.error("--review requires --input")
    if args.jobs < 1:
        p.error("--jobs must be positive")
    if args.input and args.input.resolve() == (args.out / "videos/input.mp4").resolve():
        p.error("Choose a separate output directory to protect the input video")
    out = args.out
    for name in ["frames", "shots", "videos"]:
        (out / name).mkdir(parents=True, exist_ok=True)
    if args.input:
        rows = [
            dict(
                id="input",
                file=str(args.input),
                source="single",
                split="single",
                category="unknown",
                onset_frame="",
                onset_type="",
            )
        ]
    else:
        rows = records(args.split)
    items = [(row, args.local, args.smoke, out, not args.no_video) for row in rows]
    clock = perf_counter()
    start = datetime.now().astimezone().isoformat(timespec="seconds")
    if len(items) == 1 or args.jobs == 1:
        results = list(map(run, items))
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            results = list(pool.map(run, items))
    save_rows(out / "summary.csv", results)
    report = {
        "start": start,
        "end": datetime.now().astimezone().isoformat(timespec="seconds"),
        "parameters": config(),
        "elapsed_s": round(perf_counter() - clock, 6),
        "jobs": args.jobs,
    }
    for split in sorted({r["split"] for r in results}):
        report[split] = metrics([r for r in results if r["split"] == split])
    text = json.dumps(report, ensure_ascii=False, indent=2)
    (out / "metrics.json").write_text(text, encoding="utf-8")
    names = {"dev": "Development", "test": "Test", "review": "Review", "single": "Single video"}
    for k in sorted({r["split"] for r in results}):
        m = report[k]
        print(
            f"{names[k]} | clips: {m['videos']} | frames: {m['frames']:,} | notifications: {m['notifications']}"
        )
        if m["accuracy"] is not None:
            print(
                f"Smoke hits {m['TP']}/{m['TP'] + m['FN']}, false positives {m['FP']}, accuracy {m['accuracy']:.2%}"
            )
        if m["mean_delay_s"] is not None:
            print(f"Delay: mean {m['mean_delay_s']:.3f} s, median {m['median_delay_s']:.3f} s")
    if args.review:
        from .review import write_review

        write_review(args.input, out, results[0])
    print(f"Output: {out}")


if __name__ == "__main__":
    main()
