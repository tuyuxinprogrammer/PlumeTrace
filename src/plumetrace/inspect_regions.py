"""Inspect all components in a frame, including rejected candidates."""

import argparse
import csv
import sys

from .smoke_rules import Detector, Evidence, Paths, predicates
from .video_source import Source, config


def main():
    p = argparse.ArgumentParser()
    p.add_argument("input")
    p.add_argument("frame", type=int)
    args = p.parse_args()
    src = Source(args.input)
    cfg = config()
    ext = Detector(src.fps, cfg)
    paths = Paths()
    for n, t, image in src:
        regions = ext.extract(image)
        paths.step(regions, cfg)
        if n == args.frame:
            writer = csv.writer(sys.stdout, lineterminator="\n")
            writer.writerow(
                ["frame", "time_s", *Evidence._fields, "p0", "q", "r", "reachable", "length"]
            )
            for region in regions:
                writer.writerow(
                    [
                        n,
                        t,
                        *region,
                        *map(int, predicates(region, cfg)),
                        int(region in paths.ends),
                        paths.lengths[paths.ends.index(region)] if region in paths.ends else 0,
                    ]
                )
            return
    raise ValueError("Frame index out of range")


if __name__ == "__main__":
    main()
