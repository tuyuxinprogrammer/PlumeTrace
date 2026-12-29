"""Extract manifest-matched FIRESENSE clips from a local archive."""

import argparse
import hashlib
import shutil
import zipfile
from pathlib import Path

from .video_source import records


def main():
    p = argparse.ArgumentParser(description="Extract matching videos by checksum")
    p.add_argument("archive", type=Path)
    p.add_argument("--target", type=Path)
    args = p.parse_args()
    groups = {"smoke": "smoke", "local": "fire"}
    files = {Path(r["file"]).name: r for r in records("all")}
    count = 0
    with zipfile.ZipFile(args.archive) as archive:
        for member in archive.infolist():
            key = Path(member.filename).name
            if key not in files:
                continue
            row = files[key]
            target = args.target or Path("data") / groups[row["source"]]
            path = target / row["file"]
            if path.exists():
                print("Skipping existing file", path)
                continue
            path.parent.mkdir(exist_ok=True, parents=True)
            tmp = path.with_suffix(".avi.part")
            with archive.open(member) as src, tmp.open("xb") as dst:
                shutil.copyfileobj(src, dst)
            with tmp.open("rb") as f:
                digest = hashlib.sha256()
                for block in iter(lambda: f.read(1024 * 1024), b""):
                    digest.update(block)
            if digest.hexdigest() != row["sha256"]:
                raise ValueError(f"Checksum mismatch for {key}")
            tmp.rename(path)
            count += 1
    print(f"Extracted {count} files.")


if __name__ == "__main__":
    main()
