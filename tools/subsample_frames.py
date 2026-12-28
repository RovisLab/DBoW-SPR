#!/usr/bin/env python3
"""Copy every n-th image (by file name) from SRC to DST, optionally from the
first N images only; SRC is unchanged."""
import argparse
import shutil
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("src", type=Path)
    parser.add_argument("dst", type=Path)
    parser.add_argument("--step", type=int, default=5)
    parser.add_argument("--first", type=int,
                        help="use only the first N images (default: all)")
    args = parser.parse_args()

    images = sorted(p for p in args.src.iterdir()
                    if p.suffix.lower() in (".png", ".jpg"))
    args.dst.mkdir(parents=True, exist_ok=True)
    kept = images[:args.first][::args.step]
    for p in kept:
        shutil.copy2(p, args.dst / p.name)
    print(f"{len(kept)} of {len(images)} images -> {args.dst}")


if __name__ == "__main__":
    main()
