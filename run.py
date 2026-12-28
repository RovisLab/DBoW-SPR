#!/usr/bin/env python3
"""Run the DBoW+SPR sequential protocol on the datasets in datasets.json.

Each dataset is one run: its sequences are learned in the listed order, one
per step. Options not listed below (--no_rehearsal, --no_stability,
--no_growth, --batch_mode, --static_vocab FILE) are passed to the binary.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
POSE_FORMATS = {"kitti", "tum", "euroc", "4seasons"}


def find_binary():
    for sub in ("build/bin", "build/bin/Release", "build/Release", "build"):
        for name in ("dbow_spr", "dbow_spr.exe"):
            path = ROOT / sub / name
            if path.is_file():
                return path
    return None


def resolve(path, data_root):
    path = Path(path)
    return path if path.is_absolute() else data_root / path


def manifest_rows(name, dataset, data_root):
    rows = ["# step\tdataset\tseq_index\tgt_dist\tscore_thr"
            "\timages\tposes\tpose_format"]
    for i, seq in enumerate(dataset["sequences"]):
        images = resolve(seq["images"], data_root)
        poses = resolve(seq["poses"], data_root)
        for p in (images, poses):
            if not p.exists():
                sys.exit(f"[{name}] not found: {p}")
        fmt = seq.get("pose_format", dataset.get("pose_format", ""))
        if fmt and fmt not in POSE_FORMATS:
            sys.exit(f"[{name}] unknown pose_format '{fmt}', "
                     f"use one of {sorted(POSE_FORMATS)}")
        gt_dist = seq.get("gt_dist_threshold", dataset["gt_dist_threshold"])
        score = seq.get("score_threshold", dataset["score_threshold"])
        row = [i, name, i, gt_dist, score, images, poses, fmt]
        rows.append("\t".join(map(str, row)))
    return "\n".join(rows) + "\n"


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, allow_abbrev=False,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=ROOT / "datasets.json")
    parser.add_argument("--data_root", type=Path, default=ROOT / "data",
                        help="base folder for relative paths in the config")
    parser.add_argument("--datasets", nargs="+",
                        help="dataset keys to run (default: all)")
    parser.add_argument("--seed", type=int,
                        help="overrides the seed in the config")
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    parser.add_argument("--bin", type=Path,
                        help="path to the dbow_spr binary")
    args, passthrough = parser.parse_known_args()

    config = json.loads(args.config.read_text(encoding="utf-8"))
    datasets = config["datasets"]
    names = args.datasets or list(datasets)
    unknown = [n for n in names if n not in datasets]
    if unknown:
        sys.exit(f"unknown dataset(s) {unknown}; "
                 f"available: {list(datasets)}")

    binary = args.bin or find_binary()
    if binary is None or not Path(binary).is_file():
        sys.exit("dbow_spr binary not found; build it first or pass --bin")
    binary = Path(binary).resolve()

    seed = args.seed if args.seed is not None else config.get("seed", 42)
    frozen_thr = config.get("frozen_threshold", 0.7)

    for name in names:
        dataset = datasets[name]
        if len(dataset["sequences"]) < 2:
            sys.exit(f"[{name}] needs at least 2 sequences")
        rows = manifest_rows(name, dataset, args.data_root)
        out_dir = args.out / f"seed{seed}" / name
        out_dir.mkdir(parents=True, exist_ok=True)
        manifest = out_dir / "manifest.tsv"
        manifest.write_text(rows, encoding="utf-8")

        cmd = [str(binary), "--manifest", str(manifest), str(out_dir),
               "--gt_dist", str(dataset["gt_dist_threshold"]),
               "--score_thr", str(dataset["score_threshold"]),
               "--frozen_thr", str(frozen_thr), "--seed", str(seed),
               *passthrough]
        n = len(dataset["sequences"])
        print(f"[{name}] {n} sequences -> {out_dir}", flush=True)
        if subprocess.call(cmd) != 0:
            sys.exit(f"[{name}] failed")


if __name__ == "__main__":
    main()
