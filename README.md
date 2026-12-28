# DBoW+SPR: Incremental Learning for Visual Bag-of-Words via Dual-Buffer Rehearsal

## Citation

```bibtex
@misc{dbowspr2026,
  author = {Nakshbandi Mohammad-maher and Sorin M. Grigorescu},
  title  = {{DBoW+SPR}: Incremental Learning for Visual Bag-of-Words via Dual-Buffer Rehearsal},
  year   = {2026}
}
```

DBoW+SPR (Stability-Preserved Replay) is a continual learning extension of the bag-of-words framework for incremental loop-closure detection. SPR maintains a dual-buffer memory of stable and plastic exemplars selected by descriptor rarity and replays them when the vocabulary is rebuilt, with stable exemplars weighted twice. It freezes consolidated nodes of an auxiliary incremental tree and sets the pruning target of that tree from the measured shift between successive descriptor distributions. Queries run on a CPU; the method needs no labels, GPU, or pre-trained model.


## Build

Requirements:

- C++17 compiler
- CMake >= 3.10
- OpenCV >= 3 (core, imgcodecs, features2d)
- Python 3 (standard library only, for `run.py` and `tools/`)

Tested on Windows 11 with MSYS2 GCC 15.2, CMake 4.2, OpenCV 4.12, and Python 3.12.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 8
```

The binary is written to `build/bin/dbow_spr`. The query times in the paper were measured with a debug build without compiler optimization (`-O0`); the Release build is faster and gives the same detections.

## Data

The experiments use 4 sequences from each of 4 public datasets:

- [KITTI Odometry](https://www.cvlibs.net/datasets/kitti/eval_odometry.php) (grayscale images and ground-truth poses): `00`, `04`, `05`, `07`
- [TUM RGB-D](https://cvg.cit.tum.de/data/datasets/rgbd-dataset): `freiburg3_long_office_household`, `freiburg1_floor`, `freiburg1_desk`, `freiburg2_desk`
- [EuRoC MAV](https://projects.asl.ethz.ch/datasets/euroc-mav/): `MH_01_easy`, `MH_02_easy`, `MH_03_medium`, `MH_05_difficult`
- [4Seasons](https://cvg.cit.tum.de/data/datasets/4seasons-dataset): `recording_2020-12-22_12-04-35`, `recording_2020-03-26_13-32-55`, `recording_2020-03-24_17-36-22`, `recording_2020-10-08_09-30-57`

Download the sequences into one folder, `$DATA_ROOT`, as shown below for one sequence of each dataset. KITTI, TUM RGB-D, and EuRoC are used as downloaded.

   ```text
   $DATA_ROOT/
   ├── kitti/
   │   ├── sequences/00/image_0/
   │   └── poses/00.txt
   ├── tum/
   │   └── rgbd_dataset_freiburg3_long_office_household/
   │       ├── rgb/
   │       └── groundtruth.txt
   ├── euroc/
   │   └── MH_01_easy/mav0/
   │       ├── cam0/data/
   │       └── state_groundtruth_estimate0/data.csv
   └── 4seasons/
       └── recording_2020-12-22_12-04-35/
           ├── undistorted_images/cam0/          (downloaded)
           ├── undistorted_images/cam0_subset/   (created in step 2)
           └── GNSSPoses.txt
   ```


## Run

```sh
python run.py --data_root $DATA_ROOT
```

This command runs the sequential protocol on the 4 benchmarks with seed 42. For each benchmark, `run.py`:

1. reads the sequences and thresholds of the benchmark from `datasets.json`;
2. checks that every image folder and pose file exists;
3. writes the sequence list to `manifest.tsv` in the output folder;
4. calls the `dbow_spr` binary with that list, the thresholds, and the seed.

The binary learns the sequences in the listed order, one per step. Before and after each step, it evaluates the new sequence and all earlier sequences.

Options:

- `--datasets <names>`: benchmarks to run, from `kitti`, `tum`, `euroc`, and `4seasons` (default: all).
- `--seed <int>`: random seed (default: 42). The paper also reports seeds 0 and 123.
- `--out <dir>`: output folder (default: `results/`).
- `--bin <path>`: path of the `dbow_spr` binary (default: searched in `build/`).

All other flags are passed to the binary. They select the configurations compared in the paper:

| Configuration | Change from the full method | Flags |
| --- | --- | --- |
| Full method | none | no flag |
| No rehearsal | no replay of past exemplars | `--no_rehearsal` |
| No stability | no node freezing and no double weighting of stable exemplars | `--no_stability` |
| No growth | the growth ratio is fixed at 1; the tree is not pruned, and fewer images of the new sequence enter the rebuild | `--no_growth` |
| No mechanisms | the 3 changes above together; the vocabulary is still rebuilt from each new sequence | `--no_rehearsal --no_stability --no_growth` |
| Batch | the vocabulary is rebuilt from the images of all sequences seen so far at every step | `--batch_mode` |
| Static vocabulary | a fixed vocabulary, for example the ORB-SLAM2 vocabulary `orbvoc.dbow3` from the [DBoW3 repository](https://github.com/rmsalinas/DBow3) | `--static_vocab <file>` |

For example, `python run.py --data_root $DATA_ROOT --datasets kitti --seed 0 --no_rehearsal` runs No rehearsal on KITTI with seed 0. `build/bin/dbow_spr --help` lists all arguments of the binary.

The protocol uses 1,500 ORB features per image; a retrieval vocabulary with k = 10 and L = 3, TF weighting, and L1 scoring; 2 replay buffers of 50,000 descriptors each; and top-5 retrieval. A candidate match must be more than 50 frames older than the query. The numeric constants are set in [`src/config.h`](src/config.h).

## Output

Each run writes its results to `results/seed<seed>/<benchmark>/`. The main files are:

| File | Content |
| --- | --- |
| `cl_metrics.txt` | recall on every sequence after every step, and AP, BWT, and FWT |
| `summary.txt` | results of the final step |
| `comprehensive_metrics.csv` | per-step statistics: vocabulary, buffer, and tree sizes, distribution shift, growth ratio, and detections |
| `initial_seq0.csv`, `before_step<t>_seq<j>.csv`, `after_step<t>_seq<j>.csv` | one row per query of sequence `j` before or after step `t`: best match, score, and the `loop_detected` and `gt_correct` flags |

The folder also holds 2 final-step tables (`verified_detections_table.csv`, `resource_metrics_table.csv`), the incremental tree after each step (`incvoc_step<t>.bin`), and the run configuration (`config_<time>.json`, `manifest.tsv`).

## Adding sequences or benchmarks

All runs are defined in `datasets.json`, and its relative paths are resolved against `--data_root`. A sequence is a folder of `.png` or `.jpg` images, read in file-name order, and a pose file in one of the formats listed at the end of this section.

To add a sequence to a benchmark:

1. Copy its images and pose file to `$DATA_ROOT`.
2. Append `{"images": "<image folder>", "poses": "<pose file>"}` to the `sequences` list of the benchmark. The sequences are learned in list order, one per step.
3. Run `python run.py --data_root $DATA_ROOT --datasets <benchmark>`.

To add a new benchmark:

1. Copy its sequences (at least 2) to `$DATA_ROOT`.
2. Add an entry under `datasets`, for example (here with the TUM thresholds):

   ```json
   "my_benchmark": {
     "pose_format": "tum",
     "gt_dist_threshold": 1.5,
     "score_threshold": 0.45,
     "sequences": [
       {"images": "my_benchmark/seq0/rgb", "poses": "my_benchmark/seq0/groundtruth.txt"},
       {"images": "my_benchmark/seq1/rgb", "poses": "my_benchmark/seq1/groundtruth.txt"}
     ]
   }
   ```

   A match is detected when its score is at least `score_threshold`, and it is correct when its ground-truth distance is below `gt_dist_threshold`.
3. Run `python run.py --data_root $DATA_ROOT --datasets my_benchmark`.

To mix sequences of different benchmarks in one run, set `pose_format`, `gt_dist_threshold`, and `score_threshold` on each sequence. Values set on a sequence override those of the benchmark.

Pose formats (only the position is used, and lines starting with `#` are ignored):

| `pose_format` | Pose file | Image file names |
| --- | --- | --- |
| `kitti` | one 3x4 matrix per line (12 values), one line per image | any; the file-name order must match the pose order |
| `tum` | `timestamp tx ty tz qx qy qz qw` | timestamp, in the unit of the pose file |
| `euroc` | `timestamp,px,py,pz,...` | timestamp, in the unit of the pose file |
| `4seasons` | `timestamp,tx,ty,tz,...` | timestamp, in the unit of the pose file |

For the timestamped formats, each image takes the pose with the nearest timestamp. A dataset with another pose format can be added by converting its ground truth to one of these formats.



## License

The DBoW+SPR code in `src/`, `run.py`, and `tools/` is released under the [MIT License](LICENSE).

`thirdparty/DBoW3` is an unmodified copy of [DBoW3](https://github.com/rmsalinas/DBow3) (commit 1cc587b) by Rafael Muñoz-Salinas and keeps its own licenses: [`LICENSE.txt`](thirdparty/DBoW3/LICENSE.txt) for the library, the notice in `DBoW3.h` for that file, and the GPL notice in `quicklz.c` and `quicklz.h` for QuickLZ.
