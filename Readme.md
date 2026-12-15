# SO-101 screw sorting with stereo vision

An SO-101 arm (LeRobot) with an eye-in-hand stereo pair: it finds the screws on the table,
measures them in millimetres, grasps them and sorts them by length into bins located by ArUco
markers. Final project of the Computer Vision course (IP Paris); the report and slides are submitted
separately.

## Layout

```
config.yaml            all the configuration (cameras, board, vision, hand-eye, robot, bins)
calib/                 files produced by steps 2 to 4
lib/                   shared functions, no classes
  cam.py               USB cameras or a folder of recorded pairs
  board.py             calibration boards (chessboard, ChArUco)  -> BOARDS
  calib.py             intrinsics, stereo, hand-eye              -> MODELS, HAND_EYE
  stereo.py            disparity, point cloud                    -> MATCHERS
  segment.py           screw segmentation (YOLO, classical)      -> SEGMENTERS
  measure.py           table plane, length, widths, grasp point
  markers.py           ArUco bins, stereo pose
  kin.py               FK / IK, camera -> base, look_at
  robot.py             LeRobot or simulated arm, motions, gripper, safety checks
  viz.py               Rerun 3D viewer
  geom.py, files.py, ui.py
0_make_board.py ... 7_sort.py   one script per step, in the order of use
tools/                 check_fk.py, report_figures.py, get_meshes.py, ...
yolo/                  auto_label.py, train.py (weights: outputs/YOLO/weights/best.pt)
runs/                  Rerun recordings of two real sorting sessions
tests/                 python -m pytest
```

## Steps

| Script | Role |
|---|---|
| `0_make_board.py` | board to print (`--type charuco` or `chessboard`) |
| `1_capture.py` | still stereo pairs (`--robot`: cameras on the arm, `--obs`: from the observation pose) |
| `2_calib_intrinsics.py --cam left` | intrinsics of one camera |
| `3_calib_stereo.py` | stereo + rectification -> `calib/stereo.npz` |
| `4_hand_eye.py teach / collect / solve / touch` | hand-eye -> `calib/hand_eye.npz` |
| `5_measure.py --pairs FOLDER` | length, shank and head of the screws |
| `6_pick.py` | full pick: observation, wide view, close view, grasp, drop |
| `7_sort.py --bins 1 2 3 --lengths 45 20 35 --tol 4` | sort a heap of screws into several bins by length |

Every script has `--help`. `--fake` simulates the arm, `--images FOLDER` replaces the cameras
with recorded pairs (`FOLDER/left`, `FOLDER/right`). Code comments and console messages are in
French.

## Adding a method

Each method choice is a dictionary of functions with the same signature, selected by name in
`config.yaml`:

| Choice | Config key | Dictionary |
|---|---|---|
| board | `board.type` | `lib/board.py` `BOARDS` |
| camera model | `camera.model` | `lib/calib.py` `MODELS` |
| hand-eye method | `hand_eye.method` | `lib/calib.py` `HAND_EYE` |
| segmentation | `vision.segment` | `lib/segment.py` `SEGMENTERS` |
| stereo matching | `vision.matcher` | `lib/stereo.py` `MATCHERS` |

Write the function, add it to the dictionary, change the key in the config.

## Installation

```
python -m venv .venv && source .venv/bin/activate
pip install -e ".[robot,yolo,viz,dev]"
python tools/get_meshes.py          # 3D parts of the arm (16 MB), otherwise a skeleton is drawn
```

`robot` (LeRobot drivers) is only needed for the real arm, `yolo` (Ultralytics) for YOLO
segmentation, `viz` (rerun-sdk) for the 3D viewer.

## Running without the robot

The whole pipeline (stereo vision, measurement, screw choice, bin detection, IK, grasp, drop)
runs on a PC alone: `--fake` replaces the arm with a simulated one (it reaches every command
exactly and the screw is assumed grasped), `--images` replaces the cameras with a recorded pair,
and `--viz` opens the Rerun viewer (3D arm, camera, masks, stereo, targets, bins).

The arm shown is the arm "as the program believes it is": the commanded angles, with no physics
(no gravity, no contact). The images never change, so the same scene is analysed at every
iteration.

### 1. Replay a real sorting session (nothing to compute)

```
rerun runs/tri_final_20261212_1854.rrd     # final sorting session, 3 bins
rerun runs/tri_multi_20261212_1846.rrd     # earlier multi-bin session
```

3D view of the arm, cameras, screws, bins and drop points, plus the live left image, the
wide/close views, stereo matching and depth. Use the timeline at the bottom to go through each
grasp.

### 2. Sort into three bins, in simulation

```
python 7_sort.py --fake --images data/screws/tri_split_final \
    --bins 1 2 3 --lengths 45 20 35 --tol 4 --max-picks 3 --no-live --viz sim.rrd
```

- `--bins`: ArUco ids of the bins; `--lengths`: screw length (mm) sorted into each bin, same
  order; `--tol`: tolerance (mm). A screw that fits no class stays on the table.
- `--max-picks` limits the number of loops (the images do not change, so the same screw would
  be picked again and again).
- `7_sort.py` opens Rerun live by default; `--viz sim.rrd` also saves the run (replay it with
  `rerun sim.rrd`), `--no-viz` uses OpenCV windows instead; `--no-live` hides the camera
  preview window.
- The console prints every candidate screw, its measured length, the chosen bin and each motion.

### 3. Pick a single screw, in simulation

```
python 6_pick.py --fake --images data/demo --seg classical --drop-at-obs --viz
```

- `--seg classical`: segmentation without a network, so PyTorch is not needed; for YOLO
  (weights in `outputs/YOLO/weights/best.pt`): `pip install -e ".[yolo]"` then `--seg yolo`;
- `--drop-at-obs`: the demo pair shows no bin marker, so the screw is released at the
  observation pose;
- `--viz demo.rrd` also records the run (replay it with `rerun demo.rrd`).

Use pairs taken from the observation pose (like `data/demo` and `data/screws/tri_split_final`):
the simulated arm assumes the images were seen from there. The simulated runs are logged in
`data/picks_sim/` (separate from `data/picks/`).

### 4. Measurement only

```
python 5_measure.py --pairs data/screws/essai1_lr      # -> outputs/measure/
python -m pytest                                       # unit tests
```

### Windows

```
cd path\to\So100-ScrewSorting
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[viz,dev]"
python tools/get_meshes.py
python 6_pick.py --fake --images data/demo --seg classical --drop-at-obs --viz
.venv\Scripts\rerun.exe runs/tri_final_20261212_1854.rrd
```

If PowerShell refuses `activate` (execution policy), use `.venv\Scripts\python.exe` instead of
`python`. The scripts use DirectX 12 on Windows; if the viewer closes by itself (graphics
driver), force another renderer with `$env:WGPU_BACKEND="gl"` before running again.

## On the real robot

```
python 0_make_board.py
python 1_capture.py
python 2_calib_intrinsics.py --cam left        # then --cam right
python 3_calib_stereo.py
python 4_hand_eye.py teach|collect|solve|touch
python 7_sort.py --bins 1 2 3 --lengths 45 20 35 --tol 4 --dry-run
python 7_sort.py --bins 1 2 3 --lengths 45 20 35 --tol 4 --viz tri.rrd
```

`--dry-run` stops above each screw without grasping (to check the calibration), `--confirm`
asks before every motion. Camera and arm ports, bins and all the settings are in `config.yaml`.
