SCREW SORTING WITH STEREO VISION - eye-in-hand SO-101
Final project, Computer Vision (IP Paris), December 2026
Repository: https://github.com/justinveras2546/So100-ScrewSorting

An SO-101 arm (LeRobot) carries two USB cameras on its wrist. It detects screws
on a table, measures their length and diameters in millimetres with stereo,
grasps them and drops them in a bin located by an ArUco marker.

----------------------------------------------------------------------------
1. INSTALLATION (Linux, Python >= 3.10)
----------------------------------------------------------------------------
  python -m venv .venv
  source .venv/bin/activate
  pip install -e ".[robot,yolo,dev]"

  ("robot" = LeRobot drivers, only needed for the real arm; "yolo" = ultralytics)

----------------------------------------------------------------------------
2. TRY IT WITHOUT THE ROBOT (recorded data included in the repository)
----------------------------------------------------------------------------
Measure screws on recorded stereo pairs:
  python 5_measure.py --pairs data/screws/essai1_lr
  -> results in outputs/measure/ (mask, disparity, measurements .json)

Report figures (rectification, SIFT, disparity, measurement):
  python tools/report_figures.py --pairs data/screws/essai1_lr --index 2 --truth 44 5.7 9.77
  -> outputs/figures/

Full pipeline with a simulated arm and recorded images:
  python 6_pick.py --fake --images data/screws/essai1_lr

Tests:
  python -m pytest

----------------------------------------------------------------------------
3. ON THE REAL ROBOT (in order)
----------------------------------------------------------------------------
  python 0_make_board.py                    ChArUco board to print
  python 1_capture.py                       stereo pairs of the board
  python 2_calib_intrinsics.py --cam left   (then --cam right)
  python 3_calib_stereo.py                  -> calib/stereo.npz
  python 4_hand_eye.py teach|collect|solve|touch   -> calib/hand_eye.npz
  python 6_pick.py --all --length 44 --tol 3 --viz run.rrd
                                            sort all 44 +/- 3 mm screws in a loop
  rerun run.rrd                             replay the session in 3D

Every script has --help. All the configuration is in config.yaml
(camera and arm ports, calibration board, segmentation method, ArUco bins...).
Code comments and console messages are in French.

----------------------------------------------------------------------------
4. LAYOUT
----------------------------------------------------------------------------
  config.yaml      single configuration file
  lib/             functions: cam, board, calib, stereo, segment, measure,
                   kin (FK/IK), robot, markers (ArUco), viz (Rerun)
  0_ ... 6_*.py    one script per step
  yolo/            YOLOv8-seg auto-labelling and training
  outputs/YOLO/weights/best.pt   trained weights
  calib/           calibrations used for the results in the report
  data/            recorded pairs, grasp and touch-test logs
  report/          report and slides (LaTeX, Polytechnique template)

The robot STL meshes (urdf/assets/) are not versioned: they are only used
for the Rerun display.
