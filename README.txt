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
  pip install -e ".[robot,yolo,viz,dev]"

  ("robot" = LeRobot drivers, only needed for the real arm; "yolo" = ultralytics;
   "viz" = rerun-sdk, the 3D viewer)

----------------------------------------------------------------------------
2. TRY IT WITHOUT THE ROBOT (recorded data included in the repository)
----------------------------------------------------------------------------
The Rerun viewer is installed in the venv with rerun-sdk (command "rerun").
For the arm to be drawn with its 3D parts instead of a skeleton, copy the
STL meshes into urdf/assets/ (see urdf/README.md); this is optional.

2a. Replay a real sorting run in Rerun (no computation, just the viewer)
  rerun runs/tri_final_20261212_1854.rrd     final sorting session (3 bins)
  rerun runs/tri_multi_20261212_1846.rrd     earlier multi-bin session
  -> 3D view of the arm, cameras, screws, bins and drop points, plus the
     live left image, wide/close views, stereo matching and depth.
     Use the timeline at the bottom to step through each grasp.

2b. Run the sorting pipeline in simulation
  "--fake" replaces the arm with a simulated one (the gripper always
  "holds" the screw); "--images" replaces the cameras with a recorded
  stereo pair (folder with left/ and right/). Vision, measurement, bin
  detection, IK, grasp and drop planning run exactly as on the real robot.

  python 7_sort.py --fake --images data/screws/tri_split_final \
      --bins 1 2 3 --lengths 45 20 35 --tol 4 --max-picks 3 --no-live \
      --viz sim.rrd
  -> the Rerun viewer opens live; the run is also saved in sim.rrd
     (replay later with: rerun sim.rrd). The console prints every candidate
     screw, its measured length, the chosen bin and each motion.
     Grasp log: data/picks_sim/pick_log.jsonl

  Notes:
  - --bins are the ArUco ids of the bins, --lengths the screw length (mm)
    sorted into each bin, in the same order; --tol is the tolerance (mm).
  - The images never change in simulation, so the same scene is analysed
    at every iteration: --max-picks limits the number of loops.
  - 7_sort.py opens Rerun live by default (--viz FILE.rrd also saves the
    run); --no-viz uses OpenCV windows instead. --no-live hides the
    separate camera preview window.
  - Single-screw pipeline (one length; --drop-at-obs drops it at the
    observation pose instead of a bin):
      python 6_pick.py --fake --images data/screws/tri_split_final \
          --length 44 --tol 4 --drop-at-obs --no-live --viz pick.rrd
  - Use pairs taken from the observation pose (like tri_split_final): the
    simulated arm assumes the images were seen from there.
  - data/demo contains a pair with no bin in view: it shows the bin search
    (rotation of the base) and the run stops without picking.

2c. Measurement only, on recorded stereo pairs
  python 5_measure.py --pairs data/screws/essai1_lr
  -> results in outputs/measure/ (mask, disparity, measurements .json)

  Report figures (rectification, SIFT, disparity, measurement):
  python tools/report_figures.py --pairs data/screws/essai1_lr --index 2 --truth 44 5.7 9.77
  -> outputs/figures/

2d. Tests
  python -m pytest

----------------------------------------------------------------------------
3. ON THE REAL ROBOT (in order)
----------------------------------------------------------------------------
  python 0_make_board.py                    ChArUco board to print
  python 1_capture.py                       stereo pairs of the board
  python 2_calib_intrinsics.py --cam left   (then --cam right)
  python 3_calib_stereo.py                  -> calib/stereo.npz
  python 4_hand_eye.py teach|collect|solve|touch   -> calib/hand_eye.npz
  python 7_sort.py --bins 1 2 3 --lengths 45 20 35 --tol 4 --viz tri.rrd
                                            sort the heap into the 3 bins
  rerun tri.rrd                             replay the session in 3D

  First run with --dry-run (stops above each screw, no grasp) to check the
  calibration; --confirm asks before every motion.

Every script has --help. All the configuration is in config.yaml
(camera and arm ports, calibration board, segmentation method, ArUco bins...).
Code comments and console messages are in French.

----------------------------------------------------------------------------
4. LAYOUT
----------------------------------------------------------------------------
  config.yaml      single configuration file
  lib/             functions: cam, board, calib, stereo, segment, measure,
                   kin (FK/IK), robot, markers (ArUco), viz (Rerun)
  0_ ... 7_*.py    one script per step (7_sort = multi-bin sorting)
  yolo/            YOLOv8-seg auto-labelling and training
  outputs/YOLO/weights/best.pt   trained weights
  calib/           calibrations used for the results in the report
  data/            recorded pairs, grasp and touch-test logs
  runs/            Rerun recordings (.rrd) of two real sorting sessions
  report/          report and slides (LaTeX, Polytechnique template)

The robot STL meshes (urdf/assets/) are not versioned: they are only used
for the Rerun display.
