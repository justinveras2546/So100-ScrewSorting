# Teach-and-sort: implementation and technical report

Ahmed Yassine Ghosne — SO100/SO101 computer vision project  
Implementation review: 26 November 2026

## Update, 2 December 2026: DINOv2 only

After testing on phone photos of a bottle, a game controller and a coin, the colour/shape/SIFT baseline (section 5.2) was removed. It confused the bottle with the controller and left only a 0.67-0.70 window between known and unknown objects. Recognition now always uses DINOv2 (section 5.3).

The acceptance rule (section 6) is now score >= 0.45 and margin >= 0.35. On the phone photos (`tools/phone_recognition.py`), known objects scored 0.69-0.90 with margin >= 0.59 against the other reference photos; objects whose own references were hidden (simulated unknowns) scored <= 0.18 with margin <= 0.17. All 3 scene objects and all 14 leave-one-out references were accepted correctly; none of the 17 simulated unknowns was accepted. This is a small, visually distinct set: add real distractor photos and re-run before relying on the rule.

Libraries taught with the old classical encoder cannot be loaded; re-teach the objects. The unit tests use a small stand-in encoder so they still run without torch. The earlier phone and real-screw experiment scripts were replaced by `tools/phone_recognition.py`. Sections 5.2, 6 (numbers) and 9 below describe the original implementation.

**Moved to the `simplify` architecture (2 December 2026).** The code now follows the `lib/` + numbered-script layout of the `simplify` branch: `lib/objects.py` (plain functions and dicts instead of the `Encoder` / `ObjectLibrary` classes, same JSON library format and encoder identity `dinov2:facebook/dinov2-small`), `7_sort_objects.py` (same `teach` / `bin` / `scan` / `live` commands) and `tools/`. Depth and rectification use `lib/calib.py` and `lib/stereo.py` (same SGBM settings, depth range 0.10-0.60 m), motion uses `lib/robot.py` and `lib/kin.py`, and a bin can now also be an ArUco-marked box from `bins.boxes` in `config.yaml`, using the drop logic of `6_pick.py` (section 8). Thresholds, segmentation and localization are unchanged; the phone-photo check gives identical numbers (14/14 known, 3/3 scene, 0/17 unknown).

**Shared pick logic (2 December 2026).** Grasp, drop and path checks now live in `lib/pick.py`, used by both `6_pick.py` and `7_sort_objects.py` (which no longer imports a numbered script): `vertical_grasp`, `drop_poses` / `bin_drop` / `drop_angles`, `path_clear`, `validate_path`, `plan_pick` and `execute_pick`. The object-specific grasp checks moved to `lib/objects.grasp_target`. Teach-and-sort defaults (library path, model, threshold, margin, segmentation, depth range, approach, speed, tracking tolerance, path step) are read from the `objects` section of `config.yaml`; command-line options still override them. Values and safety behaviour are unchanged; `6_pick.py` sends the same commands as before.

## 1. Goal and delivered scope

The user photographs an individual object, gives it an identity, and assigns a destination box. Later, a stereo observation identifies visible objects by comparison with those reference photographs and estimates their positions. No object-specific neural-network training is required.

The implementation includes reference registration, persistent object-to-box assignments, foreground segmentation, two appearance encoders, uncertainty rejection, stereo localization, camera-to-base transformation, annotated images and JSON results, box-pose registration, one-object motion planning, and an explicitly confirmed live pick-and-place command.

This is a prototype for separate, small, rigid, opaque tabletop objects. It is not a universal grasping system. A colour/shape/texture baseline is tested locally. A DINOv2 encoder is implemented but its model could not be downloaded or executed in this environment. Real hardware execution and recognition of the user's new objects still require validation.

The implementation is in a writable copy of the repository; the original Desktop repository was not modified. No robot was connected or moved while developing this extension.

## 2. Architecture and files

| File | Responsibility |
|---|---|
| `lib/objects.py` | Foreground masks, masked crops, DINOv2 encoder, reference storage, matching and localization (no hardware IO) |
| `7_sort_objects.py` | `teach`, `bin`, `scan`, and `live` commands (command line and orchestration only) |
| `lib/pick.py` | Grasp planning, full-path preflight, bin drop and reviewed execution, shared with `6_pick.py` |
| `tools/download_object_encoder.py` | Explicit one-time model download |
| `tools/phone_recognition.py` | DINOv2 on the phone photos and acceptance-rule check |
| `tools/demo_object_sorting.py` | Reproducible synthetic stereo demonstration |
| `tests/test_objects.py` | Hardware-independent recognition and localization tests |
| `tests/test_pick.py` | Grasp, drop and path tests with the simulated arm |
| `config.yaml` (`objects`) | Default library, model, acceptance rule and motion settings |
| `data/phone_objects/` | Phone reference photos and manifest |
| `pyproject.toml` | New optional `recognition` dependencies |

Existing stereo calibration and rectification (`lib/calib.py`), SGBM depth (`lib/stereo.py`), forward/inverse kinematics (`lib/kin.py`), cameras (`lib/cam.py`), the arm (`lib/robot.py`), ArUco bins (`lib/markers.py`) and the bin drop shared with `6_pick.py` (`lib/pick.py`) are reused. The screw classifier and screw-radius grasp heuristic are not used for general objects. Existing screw scripts are unchanged.

## 3. Registering an object

Each identity has a destination-box name, one or more image descriptors, an optional taught grasp height above the table, and a gripper-opening value. Repeating `teach` with the same name appends another reference. Conflicting box assignments are rejected. A JSON file stores this information, with a schema version and encoder identity. Writing uses a temporary file followed by replacement to avoid partially written JSON.

The teaching mask can be supplied explicitly as a binary PNG, or obtained by subtracting an empty-scene photograph. Automatic teaching requires exactly one foreground component. Explicit masks should isolate one whole object, not multiple objects or background.

Take several reference photographs spanning the orientations and lighting expected during use. Registration does not estimate a full 3D CAD model. Store the original photographs separately: the JSON library stores descriptors, not the original image bytes. Do not edit a library concurrently from several processes.

## 4. Foreground segmentation

The general-object workflow uses an empty-scene image captured from the same camera pose and with the same exposure and white balance as the current image. The raw images are rectified before subtraction.

For each pixel, the foreground signal is the maximum absolute difference across B, G and R. A 5×5 Gaussian blur reduces pixel noise, a threshold of 30 intensity units produces the initial binary mask, and 3×3 morphological opening and closing suppress isolated noise and bridge small gaps. Connected components smaller than 400 pixels are discarded by default.

This approach has no object-class vocabulary. It can separate objects of different types without training, provided they differ from the empty background and are not touching. Threshold and minimum area are configurable.

Camera motion, changing illumination, moving shadows or a changed table can produce false foreground. Touching objects can merge into one component; overlapping objects are not separated. The system does not claim automatic detection of these conditions. Keep the arm at the background capture pose for observation, with objects separated and the gripper clear of them. Recapture the empty background whenever that pose changes. No learned segmentation model is implemented in this version.

## 5. Appearance encoding

### 5.1 Masked crop

The bounding rectangle of each mask is extracted. Pixels outside the mask are set to neutral grey (127), and the crop is placed on a square canvas with padding. This reduces the influence of background while preserving the object's aspect ratio. It does not create viewpoint invariance by itself.

### 5.2 Tested offline baseline

Three complementary cues are implemented:

1. **Colour:** a 24×8 hue/saturation histogram in HSV space, normalized to sum to one and square-rooted. The dot product of two such histograms is their Bhattacharyya coefficient, between zero and one.
2. **Shape:** the first two Hu moments of the largest external contour, transformed with signed logarithms. The shape similarity is `exp(-mean(min(abs(hu_a-hu_b), 8))/2)`. Only the first two moments are used because higher-order moments near zero were unstable for symmetric shapes during testing. These moments offer idealized translation, scale and in-plane rotation invariance; discretization and perspective still affect them.
3. **Texture:** SIFT descriptors, limited to 300 features and computed inside an eroded object mask. Matching uses Euclidean nearest neighbours with a 0.75 nearest/second-nearest distance ratio. The texture score averages the accepted-match fraction in both directions. This implementation uses brute-force matching, not FLANN or a homography. SIFT is skipped for interiors with fewer than 20 pixels or grayscale standard deviation at most 8, to avoid treating a flat object's background boundary as identifying texture.

When each image has at least four SIFT descriptors, the score is:

`score = 0.55 × colour + 0.30 × shape + 0.15 × texture`.

Otherwise it is `0.65 × colour + 0.35 × shape`.

These are engineering heuristics, not learned or statistically calibrated probabilities. Different objects with similar colours and silhouettes may be indistinguishable. Higher-quality masks and more views help, but do not eliminate this limitation.

### 5.3 Optional DINOv2 encoder

The alternative encoder loads `facebook/dinov2-small` using Hugging Face `AutoImageProcessor` and `AutoModel`. It runs the model in evaluation/inference mode on CPU, extracts the first token of `last_hidden_state` (the CLS token), L2-normalizes it, and compares two embeddings using cosine similarity. DINOv2 is a pretrained self-supervised visual feature extractor; there is no fine-tuning here [1,2].

The normal encoder uses `local_files_only=True`: it cannot silently download a model. `download_object_encoder.py` provides an explicit setup step on a machine with network access. Create a separate library for this encoder and re-teach the objects; descriptor formats cannot be mixed. The encoder identity is recorded, but a remote model revision is not pinned, so reproducible experiments should preserve the downloaded model directory and package versions.

The DINOv2 branch is implemented, but not executed or benchmarked in this session. It must be evaluated on the actual objects before selecting operational thresholds. It does not guarantee identification of visually identical physical instances.

## 6. Reference matching and unknown objects

For each identity, the query score is the maximum similarity across that identity's references. The identities are then ranked. An identity is accepted only if its best score is at least 0.82 and exceeds the second-best identity's score by at least 0.08. Both values are configurable starting points.

The margin compares different identities, not different photos of the same identity. If only one identity has been taught, only the absolute threshold is available. Low scores, ties and near ties yield `name: null` and `bin: null`; the candidate identity and score remain available for inspection. Recognition failure does not prevent reporting a valid camera position.

Tune thresholds using held-out photographs and distractor objects. Record false acceptances, false rejections and wrong-box decisions separately. The current test results do not provide a real-world accuracy estimate.

## 7. Stereo localization and coordinate frames

The existing calibrated rectification and semi-global block matching implementation are reused [3]. For ideal rectified stereo, `Z = fB/d`, where `f` is focal length in pixels, `B` baseline in metres and `d` disparity in pixels. The repository reprojects disparities with the calibrated Q matrix and rotates rectified points back into the original left-camera frame using R1.

For each object:

1. Reject masks touching a three-pixel image border.
2. Erode the mask with a 3×3 kernel to reduce foreground/background depth mixing.
3. Keep finite points with rectified depth between 0.02 and 2 m. The CLI also limits SGBM's expected depth range to 0.10–0.60 m.
4. Require at least 30 valid points and 30% valid coverage inside the eroded mask.
5. Reject depth outliers more than `max(3 mm, 3 × 1.4826 × MAD)` from the median depth, and require at least 30 remaining points.
6. Report the coordinate-wise median as a robust visible-surface position.

The output is a visible-surface location, not a centre of mass, full six-degree-of-freedom pose or guaranteed grasp point. Coverage and depth MAD are diagnostics, not a calibrated uncertainty interval. A consistently wrong stereo match can still pass these checks. Textureless, shiny or transparent objects may have insufficient depth and be rejected.

For an eye-in-hand camera:

`T_base_camL = FK(q_capture) × T_gripper_camL`

`p_base = R_base_camL × p_camL + t_base_camL + vision_offset`.

The transform must correspond to the exact image capture pose. Offline `scan` can accept a supplied 4×4 transform plus a correction offset; without a transform, only camera coordinates are reported. Live execution reads the robot's joint angles and uses the stored hand-eye calibration. Homogeneous transforms are checked for finite values, an orthonormal rotation with determinant +1, and bottom row `[0,0,0,1]`.

For a coarse tabletop orientation, PCA/SVD of the valid base-frame XY points estimates a principal axis. This is a 2D long-axis estimate with 180° ambiguity. It is unreliable for symmetric, irregular or poorly observed objects; the operator must review the proposed grasp.

## 8. Grasp planning and placement

Each object must have a manually taught TCP grasp height above the configured table (`robot.table_z`) before physical execution is allowed. The visible-surface XY median sets the proposed grasp XY. The jaw yaw is perpendicular to the estimated long axis; both yaw directions separated by 180° are planned and, as in `6_pick.py`, the one that turns the wrist least is kept. Poses that turn the wrist more than `robot.wrist_roll.max_dev` from `robot.wrist_roll.ref` are refused (the camera cable).

Destination box, in this order: a five-joint driver pose taught with `bin --name BOX`; otherwise the ArUco-marked box of the same name in `bins.boxes` of `config.yaml`. The marker must be visible in the observation pair; its drop point comes from `lib/markers.find_bin`, and the pre-approach and drop joint angles from `lib/pick.drop_angles` / `bin_drop` / `drop_poses`, the same drop as `6_pick.py` (gripper possibly tilted up to `bins.max_tilt_deg`, wrist roll fixed, drop lowered step by step down to `bins.drop_margin_min` above the marker if needed).

The planner (`lib/pick.plan_pick`, after the checks of `lib/objects.grasp_target`) builds a pre-approach 5 cm above the grasp by default (`objects.approach`, `--approach`), samples the vertical descent in 15 segments, reverses that descent for lifting, returns through the observation pose, goes down to the bin drop, opens the gripper, comes back up and returns to observation. `lib/kin.ik` and its base/driver conventions are reused. The planner explicitly checks endpoint position, approach-axis and yaw residuals, because `lib/kin.ik` only warns about yaw error.

All waypoints and interpolation samples at no more than 0.1° maximum joint spacing (`objects.path_step_deg`) are checked against joint limits and the TCP workspace (`lib/pick.validate_path`, `lib/robot.check_q`) before a command is sent. Execution (`lib/pick.execute_pick`) uses 10°/s maximum requested speed (`objects.speed_deg_s`), `lib/robot.move_q` with its per-step workspace check, and no settle correction (`correct=False`), because the correction's added commands bypass the path checks. After each segment the measured joints must be within 3° of the target (`objects.max_tracking_deg`; the warning level used by `6_pick.py`, since the loaded arm stops short of its setpoint); otherwise execution stops before the next motion. This threshold must be assessed on hardware.

Offline commands never move the robot. `live` without `--execute` only reads cameras. `live --execute --target NAME` requires explicit CONNECT and PICK prompts. It permits one target per invocation, saves the proposed plan, recaptures the scene after operator review, rejects a target that moves more than 3 mm, and rejects a robot pose change over 0.5°. Supporting the arm is requested before torque is disconnected.

These checks are not whole-arm collision detection. They do not verify object clearance, grasp force, stable contact, successful pickup, other objects along the transfer path, or bin occupancy. No autonomous multi-object loop is enabled. Physical operation remains a supervised prototype with taught grasp heights, opening values and bin poses.

## 9. Validation and observed results

Twenty-one test functions pass locally, in the pytest style of the other tests and also runnable without pytest: ten recognition/localization tests (`python tests/test_objects.py`, including the object grasp checks of `lib/objects.grasp_target`) and eleven grasp/drop/path tests of `lib/pick.py` with the simulated arm of `lib/robot.py` and a stand-in kinematics (`python tests/test_pick.py`: wrist-roll wrap-around and yaw choice, path checks, direct-path clearance, execution without settle correction, tracking-error stop, stale pose, full planning/execution, bin selection, drop lowering). The rest of this paragraph describes the original run.

Fourteen new unittest cases pass locally. They cover library persistence, rotated/translated matching, unknown rejection, visually identical-object ambiguity, multiple references per identity, empty/two-object segmentation, invalid masks and encoder mismatches, metric coordinate transforms, insufficient stereo support, invalid transforms, combined recognition/localization, joint limits, intermediate-path violations, full simulated planning/execution, correction-setting restoration and stale-pose rejection.

The synthetic demo uses a 640×480 pinhole pair, focal length 400 pixels, baseline 50 mm, table disparity 40 pixels (0.5 m), and two textured blocks at disparity 50 pixels (0.4 m). It executes actual OpenCV rectification, SGBM and Q reprojection, rather than injecting a depth array. The reference images and scene share synthetic object appearances: this tests pipeline integration, not independent recognition generalization.

| Synthetic object | Assigned box | Matching score | Recovered Z | Stereo coverage |
|---|---|---:|---:|---:|
| red_block | A | 0.8799 | 400.0 mm | 92.6% |
| blue_block | B | 0.8846 | 400.0 mm | 100.0% |

The same saved pair was also processed successfully through the public `7_sort_objects.py scan` command. `outputs/object_demo` contains reproducible inputs and a test log; `outputs/cli_check` contains the command-line result.

The pre-existing five standalone controller/measurement tests were also run during the earlier project review and passed. Earlier classical screw processing of three real saved stereo pairs produced lengths 44.88, 44.08 and 44.63 mm; those results concern the old screw pipeline, not validation of this new general-object matcher.

The available interpreter is Python 3.11.18 with NumPy 2.4.6 and OpenCV 5.0.0. This differs from the repository's declared OpenCV `<4.14` constraint. A clean installation in the declared dependency range, pytest calibration suite, real IK/URDF integration, DINOv2 inference and real robot motion could not be validated here because required packages/model downloads were unavailable. Do not interpret passing synthetic tests as hardware certification or recognition accuracy on arbitrary objects.

## 10. Installation and commands

Run commands from the repository root. Paths below are examples, not files assumed to exist in your data folder.

```sh
python -m pip install -e .
# Image encoder (required for recognition):
python -m pip install -e ".[recognition]"
python tools/download_object_encoder.py
```

The unit tests need only NumPy/OpenCV. The demo and the phone-photo check also need the cached DINOv2 model:

```sh
python tests/test_objects.py
python tests/test_pick.py
python tools/demo_object_sorting.py
python tools/phone_recognition.py
```

Register each object, keeping the camera and empty background aligned. Repeat with other views and identities:

```sh
python 7_sort_objects.py --library data/objects.json teach --name object_A --bin box_A --image data/references/object_A.png --background data/references/empty.png --grasp-height-mm 8 --open-value 30
```

Alternatively supply `--mask data/references/object_A_mask.png`. A reference should fill much of its isolated crop. (Since 2 December 2026 every library uses DINOv2; there is no `--encoder` option.)

Recognize/localize a saved pair:

```sh
python 7_sort_objects.py --library data/objects.json scan --left data/scene/left.png --right data/scene/right.png --background data/scene/empty_left.png --out outputs/objects
```

`--calibration` defaults to `calib.stereo` of `config.yaml`; give another `.npz` to scan pairs from a different calibration (as for the demo pair). Relative paths are taken from the repository root. For base-frame coordinates, additionally provide `--transform path/to/T_base_camL.json` and, when appropriate, `--offset-mm 3 6 1`. The transform JSON is the 4×4 matrix itself; translation and output coordinates use metres. Never reuse the identity matrix in the synthetic demo as a physical robot transform.

Register a bin using actual measured driver angles, in order shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll:

```sh
python 7_sort_objects.py --library data/objects.json bin --name box_A --joints PAN LIFT ELBOW FLEX ROLL
```

Replace the five uppercase placeholders with real measurements; do not use the old placeholder `cube`/`cylinder` poses. Alternatively, leave the bin untaught and add an ArUco-marked box with the same name under `bins.boxes` in `config.yaml` (check it with `tools/check_bin.py`). Hardware dependencies require `python -m pip install -e ".[robot]"` and the correct camera/robot configuration for the operating system.

First inspect live camera recognition without connecting the robot:

```sh
python 7_sort_objects.py --library data/objects.json live --background data/scene/empty_left.png
```

Only after verifying calibration, object isolation, grasp height, opening and a clear path, run one supervised pick:

```sh
python 7_sort_objects.py --library data/objects.json live --background data/scene/empty_left.png --target object_A --execute
```

`objects.json` contains identity, box, score, acceptance reason, camera/base coordinates and depth diagnostics. `objects.png` shows masks and labels. `plan.json` records the reviewed joint waypoints. These output filenames are replaced each invocation; choose a distinct `--out` directory to keep each experiment.

## 11. Recommended next experiment

Use three to five visually distinct graspable objects. Capture several reference views and keep a separate set of test scenes, including unknown distractors. Keep camera pose, exposure and background fixed. First evaluate recognition and compare measured positions to known placements. Then test one supervised pick at a time with conservative measured box poses. Record recognition correctness, localization error, grasp success and destination correctness as separate outcomes. More demanding backgrounds or touching objects would require a stronger segmentation stage; arbitrary geometries would require a genuine grasp planner.

## 12. Sources

1. Meta FAIR, **DINOv2**, official implementation and model documentation: https://github.com/facebookresearch/dinov2
2. Hugging Face, **DINOv2 documentation**, CLS/image feature extraction: https://huggingface.co/docs/transformers/model_doc/dinov2
3. OpenCV, **StereoSGBM class reference**: https://docs.opencv.org/4.12.0/d2/d85/classcv_1_1StereoSGBM.html

The numerical matching weights, thresholds, morphology, depth rejection and execution rules above describe this implementation. They are engineering choices, not results claimed by the cited sources. Calibration, kinematics and hardware driver code originate in the existing So100-ScrewSorting repository.
