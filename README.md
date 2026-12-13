# Stereo ORB Visual-Inertial Odometry

Homework 1 — Navigation, Mapping, and Localization Algorithms (Course 3680-27-A01),
University of Haifa.

A stereo Visual-Inertial Odometry (VIO) system that reconstructs the 3D trajectory of
a moving camera/IMU rig, frame by frame, from stereo images and inertial
measurements: ORB feature extraction and Hamming-distance matching, stereo
triangulation, PnP-based visual odometry, IMU strapdown integration, and an
error-state Kalman filter (ESKF) fusing the two. Includes an interactive 3D
viewer and Ground-Truth evaluation.

## 1. System Overview

Four trajectories are produced, all expressed in the body/IMU frame:

| Trajectory    | Produced by                                           |
|---------------|--------------------------------------------------------|
| IMU-only      | Pure strapdown integration, no camera correction        |
| Vision-only   | Stereo ORB visual odometry (PnP), no IMU correction      |
| Fusion        | Error-state EKF: IMU prediction + stereo-VO pose update |
| Ground Truth  | Dataset-provided reference (evaluation/display only)     |

The pipeline is **strictly causal**: at camera frame *k*, only IMU samples up to
timestamp *k* and images up to frame *k* are used. No trajectory is precomputed or
copied from reference data, and Ground Truth is never read by the estimators
(`StereoVisualOdometry`, `IMUPropagation`, `KalmanFusion`) — only by
`TrajectoryEvaluator` and the viewer's display code.

## 2. Libraries / Versions

- Python 3.12
- NumPy, SciPy
- OpenCV (`opencv-python` ≥ 4.9) — ORB, BFMatcher, `stereoRectify`,
  `triangulatePoints`, `solvePnPRansac`
- Matplotlib — evaluation plots, and the interactive 3D viewer GUI (3D
  trajectory axes + camera panel + Play/Step/Restart/Speed/visibility
  widgets, replacing an earlier Open3D-based viewer; see §5)
- PyYAML — calibration and config parsing
- pytest — unit/integration tests

See `requirements.txt`.

## 3. Installation & Reproduction

```bash
pip install -r requirements.txt
python scripts/run_vio.py --data /path/to/mav0 --out results
```

- `--data` is the dataset root (the `mav0/` folder of an EuRoC-format sequence,
  e.g. `V1_01_easy`) — **no hard-coded paths**; pass your own dataset location.
- `--viewer` additionally launches the interactive 3D viewer + camera panel as a
  replay of the (causally-computed) run.
- `--max-frames N` limits the run for quick smoke tests.
- `--no-eval` skips Ground-Truth evaluation/plots.
- `--config path.yaml` overrides `config/default.yaml` (ORB/matching/PnP
  thresholds, EKF measurement-noise parameters, init window duration).

Run the test suite (includes integration tests against the real dataset, which
must be present at `mav0/` relative to the repo root — these are skipped
otherwise):

```bash
pytest tests/ -q
```

## 4. Folder Structure

```
vio/
  geometry_utils.py        SO(3)/SE(3)/quaternion primitives, Umeyama alignment
  dataset_reader.py        DatasetReader
  frame_state.py           FrameState
  stereo_vo.py              StereoVisualOdometry
  imu_propagation.py        IMUPropagation
  kalman_fusion.py           KalmanFusion (ESKF)
  trajectory_viewer.py       TrajectoryViewer (matplotlib GUI + camera panel)
  trajectory_evaluator.py    TrajectoryEvaluator
config/default.yaml         thresholds / noise parameters
scripts/run_vio.py           CLI entrypoint
tests/                       unit + real-data integration tests
results/                     generated CSVs + evaluation plots (gitignored contents)
```

## 5. Classes

- **`DatasetReader`** — parses `cam0/cam1/imu0` calibration (intrinsics,
  distortion, `T_BS` extrinsics) and `data.csv` indices; `iter_frames()` yields
  event-driven synchronized `(image pair, IMU batch)` per camera frame (IMU
  samples strictly after the previous frame up to and including the current
  frame's timestamp). `load_ground_truth()` is a separate method, used only by
  evaluation/visualization code.
- **`FrameState`** — per-frame record: id, timestamp, the three estimated poses,
  tracking status, ORB match / PnP inlier counts, whether a visual update was
  applied.
- **`StereoVisualOdometry`** — ORB + Hamming stereo matching → triangulation →
  frame-to-frame ORB matching → `solvePnPRansac` → incremental camera motion.
- **`IMUPropagation`** — strapdown mechanization (gravity-aligned
  initialization + IMU-only integration), and the single shared
  `propagate_nominal_state` function reused by `KalmanFusion`'s prediction step.
- **`KalmanFusion`** — the error-state EKF (see §7).
- **`TrajectoryEvaluator`** — single rigid (no-scale) SE(3) alignment to Ground
  Truth, ATE/RPE/running-RMSE, and all evaluation plots.
- **`TrajectoryViewer`** — single-window matplotlib GUI replay of the stored
  run: growing 3D trajectories, camera frustum, Play/Step/Restart/speed,
  per-trajectory visibility checkboxes, a status panel, and a synchronized
  camera-image panel (ORB keypoints overlaid) in the same window. An
  earlier version used Open3D's GUI module with a separate `cv2` window for
  the camera panel; both were replaced after Open3D's GUI/Filament
  rendering stack proved incompatible with this environment (a bare,
  minimal Open3D GUI window with no application logic also flashed/didn't
  respond to clicks), isolating the problem to that library/environment
  pairing rather than anything application-specific. matplotlib's native
  backend does not hit this.

## 6. Coordinate Frames & Conventions

- Rotations `R` are body→world (`R_wb`); quaternions `[w,x,y,z]` represent the
  same rotation. 4×4 poses `T` map body-frame points into the world frame.
- Each sensor's `T_BS` (from `sensor.yaml`) maps that sensor's frame into the
  shared **body frame** (= IMU frame in this dataset, since `imu0`'s `T_BS` is
  identity). `T_cam1_cam0 = inv(T_BS_cam1) @ T_BS_cam0`.
- **Stereo rectification frame**: `StereoVisualOdometry` computes its stereo
  rectification once at construction (`cv2.stereoRectify`) and operates
  entirely in the resulting *rectified cam0* frame internally (a fixed, valid
  rigid frame for the whole run). Converting a rectified-cam0 pose to the body
  frame uses the one-time extrinsic `T_B_C0r = T_BS_cam0 @ [R0ᵀ | 0]`
  (`StereoVisualOdometry.T_body_to_rectified_cam0`), where `R0` is the
  rectification rotation OpenCV returns for cam0.
- **World-frame alignment (vision ↔ IMU/fusion)**: the vision-only trajectory's
  world frame (origin/orientation = the first camera pose) and the IMU/fusion
  world frame (gravity-aligned, yaw fixed by convention — see §8) are two
  *different* rigid frames related by an unknown constant transform. Feeding
  raw vision poses into the EKF without correcting for this presents the
  filter with a large, systematic (non-noise) residual every update, which it
  can only "explain" by corrupting the bias states — this was observed
  empirically (accelerometer bias diverging past 10 m/s² within a few seconds)
  before the fix. **Fix**: the first time VO succeeds, `run_vio.py` anchors the
  vision world frame to the fusion filter's own gravity+gyro pose estimate at
  that same instant (pure dead reckoning over a fraction of a second — not
  Ground Truth) via a one-time rigid transform `T_align`, applied to every
  vision pose from then on, both as the EKF measurement and as the displayed
  vision-only pose. This keeps "world frame W" single and consistent, per the
  assignment's requirement to represent all poses consistently.
- **Evaluation frame**: `TrajectoryEvaluator`/viewer additionally apply a
  single rigid, no-scale Umeyama alignment of each trajectory to Ground Truth,
  strictly for display/metrics (never fed back into estimation).

## 7. ORB / Hamming Matching Strategy & Thresholds

(`config/default.yaml`, `StereoVisualOdometry`)

- ORB (`cv2.ORB_create`, 2000 features/image) on rectified left/right images.
- **Stereo (left-right) matching**: Hamming-distance kNN (k=2) + Lowe ratio
  test (0.75) + mutual cross-check (keep only matches that are each other's
  best match in both directions) + a rectified-epipolar geometric check
  (`|y_L - y_R| ≤ 2 px`) + a disparity-range check (`1 ≤ x_L - x_R ≤ 128 px`,
  rejecting points at effective infinity or implausibly close). Surviving
  matches are triangulated (`cv2.triangulatePoints`) to metric-scale 3D points
  using the known stereo baseline (recovered from the rectified projection
  matrices: ≈ 0.11 m, matching the EuRoC V1 stereo rig).
- **Frame-to-frame matching**: the same Hamming kNN + ratio test + cross-check
  pipeline, between the previous frame's (triangulated) left keypoints and the
  current frame's left keypoints, producing 3D(prev)↔2D(current)
  correspondences for PnP.
- **PnP**: `cv2.solvePnPRansac` (2 px reprojection threshold, 0.999 confidence,
  200 iterations), accepted only with ≥ 15 inliers. Rejected/low-inlier frames
  are marked `tracking_status = "vision_failed"` and contribute no visual
  update that step (pure IMU propagation continues).
- These thresholds were chosen as standard, conservative defaults for
  ORB/Hamming VO (0.75 ratio is the widely-used Lowe default; 2 px reprojection
  error matches typical sub-pixel keypoint localization noise) and validated
  empirically: on `V1_01_easy`, the pipeline achieves ~800+ stereo matches/frame
  and a ~97% PnP inlier ratio on well-textured indoor frames.

## 8. IMU Prediction & Fusion — Equations (course-material-based)

Extracted directly from the instructor's own lecture slides
(`IMU_Full_94_Slides`, `Kalman_Filter_IMU_Prediction_Click_Reveal_EN`,
`EKF_Full_101_Slides`), which derive exactly this design as the "real 3-D VIO"
extension of the course's toy `[p,v]` Kalman filter: a 16-entry nominal state
with a 15-D minimal error-state — i.e. a standard **error-state EKF (ESKF)**.

**Nominal state** (`IMUPropagation.NominalState` / `KalmanFusion.state`):
`x = [p (3), v (3), q (4, w-x-y-z), b_a (3), b_g (3)]` — position, velocity,
body→world orientation, accelerometer bias, gyroscope bias.

**Error-state** (`KalmanFusion.P`, 15×15, block order
`[δp, δv, δθ, δb_a, δb_g]`).

**Strapdown prediction** (IMU as a control input — "Method B" in the slides;
shared by `IMUPropagation` and `KalmanFusion.predict`):
```
a_world_k = R_k · (f_meas_k − b_a) + g_w          g_w = [0, 0, −9.81]ᵀ
v_{k+1}   = v_k + a_world_k · dt
p_{k+1}   = p_k + v_k · dt + ½ · a_world_k · dt²
R_{k+1}   = R_k · Exp((ω_meas_k − b_g) · dt)
```
Biases are held constant by the nominal transition itself (random-walk model —
only the EKF update changes them).

**Error-state transition** `F` (15×15, first-order discretization
`F = I + dt·A`, standard ESKF linearization, with `â = f_meas − b_a`,
`ŵ = ω_meas − b_g`):
```
A[δp, δv]  = I₃
A[δv, δθ]  = −R·[â]×
A[δv, δb_a] = −R
A[δθ, δθ]  = −[ŵ]×
A[δθ, δb_g] = −I₃
```
**Process noise `Q`** (15×15, block-diagonal), built directly from
`imu0/sensor.yaml`'s noise densities (`σ_g`=gyro noise density, `σ_a`=accel
noise density, `σ_bg`=gyro random walk, `σ_ba`=accel random walk):
```
Q[δv,δv]   = σ_a²  · dt · I₃
Q[δθ,δθ]   = σ_g²  · dt · I₃
Q[δb_a,δb_a] = σ_ba² · dt · I₃
Q[δb_g,δb_g] = σ_bg² · dt · I₃
```
(the `δp` block is left at zero — position error isn't directly driven by
white noise at first order, only indirectly through `F·P·Fᵀ`; a standard,
documented simplification, explicitly allowed by the assignment §2: "a
simplified fusion model is acceptable if its assumptions and limitations are
documented").

**Measurement update** — the course slides explicitly sanction "PnP pose ...
constraints" as the camera measurement (`IMU_Full_94_Slides`, slide 59); we
feed the stereo-VO's PnP-derived, frame-aligned world pose `(p_meas, q_meas)`
directly:
```
y  = [ p_meas − p ;  Log(Rᵀ · R_meas) ]              (6,)   innovation
H  = [[ I₃  0  0  0  0 ],
      [ 0   0  I₃ 0  0 ]]                              (6×15)
S  = H P Hᵀ + R_meas
K  = P Hᵀ S⁻¹
x  ← x ⊕ (K y)        (p+=δp, v+=δv, q←q⊗Exp(δθ), b_a+=δb_a, b_g+=δb_g)
P  = (I−KH) P (I−KH)ᵀ + K R_meas Kᵀ        (Joseph form, as the slides prefer
                                             for numerical stability/symmetry)
```
This is exactly the six-step EKF cycle the slides name (predict state →
predict covariance → predict measurement → residual+S → gain+correct →
correct covariance).

**Measurement noise `R_meas`** (6×6, diagonal): base values
`σ_p = 0.05 m`, `σ_θ = 0.05 rad` (config), inflated by
`1 / min(1, num_pnp_inliers / 50)` — a documented heuristic down-weighting
lower-confidence PnP solutions (fewer inliers ⇒ larger `R_meas` ⇒ smaller
Kalman gain ⇒ less trust placed in that update).

## 9. Initialization (no Ground Truth)

From a 2 s stationary lead-in window (`DatasetReader.get_initial_static_imu`):
- **Gyro bias** `b_g0`: the **median** (not mean) of the static gyro readings.
  This dataset's log has a brief handling transient (~0.75 s in) even during
  the nominally-stationary window; a median is robust to that outlier while a
  mean is not (verified empirically — see `tests/test_dataset_reader.py`).
- **Initial roll/pitch**: the rotation aligning the (median) measured
  accelerometer direction to world "up" (`geometry_utils.
  rotation_from_two_vectors`).
- **Initial yaw**: fixed by convention (the minimal-rotation choice above has
  no extra twist about the up-axis). **Yaw is not observable from gravity
  alone** — stated explicitly in the course slides — and is never corrected
  using Ground Truth; it is only ever (indirectly) constrained by gyro
  integration and, in `KalmanFusion`, by the vision measurement.
- **Accelerometer bias**: initialized to zero (a single static pose cannot
  separate a true accel bias from a small gravity-direction misalignment);
  left for the EKF's visual updates to correct. `IMUPropagation` itself never
  receives updates, so its own `b_a` never improves past zero — a known,
  intentional source of the IMU-only trajectory's drift.
- **Initial covariance `P₀`**: small for `δp`/`δv`/roll/pitch, deliberately
  large for yaw (`P₀[δθ_z] = 1.0 rad²`, reflecting the unobservability above),
  moderate for `b_a` (genuinely unsure), small for `b_g` (estimated from data).

## 10. Limitations / Simplifications (documented, per assignment §2)

- Frame-to-frame VO (re-triangulates fresh stereo landmarks every frame; no
  persistent map, no keyframing, no loop closure, no bundle adjustment).
- First-order (Euler) discretization of the ESKF's continuous-time dynamics,
  rather than a closed-form Van Loan discretization.
- Diagonal, block-structured `Q`/`R` with no cross-axis correlation.
- No ESKF "reset Jacobian" correction after injecting the error state (the
  standard `δx ← 0` reset is applied without additionally warping `P` by the
  small reset Jacobian some stricter ESKF derivations use) — a minor,
  documented simplification.
- Measurement-noise inflation by inlier count is a heuristic, not a
  statistically derived covariance from the PnP solve's actual Hessian/
  reprojection residuals.
- IMU-only and (early in a run) Vision-only trajectories are expected, by
  design, to drift/misbehave over long horizons — this is the whole point of
  comparison, not a bug.
- **`orientation_rmse_deg` in `evaluation_summary.json` is large (~60-103°)
  and, taken alone, looks alarming — it is not a bug, and here is why.**
  Initial yaw is unobservable from gravity alone (§9), so every trajectory's
  world-frame heading starts offset from Ground Truth's own (equally
  arbitrary) heading convention by some essentially random amount — on
  `V1_01_easy` with this pipeline, that offset happens to be ~171.5°
  (verified to be a rotation almost exactly about the vertical/gravity axis,
  i.e. pure yaw, not a roll/pitch bug). The single rigid Umeyama alignment
  used for the summary metrics is fit from *positions only* (per the
  assignment's no-scale-fitting SE(3) alignment), so it cannot undo a
  *time-varying* orientation bias, and `orientation_rmse_deg` — RMS'd over
  the whole aligned run — ends up dominated by this unavoidable initial
  offset rather than reflecting how well the estimator is actually tracking
  orientation.
  What matters instead is whether that initial offset shrinks as evidence
  accumulates, which `results/orientation_error_raw.png` shows directly
  (raw, pre-alignment orientation error vs. time, all three trajectories):
  IMU-only's error stays flat (~171° → ~176°, as expected — no visual
  correction, so the arbitrary initial yaw never gets fixed), while
  **Fusion's error shrinks from the same ~171.5° initial offset down to
  ~7° by the end of the run**, and Vision-only similarly converges
  (~129° → ~38°). This is exactly the intended behavior of the EKF's
  orientation correction: it starts from the same ambiguous initial heading
  as IMU-only, and corrects it using only causal visual measurements (never
  Ground Truth). The per-trajectory `orientation_error_raw_initial_deg` /
  `orientation_error_raw_final_deg` fields in `evaluation_summary.json`
  record the same before/after numbers.

## 11. Outputs

- `results/trajectory_{imu_only,vision_only,fusion}.csv` — per-frame pose
  (position + quaternion) and tracking diagnostics.
- `results/trajectories_3d.png`, `results/trajectories_xy_topdown.png` —
  GT-aligned 3D and top-down views of all four trajectories (full scale,
  showing IMU-only's drift magnitude). `*_zoom.png` variants exclude IMU-only
  from the axis scaling, for a legible vision/fusion/GT comparison.
- `results/error_{imu_only,vision_only,fusion}.png` — per-axis error, |error|,
  and running RMSE vs. time.
- `results/orientation_error_raw.png` — raw (pre-alignment) orientation error
  vs. Ground Truth over time, all three trajectories on one plot; see §10 for
  why this (not the single `orientation_rmse_deg` number) is the right way to
  read orientation accuracy here.
- `results/evaluation_summary.json` — ATE RMSE, orientation RMSE, RPE
  (10-frame baseline), successful-frame rate, and raw initial/final
  orientation error (§10), per trajectory.
