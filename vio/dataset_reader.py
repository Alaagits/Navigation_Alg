"""
DatasetReader: loads an EuRoC-MAV-format visual-inertial sequence
(cam0/cam1/imu0/state_groundtruth_estimate0 under a `mav0/`-style root) and
exposes synchronized, event-driven access to images and IMU samples.

Coordinate frames (documented here, referenced from README.md):
  - Each sensor's `sensor.yaml` gives T_BS: a 4x4 transform from that sensor's
    frame into the robot BODY frame (same convention as the IMU frame; the
    IMU extrinsic T_BS is identity in this dataset, i.e. body == IMU frame).
  - T_cam1_cam0 (computed here) maps a point in the cam0 frame into the cam1
    frame: T_cam1_cam0 = inv(T_BS_cam1) @ T_BS_cam0.
  - Ground Truth position/orientation are already expressed for the BODY
    frame in a fixed vicon-room world frame.
  - Physical units: IMU gyro in rad/s, accel in m/s^2; positions in meters;
    timestamps in the source data are integer nanoseconds; this reader also
    exposes a `t_rel_s` (float seconds, relative to the dataset's first
    sensor sample) for convenience in integration and plotting.

Ground truth is intentionally only reachable via `load_ground_truth()`,
kept separate from the synchronized frame iterator used by the estimators,
so that estimator code (StereoVisualOdometry, IMUPropagation, KalmanFusion)
has no import-time access to it -- only `TrajectoryEvaluator` and the
visualization code should call `load_ground_truth()`.
"""
from dataclasses import dataclass, field
from pathlib import Path
import csv

import numpy as np
import yaml

from vio.geometry_utils import se3_inverse, se3_compose


@dataclass
class CameraCalib:
    K: np.ndarray
    dist_coeffs: np.ndarray
    resolution: tuple
    T_BS: np.ndarray
    rate_hz: float


@dataclass
class IMUCalib:
    T_BS: np.ndarray
    rate_hz: float
    gyro_noise_density: float
    gyro_random_walk: float
    accel_noise_density: float
    accel_random_walk: float


@dataclass
class FrameSync:
    frame_id: int
    t_ns: int
    t_rel_s: float
    left_path: str
    right_path: str
    # imu_batch columns: [t_rel_s, wx, wy, wz, ax, ay, az], rows sorted by time.
    # Contains exactly the IMU samples with prev_frame_t_ns < t <= this t_ns
    # (or t <= this t_ns for the very first frame).
    imu_batch: np.ndarray = field(repr=False)


def _parse_T_BS(sensor_yaml):
    data = sensor_yaml["T_BS"]["data"]
    return np.array(data, dtype=float).reshape(4, 4)


def _load_camera_calib(sensor_yaml_path):
    with open(sensor_yaml_path, "r") as f:
        y = yaml.safe_load(f)
    fu, fv, cu, cv = y["intrinsics"]
    K = np.array([[fu, 0.0, cu], [0.0, fv, cv], [0.0, 0.0, 1.0]])
    dist = np.array(y["distortion_coefficients"], dtype=float)
    return CameraCalib(
        K=K,
        dist_coeffs=dist,
        resolution=tuple(y["resolution"]),
        T_BS=_parse_T_BS(y),
        rate_hz=float(y["rate_hz"]),
    )


def _load_imu_calib(sensor_yaml_path):
    with open(sensor_yaml_path, "r") as f:
        y = yaml.safe_load(f)
    return IMUCalib(
        T_BS=_parse_T_BS(y),
        rate_hz=float(y["rate_hz"]),
        gyro_noise_density=float(y["gyroscope_noise_density"]),
        gyro_random_walk=float(y["gyroscope_random_walk"]),
        accel_noise_density=float(y["accelerometer_noise_density"]),
        accel_random_walk=float(y["accelerometer_random_walk"]),
    )


def _load_image_index(csv_path):
    """Returns (timestamps_ns sorted ascending int64 array, filenames list)."""
    timestamps = []
    filenames = []
    with open(csv_path, "r") as f:
        reader = csv.reader(f)
        for row in reader:
            if not row or row[0].startswith("#"):
                continue
            timestamps.append(int(row[0]))
            filenames.append(row[1])
    order = np.argsort(timestamps)
    timestamps = np.array(timestamps, dtype=np.int64)[order]
    filenames = [filenames[i] for i in order]
    return timestamps, filenames


def _load_imu_csv(csv_path):
    """Returns Nx7 float array: [t_ns, wx, wy, wz, ax, ay, az], sorted by time."""
    rows = []
    with open(csv_path, "r") as f:
        reader = csv.reader(f)
        for row in reader:
            if not row or row[0].startswith("#"):
                continue
            rows.append([float(x) for x in row])
    arr = np.array(rows, dtype=float)
    order = np.argsort(arr[:, 0])
    return arr[order]


class DatasetReader:
    def __init__(self, root):
        self.root = Path(root)
        if not self.root.exists():
            raise FileNotFoundError(f"Dataset root does not exist: {self.root}")

        self.cam0_calib = _load_camera_calib(self.root / "cam0" / "sensor.yaml")
        self.cam1_calib = _load_camera_calib(self.root / "cam1" / "sensor.yaml")
        self.imu_calib = _load_imu_calib(self.root / "imu0" / "sensor.yaml")

        # cam0 frame -> cam1 frame (both via the shared body frame).
        self.T_cam1_cam0 = se3_compose(se3_inverse(self.cam1_calib.T_BS), self.cam0_calib.T_BS)
        # cam0 frame -> body frame, for reporting trajectories in the body frame.
        self.T_B_cam0 = self.cam0_calib.T_BS

        self._cam0_ts, self._cam0_files = _load_image_index(self.root / "cam0" / "data.csv")
        self._cam1_ts, self._cam1_files = _load_image_index(self.root / "cam1" / "data.csv")
        self._cam1_lookup = dict(zip(self._cam1_ts.tolist(), self._cam1_files))

        self._imu = _load_imu_csv(self.root / "imu0" / "data.csv")  # [t_ns, wx,wy,wz,ax,ay,az]

        self.t0_ns = int(min(self._cam0_ts[0], self._imu[0, 0]))

    # ---- stereo/image/IMU access (used by the estimators) ----

    @property
    def num_frames(self):
        return len(self._cam0_ts)

    def _match_cam1(self, t_ns, tol_ns=1_000_000):
        """Find the cam1 filename for a given cam0 timestamp (EuRoC streams
        are hardware-synchronized, so an exact match is expected; a small
        tolerance guards against any off-by-one-sample edge cases)."""
        if t_ns in self._cam1_lookup:
            return self._cam1_lookup[t_ns]
        idx = np.searchsorted(self._cam1_ts, t_ns)
        candidates = [i for i in (idx - 1, idx) if 0 <= i < len(self._cam1_ts)]
        best = min(candidates, key=lambda i: abs(int(self._cam1_ts[i]) - t_ns))
        if abs(int(self._cam1_ts[best]) - t_ns) > tol_ns:
            raise ValueError(f"No cam1 frame within tolerance for cam0 t={t_ns}")
        return self._cam1_files[best]

    def iter_frames(self, max_frames=None):
        """Yields FrameSync objects in increasing timestamp order, with each
        frame's imu_batch containing exactly the IMU samples strictly after
        the previous frame's timestamp and up to (inclusive) this frame's
        timestamp -- the event-driven sync the assignment requires."""
        prev_t_ns = None
        n = self.num_frames if max_frames is None else min(max_frames, self.num_frames)
        imu_t = self._imu[:, 0]
        for i in range(n):
            t_ns = int(self._cam0_ts[i])
            left_file = self._cam0_files[i]
            right_file = self._match_cam1(t_ns)

            if prev_t_ns is None:
                mask = imu_t <= t_ns
            else:
                mask = (imu_t > prev_t_ns) & (imu_t <= t_ns)
            batch_raw = self._imu[mask]
            imu_batch = np.empty((batch_raw.shape[0], 7))
            imu_batch[:, 0] = (batch_raw[:, 0] - self.t0_ns) * 1e-9
            imu_batch[:, 1:] = batch_raw[:, 1:]

            yield FrameSync(
                frame_id=i,
                t_ns=t_ns,
                t_rel_s=(t_ns - self.t0_ns) * 1e-9,
                left_path=str(self.root / "cam0" / "data" / left_file),
                right_path=str(self.root / "cam1" / "data" / right_file),
                imu_batch=imu_batch,
            )
            prev_t_ns = t_ns

    def get_initial_static_imu(self, duration_s=2.0):
        """IMU samples in the first `duration_s` seconds of the sequence,
        used to initialize gyro bias and the gravity-aligned roll/pitch
        (the MAV starts stationary in this sequence)."""
        imu_t = self._imu[:, 0]
        cutoff = self._imu[0, 0] + duration_s * 1e9
        mask = imu_t <= cutoff
        batch_raw = self._imu[mask]
        imu_batch = np.empty((batch_raw.shape[0], 7))
        imu_batch[:, 0] = (batch_raw[:, 0] - self.t0_ns) * 1e-9
        imu_batch[:, 1:] = batch_raw[:, 1:]
        return imu_batch

    # ---- ground truth (evaluation/visualization only) ----

    def load_ground_truth(self):
        """Returns Nx8 array: [t_rel_s, px,py,pz, qw,qx,qy,qz]. Must only be
        called from evaluation/visualization code, never from the
        estimators (StereoVisualOdometry / IMUPropagation / KalmanFusion)."""
        gt_path = self.root / "state_groundtruth_estimate0" / "data.csv"
        rows = []
        with open(gt_path, "r") as f:
            reader = csv.reader(f)
            for row in reader:
                if not row or row[0].startswith("#"):
                    continue
                rows.append([float(x) for x in row[:8]])
        arr = np.array(rows, dtype=float)
        arr = arr[np.argsort(arr[:, 0])]
        out = np.empty_like(arr)
        out[:, 0] = (arr[:, 0] - self.t0_ns) * 1e-9
        out[:, 1:] = arr[:, 1:8]
        return out
