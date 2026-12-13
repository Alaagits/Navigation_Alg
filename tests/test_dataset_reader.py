import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest

from vio.dataset_reader import DatasetReader

DATA_ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "mav0")


@pytest.fixture(scope="module")
def reader():
    if not os.path.isdir(DATA_ROOT):
        pytest.skip("mav0 dataset not present")
    return DatasetReader(DATA_ROOT)


def test_calibration_parses(reader):
    assert reader.cam0_calib.K.shape == (3, 3)
    assert reader.cam0_calib.K[0, 0] == pytest.approx(458.654, rel=1e-6)
    assert reader.cam1_calib.K[0, 0] == pytest.approx(457.587, rel=1e-6)
    assert reader.imu_calib.gyro_noise_density > 0
    assert reader.imu_calib.accel_noise_density > 0
    assert reader.cam0_calib.T_BS.shape == (4, 4)


def test_stereo_baseline_is_reasonable(reader):
    # EuRoC V1 stereo baseline is ~0.11 m along the cam x-axis.
    t = reader.T_cam1_cam0[:3, 3]
    baseline = np.linalg.norm(t)
    assert 0.08 < baseline < 0.15


def test_num_frames_matches_image_count(reader):
    assert reader.num_frames > 2000  # V1_01_easy has 2912 cam0 images


def test_iter_frames_event_driven_sync(reader):
    frames = list(reader.iter_frames(max_frames=20))
    assert len(frames) == 20
    prev_t_ns = None
    for fr in frames:
        assert os.path.isfile(fr.left_path)
        assert os.path.isfile(fr.right_path)
        if prev_t_ns is not None and fr.imu_batch.shape[0] > 0:
            # all imu samples strictly after previous frame's time
            imu_t_ns_est = fr.imu_batch[:, 0] * 1e9 + reader.t0_ns
            assert np.all(imu_t_ns_est > prev_t_ns - 1.0)  # ns-scale float slack
            assert np.all(imu_t_ns_est <= fr.t_ns + 1.0)
        prev_t_ns = fr.t_ns
    # timestamps strictly increasing
    ts = [fr.t_ns for fr in frames]
    assert all(b > a for a, b in zip(ts, ts[1:]))


def test_initial_static_imu_window(reader):
    batch = reader.get_initial_static_imu(duration_s=2.0)
    assert batch.shape[0] > 100  # 200 Hz IMU -> ~400 samples in 2s
    assert batch.shape[1] == 7
    # Roughly stationary: gyro readings should be near-constant (dominated by
    # bias), even though the raw bias magnitude itself need not be near zero.
    # Use median absolute deviation rather than std: this real sequence has a
    # brief handling transient (a jolt) a fraction of a second in, which a
    # robust statistic should shrug off while a plain std would not.
    gyro_norm = np.linalg.norm(batch[:, 1:4], axis=1)
    median = np.median(gyro_norm)
    mad = np.median(np.abs(gyro_norm - median))
    assert mad < 0.02


def test_ground_truth_loads_and_is_separate_call(reader):
    gt = reader.load_ground_truth()
    assert gt.shape[1] == 8
    assert gt.shape[0] > 1000
    # quaternion should be roughly unit norm
    qnorms = np.linalg.norm(gt[:10, 4:8], axis=1)
    assert np.allclose(qnorms, 1.0, atol=1e-3)
