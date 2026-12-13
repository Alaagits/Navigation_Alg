import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from vio.kalman_fusion import KalmanFusion
from vio.imu_propagation import NominalState, IMUPropagation
from vio.geometry_utils import quat_to_rot
from vio.dataset_reader import IMUCalib


def _dummy_imu_calib():
    return IMUCalib(
        T_BS=np.eye(4), rate_hz=200.0,
        gyro_noise_density=1.7e-4, gyro_random_walk=1.9e-5,
        accel_noise_density=2.0e-3, accel_random_walk=3.0e-3,
    )


def _initial_state():
    return NominalState(
        p=np.zeros(3), v=np.zeros(3), q=np.array([1.0, 0.0, 0.0, 0.0]),
        ba=np.zeros(3), bg=np.zeros(3),
    )


def test_predict_matches_imu_propagation_bit_for_bit():
    rng = np.random.default_rng(42)
    kf = KalmanFusion(_dummy_imu_calib())
    kf.initialize(_initial_state())

    imu_prop = IMUPropagation()
    ref_state = _initial_state()

    for _ in range(200):
        gyro = rng.normal(scale=0.05, size=3)
        accel = np.array([0.0, 0.0, 9.81]) + rng.normal(scale=0.1, size=3)
        dt = 0.005
        kf.predict(gyro, accel, dt)
        ref_state = imu_prop.propagate(ref_state, gyro, accel, dt)

    assert np.allclose(kf.state.p, ref_state.p, atol=1e-12)
    assert np.allclose(kf.state.v, ref_state.v, atol=1e-12)
    assert np.allclose(kf.state.q, ref_state.q, atol=1e-12)
    # Covariance must stay symmetric and positive-semidefinite through many predicts.
    assert np.allclose(kf.P, kf.P.T, atol=1e-10)
    eigvals = np.linalg.eigvalsh(kf.P)
    assert np.all(eigvals > -1e-9)


def test_update_toy_example_equal_weighting():
    # With P's position block exactly equal to the measurement noise's
    # position block, and no cross-correlation (diagonal P), the Kalman
    # gain for position reduces to the textbook K = P/(P+R) = 0.5*I, so the
    # corrected position should land exactly halfway between the prior (0)
    # and the measurement.
    kf = KalmanFusion(_dummy_imu_calib(), meas_sigma_p=0.1, meas_sigma_theta=0.1,
                       reference_inlier_count=50)
    kf.initialize(_initial_state())
    kf.P = np.eye(15) * (0.1 ** 2)  # matches meas_sigma_p^2 / meas_sigma_theta^2 exactly

    p_meas = np.array([2.0, -1.0, 0.5])
    q_meas = np.array([1.0, 0.0, 0.0, 0.0])  # same orientation as nominal -> zero theta residual
    kf.update(p_meas, q_meas, num_inliers=50)  # num_inliers == reference -> confidence=1, no inflation

    assert np.allclose(kf.state.p, 0.5 * p_meas, atol=1e-9)
    assert np.allclose(quat_to_rot(kf.state.q), np.eye(3), atol=1e-9)
    # Covariance should shrink (less uncertain) after an update.
    assert np.trace(kf.P) < np.trace(np.eye(15) * (0.1 ** 2))
    assert np.allclose(kf.P, kf.P.T, atol=1e-9)


def test_update_with_fewer_inliers_is_less_confident():
    # Same measurement, but with inlier count far below the reference count
    # -> R is inflated -> the state should move LESS toward the measurement
    # than the equal-weighting case above (lower trust in a shakier VO pose).
    kf = KalmanFusion(_dummy_imu_calib(), meas_sigma_p=0.1, meas_sigma_theta=0.1,
                       reference_inlier_count=50)
    kf.initialize(_initial_state())
    kf.P = np.eye(15) * (0.1 ** 2)

    p_meas = np.array([2.0, -1.0, 0.5])
    q_meas = np.array([1.0, 0.0, 0.0, 0.0])
    kf.update(p_meas, q_meas, num_inliers=5)  # well below reference_inlier_count

    assert np.linalg.norm(kf.state.p) < np.linalg.norm(0.5 * p_meas)
