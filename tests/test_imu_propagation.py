import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest

from vio.dataset_reader import DatasetReader
from vio.imu_propagation import IMUPropagation, NominalState, propagate_nominal_state
from vio.geometry_utils import quat_to_rot

DATA_ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "mav0")


def test_stationary_zero_bias_level_pose_stays_at_rest():
    # If the body is level (q=identity) and the accelerometer reads exactly
    # [0,0,g] (i.e. measures the upward reaction to gravity with zero bias),
    # a_world should cancel gravity exactly and velocity/position must not
    # drift.
    state = NominalState(
        p=np.zeros(3), v=np.zeros(3), q=np.array([1.0, 0.0, 0.0, 0.0]),
        ba=np.zeros(3), bg=np.zeros(3),
    )
    accel_reading = np.array([0.0, 0.0, 9.81])
    gyro_reading = np.zeros(3)
    for _ in range(100):
        state = propagate_nominal_state(state, gyro_reading, accel_reading, dt=0.005)
    assert np.allclose(state.v, 0.0, atol=1e-9)
    assert np.allclose(state.p, 0.0, atol=1e-9)
    assert np.allclose(quat_to_rot(state.q), np.eye(3), atol=1e-9)


def test_pure_gyro_rotation_matches_exp_so3():
    from vio.geometry_utils import exp_so3
    state = NominalState(
        p=np.zeros(3), v=np.zeros(3), q=np.array([1.0, 0.0, 0.0, 0.0]),
        ba=np.zeros(3), bg=np.zeros(3),
    )
    omega = np.array([0.0, 0.0, 0.5])  # rad/s about z
    accel_reading = np.array([0.0, 0.0, 9.81])  # keep it "stationary" so p,v don't blow up
    dt = 0.01
    n_steps = 50
    for _ in range(n_steps):
        state = propagate_nominal_state(state, omega, accel_reading, dt)
    R_expected = exp_so3(omega * dt * n_steps)
    assert np.allclose(quat_to_rot(state.q), R_expected, atol=1e-6)


def test_accel_bias_not_corrected_without_update():
    # Nominal propagation must hold biases constant (only the EKF update
    # step is allowed to change them).
    state = NominalState(
        p=np.zeros(3), v=np.zeros(3), q=np.array([1.0, 0.0, 0.0, 0.0]),
        ba=np.array([0.1, 0.0, 0.0]), bg=np.array([0.0, 0.01, 0.0]),
    )
    state2 = propagate_nominal_state(state, np.zeros(3), np.array([0, 0, 9.81]), dt=0.01)
    assert np.allclose(state2.ba, state.ba)
    assert np.allclose(state2.bg, state.bg)


@pytest.fixture(scope="module")
def reader():
    if not os.path.isdir(DATA_ROOT):
        pytest.skip("mav0 dataset not present")
    return DatasetReader(DATA_ROOT)


def test_initialize_from_static_levels_against_measured_gravity(reader):
    imu_prop = IMUPropagation()
    static_batch = reader.get_initial_static_imu(duration_s=2.0)
    state0 = imu_prop.initialize_from_static(static_batch)

    R0 = quat_to_rot(state0.q)
    accel_dir = np.median(static_batch[:, 4:7], axis=0)
    accel_dir_unit = accel_dir / np.linalg.norm(accel_dir)
    # R0 must map the measured (median) gravity-reaction direction to world up.
    assert np.allclose(R0 @ accel_dir_unit, np.array([0.0, 0.0, 1.0]), atol=1e-6)

    # Gravity-compensated acceleration at this initial orientation, using
    # the median static reading, should be near zero (sanity-check of sign
    # conventions against real sensor data, not just synthetic numbers).
    a_world = R0 @ (accel_dir - state0.ba) + imu_prop.gravity
    assert np.linalg.norm(a_world) < 0.3  # m/s^2, allows for residual noise/bias


def test_imu_only_short_horizon_stays_near_ground_truth(reader):
    # Over a short horizon right after initialization, IMU-only dead
    # reckoning should still roughly track Ground Truth (large drift is
    # expected over the full sequence -- that's the whole point of fusion --
    # but a gross sign/unit/frame bug would show up within a few seconds).
    imu_prop = IMUPropagation()
    static_batch = reader.get_initial_static_imu(duration_s=2.0)
    state0 = imu_prop.initialize_from_static(static_batch)
    t0 = static_batch[-1, 0]

    frames = list(reader.iter_frames(max_frames=100))  # ~5 s of data
    history = imu_prop.integrate_sequence(frames, state0, t0)

    gt = reader.load_ground_truth()
    t_end = history[-1][0]
    gt_idx = np.argmin(np.abs(gt[:, 0] - t_end))
    gt_pos_end = gt[gt_idx, 1:4]
    gt_pos_start = gt[np.argmin(np.abs(gt[:, 0] - t0)), 1:4]
    gt_displacement = np.linalg.norm(gt_pos_end - gt_pos_start)

    est_pos_end = history[-1][1].p
    est_displacement = np.linalg.norm(est_pos_end)

    # The rig barely moves in the first ~5s of V1_01 (still near-stationary),
    # so both displacements should be small (well under a meter), not the
    # tens/hundreds of meters a sign or unit bug would produce.
    assert gt_displacement < 1.0
    assert est_displacement < 2.0
