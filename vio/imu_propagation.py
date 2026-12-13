"""
IMUPropagation: strapdown IMU mechanization (gyro+accel integration), used
both (a) standalone, to produce the required IMU-only trajectory with no
camera correction, and (b) as the prediction-step nominal-state update
inside KalmanFusion (so there is exactly one implementation of the motion
model, reused by both -- see propagate_nominal_state below).

Equations follow the course slides (IMU_Full_94_Slides, "Method B": IMU
drives the prediction as a control input; Kalman_Filter_IMU_Prediction_Click_
Reveal_EN, slides 27-55):
    a_world_k = R_k @ (f_meas_k - b_a) + g_w            (g_w = [0,0,-9.81])
    v_{k+1}   = v_k + a_world_k * dt
    p_{k+1}   = p_k + v_k * dt + 0.5 * a_world_k * dt^2
    R_{k+1}   = R_k @ Exp((w_meas_k - b_g) * dt)
Biases are held constant by the nominal-state transition itself; they are
only corrected by the EKF's measurement update (KalmanFusion), consistent
with the standard error-state EKF bias-as-random-walk model.
"""
from dataclasses import dataclass, replace

import numpy as np

from vio.geometry_utils import exp_so3, quat_to_rot, rot_to_quat, rotation_from_two_vectors

GRAVITY_MAGNITUDE = 9.81
GRAVITY_WORLD = np.array([0.0, 0.0, -GRAVITY_MAGNITUDE])


@dataclass
class NominalState:
    p: np.ndarray   # (3,) world position
    v: np.ndarray   # (3,) world velocity
    q: np.ndarray   # (4,) [w,x,y,z] body->world orientation
    ba: np.ndarray  # (3,) accelerometer bias
    bg: np.ndarray  # (3,) gyroscope bias

    def copy(self):
        return replace(
            self, p=self.p.copy(), v=self.v.copy(), q=self.q.copy(),
            ba=self.ba.copy(), bg=self.bg.copy(),
        )

    def pose_matrix(self):
        from vio.geometry_utils import make_T
        return make_T(quat_to_rot(self.q), self.p)


def propagate_nominal_state(state: NominalState, gyro, accel, dt, gravity=GRAVITY_WORLD):
    """One strapdown integration step. Pure function: does not mutate `state`."""
    if dt <= 0:
        return state.copy()
    R_k = quat_to_rot(state.q)
    a_world = R_k @ (np.asarray(accel) - state.ba) + gravity

    v_new = state.v + a_world * dt
    p_new = state.p + state.v * dt + 0.5 * a_world * dt * dt
    R_new = R_k @ exp_so3((np.asarray(gyro) - state.bg) * dt)
    q_new = rot_to_quat(R_new)

    return NominalState(p=p_new, v=v_new, q=q_new, ba=state.ba.copy(), bg=state.bg.copy())


class IMUPropagation:
    """Standalone IMU-only integrator (no camera updates whatsoever)."""

    def __init__(self, gravity_magnitude=GRAVITY_MAGNITUDE):
        self.gravity = np.array([0.0, 0.0, -gravity_magnitude])

    def initialize_from_static(self, imu_static_batch):
        """Initializes a NominalState from a stationary lead-in window.

        - Gyro bias: robust (median) average of the static gyro readings.
          Median is used rather than the mean because real IMU logs can
          contain brief handling transients even in a "stationary" window
          (observed in this dataset's first ~0.75s); the median shrugs off
          such outliers while a mean would bake them into the bias estimate.
        - Initial roll/pitch: recovered by aligning the (robust, median)
          measured gravity direction to world "up" -- see
          `rotation_from_two_vectors`.
        - Initial yaw: fixed at the value implied by that minimal rotation
          (equivalently, yaw = 0 by convention). Yaw is NOT observable from
          gravity alone (explicitly stated in the course slides) and cannot
          be recovered without Ground Truth, which the estimator is not
          allowed to read -- this is a documented limitation, not a bug.
        - Accel bias: initialized to zero. A single static pose cannot
          separate a true accelerometer bias from a small gravity-direction
          misalignment; ba is left for the EKF's visual updates to correct
          over time (IMUPropagation itself never receives updates, so its
          own ba estimate never improves past this -- documented drift
          source for the IMU-only trajectory).
        """
        gyro = imu_static_batch[:, 1:4]
        accel = imu_static_batch[:, 4:7]
        bg0 = np.median(gyro, axis=0)
        accel_dir = np.median(accel, axis=0)
        R0 = rotation_from_two_vectors(accel_dir, np.array([0.0, 0.0, 1.0]))
        q0 = rot_to_quat(R0)
        return NominalState(
            p=np.zeros(3), v=np.zeros(3), q=q0,
            ba=np.zeros(3), bg=bg0,
        )

    def propagate(self, state: NominalState, gyro, accel, dt):
        return propagate_nominal_state(state, gyro, accel, dt, self.gravity)

    def integrate_sequence(self, frames, initial_state: NominalState, initial_time_s: float):
        """frames: iterable of FrameSync (as yielded by DatasetReader.iter_
        frames), each carrying its own imu_batch. Integrates every IMU
        sample across every frame in order, ignoring images/vision entirely,
        starting from `initial_state` at `initial_time_s` (typically the
        output of initialize_from_static and the timestamp of that static
        window's last sample). Returns a list of (t_rel_s, NominalState)
        pairs, one per IMU sample processed (so the IMU-only trajectory is
        at full IMU rate, not camera rate)."""
        history = []
        state = initial_state
        last_t = initial_time_s
        for fr in frames:
            for row in fr.imu_batch:
                t, wx, wy, wz, ax, ay, az = row
                dt = t - last_t
                state = self.propagate(state, (wx, wy, wz), (ax, ay, az), dt)
                last_t = t
                history.append((t, state.copy()))
        return history
