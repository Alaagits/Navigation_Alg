"""
KalmanFusion: error-state EKF (ESKF) fusing IMU strapdown prediction with
stereo-VO pose measurements. This is the course-endorsed design extracted
from the instructor's own slides (IMU_Full_94_Slides, slides 65-72): a
16-entry nominal state [p,v,q,ba,bg] with a 15-D minimal error-state
[dp,dv,dtheta,dba,dbg], IMU-driven prediction, and a camera-pose measurement
update -- "use feature reprojection, landmark observations, PnP pose or
relative-pose constraints" (same deck, slide 59). We feed the stereo VO's
PnP-derived world pose in directly as that measurement.

Six-step EKF cycle (names kept consistent with EKF_Full_101_Slides, slide
94's pseudocode and slide 78-80's six-step description):
  1. predict state       -> propagate_nominal_state (IMUPropagation's motion model)
  2. predict covariance   -> P = F P F^T + Q
  3. predict measurement  -> h(x) = (p, q) of the nominal state
  4. residual + S         -> y = z - h(x); S = H P H^T + R
  5. gain + correct state -> K = P H^T S^-1; x += K y
  6. correct covariance   -> Joseph form: P = (I-KH) P (I-KH)^T + K R K^T

Error-state ordering throughout: [dp(0:3), dv(3:6), dtheta(6:9), dba(9:12), dbg(12:15)].

Process noise Q is built directly from imu0/sensor.yaml's noise-density and
random-walk parameters (documented in README.md per the assignment's
requirement to document Q/R and noise assumptions):
  - velocity block driven by accelerometer white noise (sigma_a^2 * dt * I3)
  - theta block driven by gyroscope white noise (sigma_g^2 * dt * I3)
  - ba block driven by accelerometer bias random walk (sigma_ba^2 * dt * I3)
  - bg block driven by gyroscope bias random walk (sigma_bg^2 * dt * I3)
  - position row/col left at zero: position error isn't directly driven by
    white noise, only indirectly (through the F P F^T coupling via the
    dp/dv block of F) -- a standard, documented simplification consistent
    with "a simplified fusion model is acceptable if its assumptions and
    limitations are documented" (assignment, Sec. 2).

Measurement noise R is a simple, documented heuristic: a fixed base
covariance inflated when the VO update that produced this measurement had
fewer PnP inliers (less confident pose estimate) -- see `_measurement_noise`.
"""
import numpy as np

from vio.geometry_utils import skew, quat_to_rot, quat_multiply, quat_from_small_angle, \
    quat_normalize, log_so3, make_T
from vio.imu_propagation import NominalState, propagate_nominal_state, GRAVITY_WORLD


class KalmanFusion:
    def __init__(self, imu_calib, gravity_magnitude=9.81,
                 meas_sigma_p=0.05, meas_sigma_theta=0.05,
                 reference_inlier_count=50):
        self.gravity = np.array([0.0, 0.0, -gravity_magnitude])
        self.sigma_g = imu_calib.gyro_noise_density
        self.sigma_a = imu_calib.accel_noise_density
        self.sigma_bg = imu_calib.gyro_random_walk
        self.sigma_ba = imu_calib.accel_random_walk
        self.meas_sigma_p = meas_sigma_p
        self.meas_sigma_theta = meas_sigma_theta
        self.reference_inlier_count = reference_inlier_count

        self.state: NominalState = None
        self.P = None

    def initialize(self, initial_state: NominalState):
        self.state = initial_state.copy()
        P0 = np.zeros((15, 15))
        P0[0:3, 0:3] = np.diag([1e-4, 1e-4, 1e-4])          # p: known ~exactly (origin)
        P0[3:6, 3:6] = np.diag([1e-3, 1e-3, 1e-3])          # v: known ~exactly (at rest)
        # theta: roll/pitch well-constrained by gravity alignment; yaw is
        # explicitly unobservable from gravity alone (course slides) -> much
        # larger initial uncertainty on the yaw (z) component.
        P0[6:9, 6:9] = np.diag([1e-3, 1e-3, 1.0])
        P0[9:12, 9:12] = np.diag([0.05, 0.05, 0.05]) ** 2   # ba: initialized to 0, genuinely unsure
        P0[12:15, 12:15] = np.diag([1e-4, 1e-4, 1e-4])      # bg: estimated from static window, confident
        self.P = P0

    def _build_F(self, R_k, accel_meas, gyro_meas, dt):
        a_hat = accel_meas - self.state.ba
        w_hat = gyro_meas - self.state.bg
        A = np.zeros((15, 15))
        A[0:3, 3:6] = np.eye(3)
        A[3:6, 6:9] = -R_k @ skew(a_hat)
        A[3:6, 9:12] = -R_k
        A[6:9, 6:9] = -skew(w_hat)
        A[6:9, 12:15] = -np.eye(3)
        return np.eye(15) + dt * A

    def _build_Q(self, dt):
        Q = np.zeros((15, 15))
        Q[3:6, 3:6] = (self.sigma_a ** 2) * dt * np.eye(3)
        Q[6:9, 6:9] = (self.sigma_g ** 2) * dt * np.eye(3)
        Q[9:12, 9:12] = (self.sigma_ba ** 2) * dt * np.eye(3)
        Q[12:15, 12:15] = (self.sigma_bg ** 2) * dt * np.eye(3)
        return Q

    def predict(self, gyro, accel, dt):
        if dt <= 0:
            return
        R_k = quat_to_rot(self.state.q)
        F = self._build_F(R_k, np.asarray(accel), np.asarray(gyro), dt)
        Q = self._build_Q(dt)
        self.P = F @ self.P @ F.T + Q
        self.state = propagate_nominal_state(self.state, gyro, accel, dt, self.gravity)

    def _measurement_noise(self, num_inliers):
        confidence = min(1.0, num_inliers / self.reference_inlier_count) if num_inliers > 0 else 1e-6
        inflate = 1.0 / confidence
        R = np.eye(6)
        R[0:3, 0:3] *= (self.meas_sigma_p ** 2) * inflate
        R[3:6, 3:6] *= (self.meas_sigma_theta ** 2) * inflate
        return R

    def update(self, p_meas, q_meas, num_inliers):
        """p_meas (3,), q_meas (4,) [w,x,y,z]: the VO-estimated world pose
        of the body/IMU frame (already converted from the camera frame via
        the known T_B_C0 extrinsic by the caller) to use as the measurement."""
        R_nominal = quat_to_rot(self.state.q)
        R_meas = quat_to_rot(q_meas)

        y = np.zeros(6)
        y[0:3] = np.asarray(p_meas) - self.state.p
        y[3:6] = log_so3(R_nominal.T @ R_meas)

        H = np.zeros((6, 15))
        H[0:3, 0:3] = np.eye(3)
        H[3:6, 6:9] = np.eye(3)

        R_cov = self._measurement_noise(num_inliers)
        S = H @ self.P @ H.T + R_cov
        K = self.P @ H.T @ np.linalg.solve(S, np.eye(6))

        dx = K @ y

        self.state.p = self.state.p + dx[0:3]
        self.state.v = self.state.v + dx[3:6]
        self.state.q = quat_normalize(quat_multiply(self.state.q, quat_from_small_angle(dx[6:9])))
        self.state.ba = self.state.ba + dx[9:12]
        self.state.bg = self.state.bg + dx[12:15]

        I_KH = np.eye(15) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + K @ R_cov @ K.T

    def pose_matrix(self):
        return make_T(quat_to_rot(self.state.q), self.state.p)
