"""
Shared SO(3)/SE(3)/quaternion primitives used across the VIO pipeline.

Conventions (documented here once, referenced from README.md):
  - Rotation matrices R are body->world (R_wb) unless named otherwise.
  - Quaternions are stored as [w, x, y, z] (scalar-first), representing the
    same body->world rotation as R_wb.
  - 4x4 poses T are homogeneous transforms: T = [[R, t], [0, 1]], mapping a
    point expressed in the body/sensor frame into the world frame.
  - Exp/Log are the standard SO(3) exponential/logarithm maps (Rodrigues).
"""
import numpy as np

_EPS = 1e-8


def skew(v):
    """3-vector -> 3x3 skew-symmetric matrix such that skew(v) @ x == v x x."""
    v = np.asarray(v, dtype=float).reshape(3)
    return np.array([
        [0.0, -v[2], v[1]],
        [v[2], 0.0, -v[0]],
        [-v[1], v[0], 0.0],
    ])


def exp_so3(phi):
    """SO(3) exponential map: axis-angle 3-vector -> 3x3 rotation matrix."""
    phi = np.asarray(phi, dtype=float).reshape(3)
    angle = np.linalg.norm(phi)
    if angle < _EPS:
        return np.eye(3) + skew(phi)
    axis = phi / angle
    K = skew(axis)
    return np.eye(3) + np.sin(angle) * K + (1.0 - np.cos(angle)) * (K @ K)


def log_so3(R):
    """SO(3) logarithm map: 3x3 rotation matrix -> axis-angle 3-vector."""
    R = np.asarray(R, dtype=float)
    cos_angle = np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)
    angle = np.arccos(cos_angle)
    if angle < _EPS:
        return 0.5 * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if np.pi - angle < _EPS:
        # Near-pi rotation: extract axis from (R + I) diagonal (robust fallback).
        A = R + np.eye(3)
        axis = A[:, np.argmax(np.diag(A))]
        axis = axis / np.linalg.norm(axis)
        return angle * axis
    w = (1.0 / (2.0 * np.sin(angle))) * np.array(
        [R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]
    )
    return angle * w


def quat_normalize(q):
    q = np.asarray(q, dtype=float).reshape(4)
    n = np.linalg.norm(q)
    if n < _EPS:
        return np.array([1.0, 0.0, 0.0, 0.0])
    return q / n


def quat_to_rot(q):
    """[w,x,y,z] quaternion -> 3x3 rotation matrix."""
    w, x, y, z = quat_normalize(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def rot_to_quat(R):
    """3x3 rotation matrix -> [w,x,y,z] quaternion."""
    R = np.asarray(R, dtype=float)
    tr = np.trace(R)
    if tr > 0:
        S = np.sqrt(tr + 1.0) * 2.0
        w = 0.25 * S
        x = (R[2, 1] - R[1, 2]) / S
        y = (R[0, 2] - R[2, 0]) / S
        z = (R[1, 0] - R[0, 1]) / S
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        S = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        w = (R[2, 1] - R[1, 2]) / S
        x = 0.25 * S
        y = (R[0, 1] + R[1, 0]) / S
        z = (R[0, 2] + R[2, 0]) / S
    elif R[1, 1] > R[2, 2]:
        S = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        w = (R[0, 2] - R[2, 0]) / S
        x = (R[0, 1] + R[1, 0]) / S
        y = 0.25 * S
        z = (R[1, 2] + R[2, 1]) / S
    else:
        S = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        w = (R[1, 0] - R[0, 1]) / S
        x = (R[0, 2] + R[2, 0]) / S
        y = (R[1, 2] + R[2, 1]) / S
        z = 0.25 * S
    return quat_normalize(np.array([w, x, y, z]))


def quat_multiply(q1, q2):
    """Hamilton product q1 * q2, both [w,x,y,z]."""
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ])


def quat_from_small_angle(dtheta):
    """
    Quaternion exponential map used for the ESKF orientation-error injection:
    q_new = q ⊗ Exp(dtheta), with Exp(dtheta) the quaternion equivalent of
    exp_so3(dtheta) (exact, not the first-order approximation).
    """
    dtheta = np.asarray(dtheta, dtype=float).reshape(3)
    angle = np.linalg.norm(dtheta)
    if angle < _EPS:
        return quat_normalize(np.array([1.0, 0.5 * dtheta[0], 0.5 * dtheta[1], 0.5 * dtheta[2]]))
    axis = dtheta / angle
    return np.array([np.cos(angle / 2.0), *(np.sin(angle / 2.0) * axis)])


def rotation_from_two_vectors(a, b):
    """Returns the minimal-angle rotation R such that R @ normalize(a) ==
    normalize(b). Used for gravity-alignment initialization: aligning the
    measured (stationary) accelerometer direction to the world "up" axis.
    Leaves rotation about the b-axis (e.g. yaw, when b = world-up) undefined
    by construction -- this is the gravity/yaw-unobservability ambiguity,
    resolved here by picking the minimal rotation (no extra twist about b)."""
    a = np.asarray(a, dtype=float).reshape(3)
    b = np.asarray(b, dtype=float).reshape(3)
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    cos_angle = np.clip(np.dot(a, b), -1.0, 1.0)
    axis = np.cross(a, b)
    axis_norm = np.linalg.norm(axis)
    if axis_norm < _EPS:
        if cos_angle > 0:
            return np.eye(3)
        # a and b are anti-parallel: rotate 180 deg about any axis perpendicular to a.
        perp = np.array([1.0, 0.0, 0.0])
        if abs(a[0]) > 0.9:
            perp = np.array([0.0, 1.0, 0.0])
        axis = np.cross(a, perp)
        axis = axis / np.linalg.norm(axis)
        return exp_so3(np.pi * axis)
    axis = axis / axis_norm
    angle = np.arccos(cos_angle)
    return exp_so3(angle * axis)


def make_T(R, t):
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = np.asarray(t, dtype=float).reshape(3)
    return T


def se3_inverse(T):
    R = T[:3, :3]
    t = T[:3, 3]
    T_inv = np.eye(4)
    T_inv[:3, :3] = R.T
    T_inv[:3, 3] = -R.T @ t
    return T_inv


def se3_compose(T1, T2):
    return T1 @ T2


def umeyama_alignment(src, dst, with_scale=False):
    """
    Umeyama (1991) closed-form rigid alignment: finds R, t (and optionally
    scale s) minimizing sum || dst_i - (s * R @ src_i + t) ||^2.

    src, dst: (N,3) arrays of corresponding points (e.g. estimated vs. GT
    trajectory positions). Returns (R (3x3), t (3,), scale (float)).

    Per the assignment, GT evaluation uses a single rigid SE(3) alignment
    with NO scale fitting -- callers should pass with_scale=False (default)
    and ignore/assert scale == 1.0.
    """
    src = np.asarray(src, dtype=float)
    dst = np.asarray(dst, dtype=float)
    assert src.shape == dst.shape and src.shape[1] == 3

    mu_src = src.mean(axis=0)
    mu_dst = dst.mean(axis=0)
    src_c = src - mu_src
    dst_c = dst - mu_dst

    n = src.shape[0]
    cov = (dst_c.T @ src_c) / n

    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1.0
    R = U @ S @ Vt

    if with_scale:
        var_src = (src_c ** 2).sum(axis=1).mean()
        scale = np.trace(np.diag(D) @ S) / var_src
    else:
        scale = 1.0

    t = mu_dst - scale * R @ mu_src
    return R, t, scale
