import numpy as np
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vio.geometry_utils import (
    skew, exp_so3, log_so3, quat_to_rot, rot_to_quat, quat_multiply,
    quat_from_small_angle, umeyama_alignment, se3_inverse, se3_compose, make_T,
    rotation_from_two_vectors,
)


def test_skew_cross_product_equivalence():
    v = np.array([1.0, 2.0, 3.0])
    x = np.array([4.0, -1.0, 2.0])
    assert np.allclose(skew(v) @ x, np.cross(v, x))


def test_exp_log_so3_roundtrip():
    rng = np.random.default_rng(0)
    for _ in range(20):
        phi = rng.normal(scale=0.5, size=3)
        R = exp_so3(phi)
        # R must be a valid rotation matrix
        assert np.allclose(R @ R.T, np.eye(3), atol=1e-8)
        assert np.isclose(np.linalg.det(R), 1.0, atol=1e-8)
        phi_back = log_so3(R)
        assert np.allclose(exp_so3(phi_back), R, atol=1e-8)


def test_exp_so3_zero_is_identity():
    assert np.allclose(exp_so3(np.zeros(3)), np.eye(3))


def test_quat_rot_roundtrip():
    rng = np.random.default_rng(1)
    for _ in range(20):
        phi = rng.normal(scale=0.8, size=3)
        R = exp_so3(phi)
        q = rot_to_quat(R)
        R_back = quat_to_rot(q)
        assert np.allclose(R, R_back, atol=1e-8)


def test_quat_multiply_matches_rotation_composition():
    rng = np.random.default_rng(2)
    phi1 = rng.normal(scale=0.3, size=3)
    phi2 = rng.normal(scale=0.3, size=3)
    R1, R2 = exp_so3(phi1), exp_so3(phi2)
    q1, q2 = rot_to_quat(R1), rot_to_quat(R2)
    q12 = quat_multiply(q1, q2)
    assert np.allclose(quat_to_rot(q12), R1 @ R2, atol=1e-8)


def test_quat_from_small_angle_matches_exp_so3():
    dtheta = np.array([0.01, -0.02, 0.03])
    R_expected = exp_so3(dtheta)
    q = quat_from_small_angle(dtheta)
    assert np.allclose(quat_to_rot(q), R_expected, atol=1e-8)


def test_se3_inverse_and_compose():
    rng = np.random.default_rng(3)
    R = exp_so3(rng.normal(scale=0.4, size=3))
    t = rng.normal(size=3)
    T = make_T(R, t)
    T_inv = se3_inverse(T)
    identity = se3_compose(T, T_inv)
    assert np.allclose(identity, np.eye(4), atol=1e-8)


def test_umeyama_recovers_known_rigid_transform():
    rng = np.random.default_rng(4)
    R_true = exp_so3(np.array([0.1, -0.2, 0.3]))
    t_true = np.array([1.0, 2.0, -0.5])
    src = rng.normal(size=(30, 3))
    dst = (R_true @ src.T).T + t_true

    R_est, t_est, scale = umeyama_alignment(src, dst, with_scale=False)
    assert np.isclose(scale, 1.0)
    assert np.allclose(R_est, R_true, atol=1e-6)
    assert np.allclose(t_est, t_true, atol=1e-6)


def test_rotation_from_two_vectors_generic():
    rng = np.random.default_rng(6)
    for _ in range(20):
        a = rng.normal(size=3)
        b = rng.normal(size=3)
        R = rotation_from_two_vectors(a, b)
        assert np.allclose(R @ R.T, np.eye(3), atol=1e-8)
        a_rotated = R @ (a / np.linalg.norm(a))
        assert np.allclose(a_rotated, b / np.linalg.norm(b), atol=1e-8)


def test_rotation_from_two_vectors_antiparallel():
    a = np.array([0.0, 0.0, 1.0])
    b = np.array([0.0, 0.0, -1.0])
    R = rotation_from_two_vectors(a, b)
    assert np.allclose(R @ a, b, atol=1e-8)


def test_rotation_from_two_vectors_identity_case():
    a = np.array([1.0, 2.0, 3.0])
    R = rotation_from_two_vectors(a, a)
    assert np.allclose(R, np.eye(3), atol=1e-8)


def test_umeyama_with_scale():
    rng = np.random.default_rng(5)
    R_true = exp_so3(np.array([-0.3, 0.1, 0.05]))
    t_true = np.array([0.2, -1.0, 0.7])
    s_true = 2.5
    src = rng.normal(size=(30, 3))
    dst = s_true * (R_true @ src.T).T + t_true

    R_est, t_est, scale = umeyama_alignment(src, dst, with_scale=True)
    assert np.isclose(scale, s_true, atol=1e-6)
    assert np.allclose(R_est, R_true, atol=1e-6)
    assert np.allclose(t_est, t_true, atol=1e-6)
