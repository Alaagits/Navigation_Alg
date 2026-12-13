import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import cv2
import pytest

from vio.dataset_reader import DatasetReader
from vio.stereo_vo import StereoVisualOdometry, VOConfig

DATA_ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "mav0")


@pytest.fixture(scope="module")
def reader():
    if not os.path.isdir(DATA_ROOT):
        pytest.skip("mav0 dataset not present")
    return DatasetReader(DATA_ROOT)


@pytest.fixture(scope="module")
def vo(reader):
    return StereoVisualOdometry(reader.cam0_calib, reader.cam1_calib, reader.T_cam1_cam0)


def test_rectification_baseline_matches_calibration(vo, reader):
    expected = np.linalg.norm(reader.T_cam1_cam0[:3, 3])
    assert vo.baseline_m == pytest.approx(expected, rel=0.05)


def test_synthetic_triangulation_round_trip(vo):
    # A 3D point in the rectified cam0 frame, projected through P0 and P1,
    # should be recovered accurately by cv2.triangulatePoints using the same
    # projection matrices -- sanity-checks our rectification/P0,P1 usage
    # independent of ORB/matching.
    X = np.array([0.3, -0.2, 2.5, 1.0])  # homogeneous, 2.5 m in front of camera
    x0 = vo.P0 @ X
    x0 = x0[:2] / x0[2]
    x1 = vo.P1 @ X
    x1 = x1[:2] / x1[2]

    pts4d = cv2.triangulatePoints(vo.P0, vo.P1, x0.reshape(2, 1), x1.reshape(2, 1))
    X_rec = (pts4d[:3] / pts4d[3]).flatten()
    assert np.allclose(X_rec, X[:3], atol=1e-6)


def test_vo_on_real_sequence_smoke(reader, vo):
    vo.reset()
    frames = list(reader.iter_frames(max_frames=60))
    n_success = 0
    inlier_ratios = []
    positions = [np.zeros(3)]
    T_world = np.eye(4)

    for fr in frames:
        img_l = cv2.imread(fr.left_path, cv2.IMREAD_GRAYSCALE)
        img_r = cv2.imread(fr.right_path, cv2.IMREAD_GRAYSCALE)
        assert img_l is not None and img_r is not None
        result = vo.process(img_l, img_r)

        assert result.num_stereo_matches >= 0
        if result.success:
            n_success += 1
            if result.num_candidate_matches > 0:
                inlier_ratios.append(result.num_pnp_inliers / result.num_candidate_matches)
            T_world = StereoVisualOdometry.compose_world_pose(T_world, result.T_rel)
            positions.append(T_world[:3, 3].copy())

    # On an easy, well-textured indoor sequence we expect most frames to
    # track successfully (first frame always "fails" by definition: no prev).
    assert n_success >= 0.7 * (len(frames) - 1)
    assert np.mean(inlier_ratios) > 0.3

    positions = np.array(positions)
    # Sanity bound: over the first ~3 seconds of V1_01 (slow start), the rig
    # should not have apparently moved tens of meters (would indicate a
    # convention/scale bug).
    total_path_length = np.sum(np.linalg.norm(np.diff(positions, axis=0), axis=1))
    assert total_path_length < 10.0
