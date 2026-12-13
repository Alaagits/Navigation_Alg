import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

# NOTE: only the pure geometry helpers are imported/tested here -- never
# instantiate TrajectoryViewer itself in a test, since its __init__ opens a
# real GUI window (verifiable only by a human; see run_vio.py --viewer).
from vio.trajectory_viewer import (
    make_grid, make_frustum_template, transformed_frustum, make_trajectory_lineset,
)
from vio.geometry_utils import make_T, exp_so3


def test_make_grid_shape():
    grid = make_grid(extent=5.0, step=1.0)
    n = int(5.0 / 1.0)
    expected_lines = 2 * (2 * n + 1)
    assert len(grid.lines) == expected_lines
    assert len(grid.points) == 2 * expected_lines


def test_frustum_template_apex_at_origin():
    f = make_frustum_template(size=0.3)
    points = np.asarray(f.points)
    assert points.shape == (5, 3)
    assert np.allclose(points[0], [0, 0, 0])
    assert len(f.lines) == 8


def test_transformed_frustum_translates_apex():
    t = np.array([1.0, 2.0, 3.0])
    T = make_T(np.eye(3), t)
    f = transformed_frustum(T, size=0.2)
    points = np.asarray(f.points)
    assert np.allclose(points[0], t)


def test_transformed_frustum_rotates_correctly():
    R = exp_so3(np.array([0, 0, np.pi / 2]))
    T = make_T(R, np.zeros(3))
    f_template = make_frustum_template(size=0.2)
    f = transformed_frustum(T, size=0.2)
    pts_before = np.asarray(f_template.points)
    pts_after = np.asarray(f.points)
    expected = (R @ pts_before.T).T
    assert np.allclose(pts_after, expected, atol=1e-10)


def test_trajectory_lineset_empty_and_single_point():
    ls0 = make_trajectory_lineset(np.zeros((0, 3)), (1, 0, 0))
    assert len(ls0.points) == 0
    assert len(ls0.lines) == 0

    ls1 = make_trajectory_lineset(np.array([[1.0, 2.0, 3.0]]), (1, 0, 0))
    assert len(ls1.points) == 1
    assert len(ls1.lines) == 0


def test_trajectory_lineset_growing():
    pos = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [2, 1, 0]], dtype=float)
    ls = make_trajectory_lineset(pos, (0, 1, 0))
    assert len(ls.points) == 4
    assert len(ls.lines) == 3
    lines = np.asarray(ls.lines)
    assert np.array_equal(lines, np.array([[0, 1], [1, 2], [2, 3]]))
