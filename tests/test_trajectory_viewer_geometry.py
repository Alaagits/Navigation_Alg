import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

# NOTE: only the pure geometry helpers are imported/tested here -- never
# instantiate TrajectoryViewer itself in a test, since its __init__ opens a
# real GUI window (verifiable only by a human; see run_vio.py --viewer).
from vio.trajectory_viewer import frustum_vertices_local, transformed_frustum_vertices
from vio.geometry_utils import make_T, exp_so3


def test_frustum_local_apex_at_origin():
    pts = frustum_vertices_local(size=0.3)
    assert np.allclose(pts[0], [0, 0, 0])


def test_frustum_local_has_no_degenerate_edges():
    # Every consecutive non-NaN pair must be a real (non-zero-length) edge.
    pts = frustum_vertices_local(size=0.2)
    for a, b in zip(pts[:-1], pts[1:]):
        if np.any(np.isnan(a)) or np.any(np.isnan(b)):
            continue
        assert np.linalg.norm(b - a) > 1e-9


def test_transformed_frustum_translates_apex():
    t = np.array([1.0, 2.0, 3.0])
    T = make_T(np.eye(3), t)
    pts = transformed_frustum_vertices(T, size=0.2)
    assert np.allclose(pts[0], t)


def test_transformed_frustum_rotates_correctly():
    R = exp_so3(np.array([0, 0, np.pi / 2]))
    T = make_T(R, np.zeros(3))
    pts_before = frustum_vertices_local(size=0.2)
    pts_after = transformed_frustum_vertices(T, size=0.2)
    # NaN rows stay NaN; compare only the real vertices.
    mask = ~np.isnan(pts_before).any(axis=1)
    expected = (R @ pts_before[mask].T).T
    assert np.allclose(pts_after[mask], expected, atol=1e-10)
