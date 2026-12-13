import sys
import os
import json
import csv

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_ROOT = os.path.join(ROOT, "mav0")


@pytest.fixture(scope="module")
def run_result(tmp_path_factory):
    if not os.path.isdir(DATA_ROOT):
        pytest.skip("mav0 dataset not present")
    import scripts.run_vio as run_vio

    out_dir = str(tmp_path_factory.mktemp("vio_integration_out"))
    args = argparse_namespace(data=DATA_ROOT, config=run_vio.DEFAULT_CONFIG_PATH,
                               max_frames=40, out=out_dir, static_window_s=None,
                               viewer=False, no_eval=False, save_video=None,
                               video_fps=15.0, video_stride=1)
    history = run_vio.run(args)
    return history, out_dir


def argparse_namespace(**kwargs):
    import argparse
    return argparse.Namespace(**kwargs)


def test_history_length_and_monotonic_time(run_result):
    history, out_dir = run_result
    assert len(history) == 40
    ts = [fs.timestamp_s for fs in history]
    assert all(b > a for a, b in zip(ts, ts[1:]))


def test_csv_outputs_written_with_correct_row_count(run_result):
    history, out_dir = run_result
    for name in ["imu_only", "vision_only", "fusion"]:
        path = os.path.join(out_dir, f"trajectory_{name}.csv")
        assert os.path.isfile(path)
        rows = list(csv.DictReader(open(path)))
        assert len(rows) == len(history)
        first = rows[0]
        for col in ["timestamp_s", "px", "py", "pz", "qw", "qx", "qy", "qz"]:
            float(first[col])  # must parse as a number, not NaN/garbage


def test_evaluation_summary_has_expected_keys(run_result):
    history, out_dir = run_result
    summary_path = os.path.join(out_dir, "evaluation_summary.json")
    assert os.path.isfile(summary_path)
    summary = json.load(open(summary_path))
    for name in ["imu_only", "vision_only", "fusion"]:
        assert name in summary
        for key in ["ate_rmse_m", "orientation_rmse_deg", "successful_frame_rate"]:
            assert key in summary[name]
            assert summary[name][key] is not None


def test_evaluation_plots_written(run_result):
    history, out_dir = run_result
    for fname in ["trajectories_3d.png", "trajectories_3d_zoom.png",
                  "trajectories_xy_topdown.png", "trajectories_xy_topdown_zoom.png",
                  "error_imu_only.png", "error_vision_only.png", "error_fusion.png"]:
        assert os.path.isfile(os.path.join(out_dir, fname))


def test_no_nan_in_any_trajectory(run_result):
    history, out_dir = run_result
    import numpy as np
    for fs in history:
        for T in [fs.pose_imu_only, fs.pose_vision_only, fs.pose_fusion]:
            assert not np.isnan(T).any()
