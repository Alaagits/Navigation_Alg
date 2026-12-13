#!/usr/bin/env python3
"""
CLI entrypoint for the VIO pipeline. Runs IMU-only, Vision-only, and Fusion
trajectories frame-by-frame over an EuRoC-format dataset (strictly causal,
online estimation -- no look-ahead, no Ground Truth used by the estimators),
writes results (CSVs + evaluation plots), and optionally launches an
interactive frame-by-frame replay of the stored result (3D viewer + camera
panel).

Usage:
    python scripts/run_vio.py --data /path/to/mav0 [--max-frames N] [--out results/] [--viewer]
"""
import argparse
import os
import sys
import time

import cv2
import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vio.dataset_reader import DatasetReader
from vio.stereo_vo import StereoVisualOdometry, VOConfig
from vio.imu_propagation import IMUPropagation
from vio.kalman_fusion import KalmanFusion
from vio.frame_state import FrameState
from vio.geometry_utils import se3_compose, se3_inverse, rot_to_quat

DEFAULT_CONFIG_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                    "config", "default.yaml")


def parse_args():
    p = argparse.ArgumentParser(description="Stereo ORB Visual-Inertial Odometry")
    p.add_argument("--data", required=True, help="Path to the dataset root (the mav0/ folder)")
    p.add_argument("--config", default=DEFAULT_CONFIG_PATH, help="Path to the thresholds/config YAML")
    p.add_argument("--max-frames", type=int, default=None, help="Limit number of camera frames processed")
    p.add_argument("--out", default="results", help="Output directory for CSVs/plots")
    p.add_argument("--static-window-s", type=float, default=None,
                   help="Override the config's stationary lead-in window duration (s)")
    p.add_argument("--viewer", action="store_true",
                   help="After estimation, launch the interactive 3D viewer + camera panel "
                        "as a frame-by-frame replay of the (causally, online-computed) trajectories")
    p.add_argument("--no-eval", action="store_true", help="Skip Ground-Truth evaluation/plots")
    p.add_argument("--save-video", nargs="?", const=True, default=None, metavar="PATH",
                   help="Render the frame-by-frame viewer replay to an MP4 file "
                        "(same draw path as --viewer, captured frame-by-frame -- no screen "
                        "recording needed). Can be combined with --viewer. With no PATH, "
                        "saves to <out>/vio_replay.mp4.")
    p.add_argument("--video-fps", type=float, default=15.0, help="Playback fps baked into --save-video's output")
    p.add_argument("--video-stride", type=int, default=1,
                   help="Render every Nth camera frame to --save-video, for a shorter file on long runs")
    p.add_argument("--video-scale", type=float, default=0.5,
                   help="Downsize each captured frame by this factor before writing to --save-video "
                        "(the figure canvas renders at 2x on a Retina display, so 0.5 recovers its "
                        "nominal pixel size and roughly quarters the file size)")
    return p.parse_args()


def run(args):
    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)
    static_window_s = args.static_window_s if args.static_window_s is not None else cfg["init"]["static_window_s"]

    reader = DatasetReader(args.data)
    vo_config = VOConfig(**cfg["vo"])
    vo = StereoVisualOdometry(reader.cam0_calib, reader.cam1_calib, reader.T_cam1_cam0, vo_config)
    vo.reset()

    gravity_magnitude = cfg["init"]["gravity_magnitude"]
    imu_prop = IMUPropagation(gravity_magnitude=gravity_magnitude)
    static_batch = reader.get_initial_static_imu(duration_s=static_window_s)
    init_state = imu_prop.initialize_from_static(static_batch)
    last_imu_t = static_batch[-1, 0]

    imu_only_state = init_state.copy()
    kf = KalmanFusion(reader.imu_calib, gravity_magnitude=gravity_magnitude, **cfg["kalman"])
    kf.initialize(init_state.copy())

    T_B_C0r = vo.T_body_to_rectified_cam0(reader.T_B_cam0)

    # The vision-only trajectory and the IMU/fusion trajectory each define
    # their OWN world frame: vision's origin/orientation come from the first
    # camera pose (arbitrary heading), while the IMU/fusion world frame is
    # gravity-aligned with yaw fixed by convention (Sec. "IMUPropagation").
    # These are two different rigid frames related by an unknown, CONSTANT
    # rotation+translation -- feeding raw vision poses into the EKF without
    # correcting for this would present the filter with a large, systematic
    # (non-noise) residual every single update, which it can only "explain"
    # by corrupting the bias states (observed empirically: accel bias blew
    # up past 10 m/s^2 within a few seconds before this fix).
    #
    # Fix: the first time VO succeeds, anchor the vision world frame to the
    # fusion filter's own gravity+gyro-based pose estimate at that same
    # instant (pure dead-reckoning over a few tenths of a second -- not
    # Ground Truth) via a one-time rigid transform T_align, and apply it to
    # every vision pose (this first one and all future ones) before using it
    # either as the EKF measurement or as the displayed vision-only pose.
    T_align = None

    history = []
    left_image_paths = []

    t_start = time.time()
    for fr in reader.iter_frames(max_frames=args.max_frames):
        for row in fr.imu_batch:
            t, wx, wy, wz, ax, ay, az = row
            dt = t - last_imu_t
            if dt > 0:
                imu_only_state = imu_prop.propagate(imu_only_state, (wx, wy, wz), (ax, ay, az), dt)
                kf.predict((wx, wy, wz), (ax, ay, az), dt)
            last_imu_t = t

        img_l = cv2.imread(fr.left_path, cv2.IMREAD_GRAYSCALE)
        img_r = cv2.imread(fr.right_path, cv2.IMREAD_GRAYSCALE)
        vo_result = vo.process(img_l, img_r)

        visual_update_applied = False
        T_world_B_vision_raw = se3_compose(vo_result.T_world_c0r, se3_inverse(T_B_C0r))
        if vo_result.success:
            if T_align is None:
                T_align = se3_compose(kf.pose_matrix(), se3_inverse(T_world_B_vision_raw))
            T_world_B_vision = se3_compose(T_align, T_world_B_vision_raw)
            p_meas = T_world_B_vision[:3, 3]
            q_meas = rot_to_quat(T_world_B_vision[:3, :3])
            kf.update(p_meas, q_meas, vo_result.num_pnp_inliers)
            visual_update_applied = True
            tracking_status = "ok"
        else:
            T_world_B_vision = T_world_B_vision_raw if T_align is None else se3_compose(T_align, T_world_B_vision_raw)
            tracking_status = "vision_failed"

        fstate = FrameState(
            frame_id=fr.frame_id,
            timestamp_s=fr.t_rel_s,
            pose_imu_only=imu_only_state.pose_matrix(),
            pose_vision_only=T_world_B_vision,
            pose_fusion=kf.pose_matrix(),
            tracking_status=tracking_status,
            num_orb_matches=vo_result.num_candidate_matches,
            num_pnp_inliers=vo_result.num_pnp_inliers,
            visual_update_applied=visual_update_applied,
            used_local_map=vo_result.used_local_map,
        )
        history.append(fstate)
        left_image_paths.append(fr.left_path)

    elapsed = time.time() - t_start
    print(f"Processed {len(history)} frames in {elapsed:.1f}s "
          f"({len(history) / max(elapsed, 1e-6):.1f} fps)")

    os.makedirs(args.out, exist_ok=True)
    save_trajectories_csv(history, args.out)

    evaluator = None
    needs_viewer = args.viewer or args.save_video
    if not args.no_eval or needs_viewer:
        from vio.trajectory_evaluator import TrajectoryEvaluator
        evaluator = TrajectoryEvaluator(reader)
    if not args.no_eval:
        evaluator.evaluate_and_plot(history, args.out)

    if needs_viewer:
        from vio.trajectory_viewer import TrajectoryViewer
        # Reuse the evaluator's single rigid (no-scale) GT alignment so the
        # viewer's overlay is directly comparable to the saved evaluation
        # plots -- all trajectories and GT rendered in one common frame.
        aligned_poses, gt_poses_matched, _, _ = evaluator.align(history)
        viewer = TrajectoryViewer(history, left_image_paths, aligned_poses, gt_poses_matched)
        if args.save_video:
            video_path = (args.save_video if isinstance(args.save_video, str)
                          else os.path.join(args.out, "vio_replay.mp4"))
            viewer.save_video(video_path, fps=args.video_fps, stride=args.video_stride,
                               scale=args.video_scale)
            print(f"Wrote viewer replay video to {video_path}")
        if args.viewer:
            viewer.run()

    return history


def save_trajectories_csv(history, out_dir):
    names = ["imu_only", "vision_only", "fusion"]
    attrs = ["pose_imu_only", "pose_vision_only", "pose_fusion"]
    for name, attr in zip(names, attrs):
        path = os.path.join(out_dir, f"trajectory_{name}.csv")
        with open(path, "w") as f:
            f.write("timestamp_s,px,py,pz,qw,qx,qy,qz,tracking_status,"
                    "num_orb_matches,num_pnp_inliers,visual_update_applied,used_local_map\n")
            for fs in history:
                T = getattr(fs, attr)
                q = rot_to_quat(T[:3, :3])
                p = T[:3, 3]
                f.write(f"{fs.timestamp_s},{p[0]},{p[1]},{p[2]},"
                        f"{q[0]},{q[1]},{q[2]},{q[3]},{fs.tracking_status},"
                        f"{fs.num_orb_matches},{fs.num_pnp_inliers},{fs.visual_update_applied},"
                        f"{fs.used_local_map}\n")
    print(f"Wrote trajectory CSVs to {out_dir}/")


if __name__ == "__main__":
    run(parse_args())
