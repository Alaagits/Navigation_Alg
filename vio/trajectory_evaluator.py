"""
TrajectoryEvaluator: compares estimated trajectories (IMU-only, Vision-only,
Fusion) against Ground Truth. This is the ONLY estimator-side consumer of
DatasetReader.load_ground_truth() -- it must never be imported by
StereoVisualOdometry, IMUPropagation, or KalmanFusion.

Per the assignment (Sec. 4): a single rigid SE(3) alignment (rotation +
translation, NO scale) is applied per trajectory, after estimation is
complete, purely for evaluation/display.
"""
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from vio.geometry_utils import umeyama_alignment, se3_inverse, se3_compose, log_so3


def _nearest_match(t_query, t_ref):
    """For each timestamp in t_query, index of the nearest timestamp in
    (sorted) t_ref."""
    idx = np.searchsorted(t_ref, t_query)
    idx = np.clip(idx, 1, len(t_ref) - 1)
    left = idx - 1
    choose_left = np.abs(t_ref[left] - t_query) <= np.abs(t_ref[idx] - t_query)
    return np.where(choose_left, left, idx)


class TrajectoryEvaluator:
    def __init__(self, dataset_reader):
        self.reader = dataset_reader

    def align(self, history):
        """Computes, per trajectory, the single rigid (rotation+translation,
        no scale) alignment to Ground Truth and returns everything needed
        both for metric computation and for GT-comparable display (e.g. in
        TrajectoryViewer), without writing any files:
            (aligned_poses: {name: [4x4,...]}, gt_poses_matched: [4x4,...],
             gt_pos_matched: (N,3), gt_quat_matched: (N,4))
        """
        gt = self.reader.load_ground_truth()  # [t_rel_s, px,py,pz, qw,qx,qy,qz]
        gt_t = gt[:, 0]
        gt_pos = gt[:, 1:4]
        gt_quat = gt[:, 4:8]

        est_t = np.array([fs.timestamp_s for fs in history])
        gt_idx = _nearest_match(est_t, gt_t)
        gt_pos_matched = gt_pos[gt_idx]
        gt_quat_matched = gt_quat[gt_idx]
        gt_poses_matched = [self._gt_pose_at(gt, i) for i in gt_idx]

        trajectories = {
            "imu_only": [fs.pose_imu_only for fs in history],
            "vision_only": [fs.pose_vision_only for fs in history],
            "fusion": [fs.pose_fusion for fs in history],
        }

        aligned_poses = {}
        for name, poses in trajectories.items():
            est_pos = np.array([T[:3, 3] for T in poses])
            R_align, t_align, scale = umeyama_alignment(est_pos, gt_pos_matched, with_scale=False)
            T_align = np.eye(4)
            T_align[:3, :3] = R_align
            T_align[:3, 3] = t_align
            aligned_poses[name] = [se3_compose(T_align, T) for T in poses]

        return aligned_poses, gt_poses_matched, gt_pos_matched, gt_quat_matched

    def evaluate_and_plot(self, history, out_dir, rpe_delta_frames=10):
        aligned_poses, gt_poses_matched, gt_pos_matched, gt_quat_matched = self.align(history)
        est_t = np.array([fs.timestamp_s for fs in history])
        tracking_ok = np.array([fs.tracking_status == "ok" for fs in history])

        summary = {}
        aligned_positions = {}
        for name, poses in aligned_poses.items():
            aligned_pos = np.array([T[:3, 3] for T in poses])
            aligned_positions[name] = aligned_pos

            pos_err = np.linalg.norm(aligned_pos - gt_pos_matched, axis=1)
            running_rmse = np.sqrt(np.cumsum(pos_err ** 2) / np.arange(1, len(pos_err) + 1))
            ate_rmse = float(np.sqrt(np.mean(pos_err ** 2)))

            orient_errs = []
            for T_est, q_gt in zip(poses, gt_quat_matched):
                from vio.geometry_utils import quat_to_rot
                R_gt = quat_to_rot(q_gt)
                dR = T_est[:3, :3].T @ R_gt
                orient_errs.append(np.linalg.norm(log_so3(dR)))
            orient_errs = np.array(orient_errs)
            orient_rmse_deg = float(np.degrees(np.sqrt(np.mean(orient_errs ** 2))))

            # RPE is alignment-invariant (a shared rigid transform cancels
            # out of a relative-pose comparison), so using the already-
            # aligned `poses` against `gt_poses_matched` here is equivalent
            # to using the raw estimate, and lets us reuse align()'s output
            # directly instead of recomputing GT poses per index.
            rpe_errors = []
            n = len(poses)
            for i in range(0, n - rpe_delta_frames):
                j = i + rpe_delta_frames
                rel_est = se3_compose(se3_inverse(poses[i]), poses[j])
                rel_gt = se3_compose(
                    se3_inverse(gt_poses_matched[i]),
                    gt_poses_matched[j],
                )
                err = se3_compose(se3_inverse(rel_gt), rel_est)
                rpe_errors.append(np.linalg.norm(err[:3, 3]))
            rpe_rmse = float(np.sqrt(np.mean(np.array(rpe_errors) ** 2))) if rpe_errors else None

            success_rate = float(np.mean(tracking_ok)) if name != "imu_only" else 1.0

            summary[name] = {
                "ate_rmse_m": ate_rmse,
                "orientation_rmse_deg": orient_rmse_deg,
                "rpe_rmse_m_per_%dframes" % rpe_delta_frames: rpe_rmse,
                "successful_frame_rate": success_rate,
                "final_running_rmse_m": float(running_rmse[-1]),
            }

            self._plot_position_error(est_t, aligned_pos, gt_pos_matched, pos_err, running_rmse, name, out_dir)

        self._plot_3d_trajectories(aligned_positions, gt_pos_matched, out_dir)
        self._plot_xy_top_down(aligned_positions, gt_pos_matched, out_dir)

        with open(os.path.join(out_dir, "evaluation_summary.json"), "w") as f:
            json.dump(summary, f, indent=2)
        print(json.dumps(summary, indent=2))
        return summary

    @staticmethod
    def _gt_pose_at(gt, idx):
        from vio.geometry_utils import quat_to_rot, make_T
        return make_T(quat_to_rot(gt[idx, 4:8]), gt[idx, 1:4])

    _COLORS = {"imu_only": "tab:red", "vision_only": "tab:blue", "fusion": "tab:green"}

    def _plot_3d_trajectories(self, aligned_positions, gt_pos, out_dir):
        self._plot_3d_trajectories_impl(aligned_positions, gt_pos, out_dir,
                                         "trajectories_3d.png", zoom=False)
        # IMU-only's drift is typically orders of magnitude larger than
        # vision/fusion (by design -- that's the point of the comparison),
        # which otherwise squashes the much more interesting vision/fusion/GT
        # comparison into an unreadable dot. A second, zoomed-in version
        # (axis limits from vision/fusion/GT only) makes that comparison
        # legible; IMU-only is still drawn and simply exits the frame.
        self._plot_3d_trajectories_impl(aligned_positions, gt_pos, out_dir,
                                         "trajectories_3d_zoom.png", zoom=True)

    def _plot_3d_trajectories_impl(self, aligned_positions, gt_pos, out_dir, filename, zoom):
        fig = plt.figure(figsize=(8, 7))
        ax = fig.add_subplot(111, projection="3d")
        for name, pos in aligned_positions.items():
            ax.plot(pos[:, 0], pos[:, 1], pos[:, 2], label=name, color=self._COLORS[name])
        ax.plot(gt_pos[:, 0], gt_pos[:, 1], gt_pos[:, 2], label="ground_truth", color="black", linestyle="--")
        if zoom:
            zoom_pts = np.vstack([aligned_positions["vision_only"], aligned_positions["fusion"], gt_pos])
            self._set_equal_limits_3d(ax, zoom_pts)
        ax.set_xlabel("X [m]"); ax.set_ylabel("Y [m]"); ax.set_zlabel("Z [m]")
        ax.legend()
        ax.set_title("3D Trajectories vs Ground Truth" + (" (zoomed, excl. IMU-only)" if zoom else ""))
        fig.savefig(os.path.join(out_dir, filename), dpi=150)
        plt.close(fig)

    @staticmethod
    def _set_equal_limits_3d(ax, pts, pad_frac=0.1):
        mins = pts.min(axis=0)
        maxs = pts.max(axis=0)
        center = (mins + maxs) / 2.0
        half_range = max((maxs - mins).max() / 2.0, 1e-3) * (1.0 + pad_frac)
        ax.set_xlim(center[0] - half_range, center[0] + half_range)
        ax.set_ylim(center[1] - half_range, center[1] + half_range)
        ax.set_zlim(center[2] - half_range, center[2] + half_range)

    def _plot_xy_top_down(self, aligned_positions, gt_pos, out_dir):
        self._plot_xy_top_down_impl(aligned_positions, gt_pos, out_dir,
                                     "trajectories_xy_topdown.png", zoom=False)
        self._plot_xy_top_down_impl(aligned_positions, gt_pos, out_dir,
                                     "trajectories_xy_topdown_zoom.png", zoom=True)

    def _plot_xy_top_down_impl(self, aligned_positions, gt_pos, out_dir, filename, zoom):
        fig, ax = plt.subplots(figsize=(7, 7))
        for name, pos in aligned_positions.items():
            ax.plot(pos[:, 0], pos[:, 1], label=name, color=self._COLORS[name])
        ax.plot(gt_pos[:, 0], gt_pos[:, 1], label="ground_truth", color="black", linestyle="--")
        if zoom:
            zoom_pts = np.vstack([aligned_positions["vision_only"][:, :2],
                                   aligned_positions["fusion"][:, :2], gt_pos[:, :2]])
            pad = max((zoom_pts.max(axis=0) - zoom_pts.min(axis=0)).max() * 0.1, 1e-3)
            ax.set_xlim(zoom_pts[:, 0].min() - pad, zoom_pts[:, 0].max() + pad)
            ax.set_ylim(zoom_pts[:, 1].min() - pad, zoom_pts[:, 1].max() + pad)
        ax.set_xlabel("X [m]"); ax.set_ylabel("Y [m]")
        ax.set_aspect("equal", adjustable="box" if zoom else "datalim")
        ax.legend(); ax.set_title("XY Top-Down View vs Ground Truth" + (" (zoomed, excl. IMU-only)" if zoom else ""))
        fig.savefig(os.path.join(out_dir, filename), dpi=150)
        plt.close(fig)

    def _plot_position_error(self, t, aligned_pos, gt_pos, pos_err, running_rmse, name, out_dir):
        axis_err = aligned_pos - gt_pos  # signed per-axis error
        fig, axes = plt.subplots(3, 1, figsize=(9, 9), sharex=True)
        axes[0].plot(t, axis_err[:, 0], label="X")
        axes[0].plot(t, axis_err[:, 1], label="Y")
        axes[0].plot(t, axis_err[:, 2], label="Z")
        axes[0].axhline(0, color="gray", linewidth=0.5)
        axes[0].set_ylabel("Per-axis error [m]")
        axes[0].set_title(f"{name}: Position Error vs Time")
        axes[0].legend()
        axes[1].plot(t, pos_err, color="tab:purple")
        axes[1].set_ylabel("|Position error| [m]")
        axes[2].plot(t, running_rmse, color="tab:orange")
        axes[2].set_ylabel("Running RMSE [m]")
        axes[2].set_xlabel("Time [s]")
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, f"error_{name}.png"), dpi=150)
        plt.close(fig)
