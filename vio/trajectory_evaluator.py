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
# A dedicated Agg canvas is attached to each Figure explicitly (below),
# rather than calling matplotlib.use("Agg") here: that call sets the
# *global* pyplot backend for the whole process, which would silently break
# TrajectoryViewer's interactive matplotlib GUI if this module happens to
# be imported first (as run_vio.py does whenever --viewer is passed) --
# every subsequent plt.figure()/plt.show() in the process would then be
# stuck non-interactive too. Building figures directly via
# matplotlib.figure.Figure + FigureCanvasAgg never touches pyplot's global
# backend at all, so this module stays headless-safe without affecting
# anyone else in the process.
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg

from vio.geometry_utils import umeyama_alignment, se3_inverse, se3_compose, log_so3, quat_to_rot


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

        # Raw (pre-Umeyama) orientation error per trajectory: the single
        # rigid alignment in align() is fit from *positions* only (per the
        # assignment's no-scale-fitting SE(3) alignment), so it cannot undo
        # a time-varying orientation bias. Initial yaw is unobservable from
        # gravity alone (Sec. 9), so every trajectory starts from the same,
        # essentially arbitrary, heading offset against Ground Truth's own
        # (equally arbitrary) world-frame convention; comparing raw (not
        # aligned) orientation against Ground Truth over time shows whether
        # that initial offset is actually being corrected as evidence
        # accumulates, which the aligned summary RMSE alone cannot show.
        raw_poses = {
            "imu_only": [fs.pose_imu_only for fs in history],
            "vision_only": [fs.pose_vision_only for fs in history],
            "fusion": [fs.pose_fusion for fs in history],
        }
        raw_orient_errs_deg = {}
        for name, poses in raw_poses.items():
            errs = [
                np.degrees(np.linalg.norm(log_so3(T_est[:3, :3].T @ quat_to_rot(q_gt))))
                for T_est, q_gt in zip(poses, gt_quat_matched)
            ]
            raw_orient_errs_deg[name] = np.array(errs)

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
                # Raw (unaligned) orientation error at the start and end of
                # the run -- see raw_orient_errs_deg comment above. A large
                # initial value that shrinks by the end indicates the
                # estimator is correcting the unobservable initial-yaw
                # offset as evidence accumulates, which orientation_rmse_deg
                # (RMS'd over the whole, aligned run) alone does not show.
                "orientation_error_raw_initial_deg": float(raw_orient_errs_deg[name][0]),
                "orientation_error_raw_final_deg": float(raw_orient_errs_deg[name][-1]),
            }

            self._plot_position_error(est_t, aligned_pos, gt_pos_matched, pos_err, running_rmse, name, out_dir)

        self._plot_3d_trajectories(aligned_positions, gt_pos_matched, out_dir)
        self._plot_xy_top_down(aligned_positions, gt_pos_matched, out_dir)
        self._plot_orientation_error_raw(est_t, raw_orient_errs_deg, out_dir)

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
        fig = Figure(figsize=(8, 7))
        FigureCanvasAgg(fig)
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
        fig = Figure(figsize=(7, 7))
        FigureCanvasAgg(fig)
        ax = fig.add_subplot(111)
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

    def _plot_position_error(self, t, aligned_pos, gt_pos, pos_err, running_rmse, name, out_dir):
        axis_err = aligned_pos - gt_pos  # signed per-axis error
        fig = Figure(figsize=(9, 9))
        FigureCanvasAgg(fig)
        axes = fig.subplots(3, 1, sharex=True)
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

    def _plot_orientation_error_raw(self, t, raw_orient_errs_deg, out_dir):
        """Raw (pre-Umeyama) orientation error vs Ground Truth, all three
        trajectories on one plot. See the comment at the computation site in
        evaluate_and_plot(): this intentionally does NOT use the aligned
        poses, because the single rigid alignment is fit from positions only
        and cannot undo a time-varying orientation bias -- the point of this
        plot is to show that time variation (in particular, whether the
        large, unobservable initial-yaw offset shrinks as visual updates
        accumulate) directly, rather than hide it inside one RMSE number."""
        fig = Figure(figsize=(9, 5))
        FigureCanvasAgg(fig)
        ax = fig.add_subplot(111)
        for name, errs in raw_orient_errs_deg.items():
            ax.plot(t, errs, label=name, color=self._COLORS[name])
        ax.set_xlabel("Time [s]")
        ax.set_ylabel("Orientation error vs Ground Truth [deg]")
        ax.set_title("Raw (Unaligned) Orientation Error vs Time")
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "orientation_error_raw.png"), dpi=150)
