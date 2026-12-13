"""
TrajectoryViewer: interactive, frame-by-frame REPLAY of an already-computed
VIO run, built on matplotlib (mpl_toolkits.mplot3d + widgets) -- not Open3D.

Why matplotlib and not Open3D's GUI module: Open3D's GUI/Filament rendering
stack (the only 3D-viewer option originally used here) was found to be
incompatible with this environment (macOS 27.2 + Open3D 0.20, the latest
PyPI release, so there was no newer version to try). Even a bare, minimal
Open3D GUI window with no application logic at all -- just a coordinate
frame, no trajectories, no camera panel -- flashed continuously and stopped
responding to clicks, which isolates the problem to the environment/library
pairing rather than anything that was in this file. matplotlib's native
macOS backend is a much simpler, more established rendering path and does
not hit this (verified working interactively on this same machine).

Design note: the underlying estimation (run_vio.py) is strictly causal --
every pose in `history` was produced frame-by-frame with no look-ahead and
no Ground Truth. This viewer REPLAYS that stored, already-causally-computed
result so Play/Pause/Step/Restart/Speed are simple and responsive; it never
reveals a pose the estimator hadn't "seen" yet at a given replay index (the
trajectories are built up to `current_idx` only -- "do not display the
entire trajectory in advance").

Pure, independently-testable geometry helpers are kept separate from the
matplotlib GUI wiring (figure/widgets/timer) below, since the GUI loop
itself can only be verified by a human looking at the window.
"""
import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Button, CheckButtons, Slider
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 (registers the '3d' projection)

TRAJ_COLORS = {
    "imu_only": "tab:red",
    "vision_only": "tab:blue",
    "fusion": "tab:green",
    "ground_truth": "black",
}

TRAJ_LABELS = {
    "imu_only": "IMU-only",
    "vision_only": "Vision-only",
    "fusion": "Fusion",
    "ground_truth": "Ground Truth",
}

LABEL_TO_NAME = {v: k for k, v in TRAJ_LABELS.items()}

# IMU-only drifts to a scale (100s-1000s of meters) that would otherwise
# dominate autoscaling and squash vision/fusion/GT to an unreadable dot, so
# it starts hidden (still toggleable) -- same rationale as the evaluator's
# "zoom" plot variants (results/trajectories_3d_zoom.png etc).
DEFAULT_VISIBILITY = {"imu_only": False, "vision_only": True, "fusion": True, "ground_truth": True}


def frustum_vertices_local(size=0.2):
    """Camera-frustum wireframe (apex at origin, looking down +Z) as a
    single (13,3) polyline with NaN-separated breaks, so it can be drawn
    with one Line3D (matplotlib skips segments that touch a NaN row)."""
    half = size * 0.6
    depth = size
    apex = np.array([0.0, 0.0, 0.0])
    c0 = np.array([-half, -half, depth])
    c1 = np.array([half, -half, depth])
    c2 = np.array([half, half, depth])
    c3 = np.array([-half, half, depth])
    nan = np.array([np.nan, np.nan, np.nan])
    return np.array([
        apex, c0, nan,
        apex, c1, nan,
        apex, c2, nan,
        apex, c3, nan,
        c0, c1, c2, c3, c0,
    ])


def transformed_frustum_vertices(pose, size=0.2):
    pts = frustum_vertices_local(size)
    R = pose[:3, :3]
    t = pose[:3, 3]
    return (R @ pts.T).T + t


def overlay_orb_keypoints(gray_image, max_features=500):
    """Detects ORB keypoints fresh (display-only, independent of the VO
    run's own descriptors) and draws them on a BGR copy of the image."""
    orb = cv2.ORB_create(nfeatures=max_features)
    kp = orb.detect(gray_image, None)
    bgr = cv2.cvtColor(gray_image, cv2.COLOR_GRAY2BGR)
    return cv2.drawKeypoints(bgr, kp, None, color=(0, 255, 0),
                              flags=cv2.DrawMatchesFlags_DRAW_RICH_KEYPOINTS)


class TrajectoryViewer:
    def __init__(self, history, left_image_paths, aligned_poses, gt_poses_matched,
                 window_size=(1280, 800), default_playback_fps=15.0):
        self.history = history
        self.left_image_paths = left_image_paths
        self.aligned_poses = aligned_poses  # {"imu_only":[...], "vision_only":[...], "fusion":[...]}
        self.gt_poses = gt_poses_matched
        self.n = len(history)

        self.current_idx = 0
        self.playing = False
        self.playback_fps = default_playback_fps
        self.visible = dict(DEFAULT_VISIBILITY)

        self._build_figure(window_size)

    # ---- GUI construction (manual-verification only) ----

    def _build_figure(self, window_size):
        dpi = 100.0
        self.fig = plt.figure(figsize=(window_size[0] / dpi, window_size[1] / dpi), dpi=dpi)
        try:
            self.fig.canvas.manager.set_window_title("VIO Trajectory Viewer")
        except Exception:
            pass

        self.ax3d = self.fig.add_axes([0.04, 0.30, 0.52, 0.66], projection="3d")
        self.ax_image = self.fig.add_axes([0.60, 0.42, 0.37, 0.54])
        self.ax_image.set_title("Camera 0 (ORB keypoints)")
        self.ax_image.axis("off")
        self.image_artist = self.ax_image.imshow(np.zeros((480, 752, 3), dtype=np.uint8))

        self.status_text = self.fig.text(0.60, 0.38, "", fontsize=9,
                                          verticalalignment="top", family="monospace")

        self._setup_3d_axes()
        self._setup_controls()

        self.timer = self.fig.canvas.new_timer(interval=self._interval_ms())
        self.timer.add_callback(self._on_timer)
        self.fig.canvas.mpl_connect("close_event", self._on_close)

    def _setup_3d_axes(self):
        ax = self.ax3d
        ax.set_title("3D Trajectories (growing replay)")
        ax.set_xlabel("X [m]")
        ax.set_ylabel("Y [m]")
        ax.set_zlabel("Z [m]")
        ax.grid(True)
        ax.scatter([0], [0], [0], color="black", s=30, label="Origin (W)")

        # Fixed, local world-frame reference axes (1 m each), per the
        # assignment's "fixed X/Y/Z axes, marked origin, meter units".
        ax.plot([0, 1], [0, 0], [0, 0], color="red", linewidth=1)
        ax.plot([0, 0], [0, 1], [0, 0], color="green", linewidth=1)
        ax.plot([0, 0], [0, 0], [0, 1], color="blue", linewidth=1)

        self.traj_lines = {}
        for name in TRAJ_COLORS:
            line, = ax.plot([], [], [], color=TRAJ_COLORS[name], linewidth=1.8, label=TRAJ_LABELS[name])
            line.set_visible(self.visible[name])
            self.traj_lines[name] = line

        self.frustum_line, = ax.plot([], [], [], color="darkorange", linewidth=1.5)

        ax.set_xlim(-1, 1)
        ax.set_ylim(-1, 1)
        ax.set_zlim(-1, 1)
        ax.legend(loc="upper left", fontsize=8)

    def _setup_controls(self):
        fig = self.fig
        self.btn_play = Button(fig.add_axes([0.04, 0.14, 0.09, 0.05]), "Play")
        self.btn_step = Button(fig.add_axes([0.15, 0.14, 0.09, 0.05]), "Step")
        self.btn_restart = Button(fig.add_axes([0.26, 0.14, 0.09, 0.05]), "Restart")
        self.btn_play.on_clicked(self._toggle_play)
        self.btn_step.on_clicked(self._on_step)
        self.btn_restart.on_clicked(self._on_restart)

        self.speed_slider = Slider(fig.add_axes([0.04, 0.08, 0.35, 0.03]),
                                    "Speed (fps)", 1.0, 60.0, valinit=self.playback_fps)
        self.speed_slider.on_changed(self._on_speed_changed)

        active = [self.visible[name] for name in TRAJ_COLORS]
        self.checks = CheckButtons(fig.add_axes([0.42, 0.02, 0.17, 0.14]),
                                    [TRAJ_LABELS[name] for name in TRAJ_COLORS], active)
        self.checks.on_clicked(self._on_visibility_toggled)

    def _interval_ms(self):
        return max(1, int(1000.0 / max(self.playback_fps, 1e-3)))

    def _toggle_play(self, event=None):
        self.playing = not self.playing
        self.btn_play.label.set_text("Pause" if self.playing else "Play")
        if self.playing:
            self.timer.interval = self._interval_ms()
            self.timer.start()
        else:
            self.timer.stop()

    def _on_step(self, event=None):
        self.playing = False
        self.btn_play.label.set_text("Play")
        self.timer.stop()
        self._advance_to(min(self.current_idx + 1, self.n - 1))

    def _on_restart(self, event=None):
        self.playing = False
        self.btn_play.label.set_text("Play")
        self.timer.stop()
        self.current_idx = 0
        self._refresh_display()

    def _on_speed_changed(self, value):
        self.playback_fps = value
        self.timer.interval = self._interval_ms()

    def _on_visibility_toggled(self, label):
        name = LABEL_TO_NAME[label]
        self.visible[name] = not self.visible[name]
        self.traj_lines[name].set_visible(self.visible[name])
        self.fig.canvas.draw_idle()

    def _on_timer(self):
        if not self.playing:
            return
        if self.current_idx < self.n - 1:
            self._advance_to(self.current_idx + 1)
        else:
            self._toggle_play()  # auto-pause at the end of the run

    def _on_close(self, event):
        self.playing = False
        try:
            self.timer.stop()
        except Exception:
            pass

    # ---- display update ----

    def _advance_to(self, idx):
        self.current_idx = idx
        self._refresh_display()

    def _refresh_display(self):
        idx = self.current_idx

        for name, poses in self.aligned_poses.items():
            pos = np.array([T[:3, 3] for T in poses[:idx + 1]])
            if len(pos):
                self.traj_lines[name].set_data_3d(pos[:, 0], pos[:, 1], pos[:, 2])

        gt_pos = np.array([T[:3, 3] for T in self.gt_poses[:idx + 1]])
        if len(gt_pos):
            self.traj_lines["ground_truth"].set_data_3d(gt_pos[:, 0], gt_pos[:, 1], gt_pos[:, 2])

        fusion_pose = self.aligned_poses["fusion"][idx]
        fverts = transformed_frustum_vertices(fusion_pose)
        self.frustum_line.set_data_3d(fverts[:, 0], fverts[:, 1], fverts[:, 2])

        self._autoscale()

        fs = self.history[idx]
        p = fusion_pose[:3, 3]
        self.status_text.set_text(
            f"frame {fs.frame_id} / {self.n - 1}\n"
            f"t = {fs.timestamp_s:.2f} s\n"
            f"XYZ = ({p[0]:.2f}, {p[1]:.2f}, {p[2]:.2f}) m\n"
            f"status = {fs.tracking_status}\n"
            f"visual_update = {fs.visual_update_applied}\n"
            f"orb_matches = {fs.num_orb_matches}\n"
            f"pnp_inliers = {fs.num_pnp_inliers}"
        )

        img = cv2.imread(self.left_image_paths[idx], cv2.IMREAD_GRAYSCALE)
        if img is not None:
            overlay = overlay_orb_keypoints(img)
            cv2.putText(overlay, f"frame {fs.frame_id}  status={fs.tracking_status}",
                        (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            self.image_artist.set_data(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB))

        self.fig.canvas.draw_idle()

    def _autoscale(self):
        idx = self.current_idx
        pts = [np.zeros((1, 3))]
        for name, poses in self.aligned_poses.items():
            if self.visible[name]:
                pts.append(np.array([T[:3, 3] for T in poses[:idx + 1]]))
        if self.visible["ground_truth"]:
            pts.append(np.array([T[:3, 3] for T in self.gt_poses[:idx + 1]]))
        all_pts = np.vstack([p for p in pts if len(p)])

        lower = all_pts.min(axis=0)
        upper = all_pts.max(axis=0)
        center = (lower + upper) / 2.0
        radius = max((upper - lower).max() / 2.0 * 1.2, 1.0)
        new_lower, new_upper = center - radius, center + radius

        cur_lower = np.array([self.ax3d.get_xlim()[0], self.ax3d.get_ylim()[0], self.ax3d.get_zlim()[0]])
        cur_upper = np.array([self.ax3d.get_xlim()[1], self.ax3d.get_ylim()[1], self.ax3d.get_zlim()[1]])
        # Only ever expand (never shrink) while playing, so the view doesn't
        # jitter/rescale on every single frame.
        if np.any(new_lower < cur_lower) or np.any(new_upper > cur_upper):
            self.ax3d.set_xlim(new_lower[0], new_upper[0])
            self.ax3d.set_ylim(new_lower[1], new_upper[1])
            self.ax3d.set_zlim(new_lower[2], new_upper[2])

    def run(self):
        self._refresh_display()
        plt.show()

    def save_video(self, path, fps=15.0, stride=1, max_frames=None, scale=0.5):
        """Renders the frame-by-frame replay to an MP4 file by driving the
        same _refresh_display() draw path the interactive Play button uses
        (growing trajectories + camera panel + status text, frame by
        frame), then grabbing each drawn frame straight off the figure
        canvas -- so the video is exactly what the live viewer shows, with
        no separate screen-recording step needed. `stride` samples every
        Nth frame (for a shorter file on a long run); `max_frames` caps how
        many camera frames are rendered; `scale` downsizes each captured
        frame before writing (the figure canvas renders at 2x on a Retina
        display, so 0.5 recovers the figure's nominal pixel size).

        Uses the 'mp4v' fourcc: 'avc1'/H.264 was tried first, but on this
        machine's OpenCV/ffmpeg build it silently falls back to a tag that
        is NOT actually compressed (672 MB for this run, vs 320 MB with
        plain mp4v for the same content) -- so mp4v is in fact the smaller,
        more reliable option here, not a lesser fallback."""
        n = self.n if max_frames is None else min(max_frames, self.n)
        writer = None
        try:
            for idx in range(0, n, max(1, stride)):
                self._advance_to(idx)
                self.fig.canvas.draw()
                frame_rgba = np.asarray(self.fig.canvas.buffer_rgba())
                frame_bgr = cv2.cvtColor(frame_rgba, cv2.COLOR_RGBA2BGR)
                if scale != 1.0:
                    frame_bgr = cv2.resize(frame_bgr, None, fx=scale, fy=scale,
                                            interpolation=cv2.INTER_AREA)
                if writer is None:
                    h, w = frame_bgr.shape[:2]
                    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
                writer.write(frame_bgr)
        finally:
            if writer is not None:
                writer.release()
