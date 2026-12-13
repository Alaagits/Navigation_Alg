"""
TrajectoryViewer: interactive replay of an already-computed VIO run (Open3D
GUI window for the 3D trajectories + a separate cv2 window for the
synchronized camera image panel, per the assignment's Sec. 3 requirements).

Design note: the underlying estimation (run_vio.py) is strictly causal --
every pose in `history` was produced frame-by-frame with no look-ahead and
no Ground Truth. This viewer REPLAYS that stored, already-causally-computed
result so Play/Pause/Step/Restart/Speed are simple and responsive; it never
reveals a pose the estimator hadn't "seen" yet at a given replay index (the
trajectories are built up to `current_idx` only -- "do not display the
entire trajectory in advance").

Pure, independently-testable geometry helpers are kept separate from the
Open3D GUI wiring (window/buttons/tick loop) below, since the GUI loop
itself can only be verified by a human looking at the window.
"""
import time

import cv2
import numpy as np
import open3d as o3d

TRAJ_COLORS = {
    "imu_only": (0.8, 0.1, 0.1),
    "vision_only": (0.1, 0.3, 0.9),
    "fusion": (0.1, 0.7, 0.2),
    "ground_truth": (0.0, 0.0, 0.0),
}


def make_grid(extent=10.0, step=1.0, z=0.0):
    """XY-plane reference grid as a LineSet, centered at the origin."""
    n = int(extent / step)
    points = []
    lines = []
    for i in range(-n, n + 1):
        idx0 = len(points)
        points.append([i * step, -extent, z])
        points.append([i * step, extent, z])
        lines.append([idx0, idx0 + 1])
        idx0 = len(points)
        points.append([-extent, i * step, z])
        points.append([extent, i * step, z])
        lines.append([idx0, idx0 + 1])
    grid = o3d.geometry.LineSet()
    grid.points = o3d.utility.Vector3dVector(np.array(points))
    grid.lines = o3d.utility.Vector2iVector(np.array(lines))
    grid.paint_uniform_color([0.7, 0.7, 0.7])
    return grid


def make_frustum_template(size=0.2):
    """Canonical camera-frustum wireframe (apex at origin, looking down +Z),
    to be transformed by a pose each frame (never mutated in place -- callers
    should re-create or deep-copy this before transforming)."""
    apex = [0, 0, 0]
    half = size * 0.6
    depth = size
    corners = [
        [-half, -half, depth], [half, -half, depth],
        [half, half, depth], [-half, half, depth],
    ]
    points = [apex] + corners
    lines = [
        [0, 1], [0, 2], [0, 3], [0, 4],
        [1, 2], [2, 3], [3, 4], [4, 1],
    ]
    frustum = o3d.geometry.LineSet()
    frustum.points = o3d.utility.Vector3dVector(np.array(points, dtype=float))
    frustum.lines = o3d.utility.Vector2iVector(np.array(lines))
    frustum.paint_uniform_color([1.0, 0.6, 0.0])
    return frustum


def transformed_frustum(pose, size=0.2):
    f = make_frustum_template(size)
    f.transform(pose)
    return f


def make_trajectory_lineset(positions, color):
    """positions: (N,3) array, N>=0. Returns a LineSet with N-1 segments (a
    single point yields an empty-but-valid LineSet)."""
    ls = o3d.geometry.LineSet()
    if len(positions) < 2:
        ls.points = o3d.utility.Vector3dVector(np.asarray(positions).reshape(-1, 3))
        ls.lines = o3d.utility.Vector2iVector(np.zeros((0, 2), dtype=int))
    else:
        n = len(positions)
        lines = np.column_stack([np.arange(n - 1), np.arange(1, n)])
        ls.points = o3d.utility.Vector3dVector(np.asarray(positions))
        ls.lines = o3d.utility.Vector2iVector(lines)
    ls.paint_uniform_color(list(color))
    return ls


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
        self._last_advance_time = 0.0
        self.visible = {name: True for name in TRAJ_COLORS}

        self._window_size = window_size
        self._init_gui()

    # ---- GUI construction (manual-verification only) ----

    def _init_gui(self):
        import open3d.visualization.gui as gui
        import open3d.visualization.rendering as rendering
        self._gui = gui
        self._rendering = rendering

        self.app = gui.Application.instance
        self.app.initialize()
        self.window = self.app.create_window("VIO Trajectory Viewer", *self._window_size)

        self.scene_widget = gui.SceneWidget()
        self.scene_widget.scene = rendering.Open3DScene(self.window.renderer)
        self.scene_widget.scene.set_background([1, 1, 1, 1])
        self.window.add_child(self.scene_widget)

        self._material = rendering.MaterialRecord()
        self._material.shader = "unlitLine"
        self._material.line_width = 2.0

        all_positions = []
        for poses in self.aligned_poses.values():
            all_positions.extend([T[:3, 3] for T in poses])
        all_positions.extend([T[:3, 3] for T in self.gt_poses])
        all_positions = np.array(all_positions)
        center = all_positions.mean(axis=0) if len(all_positions) else np.zeros(3)
        extent = float(np.max(np.linalg.norm(all_positions - center, axis=1))) if len(all_positions) else 5.0
        extent = max(extent, 1.0)

        self.scene_widget.scene.add_geometry("axes", o3d.geometry.TriangleMesh.create_coordinate_frame(
            size=max(0.5, extent * 0.1)), self._material_lit())
        self.scene_widget.scene.add_geometry("grid", make_grid(extent=extent * 1.5, step=max(0.5, extent / 10)),
                                              self._material)

        bounds = o3d.geometry.AxisAlignedBoundingBox(center - extent, center + extent)
        self.scene_widget.setup_camera(60, bounds, center)

        for name in TRAJ_COLORS:
            self.scene_widget.scene.add_geometry(f"traj_{name}", make_trajectory_lineset(
                np.zeros((0, 3)), TRAJ_COLORS[name]), self._material)
        self.scene_widget.scene.add_geometry("frustum", make_frustum_template(), self._material)

        self._build_side_panel(gui)
        self.window.set_on_layout(self._on_layout)
        self.window.set_on_tick_event(self._on_tick)

        cv2.namedWindow("Camera View - cam0", cv2.WINDOW_NORMAL)

    def _material_lit(self):
        m = self._rendering.MaterialRecord()
        m.shader = "defaultLit"
        return m

    def _build_side_panel(self, gui):
        em = self.window.theme.font_size
        self.panel = gui.Vert(0.5 * em, gui.Margins(0.5 * em, 0.5 * em, 0.5 * em, 0.5 * em))

        controls = gui.Horiz(0.25 * em)
        self.btn_play = gui.Button("Play")
        self.btn_play.set_on_clicked(self._toggle_play)
        btn_step = gui.Button("Step")
        btn_step.set_on_clicked(self._on_step)
        btn_restart = gui.Button("Restart")
        btn_restart.set_on_clicked(self._on_restart)
        controls.add_child(self.btn_play)
        controls.add_child(btn_step)
        controls.add_child(btn_restart)
        self.panel.add_child(controls)

        self.panel.add_child(gui.Label("Playback speed (fps)"))
        speed_slider = gui.Slider(gui.Slider.DOUBLE)
        speed_slider.set_limits(1.0, 60.0)
        speed_slider.double_value = self.playback_fps
        speed_slider.set_on_value_changed(self._on_speed_changed)
        self.panel.add_child(speed_slider)

        self.panel.add_child(gui.Label("Visibility"))
        for name in TRAJ_COLORS:
            cb = gui.Checkbox(name)
            cb.checked = True
            cb.set_on_checked(self._make_visibility_callback(name))
            self.panel.add_child(cb)

        self.status_label = gui.Label("frame 0 / %d" % self.n)
        self.panel.add_child(self.status_label)

        self.window.add_child(self.panel)

    def _on_layout(self, layout_context):
        r = self.window.content_rect
        panel_width = 20 * self.window.theme.font_size
        self.panel.frame = self._gui.Rect(r.get_right() - panel_width, r.y, panel_width, r.height)
        self.scene_widget.frame = self._gui.Rect(r.x, r.y, r.width - panel_width, r.height)

    def _make_visibility_callback(self, name):
        def _cb(checked):
            self.visible[name] = checked
            self.scene_widget.scene.show_geometry(f"traj_{name}", checked)
        return _cb

    def _toggle_play(self):
        self.playing = not self.playing
        self.btn_play.text = "Pause" if self.playing else "Play"

    def _on_step(self):
        self.playing = False
        self.btn_play.text = "Play"
        self._advance_to(min(self.current_idx + 1, self.n - 1))

    def _on_restart(self):
        self.playing = False
        self.btn_play.text = "Play"
        self.current_idx = 0
        self._refresh_display(reset=True)

    def _on_speed_changed(self, value):
        self.playback_fps = value

    def _on_tick(self):
        if self.playing and self.current_idx < self.n - 1:
            now = time.time()
            if now - self._last_advance_time >= 1.0 / max(self.playback_fps, 1e-3):
                self._advance_to(self.current_idx + 1)
                self._last_advance_time = now
        return True

    # ---- display update ----

    def _advance_to(self, idx):
        self.current_idx = idx
        self._refresh_display()

    def _refresh_display(self, reset=False):
        idx = self.current_idx
        for name, poses in self.aligned_poses.items():
            pos = np.array([T[:3, 3] for T in poses[:idx + 1]])
            self.scene_widget.scene.remove_geometry(f"traj_{name}")
            self.scene_widget.scene.add_geometry(f"traj_{name}", make_trajectory_lineset(
                pos, TRAJ_COLORS[name]), self._material)
            self.scene_widget.scene.show_geometry(f"traj_{name}", self.visible[name])

        gt_pos = np.array([T[:3, 3] for T in self.gt_poses[:idx + 1]])
        self.scene_widget.scene.remove_geometry("traj_ground_truth")
        self.scene_widget.scene.add_geometry("traj_ground_truth", make_trajectory_lineset(
            gt_pos, TRAJ_COLORS["ground_truth"]), self._material)
        self.scene_widget.scene.show_geometry("traj_ground_truth", self.visible["ground_truth"])

        fusion_pose = self.aligned_poses["fusion"][idx]
        self.scene_widget.scene.remove_geometry("frustum")
        self.scene_widget.scene.add_geometry("frustum", transformed_frustum(fusion_pose), self._material)

        fs = self.history[idx]
        p = fusion_pose[:3, 3]
        self.status_label.text = (
            f"frame {fs.frame_id} / {self.n - 1}  t={fs.timestamp_s:.2f}s\n"
            f"XYZ=({p[0]:.2f}, {p[1]:.2f}, {p[2]:.2f})  status={fs.tracking_status}\n"
            f"visual_update={fs.visual_update_applied}  "
            f"orb_matches={fs.num_orb_matches}  pnp_inliers={fs.num_pnp_inliers}"
        )

        img = cv2.imread(self.left_image_paths[idx], cv2.IMREAD_GRAYSCALE)
        if img is not None:
            overlay = overlay_orb_keypoints(img)
            cv2.putText(overlay, f"frame {fs.frame_id}  status={fs.tracking_status}",
                        (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            cv2.imshow("Camera View - cam0", overlay)
        cv2.waitKey(1)

    def run(self):
        self._refresh_display()
        self.app.run()
        cv2.destroyAllWindows()
