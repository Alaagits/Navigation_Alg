"""
StereoVisualOdometry: ORB-based, stereo, frame-to-frame visual odometry.

Pipeline per frame:
  1. Rectify left/right images (stereo calibration computed once at init).
  2. Extract ORB keypoints + binary descriptors on both rectified images.
  3. Match left<->right descriptors (Hamming distance, ratio test + epipolar/
     disparity geometric check) and triangulate matched pairs to metric-scale
     3D points in the *current* rectified-cam0 frame.
  4. Match current-frame left descriptors against the *previous* frame's left
     descriptors (Hamming distance, ratio test + mutual cross-check) to find
     2D-3D correspondences between the previous frame's triangulated
     landmarks and the current frame's keypoints.
  5. Solve PnP+RANSAC for the previous->current camera motion, and compose it
     into the running metric-scale world trajectory.

All poses are expressed in a single consistent "rectified cam0" frame (the
stereo-rectification rotation R0 is fixed once at construction time, so this
is a valid, unchanging rigid frame for the whole sequence -- documented in
README.md rather than undone per-frame).

Convention note (non-obvious, documented once here): cv2.solvePnPRansac with
objectPoints = previous frame's 3D landmarks and imagePoints = current
frame's 2D keypoints returns (R, t) such that:
    p_current_frame = R @ p_previous_frame + t
i.e. T_rel = T_{current<-previous}. To compose into the world trajectory we
therefore need its inverse:
    T_world_current = T_world_previous @ inv(T_rel)
"""
from dataclasses import dataclass, field

import cv2
import numpy as np

from vio.geometry_utils import make_T, se3_inverse, se3_compose


@dataclass
class VOConfig:
    orb_n_features: int = 2000
    lowe_ratio: float = 0.75
    stereo_max_y_diff_px: float = 2.0
    stereo_min_disparity: float = 1.0
    stereo_max_disparity: float = 128.0
    pnp_reproj_error_px: float = 2.0
    pnp_min_inliers: int = 15
    pnp_confidence: float = 0.999
    pnp_iterations: int = 200


@dataclass
class VOResult:
    success: bool
    T_rel: np.ndarray            # T_{current<-previous}, identity if not success
    num_candidate_matches: int   # frame-to-frame candidate matches (pre-RANSAC)
    num_pnp_inliers: int
    num_stereo_matches: int      # left-right matches triangulated this frame
    keypoints_left: list = field(default_factory=list)   # for overlay drawing
    inlier_mask: np.ndarray = None


class StereoVisualOdometry:
    def __init__(self, cam0_calib, cam1_calib, T_cam1_cam0, config: VOConfig = None):
        self.cfg = config or VOConfig()
        self._build_rectification(cam0_calib, cam1_calib, T_cam1_cam0)

        self.orb = cv2.ORB_create(nfeatures=self.cfg.orb_n_features)
        self.bf = cv2.BFMatcher(cv2.NORM_HAMMING)

        # Previous-frame state (reset by reset()).
        self._prev_kp = None
        self._prev_desc = None
        self._prev_pts3d = None
        self._has_prev = False

    def _build_rectification(self, cam0_calib, cam1_calib, T_cam1_cam0):
        R = T_cam1_cam0[:3, :3]
        t = T_cam1_cam0[:3, 3].reshape(3, 1)
        size = cam0_calib.resolution  # (w, h)
        R0, R1, P0, P1, Q, roi0, roi1 = cv2.stereoRectify(
            cam0_calib.K, cam0_calib.dist_coeffs,
            cam1_calib.K, cam1_calib.dist_coeffs,
            size, R, t,
            flags=cv2.CALIB_ZERO_DISPARITY, alpha=0,
        )
        self.map0x, self.map0y = cv2.initUndistortRectifyMap(
            cam0_calib.K, cam0_calib.dist_coeffs, R0, P0, size, cv2.CV_32FC1)
        self.map1x, self.map1y = cv2.initUndistortRectifyMap(
            cam1_calib.K, cam1_calib.dist_coeffs, R1, P1, size, cv2.CV_32FC1)
        self.P0 = P0
        self.P1 = P1
        self.R0 = R0  # rotation from the physical cam0 frame into the rectified cam0 frame
        self.K_rect = P0[:, :3]
        # Baseline (meters) recovered from the rectified projection matrices:
        # P1 = K_rect @ [I | t_rect], with t_rect_x = -baseline.
        self.baseline_m = -P1[0, 3] / P1[0, 0]

    def reset(self):
        self._prev_kp = None
        self._prev_desc = None
        self._prev_pts3d = None
        self._has_prev = False

    def rectify_pair(self, img_left, img_right):
        left_rect = cv2.remap(img_left, self.map0x, self.map0y, cv2.INTER_LINEAR)
        right_rect = cv2.remap(img_right, self.map1x, self.map1y, cv2.INTER_LINEAR)
        return left_rect, right_rect

    def _match_ratio_test(self, desc_a, desc_b, ratio):
        """knn (k=2) Hamming matching + Lowe's ratio test, returns list of
        cv2.DMatch with queryIdx into desc_a, trainIdx into desc_b."""
        if desc_a is None or desc_b is None or len(desc_a) < 2 or len(desc_b) < 2:
            return []
        knn = self.bf.knnMatch(desc_a, desc_b, k=2)
        good = []
        for pair in knn:
            if len(pair) < 2:
                continue
            m, n = pair
            if m.distance < ratio * n.distance:
                good.append(m)
        return good

    def _mutual_cross_check(self, desc_a, desc_b, matches_ab):
        """Keep only matches that are also each other's best match in the
        reverse direction (symmetric/cross-check rejection of ambiguous
        matches, in addition to the ratio test)."""
        if not matches_ab:
            return []
        knn_ba = self.bf.knnMatch(desc_b, desc_a, k=1)
        best_ba = {m[0].queryIdx: m[0].trainIdx for m in knn_ba if m}
        return [m for m in matches_ab if best_ba.get(m.trainIdx) == m.queryIdx]

    def _stereo_match_and_triangulate(self, kp_l, desc_l, kp_r, desc_r):
        matches = self._match_ratio_test(desc_l, desc_r, self.cfg.lowe_ratio)
        matches = self._mutual_cross_check(desc_l, desc_r, matches)

        pts_l, pts_r, keep_l_idx = [], [], []
        for m in matches:
            pl = kp_l[m.queryIdx].pt
            pr = kp_r[m.trainIdx].pt
            y_diff = abs(pl[1] - pr[1])
            disparity = pl[0] - pr[0]
            if y_diff > self.cfg.stereo_max_y_diff_px:
                continue
            if not (self.cfg.stereo_min_disparity <= disparity <= self.cfg.stereo_max_disparity):
                continue
            pts_l.append(pl)
            pts_r.append(pr)
            keep_l_idx.append(m.queryIdx)

        if len(pts_l) < 8:
            return np.empty((0, 3)), [], np.empty((0, 32), dtype=np.uint8), 0

        pts_l = np.array(pts_l, dtype=np.float64).T  # 2xN
        pts_r = np.array(pts_r, dtype=np.float64).T
        pts4d = cv2.triangulatePoints(self.P0, self.P1, pts_l, pts_r)
        pts3d = (pts4d[:3] / pts4d[3]).T  # Nx3

        # keep only points with positive depth (in front of the camera)
        valid = pts3d[:, 2] > 0
        pts3d = pts3d[valid]
        keep_l_idx = [idx for idx, v in zip(keep_l_idx, valid) if v]
        kept_kp = [kp_l[i] for i in keep_l_idx]
        kept_desc = desc_l[keep_l_idx]
        return pts3d, kept_kp, kept_desc, len(matches)

    def process(self, img_left_raw, img_right_raw):
        """Process one stereo pair. Returns VOResult. Call in strictly
        increasing frame order; internally tracks previous-frame state."""
        left, right = self.rectify_pair(img_left_raw, img_right_raw)
        kp_l, desc_l = self.orb.detectAndCompute(left, None)
        kp_r, desc_r = self.orb.detectAndCompute(right, None)

        pts3d, kept_kp, kept_desc, num_stereo_matches = self._stereo_match_and_triangulate(
            kp_l, desc_l, kp_r, desc_r)

        result = VOResult(
            success=False,
            T_rel=np.eye(4),
            num_candidate_matches=0,
            num_pnp_inliers=0,
            num_stereo_matches=num_stereo_matches,
            keypoints_left=kp_l if kp_l is not None else [],
        )

        if self._has_prev and len(kept_kp) >= 4 and self._prev_desc is not None:
            matches = self._match_ratio_test(kept_desc, self._prev_desc, self.cfg.lowe_ratio)
            matches = self._mutual_cross_check(kept_desc, self._prev_desc, matches)
            result.num_candidate_matches = len(matches)

            if len(matches) >= 6:
                obj_pts = np.array([self._prev_pts3d[m.trainIdx] for m in matches])
                img_pts = np.array([kept_kp[m.queryIdx].pt for m in matches])

                ok, rvec, tvec, inliers = cv2.solvePnPRansac(
                    obj_pts.astype(np.float64), img_pts.astype(np.float64),
                    self.K_rect, None,
                    reprojectionError=self.cfg.pnp_reproj_error_px,
                    confidence=self.cfg.pnp_confidence,
                    iterationsCount=self.cfg.pnp_iterations,
                    flags=cv2.SOLVEPNP_ITERATIVE,
                )
                num_inliers = 0 if inliers is None else len(inliers)
                if ok and num_inliers >= self.cfg.pnp_min_inliers:
                    R_rel, _ = cv2.Rodrigues(rvec)
                    result.T_rel = make_T(R_rel, tvec.reshape(3))
                    result.num_pnp_inliers = num_inliers
                    result.success = True
                    mask = np.zeros(len(matches), dtype=bool)
                    mask[inliers.flatten()] = True
                    result.inlier_mask = mask

        # Current frame becomes "previous" for the next call.
        self._prev_kp = kept_kp
        self._prev_desc = kept_desc
        self._prev_pts3d = pts3d
        self._has_prev = len(kept_kp) > 0

        return result

    @staticmethod
    def compose_world_pose(T_world_prev, T_rel):
        """T_rel is T_{current<-previous}; returns T_world_current."""
        return se3_compose(T_world_prev, se3_inverse(T_rel))

    def T_body_to_rectified_cam0(self, T_B_cam0_phys):
        """Fixed extrinsic from the rectified-cam0 frame to the body/IMU
        frame: T_B_C0r = T_B_cam0_phys @ T_C0r_to_C0, where T_C0r_to_C0 =
        [R0^T | 0] undoes the stereo-rectification rotation. Pass the
        caller's T_B_cam0_phys (cam0_calib.T_BS from DatasetReader)."""
        T_C0r_to_C0 = make_T(self.R0.T, np.zeros(3))
        return se3_compose(T_B_cam0_phys, T_C0r_to_C0)
