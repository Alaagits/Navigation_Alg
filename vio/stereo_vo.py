"""
StereoVisualOdometry: ORB-based, stereo visual odometry with a persistent
local landmark map (frame-to-map matching, not just frame-to-frame).

Pipeline per frame:
  1. Rectify left/right images (stereo calibration computed once at init).
  2. Extract ORB keypoints + binary descriptors on both rectified images.
  3. Match left<->right descriptors (Hamming distance, ratio test + epipolar/
     disparity geometric check) and triangulate matched pairs to metric-scale
     3D points in the *current* rectified-cam0 camera frame.
  4. Query the persistent landmark map (3D points in the WORLD frame, built
     up from earlier frames) for landmarks within `map_match_radius_m` of the
     last known camera position, and match their descriptors against *all*
     of the current frame's keypoints (Hamming, ratio test + cross-check) to
     get 2D<->3D correspondences.
  5. Solve PnP+RANSAC directly for the ABSOLUTE camera pose in the world
     frame from those correspondences (not a frame-to-frame relative pose).
  6. Fallback: if the map does not yet have enough nearby landmarks, or the
     map-based PnP does not get enough inliers (e.g. very early in the run,
     before the map is populated, or just after a brief tracking gap), fall
     back to the original frame-to-frame relative PnP against the
     immediately previous frame's triangulated points, composed onto the
     last known world pose.
  7. Update the map: landmarks matched (as PnP inliers) this frame have their
     "last seen" frame index refreshed; this frame's newly stereo-
     triangulated points that were NOT already matched into the map are
     transformed into the world frame (using the pose just estimated) and
     added as new landmarks.

Why a map instead of only frame-to-frame matching: frame-to-frame-only VO
composes every new relative pose onto the previous one, so estimation error
is permanently baked in and compounds every single frame (pure dead
reckoning on top of noisy relative motions). Matching against a persistent,
world-anchored landmark map lets many frames re-observe the SAME 3D points
(including points first triangulated tens or hundreds of frames earlier, or
re-seen after the rig revisits a spot in the room), so each frame's absolute
pose is re-anchored to that shared, non-drifting reference rather than only
to its immediate predecessor. This is the single biggest lever on
accumulated drift (ATE) for this kind of short indoor sequence, and is the
documented reason this project moved from pure frame-to-frame matching to a
frame-to-map design (see README.md "Limitations / Simplifications").

All poses are expressed in a single consistent "rectified cam0" frame (the
stereo-rectification rotation R0 is fixed once at construction time, so this
is a valid, unchanging rigid frame for the whole sequence -- documented in
README.md rather than undone per-frame). The map's 3D points live in this
same frame, anchored at the identity pose of frame 0 (the assignment's
required world-frame origin convention).

Convention note (non-obvious, documented once here): cv2.solvePnPRansac with
objectPoints = world-frame 3D points and imagePoints = current frame's 2D
keypoints returns (R, t) such that:
    p_camera = R @ p_world + t
i.e. T_cam_world = T_{camera<-world}. The pose we want to report/store is its
inverse, T_world_camera = T_{world<-camera}.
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
    # --- Local landmark map (frame-to-map matching) ---
    map_match_radius_m: float = 3.0      # only landmarks within this of the last pose are matching candidates
    map_min_landmarks_for_pnp: int = 15  # minimum nearby landmarks before attempting map-based PnP at all
    map_min_correspondences: int = 8     # minimum 2D<->3D matches (post ratio+cross-check) before solving PnP
    map_max_landmarks: int = 200_000     # soft cap; oldest (least-recently-seen) landmarks evicted beyond this
    map_max_candidates: int = 2500       # bounds per-frame Hamming-match cost regardless of how large the
                                          # nearby-landmark set grows (deterministic random subsample beyond this)
    map_proj_gate_px: float = 60.0       # reject a map match if the landmark, projected via the last known
                                          # pose, lands farther than this (px) from its matched keypoint


@dataclass
class VOResult:
    success: bool
    T_world_c0r: np.ndarray      # absolute pose T_{world<-camera} in the rectified-cam0 world frame
    num_candidate_matches: int   # 2D<->3D (map) or 2D<->2D (frame-to-frame fallback) candidates, pre-RANSAC
    num_pnp_inliers: int
    num_stereo_matches: int      # left-right matches triangulated this frame
    used_local_map: bool = False  # True if the pose this frame came from the landmark map (not the f2f fallback)
    keypoints_left: list = field(default_factory=list)   # for overlay drawing
    inlier_mask: np.ndarray = None


def _transform_points(T, pts):
    """Apply a 4x4 rigid transform to an (N,3) array of points: p' = R@p + t."""
    if len(pts) == 0:
        return np.empty((0, 3))
    return (T[:3, :3] @ pts.T).T + T[:3, 3]


_SUBPIX_CRITERIA = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01)


def _refine_keypoints_subpixel(gray_image, keypoints, win_size=5):
    """Refine ORB keypoint locations to sub-pixel accuracy (cv2.cornerSubPix)
    in place of their integer-pixel FAST detections, keeping each keypoint's
    already-computed descriptor (a <1 px shift does not invalidate BRIEF's
    sampling pattern). This matters for stereo triangulation specifically:
    depth = baseline*focal/disparity, and an integer-pixel disparity (the
    difference of two integer-quantized keypoint locations) carries up to
    ~1 px of quantization error, which is a multi-percent *systematic* depth
    bias at this rig's typical indoor ranges (disparities of only 15-50 px) --
    exactly the kind of error a single rigid, no-scale GT alignment cannot
    absorb. Returns a new list of cv2.KeyPoint with refined .pt."""
    if not keypoints:
        return keypoints
    pts = np.array([kp.pt for kp in keypoints], dtype=np.float32).reshape(-1, 1, 2)
    cv2.cornerSubPix(gray_image, pts, (win_size, win_size), (-1, -1), _SUBPIX_CRITERIA)
    refined = pts.reshape(-1, 2)
    return [
        cv2.KeyPoint(float(x), float(y), kp.size, kp.angle, kp.response, kp.octave, kp.class_id)
        for kp, (x, y) in zip(keypoints, refined)
    ]


def _project_points(T_world_cam, K, pts_world):
    """Project (N,3) world points into pixel coordinates using camera pose
    T_world_cam (world<-camera) and intrinsics K. Returns (uv (N,2), valid
    (N,) bool -- False where the point is behind the camera)."""
    if len(pts_world) == 0:
        return np.empty((0, 2)), np.empty(0, dtype=bool)
    T_cam_world = se3_inverse(T_world_cam)
    pts_cam = _transform_points(T_cam_world, pts_world)
    z = pts_cam[:, 2]
    valid = z > 1e-6
    uv = np.full((len(pts_world), 2), np.inf)
    uv[valid, 0] = K[0, 0] * pts_cam[valid, 0] / z[valid] + K[0, 2]
    uv[valid, 1] = K[1, 1] * pts_cam[valid, 1] / z[valid] + K[1, 2]
    return uv, valid


class _LandmarkMap:
    """Persistent map of (world-frame 3D point, ORB descriptor) landmarks,
    queried by spatial proximity. Grows by amortized-doubling preallocated
    buffers so a 2900-frame run doesn't pay O(n^2) from repeated np.vstack."""

    def __init__(self, max_landmarks=200_000, initial_capacity=4096):
        self.max_landmarks = max_landmarks
        self._cap = min(initial_capacity, max_landmarks) or 1
        self._n = 0
        self.points = np.zeros((self._cap, 3), dtype=np.float64)
        self.descriptors = np.zeros((self._cap, 32), dtype=np.uint8)
        self.last_seen = np.zeros(self._cap, dtype=np.int64)
        # Deterministic RNG (fixed seed) for the candidate-count cap below --
        # keeps the run reproducible (course requirement) despite the subsampling.
        self._rng = np.random.default_rng(1234)

    def __len__(self):
        return self._n

    def _grow(self, min_extra):
        new_cap = min(max(self._cap * 2, self._n + min_extra), self.max_landmarks)
        if new_cap <= self._cap:
            return
        points = np.zeros((new_cap, 3), dtype=np.float64)
        descriptors = np.zeros((new_cap, 32), dtype=np.uint8)
        last_seen = np.zeros(new_cap, dtype=np.int64)
        points[:self._n] = self.points[:self._n]
        descriptors[:self._n] = self.descriptors[:self._n]
        last_seen[:self._n] = self.last_seen[:self._n]
        self.points, self.descriptors, self.last_seen = points, descriptors, last_seen
        self._cap = new_cap

    def query_nearby(self, position, radius, max_candidates=None):
        """Indices of landmarks within `radius` of `position`. When the
        working area is small (as in this dataset -- the whole run stays
        within a few cubic meters) the radius alone can match almost the
        entire map, which would make the per-frame Hamming match cost grow
        with the length of the run already processed (effectively O(n^2)
        total). `max_candidates` bounds the per-frame matching cost to a
        constant regardless of map size, by deterministically subsampling
        down to that many candidates when there are more."""
        if self._n == 0:
            return np.empty(0, dtype=np.int64)
        d = np.linalg.norm(self.points[:self._n] - position, axis=1)
        idx = np.nonzero(d <= radius)[0]
        if max_candidates is not None and len(idx) > max_candidates:
            idx = self._rng.choice(idx, size=max_candidates, replace=False)
        return idx

    def touch(self, idx, frame_id):
        if len(idx):
            self.last_seen[np.asarray(idx, dtype=np.int64)] = frame_id

    def add(self, points, descriptors, frame_id):
        m = len(points)
        if m == 0:
            return
        if self._n + m > self._cap:
            self._grow(m)
        if self._n + m > self._cap:
            # Hard cap reached: evict the globally least-recently-seen
            # landmarks to make room (soft safety bound -- not expected to
            # trigger on the course dataset's scale).
            n_evict = (self._n + m) - self._cap
            order = np.argsort(self.last_seen[:self._n])
            keep = np.sort(order[n_evict:])
            self._n = len(keep)
            self.points[:self._n] = self.points[keep]
            self.descriptors[:self._n] = self.descriptors[keep]
            self.last_seen[:self._n] = self.last_seen[keep]
        self.points[self._n:self._n + m] = points
        self.descriptors[self._n:self._n + m] = descriptors
        self.last_seen[self._n:self._n + m] = frame_id
        self._n += m


class StereoVisualOdometry:
    def __init__(self, cam0_calib, cam1_calib, T_cam1_cam0, config: VOConfig = None):
        self.cfg = config or VOConfig()
        self._build_rectification(cam0_calib, cam1_calib, T_cam1_cam0)

        self.orb = cv2.ORB_create(nfeatures=self.cfg.orb_n_features)
        self.bf = cv2.BFMatcher(cv2.NORM_HAMMING)

        self.reset()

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
        # Previous-frame state, for the frame-to-frame fallback path.
        self._prev_kp = None
        self._prev_desc = None
        self._prev_pts3d = None
        self._has_prev = False
        # Running absolute pose + persistent landmark map (frame-to-map path).
        self._T_world_c0r = np.eye(4)
        self._map = _LandmarkMap(max_landmarks=self.cfg.map_max_landmarks)
        self._frame_id = 0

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
            return np.empty((0, 3)), [], np.empty((0, 32), dtype=np.uint8), [], 0

        pts_l_arr = np.array(pts_l, dtype=np.float64).T  # 2xN
        pts_r_arr = np.array(pts_r, dtype=np.float64).T
        pts4d = cv2.triangulatePoints(self.P0, self.P1, pts_l_arr, pts_r_arr)
        pts3d = (pts4d[:3] / pts4d[3]).T  # Nx3

        # keep only points with positive depth (in front of the camera)
        valid = pts3d[:, 2] > 0
        pts3d = pts3d[valid]
        keep_l_idx = [idx for idx, v in zip(keep_l_idx, valid) if v]
        kept_kp = [kp_l[i] for i in keep_l_idx]
        kept_desc = desc_l[keep_l_idx]
        return pts3d, kept_kp, kept_desc, keep_l_idx, len(matches)

    def process(self, img_left_raw, img_right_raw):
        """Process one stereo pair. Returns VOResult. Call in strictly
        increasing frame order; internally tracks the running world pose
        and the persistent landmark map."""
        left, right = self.rectify_pair(img_left_raw, img_right_raw)
        kp_l, desc_l = self.orb.detectAndCompute(left, None)
        kp_r, desc_r = self.orb.detectAndCompute(right, None)
        kp_l = _refine_keypoints_subpixel(left, kp_l)
        kp_r = _refine_keypoints_subpixel(right, kp_r)

        pts3d_local, kept_kp, kept_desc, kept_idx, num_stereo_matches = \
            self._stereo_match_and_triangulate(kp_l, desc_l, kp_r, desc_r)

        result = VOResult(
            success=False,
            T_world_c0r=self._T_world_c0r.copy(),
            num_candidate_matches=0,
            num_pnp_inliers=0,
            num_stereo_matches=num_stereo_matches,
            keypoints_left=kp_l if kp_l is not None else [],
        )

        pose_estimate = None
        used_map = False
        map_inlier_landmark_idx = np.empty(0, dtype=np.int64)
        matched_kpl_idx = set()

        # --- Attempt 1: absolute pose via the persistent landmark map ---
        if desc_l is not None and len(desc_l) >= 2:
            nearby_idx = self._map.query_nearby(
                self._T_world_c0r[:3, 3], self.cfg.map_match_radius_m, self.cfg.map_max_candidates)
            if len(nearby_idx) >= self.cfg.map_min_landmarks_for_pnp:
                map_desc = self._map.descriptors[nearby_idx]
                matches = self._match_ratio_test(map_desc, desc_l, self.cfg.lowe_ratio)
                matches = self._mutual_cross_check(map_desc, desc_l, matches)
                # Geometric consistency gate: a correct match should project
                # (using the last known pose as a short-horizon prior --
                # frame-to-frame motion is small at 20 Hz) close to where its
                # descriptor was actually found. Descriptor similarity alone
                # is not enough on repetitive texture (e.g. the checkerboard
                # calibration target visible in this dataset), which can
                # otherwise produce a self-consistent but wrong correspondence
                # set that RANSAC accepts -- a single such frame then jumps
                # the whole subsequent trajectory. Without this gate we
                # observed exactly that: an isolated multi-meter position
                # jump partway through the run (see README "Limitations").
                if matches:
                    cand_pts_world = self._map.points[nearby_idx[[m.queryIdx for m in matches]]]
                    cand_pts_img = np.array([kp_l[m.trainIdx].pt for m in matches])
                    proj_uv, proj_valid = _project_points(self._T_world_c0r, self.K_rect, cand_pts_world)
                    proj_err = np.linalg.norm(proj_uv - cand_pts_img, axis=1)
                    geom_ok = proj_valid & (proj_err <= self.cfg.map_proj_gate_px)
                    matches = [m for m, ok in zip(matches, geom_ok) if ok]
                result.num_candidate_matches = len(matches)
                # Any current keypoint that already matched an existing map
                # landmark (geometrically consistent, whether or not it ends
                # up a PnP inlier this particular frame) represents the SAME
                # physical point as that landmark. Treat it as "already in
                # the map" regardless of PnP outcome, so it is never
                # re-triangulated and re-inserted as a near-duplicate at a
                # slightly different (noisier) position -- stereo
                # triangulation noise is not isotropic (depth/Z bias grows
                # with distance), so letting the same physical point spawn
                # many independent, un-refined copies at different noisy
                # depths was observed to produce a slow, direction-dependent
                # (mostly along Z) position bias as later frames randomly
                # matched against whichever copy happened to be sampled.
                matched_kpl_idx = {m.trainIdx for m in matches}

                if len(matches) >= self.cfg.map_min_correspondences:
                    obj_pts = self._map.points[nearby_idx[[m.queryIdx for m in matches]]]
                    img_pts = np.array([kp_l[m.trainIdx].pt for m in matches])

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
                        R_cw, _ = cv2.Rodrigues(rvec)
                        T_cam_world = make_T(R_cw, tvec.reshape(3))
                        pose_estimate = se3_inverse(T_cam_world)
                        used_map = True
                        result.num_pnp_inliers = num_inliers
                        inl = inliers.flatten()
                        map_inlier_landmark_idx = nearby_idx[[matches[i].queryIdx for i in inl]]

        # --- Attempt 2 (fallback): frame-to-frame relative PnP. Used to
        # bootstrap the trajectory before the map has enough nearby
        # landmarks (start of the run), and to bridge frames where the map
        # match above didn't get enough inliers (e.g. right after a brief
        # tracking gap, before re-observations accumulate again). ---
        if pose_estimate is None and self._has_prev and len(kept_kp) >= 4 and self._prev_desc is not None:
            matches = self._match_ratio_test(kept_desc, self._prev_desc, self.cfg.lowe_ratio)
            matches = self._mutual_cross_check(kept_desc, self._prev_desc, matches)
            if not used_map:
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
                    T_rel = make_T(R_rel, tvec.reshape(3))  # T_{current<-previous}
                    pose_estimate = se3_compose(self._T_world_c0r, se3_inverse(T_rel))
                    result.num_pnp_inliers = num_inliers
                    mask = np.zeros(len(matches), dtype=bool)
                    mask[inliers.flatten()] = True
                    result.inlier_mask = mask

        if pose_estimate is not None:
            self._T_world_c0r = pose_estimate
            result.success = True
            result.T_world_c0r = pose_estimate.copy()
            result.used_local_map = used_map

            if used_map:
                self._map.touch(map_inlier_landmark_idx, self._frame_id)

            # New landmarks: this frame's stereo-triangulated points that
            # were NOT already matched into the map this frame (either
            # because the map path wasn't used/available this frame, or
            # because they're genuinely new keypoints not yet in the map).
            if kept_idx:
                new_local_mask = np.array([i not in matched_kpl_idx for i in kept_idx])
                if np.any(new_local_mask):
                    pts_world_new = _transform_points(pose_estimate, pts3d_local[new_local_mask])
                    self._map.add(pts_world_new, kept_desc[new_local_mask], self._frame_id)
        elif self._frame_id == 0 and len(kept_kp) > 0:
            # Frame 0 defines the world origin by convention (T_world_c0r ==
            # identity): it has no previous frame to compare against and an
            # empty map to match into, so it reports no pose update of its
            # own (consistent with every other "no correspondences yet"
            # frame) -- but its own stereo-triangulated points, already
            # expressed in this same identity-anchored world frame, are
            # seeded into the map directly so frame 1 onward has something
            # to match against from the very start.
            self._map.add(pts3d_local, kept_desc, 0)

        # Current frame becomes "previous" for the frame-to-frame fallback.
        self._prev_kp = kept_kp
        self._prev_desc = kept_desc
        self._prev_pts3d = pts3d_local
        self._has_prev = len(kept_kp) > 0
        self._frame_id += 1

        return result

    def T_body_to_rectified_cam0(self, T_B_cam0_phys):
        """Fixed extrinsic from the rectified-cam0 frame to the body/IMU
        frame: T_B_C0r = T_B_cam0_phys @ T_C0r_to_C0, where T_C0r_to_C0 =
        [R0^T | 0] undoes the stereo-rectification rotation. Pass the
        caller's T_B_cam0_phys (cam0_calib.T_BS from DatasetReader)."""
        T_C0r_to_C0 = make_T(self.R0.T, np.zeros(3))
        return se3_compose(T_B_cam0_phys, T_C0r_to_C0)
