"""FrameState: per-frame processing record, as required by the assignment
(Sec. 1.5) -- one instance appended to the run's history for every camera
frame processed."""
from dataclasses import dataclass
import numpy as np


@dataclass
class FrameState:
    frame_id: int
    timestamp_s: float
    pose_imu_only: np.ndarray       # 4x4, world<-body
    pose_vision_only: np.ndarray    # 4x4, world<-body
    pose_fusion: np.ndarray         # 4x4, world<-body
    tracking_status: str            # "ok" | "vision_failed"
    num_orb_matches: int             # map (or, as fallback, frame-to-frame) candidate matches, pre-RANSAC
    num_pnp_inliers: int
    visual_update_applied: bool
    used_local_map: bool = False     # True if this frame's VO pose came from the persistent landmark map
