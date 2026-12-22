import math
from typing import Any, Dict, Optional, Tuple
import cv2
import numpy as np


class IPMTransformer:
    """Metric Perspective <-> wide Bird's-Eye View (BEV) derived from camera intrinsics."""

    def __init__(self, ipm_cfg: Dict[str, Any], camera_cfg: Optional[Dict[str, Any]] = None):
        self.bev_w = int(ipm_cfg["bev_width"])
        self.bev_h = int(ipm_cfg["bev_height"])
        self.bev_size: Tuple[int, int] = (self.bev_w, self.bev_h)

        self.x_min = float(ipm_cfg.get("x_fwd_min_m", 2.0))
        self.x_max = float(ipm_cfg.get("x_fwd_max_m", 28.0))
        self.y_half = float(ipm_cfg.get("y_lat_half_m", 10.0))

        self.xm_per_pix: float = (2.0 * self.y_half) / self.bev_w
        self.ym_per_pix: float = (self.x_max - self.x_min) / self.bev_h

        if camera_cfg is not None:
            self.src_pts, self.dst_pts = self._build_pinhole_correspondences(camera_cfg)
        else:
            self.src_pts = np.float32(ipm_cfg["src_points"])
            self.dst_pts = np.float32(ipm_cfg["dst_points"])

        self.M = cv2.getPerspectiveTransform(self.src_pts, self.dst_pts)
        self.M_inv = cv2.getPerspectiveTransform(self.dst_pts, self.src_pts)

    def _project_ground_point(
        self, x_fwd: float, y_right: float, cam_h: float, down_rad: float, f: float, cx: float, cy: float
    ) -> Tuple[float, float]:
        """Project ground point (x_fwd, y_right, z=0) into image (u, v)."""
        z_c = x_fwd * math.cos(down_rad) + cam_h * math.sin(down_rad)
        y_c = -x_fwd * math.sin(down_rad) + cam_h * math.cos(down_rad)
        x_c = y_right
        u = cx + f * (x_c / z_c)
        v = cy + f * (y_c / z_c)
        return u, v

    def _ground_to_bev(self, x_fwd: float, y_right: float) -> Tuple[float, float]:
        u_bev = (y_right + self.y_half) / self.xm_per_pix
        v_bev = (self.bev_h - 1) - ((x_fwd - self.x_min) / self.ym_per_pix)
        return u_bev, v_bev

    def _build_pinhole_correspondences(
        self, camera_cfg: Dict[str, Any]
    ) -> Tuple[np.ndarray, np.ndarray]:
        img_w = float(camera_cfg["width"])
        img_h = float(camera_cfg["height"])
        fov_deg = float(camera_cfg["fov"])
        tf = camera_cfg["transform"]

        cam_h = float(tf["z"])
        # CARLA pitch < 0 means tilted downward
        down_rad = math.radians(-float(tf["pitch"]))
        f = (img_w / 2.0) / math.tan(math.radians(fov_deg / 2.0))
        cx, cy = img_w / 2.0, img_h / 2.0

        # Four ground-plane points forming a clean rectangle on flat asphalt
        ground_quad = [
            (self.x_max, -3.0),
            (self.x_max, 3.0),
            (max(self.x_min, 3.0), 3.0),
            (max(self.x_min, 3.0), -3.0),
        ]
        src_pts = np.float32(
            [self._project_ground_point(x, y, cam_h, down_rad, f, cx, cy) for x, y in ground_quad]
        )
        dst_pts = np.float32([self._ground_to_bev(x, y) for x, y in ground_quad])
        return src_pts, dst_pts

    def to_bev(self, frame: np.ndarray, is_mask: bool = False) -> np.ndarray:
        """Warp perspective image or binary mask into wide metric BEV."""
        flag = cv2.INTER_NEAREST if is_mask else cv2.INTER_LINEAR
        return cv2.warpPerspective(frame, self.M, self.bev_size, flags=flag)

    def to_perspective(self, bev_img: np.ndarray, target_size: Tuple[int, int]) -> np.ndarray:
        """Unwarp BEV image/overlay back into perspective coordinates (width, height)."""
        return cv2.warpPerspective(bev_img, self.M_inv, target_size, flags=cv2.INTER_LINEAR)

    def draw_trapezoid(self, frame: np.ndarray) -> np.ndarray:
        vis = frame.copy()
        pts = self.src_pts.astype(np.int32).reshape((-1, 1, 2))
        cv2.polylines(vis, [pts], isClosed=True, color=(0, 255, 255), thickness=2)
        return vis
