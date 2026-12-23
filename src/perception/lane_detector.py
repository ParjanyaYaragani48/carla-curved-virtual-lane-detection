from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple
import cv2
import numpy as np


@dataclass
class LaneDetectionResult:
    left_fit: Optional[np.ndarray]          # [a, b, c] for x = ay^2 + by + c in BEV pixels
    right_fit: Optional[np.ndarray]
    left_confidence: float
    right_confidence: float
    lane_width_m: Optional[float]
    curvature_radius_m: Optional[float]
    lateral_offset_m: Optional[float]
    binary_bev: np.ndarray
    debug_bev: np.ndarray
    left_max_dist_m: float = 0.0
    right_max_dist_m: float = 0.0
    left_rmse_m: float = 99.0
    right_rmse_m: float = 99.0


class CurvedLaneDetector:
    """
    Resolution-invariant, vectorized BEV curved lane detector consuming YOLOPv2 masks,
    with box-junction rejection, O(N) centerline extraction, IMU search warping, and Ridge fit.
    """

    def __init__(self, det_cfg: Dict[str, Any], xm_per_pix: float, ym_per_pix: float):
        self.cfg = det_cfg
        self.xm_per_pix = xm_per_pix
        self.ym_per_pix = ym_per_pix

        r_min = float(det_cfg.get("min_curve_radius_m", 12.0))
        self.max_a_px = (ym_per_pix ** 2) / (2.0 * r_min * xm_per_pix)

        # Metric-derived pixel scales (invariant to 800x720 vs 400x360 BEV resolution)
        area_scale = (0.025 / xm_per_pix) * (0.03611 / ym_per_pix)
        self.min_lane_px = max(18, int(round(int(det_cfg.get("min_lane_pixels", 80)) * area_scale)))
        self.min_comp_area = max(6, int(round(25.0 * area_scale)))
        self.min_recenter_px = max(4, int(round(int(det_cfg.get("min_pixels_recenter", 15)) * area_scale)))
        self.search_margin_px = max(14, int(round(0.95 / xm_per_pix)))
        self.inlier_thresh_px = max(5.0, 0.35 / xm_per_pix)
        self.bin_px = max(2, int(round(0.15 / ym_per_pix)))

        # Pre-built morphological kernels
        box_dil_h = max(7, int(round(0.90 / ym_per_pix)) | 1)
        self._box_dil_k = np.ones((box_dil_h, 1), dtype=np.uint8)
        road_dil_sz = max(3, int(round(0.18 / xm_per_pix)) | 1)
        self._road_dil_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (road_dil_sz, road_dil_sz))
        horiz_w = max(15, int(round(1.12 / xm_per_pix)) | 1)
        horiz_h = max(3, int(round(0.25 / ym_per_pix)) | 1)
        self._horiz_k = cv2.getStructuringElement(cv2.MORPH_RECT, (horiz_w, horiz_h))

        self.prev_left_fit: Optional[np.ndarray] = None
        self.prev_right_fit: Optional[np.ndarray] = None
        self._left_missed = 0
        self._right_missed = 0
        self._max_coast_frames = 4

    def _clean_dl_mask_bev(
        self,
        bev_bgr: np.ndarray,
        lane_mask_bev: np.ndarray,
        road_mask_bev: Optional[np.ndarray],
    ) -> np.ndarray:
        binary = (lane_mask_bev > 127).astype(np.uint8) * 255

        # Suppress yellow box-junction rows (>= 4 yellow runs across BEV width)
        lab_b = cv2.cvtColor(bev_bgr, cv2.COLOR_BGR2LAB)[:, :, 2]
        yellow_px = (lab_b >= 145).astype(np.int8)
        y_pad = np.pad(yellow_px, ((0, 0), (1, 0)), mode="constant")
        yellow_runs = np.sum(np.diff(y_pad, axis=1) == 1, axis=1)
        box_rows = yellow_runs >= 4
        if np.any(box_rows):
            box_rows_dil = cv2.dilate(box_rows.astype(np.uint8)[:, None], self._box_dil_k)[:, 0] > 0
            binary[box_rows_dil, :] = 0

        if road_mask_bev is not None:
            road_gate = cv2.dilate(road_mask_bev, self._road_dil_k, iterations=1)
            binary = cv2.bitwise_and(binary, road_gate)

        binary = cv2.subtract(binary, cv2.morphologyEx(binary, cv2.MORPH_OPEN, self._horiz_k))

        # Vectorized connected-components area filter (O(N) LUT, no Python label loop)
        _, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
        keep = stats[:, cv2.CC_STAT_AREA] >= self.min_comp_area
        keep[0] = False
        return np.where(keep[labels], np.uint8(255), np.uint8(0))

    def _warp_fit_ego_motion(
        self,
        fit_px: Optional[np.ndarray],
        yaw_rate: float,
        speed_mps: float,
        dt: float,
        h: int,
        w: int,
    ) -> Optional[np.ndarray]:
        if fit_px is None or (abs(yaw_rate) < 1e-4 and speed_mps < 0.2):
            return fit_px

        y_bot = float(h - 1)
        ego_x = w / 2.0
        ds = speed_mps * dt
        dpsi = yaw_rate * dt

        ys = np.linspace(0.0, y_bot, 24)
        xs = np.polyval(fit_px, ys)
        d = (y_bot - ys) * self.ym_per_pix
        x_m = (xs - ego_x) * self.xm_per_pix

        c, s = np.cos(dpsi), np.sin(dpsi)
        d_new = (d - ds) * c + x_m * s
        x_new = -(d - ds) * s + x_m * c

        valid = (d_new >= -0.5) & (d_new <= (y_bot * self.ym_per_pix) + 2.0)
        if np.sum(valid) < 6:
            return fit_px

        ys_new = y_bot - (d_new[valid] / self.ym_per_pix)
        xs_new = ego_x + (x_new[valid] / self.xm_per_pix)
        return np.polyfit(ys_new, xs_new, 2)

    def _sliding_window_search(
        self, binary_bev: np.ndarray, draw_debug: bool = False
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        h, w = binary_bev.shape
        out_img = cv2.cvtColor(binary_bev, cv2.COLOR_GRAY2BGR) if draw_debug else binary_bev
        ego_x = w / 2.0

        l_lo = max(0, int(ego_x - 2.5 / self.xm_per_pix))
        l_hi = max(l_lo + 1, int(ego_x - 0.9 / self.xm_per_pix))
        r_lo = min(w - 1, int(ego_x + 0.9 / self.xm_per_pix))
        r_hi = min(w, int(ego_x + 2.5 / self.xm_per_pix))

        histogram = np.sum(binary_bev[int(h * 0.50) :, :] > 0, axis=0)
        left_slice = histogram[l_lo:l_hi]
        right_slice = histogram[r_lo:r_hi]

        nominal_half = (float(self.cfg["nominal_lane_width_m"]) / 2.0) / self.xm_per_pix
        leftx_current = (
            int(np.argmax(left_slice) + l_lo) if np.max(left_slice) > 0 else int(ego_x - nominal_half)
        )
        rightx_current = (
            int(np.argmax(right_slice) + r_lo) if np.max(right_slice) > 0 else int(ego_x + nominal_half)
        )

        n_windows = int(self.cfg.get("num_windows", 12))
        margin = self.search_margin_px
        minpix = self.min_recenter_px
        window_height = h // n_windows

        nonzeroy, nonzerox = binary_bev.nonzero()
        left_lane_inds, right_lane_inds = [], []
        dx_l, dx_r = 0.0, 0.0

        for win in range(n_windows):
            win_y_low = h - (win + 1) * window_height
            win_y_high = h - win * window_height

            win_xleft_low = max(0, leftx_current - margin)
            win_xleft_high = min(w, leftx_current + margin)
            win_xright_low = max(0, rightx_current - margin)
            win_xright_high = min(w, rightx_current + margin)

            if draw_debug:
                cv2.rectangle(out_img, (win_xleft_low, win_y_low), (win_xleft_high, win_y_high), (0, 255, 0), 1)
                cv2.rectangle(out_img, (win_xright_low, win_y_low), (win_xright_high, win_y_high), (255, 165, 0), 1)

            in_y = (nonzeroy >= win_y_low) & (nonzeroy < win_y_high)
            good_left = (in_y & (nonzerox >= win_xleft_low) & (nonzerox < win_xleft_high)).nonzero()[0]
            good_right = (in_y & (nonzerox >= win_xright_low) & (nonzerox < win_xright_high)).nonzero()[0]

            left_lane_inds.append(good_left)
            right_lane_inds.append(good_right)

            if len(good_left) > minpix:
                new_lx = int(np.median(nonzerox[good_left]))
                dx_l = 0.5 * dx_l + 0.5 * (new_lx - leftx_current)
                leftx_current = new_lx
            else:
                leftx_current = int(np.clip(leftx_current + dx_l, 0, w - 1))

            if len(good_right) > minpix:
                new_rx = int(np.median(nonzerox[good_right]))
                dx_r = 0.5 * dx_r + 0.5 * (new_rx - rightx_current)
                rightx_current = new_rx
            else:
                rightx_current = int(np.clip(rightx_current + dx_r, 0, w - 1))

        left_inds = np.concatenate(left_lane_inds)
        right_inds = np.concatenate(right_lane_inds)
        leftx, lefty = nonzerox[left_inds], nonzeroy[left_inds]
        rightx, righty = nonzerox[right_inds], nonzeroy[right_inds]

        if draw_debug:
            out_img[lefty, leftx] = [0, 0, 255]
            out_img[righty, rightx] = [255, 0, 0]
        return leftx, lefty, rightx, righty, out_img

    def _search_around_poly(
        self,
        binary_bev: np.ndarray,
        left_fit: Optional[np.ndarray],
        right_fit: Optional[np.ndarray],
        draw_debug: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        out_img = cv2.cvtColor(binary_bev, cv2.COLOR_GRAY2BGR) if draw_debug else binary_bev
        nonzeroy, nonzerox = binary_bev.nonzero()
        margin = self.search_margin_px

        if left_fit is not None and len(nonzeroy) > 0:
            left_poly_x = np.polyval(left_fit, nonzeroy)
            left_inds = (nonzerox > left_poly_x - margin) & (nonzerox < left_poly_x + margin)
            leftx, lefty = nonzerox[left_inds], nonzeroy[left_inds]
            if draw_debug:
                out_img[lefty, leftx] = [0, 0, 255]
        else:
            leftx, lefty = np.array([], dtype=np.int64), np.array([], dtype=np.int64)

        if right_fit is not None and len(nonzeroy) > 0:
            right_poly_x = np.polyval(right_fit, nonzeroy)
            right_inds = (nonzerox > right_poly_x - margin) & (nonzerox < right_poly_x + margin)
            rightx, righty = nonzerox[right_inds], nonzeroy[right_inds]
            if draw_debug:
                out_img[righty, rightx] = [255, 0, 0]
        else:
            rightx, righty = np.array([], dtype=np.int64), np.array([], dtype=np.int64)

        return leftx, lefty, rightx, righty, out_img

    def _collapse_to_centerline(
        self, x: np.ndarray, y: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Vectorized O(N) bin averaging collapsing thick DL ribbons into crisp centerlines."""
        if len(y) == 0:
            return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
        bins = y // self.bin_px
        counts = np.bincount(bins)
        valid = counts > 0
        cx = np.bincount(bins, weights=x)[valid] / counts[valid]
        cy = np.bincount(bins, weights=y)[valid] / counts[valid]
        return cx, cy

    def _ridge_polyfit_px(
        self,
        y: np.ndarray,
        x: np.ndarray,
        img_height: int,
        img_width: int,
        lambda_a: float = 12.0,
        lambda_b: float = 0.20,
    ) -> np.ndarray:
        y_bot = float(img_height - 1)
        ego_x = img_width / 2.0

        d = (y_bot - y.astype(np.float64)) * self.ym_per_pix
        x_m = (x.astype(np.float64) - ego_x) * self.xm_per_pix

        weights = np.exp(-d / 22.0)
        w_sum = float(np.sum(weights))
        if w_sum <= 1e-8:
            return np.polyfit(y, x, 2)
        weights /= w_sum

        A = np.column_stack([d ** 2, d, np.ones_like(d)])
        Aw = A * weights[:, None]
        reg = np.diag([lambda_a, lambda_b, 0.0])

        try:
            coef_m = np.linalg.solve(Aw.T @ A + reg, Aw.T @ x_m)
        except np.linalg.LinAlgError:
            return np.polyfit(y, x, 2)

        a_m, b_m, c_m = float(coef_m[0]), float(coef_m[1]), float(coef_m[2])
        a_px = (a_m * (self.ym_per_pix ** 2)) / self.xm_per_pix
        b_px = -2.0 * a_px * y_bot - (b_m * self.ym_per_pix) / self.xm_per_pix
        c_px = (ego_x + c_m / self.xm_per_pix) - (a_px * (y_bot ** 2) + b_px * y_bot)
        return np.array([a_px, b_px, c_px], dtype=np.float64)

    def _fit_and_score(
        self, x: np.ndarray, y: np.ndarray, img_height: int, img_width: int
    ) -> Tuple[Optional[np.ndarray], float, float, float]:
        if len(x) < self.min_lane_px:
            return None, 0.0, 0.0, 99.0

        cx, cy = self._collapse_to_centerline(x, y)
        if len(cy) < 10:
            return None, 0.0, 0.0, 99.0

        y_span = (np.max(cy) - np.min(cy)) / float(img_height)
        if y_span < 0.14:
            return None, 0.0, 0.0, 99.0

        fit = self._ridge_polyfit_px(cy, cx, img_height, img_width)
        residuals = np.abs(cx - np.polyval(fit, cy))
        inliers = residuals < self.inlier_thresh_px
        if np.sum(inliers) < 8:
            return None, 0.0, 0.0, 99.0

        cx_in, cy_in = cx[inliers], cy[inliers]
        fit = self._ridge_polyfit_px(cy_in, cx_in, img_height, img_width)
        if abs(float(fit[0])) > self.max_a_px:
            return None, 0.0, 0.0, 99.0

        d_in = ((img_height - 1) - cy_in) * self.ym_per_pix
        max_dist_m = float(np.percentile(d_in, 95))
        span_m = float(max_dist_m - np.percentile(d_in, 5))
        rmse_m = float(np.sqrt(np.mean((cx_in - np.polyval(fit, cy_in)) ** 2)) * self.xm_per_pix)

        row_score = min(len(cy_in) / 45.0, 1.0)
        coverage_score = min(span_m / 14.0, 1.0)
        inlier_ratio = float(np.mean(inliers))
        fit_score = float(np.exp(-rmse_m / 0.22))
        confidence = float(
            np.clip(
                0.28 * row_score + 0.37 * coverage_score + 0.15 * inlier_ratio + 0.20 * fit_score,
                0.0,
                1.0,
            )
        )
        return fit, confidence, max_dist_m, rmse_m

    def _compute_metrics(
        self, left_fit: Optional[np.ndarray], right_fit: Optional[np.ndarray], h: int, w: int
    ) -> Tuple[Optional[float], Optional[float], Optional[float]]:
        y_eval = h - 1
        lane_width_m, lateral_offset_m = None, None

        if left_fit is not None and right_fit is not None:
            lx = np.polyval(left_fit, y_eval)
            rx = np.polyval(right_fit, y_eval)
            lane_width_m = (rx - lx) * self.xm_per_pix
            lateral_offset_m = ((w / 2.0) - 0.5 * (lx + rx)) * self.xm_per_pix

        radii = []
        for fit in (left_fit, right_fit):
            if fit is not None:
                a_m = float(fit[0]) * self.xm_per_pix / (self.ym_per_pix ** 2)
                b_m = -(2.0 * float(fit[0]) * y_eval + float(fit[1])) * self.xm_per_pix / self.ym_per_pix
                radius = ((1.0 + b_m ** 2) ** 1.5) / max(abs(2.0 * a_m), 1e-5)
                radii.append(min(radius, 5000.0))

        return lane_width_m, (float(np.mean(radii)) if radii else None), lateral_offset_m

    def detect(
        self,
        bev_bgr: np.ndarray,
        road_mask_bev: Optional[np.ndarray] = None,
        lane_mask_bev: Optional[np.ndarray] = None,
        yaw_rate: float = 0.0,
        speed_mps: float = 0.0,
        dt: float = 0.05,
        draw_debug: bool = False,
    ) -> LaneDetectionResult:
        h, w = bev_bgr.shape[:2]

        if lane_mask_bev is not None:
            binary_bev = self._clean_dl_mask_bev(bev_bgr, lane_mask_bev, road_mask_bev)
        else:
            binary_bev = np.zeros((h, w), dtype=np.uint8)

        warped_left = self._warp_fit_ego_motion(self.prev_left_fit, yaw_rate, speed_mps, dt, h, w)
        warped_right = self._warp_fit_ego_motion(self.prev_right_fit, yaw_rate, speed_mps, dt, h, w)

        if warped_left is not None and warped_right is not None:
            leftx, lefty, rightx, righty, debug_bev = self._search_around_poly(
                binary_bev, warped_left, warped_right, draw_debug=draw_debug
            )
            if len(leftx) < self.min_lane_px and len(rightx) < self.min_lane_px:
                leftx, lefty, rightx, righty, debug_bev = self._sliding_window_search(
                    binary_bev, draw_debug=draw_debug
                )
            elif len(leftx) < self.min_lane_px or len(rightx) < self.min_lane_px:
                slx, sly, srx, sry, sw_img = self._sliding_window_search(
                    binary_bev, draw_debug=draw_debug
                )
                if len(leftx) < self.min_lane_px and len(slx) >= self.min_lane_px:
                    leftx, lefty = slx, sly
                    debug_bev = sw_img
                if len(rightx) < self.min_lane_px and len(srx) >= self.min_lane_px:
                    rightx, righty = srx, sry
                    debug_bev = sw_img
        else:
            leftx, lefty, rightx, righty, debug_bev = self._sliding_window_search(
                binary_bev, draw_debug=draw_debug
            )

        left_fit, left_conf, left_max_d, left_rmse = self._fit_and_score(leftx, lefty, h, w)
        right_fit, right_conf, right_max_d, right_rmse = self._fit_and_score(rightx, righty, h, w)

        y_bot = h - 1
        ego_x = w / 2.0
        min_off_px = 0.5 / self.xm_per_pix
        max_off_px = 2.7 / self.xm_per_pix
        if left_fit is not None:
            lx_bot = np.polyval(left_fit, y_bot)
            if not (ego_x - max_off_px <= lx_bot <= ego_x - min_off_px):
                left_fit, left_conf, left_max_d, left_rmse = None, 0.0, 0.0, 99.0
        if right_fit is not None:
            rx_bot = np.polyval(right_fit, y_bot)
            if not (ego_x + min_off_px <= rx_bot <= ego_x + max_off_px):
                right_fit, right_conf, right_max_d, right_rmse = None, 0.0, 0.0, 99.0

        lane_width_m, curvature_m, offset_m = self._compute_metrics(left_fit, right_fit, h, w)

        if lane_width_m is not None:
            if not (self.cfg["min_lane_width_m"] <= lane_width_m <= self.cfg["max_lane_width_m"]):
                if left_conf >= right_conf:
                    right_fit, right_conf, right_max_d, right_rmse = None, 0.0, 0.0, 99.0
                else:
                    left_fit, left_conf, left_max_d, left_rmse = None, 0.0, 0.0, 99.0
                lane_width_m = None

        if draw_debug:
            for fit, max_d in ((left_fit, left_max_d), (right_fit, right_max_d)):
                if fit is not None:
                    y_end = max(0, int((h - 1) - max_d / self.ym_per_pix))
                    ploty = np.linspace(y_end, h - 1, max(10, h - y_end)).astype(np.int32)
                    fitx = np.clip(np.polyval(fit, ploty), 0, w - 1).astype(np.int32)
                    pts = np.column_stack((fitx, ploty)).reshape((-1, 1, 2))
                    cv2.polylines(debug_bev, [pts], isClosed=False, color=(0, 255, 255), thickness=2)

        if left_fit is not None:
            self.prev_left_fit = left_fit
            self._left_missed = 0
        else:
            self._left_missed += 1
            self.prev_left_fit = warped_left if self._left_missed <= self._max_coast_frames else None

        if right_fit is not None:
            self.prev_right_fit = right_fit
            self._right_missed = 0
        else:
            self._right_missed += 1
            self.prev_right_fit = warped_right if self._right_missed <= self._max_coast_frames else None

        return LaneDetectionResult(
            left_fit=left_fit,
            right_fit=right_fit,
            left_confidence=left_conf,
            right_confidence=right_conf,
            lane_width_m=lane_width_m,
            curvature_radius_m=curvature_m,
            lateral_offset_m=offset_m,
            binary_bev=binary_bev,
            debug_bev=debug_bev,
            left_max_dist_m=left_max_d,
            right_max_dist_m=right_max_d,
            left_rmse_m=left_rmse,
            right_rmse_m=right_rmse,
        )
