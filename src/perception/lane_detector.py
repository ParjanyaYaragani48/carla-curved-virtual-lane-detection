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
    left_max_dist_m: float = 0.0            # 95th-percentile forward distance of left inliers (m)
    right_max_dist_m: float = 0.0           # 95th-percentile forward distance of right inliers (m)
    left_rmse_m: float = 99.0               # Lateral fit residual RMSE (m)
    right_rmse_m: float = 99.0


class CurvedLaneDetector:
    """Wide-BEV curved lane detector with Ridge-regularized fitting and prior coasting."""

    def __init__(self, det_cfg: Dict[str, Any], xm_per_pix: float, ym_per_pix: float):
        self.cfg = det_cfg
        self.xm_per_pix = xm_per_pix
        self.ym_per_pix = ym_per_pix

        r_min = float(det_cfg.get("min_curve_radius_m", 12.0))
        self.max_a_px = (ym_per_pix ** 2) / (2.0 * r_min * xm_per_pix)

        self.prev_left_fit: Optional[np.ndarray] = None
        self.prev_right_fit: Optional[np.ndarray] = None
        self._left_missed = 0
        self._right_missed = 0
        self._max_coast_frames = 4

    def _threshold_bev(self, bev_bgr: np.ndarray) -> np.ndarray:
        """Extract thin white/yellow markings at any curve angle while suppressing crosswalks."""
        hls = cv2.cvtColor(bev_bgr, cv2.COLOR_BGR2HLS)
        lab = cv2.cvtColor(bev_bgr, cv2.COLOR_BGR2LAB)
        l_chan = hls[:, :, 1]
        b_chan = lab[:, :, 2]

        k_sz = int(self.cfg.get("tophat_kernel_size", 19))
        tophat_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_sz, k_sz))

        tophat_l = cv2.morphologyEx(l_chan, cv2.MORPH_TOPHAT, tophat_kernel)
        white_mask = (tophat_l >= int(self.cfg.get("white_tophat_min", 24))).astype(np.uint8)

        tophat_b = cv2.morphologyEx(b_chan, cv2.MORPH_TOPHAT, tophat_kernel)
        yellow_mask = (
            (tophat_b >= int(self.cfg.get("yellow_tophat_min", 12)))
            & (b_chan >= int(self.cfg.get("yellow_b_min", 135)))
        ).astype(np.uint8)

        combined = np.zeros_like(l_chan, dtype=np.uint8)
        combined[(white_mask == 1) | (yellow_mask == 1)] = 255

        # Remove horizontal stop lines
        horiz_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (35, 5))
        horiz_bars = cv2.morphologyEx(combined, cv2.MORPH_OPEN, horiz_kernel)
        combined = cv2.subtract(combined, horiz_bars)

        combined = cv2.morphologyEx(
            combined, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        )

        # Suppress zebra-crosswalk rows (many parallel bright runs across the width)
        b_bin = (combined > 0).astype(np.int8)
        b_pad = np.pad(b_bin, ((0, 0), (1, 0)), mode="constant")
        runs_per_row = np.sum(np.diff(b_pad, axis=1) == 1, axis=1)
        combined[runs_per_row >= 6, :] = 0

        # Rotation-invariant connected-component filter (keeps short curved dashes)
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(combined, connectivity=8)
        filtered = np.zeros_like(combined)
        for i in range(1, num_labels):
            area = stats[i, cv2.CC_STAT_AREA]
            if area < 18:
                continue
            x, y, bw, bh = (
                stats[i, cv2.CC_STAT_LEFT],
                stats[i, cv2.CC_STAT_TOP],
                stats[i, cv2.CC_STAT_WIDTH],
                stats[i, cv2.CC_STAT_HEIGHT],
            )
            roi = (labels[y : y + bh, x : x + bw] == i).astype(np.uint8)
            contours, _ = cv2.findContours(roi, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not contours:
                continue
            (_, _), (rw, rh), _ = cv2.minAreaRect(contours[0])
            min_side = min(rw, rh)
            max_side = max(rw, rh)
            if max_side >= 8.0 and min_side <= 24.0 and (max_side / max(min_side, 1.0)) >= 1.25:
                filtered[y : y + bh, x : x + bw][roi == 1] = 255

        return filtered

    def _sliding_window_search(
        self, binary_bev: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        h, w = binary_bev.shape
        out_img = cv2.cvtColor(binary_bev, cv2.COLOR_GRAY2BGR)
        ego_x = w / 2.0

        l_lo = max(0, int(ego_x - 2.7 / self.xm_per_pix))
        l_hi = max(l_lo + 1, int(ego_x - 0.8 / self.xm_per_pix))
        r_lo = min(w - 1, int(ego_x + 0.8 / self.xm_per_pix))
        r_hi = min(w, int(ego_x + 2.7 / self.xm_per_pix))

        histogram = np.sum(binary_bev[int(h * 0.50) :, :] // 255, axis=0)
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
        margin = int(self.cfg.get("window_margin", 45))
        minpix = int(self.cfg.get("min_pixels_recenter", 15))
        window_height = h // n_windows

        nonzero = binary_bev.nonzero()
        nonzeroy = np.array(nonzero[0])
        nonzerox = np.array(nonzero[1])

        left_lane_inds, right_lane_inds = [], []
        dx_l, dx_r = 0.0, 0.0

        for win in range(n_windows):
            win_y_low = h - (win + 1) * window_height
            win_y_high = h - win * window_height

            win_xleft_low = max(0, leftx_current - margin)
            win_xleft_high = min(w, leftx_current + margin)
            win_xright_low = max(0, rightx_current - margin)
            win_xright_high = min(w, rightx_current + margin)

            cv2.rectangle(out_img, (win_xleft_low, win_y_low), (win_xleft_high, win_y_high), (0, 255, 0), 1)
            cv2.rectangle(out_img, (win_xright_low, win_y_low), (win_xright_high, win_y_high), (255, 165, 0), 1)

            good_left = (
                (nonzeroy >= win_y_low)
                & (nonzeroy < win_y_high)
                & (nonzerox >= win_xleft_low)
                & (nonzerox < win_xleft_high)
            ).nonzero()[0]
            good_right = (
                (nonzeroy >= win_y_low)
                & (nonzeroy < win_y_high)
                & (nonzerox >= win_xright_low)
                & (nonzerox < win_xright_high)
            ).nonzero()[0]

            left_lane_inds.append(good_left)
            right_lane_inds.append(good_right)

            if len(good_left) > minpix:
                new_lx = int(np.mean(nonzerox[good_left]))
                dx_l = 0.5 * dx_l + 0.5 * (new_lx - leftx_current)
                leftx_current = new_lx
            else:
                leftx_current = int(np.clip(leftx_current + dx_l, 0, w - 1))

            if len(good_right) > minpix:
                new_rx = int(np.mean(nonzerox[good_right]))
                dx_r = 0.5 * dx_r + 0.5 * (new_rx - rightx_current)
                rightx_current = new_rx
            else:
                rightx_current = int(np.clip(rightx_current + dx_r, 0, w - 1))

        left_inds = np.concatenate(left_lane_inds)
        right_inds = np.concatenate(right_lane_inds)

        leftx, lefty = nonzerox[left_inds], nonzeroy[left_inds]
        rightx, righty = nonzerox[right_inds], nonzeroy[right_inds]

        out_img[lefty, leftx] = [0, 0, 255]
        out_img[righty, rightx] = [255, 0, 0]
        return leftx, lefty, rightx, righty, out_img

    def _search_around_poly(
        self,
        binary_bev: np.ndarray,
        left_fit: Optional[np.ndarray],
        right_fit: Optional[np.ndarray],
        margin: int = 48,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        out_img = cv2.cvtColor(binary_bev, cv2.COLOR_GRAY2BGR)
        nonzero = binary_bev.nonzero()
        nonzeroy = np.array(nonzero[0])
        nonzerox = np.array(nonzero[1])

        if left_fit is not None:
            left_poly_x = np.polyval(left_fit, nonzeroy)
            left_inds = (nonzerox > left_poly_x - margin) & (nonzerox < left_poly_x + margin)
            leftx, lefty = nonzerox[left_inds], nonzeroy[left_inds]
            out_img[lefty, leftx] = [0, 0, 255]
        else:
            leftx, lefty = np.array([], dtype=np.int64), np.array([], dtype=np.int64)

        if right_fit is not None:
            right_poly_x = np.polyval(right_fit, nonzeroy)
            right_inds = (nonzerox > right_poly_x - margin) & (nonzerox < right_poly_x + margin)
            rightx, righty = nonzerox[right_inds], nonzeroy[right_inds]
            out_img[righty, rightx] = [255, 0, 0]
        else:
            rightx, righty = np.array([], dtype=np.int64), np.array([], dtype=np.int64)

        return leftx, lefty, rightx, righty, out_img

    def _ridge_polyfit_px(
        self,
        y: np.ndarray,
        x: np.ndarray,
        img_height: int,
        img_width: int,
        lambda_a: float = 1000.0,
        lambda_b: float = 3.0,
    ) -> np.ndarray:
        """
        Normalized distance-weighted Ridge quadratic fit in metric coordinates, returned
        as pixel polynomial [a_px, b_px, c_px]. Preserves full-span curves while damping
        wild curvature swings on short or sparse lane segments.
        """
        y_bot = float(img_height - 1)
        ego_x = img_width / 2.0

        d = (y_bot - y.astype(np.float64)) * self.ym_per_pix
        x_m = (x.astype(np.float64) - ego_x) * self.xm_per_pix

        weights = np.exp(-d / 20.0)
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
        """2-pass outlier-rejected Ridge fit returning (fit, conf, max_dist_m, rmse_m)."""
        min_pixels = int(self.cfg["min_lane_pixels"])
        if len(x) < min_pixels:
            return None, 0.0, 0.0, 99.0

        y_span = (np.max(y) - np.min(y)) / float(img_height)
        if y_span < 0.16:
            return None, 0.0, 0.0, 99.0

        # Pass 1: Ridge fit resists outlier-induced bending
        fit = self._ridge_polyfit_px(y, x, img_height, img_width)
        residuals = np.abs(x - np.polyval(fit, y))
        inliers = residuals < 14.0
        if np.sum(inliers) < min_pixels:
            return None, 0.0, 0.0, 99.0

        x_in, y_in = x[inliers], y[inliers]
        fit = self._ridge_polyfit_px(y_in, x_in, img_height, img_width)
        if abs(float(fit[0])) > self.max_a_px:
            return None, 0.0, 0.0, 99.0

        d_in = ((img_height - 1) - y_in.astype(np.float64)) * self.ym_per_pix
        max_dist_m = float(np.percentile(d_in, 95))
        span_m = float(max_dist_m - np.percentile(d_in, 5))
        rmse_m = float(np.sqrt(np.mean((x_in - np.polyval(fit, y_in)) ** 2)) * self.xm_per_pix)

        pixel_score = min(len(x_in) / 1300.0, 1.0)
        coverage_score = min(span_m / 16.0, 1.0)
        inlier_ratio = float(np.mean(inliers))
        fit_score = float(np.exp(-rmse_m / 0.22))
        confidence = float(
            np.clip(
                0.30 * pixel_score + 0.35 * coverage_score + 0.15 * inlier_ratio + 0.20 * fit_score,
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
        ploty = np.linspace(0, h - 1, 50)
        for fit in (left_fit, right_fit):
            if fit is not None:
                fitx = np.polyval(fit, ploty)
                fit_cr = np.polyfit(ploty * self.ym_per_pix, fitx * self.xm_per_pix, 2)
                a, b = fit_cr[0], fit_cr[1]
                y_m = y_eval * self.ym_per_pix
                radius = ((1 + (2 * a * y_m + b) ** 2) ** 1.5) / max(abs(2 * a), 1e-5)
                radii.append(min(radius, 5000.0))

        return lane_width_m, (float(np.mean(radii)) if radii else None), lateral_offset_m

    def detect(
        self, bev_bgr: np.ndarray, road_mask_bev: Optional[np.ndarray] = None
    ) -> LaneDetectionResult:
        h, w = bev_bgr.shape[:2]
        binary_bev = self._threshold_bev(bev_bgr)

        if road_mask_bev is not None:
            erode_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            safe_road = cv2.erode(road_mask_bev, erode_k, iterations=1)
            binary_bev = cv2.bitwise_and(binary_bev, safe_road)

        if self.prev_left_fit is not None and self.prev_right_fit is not None:
            leftx, lefty, rightx, righty, debug_bev = self._search_around_poly(
                binary_bev, self.prev_left_fit, self.prev_right_fit
            )
            min_px = int(self.cfg["min_lane_pixels"])
            if len(leftx) < min_px and len(rightx) < min_px:
                leftx, lefty, rightx, righty, debug_bev = self._sliding_window_search(binary_bev)
            elif len(leftx) < min_px or len(rightx) < min_px:
                slx, sly, srx, sry, sw_img = self._sliding_window_search(binary_bev)
                if len(leftx) < min_px and len(slx) >= min_px:
                    leftx, lefty = slx, sly
                    debug_bev = sw_img
                if len(rightx) < min_px and len(srx) >= min_px:
                    rightx, righty = srx, sry
                    debug_bev = sw_img
        else:
            leftx, lefty, rightx, righty, debug_bev = self._sliding_window_search(binary_bev)

        left_fit, left_conf, left_max_d, left_rmse = self._fit_and_score(leftx, lefty, h, w)
        right_fit, right_conf, right_max_d, right_rmse = self._fit_and_score(rightx, righty, h, w)

        # Ego-side base sanity bounds (0.4m to 3.0m on each side)
        y_bot = h - 1
        ego_x = w / 2.0
        min_off_px = 0.4 / self.xm_per_pix
        max_off_px = 3.0 / self.xm_per_pix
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

        # Draw fitted polynomials on debug BEV up to each lane's observed distance
        for fit, max_d in ((left_fit, left_max_d), (right_fit, right_max_d)):
            if fit is not None:
                y_end = max(0, int((h - 1) - max_d / self.ym_per_pix))
                ploty = np.linspace(y_end, h - 1, max(10, h - y_end)).astype(np.int32)
                fitx = np.clip(np.polyval(fit, ploty), 0, w - 1).astype(np.int32)
                pts = np.column_stack((fitx, ploty)).reshape((-1, 1, 2))
                cv2.polylines(debug_bev, [pts], isClosed=False, color=(0, 255, 255), thickness=3)

        # Coast search priors across brief crosswalks/dash gaps
        if left_fit is not None:
            self.prev_left_fit = left_fit
            self._left_missed = 0
        else:
            self._left_missed += 1
            if self._left_missed > self._max_coast_frames:
                self.prev_left_fit = None

        if right_fit is not None:
            self.prev_right_fit = right_fit
            self._right_missed = 0
        else:
            self._right_missed += 1
            if self._right_missed > self._max_coast_frames:
                self.prev_right_fit = None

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
