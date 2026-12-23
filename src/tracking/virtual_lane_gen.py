from dataclasses import dataclass
from typing import List, Optional, Tuple
import numpy as np
from src.perception.lane_detector import LaneDetectionResult


@dataclass
class TrackedLaneState:
    mode: str                               # "MARKED", "PARTIAL", or "VIRTUAL"
    left_fit: Optional[np.ndarray]
    right_fit: Optional[np.ndarray]
    confidence: float
    lane_width_px: float
    render_max_dist_m: float = 18.0


class VirtualLaneGenerator:
    """
    Resolution-invariant, confidence-adaptive metric lane tracker with IMU fusion,
    stationary red-light freeze, and intersection curb-flare damping.
    """

    def __init__(
        self,
        xm_per_pix: float,
        ym_per_pix: float,
        nominal_lane_width_m: float = 3.5,
        marked_conf_threshold: float = 0.38,
        min_curve_radius_m: float = 12.0,
        bev_width: int = 400,
        bev_height: int = 360,
        history_len: int = 5,
    ):
        self.xm_per_pix = xm_per_pix
        self.ym_per_pix = ym_per_pix
        self.bev_w = bev_width
        self.bev_h = bev_height
        self.y_bot = float(bev_height - 1)
        self.ego_x = bev_width / 2.0

        self.max_bev_dist_m = self.y_bot * self.ym_per_pix
        self.min_horizon_m = 6.0

        self.nominal_width_m = nominal_lane_width_m
        self.last_valid_width_m = nominal_lane_width_m
        self.conf_thresh = marked_conf_threshold

        self.max_a_m = 1.0 / (2.0 * min_curve_radius_m)
        self.max_a_px = (ym_per_pix ** 2) / (2.0 * min_curve_radius_m * xm_per_pix)

        self._state_init = False
        self._frame_idx = 0
        self._a_m = 0.0
        self._b_m = 0.0
        self._center_px = self.ego_x
        self._horizon_m = 14.0
        self._conf_smoothed = 0.50

        self._preferred_edge = "right"
        self._alt_edge_streak = 0

        self.current_mode = "MARKED"
        self.pending_mode = "MARKED"
        self.mode_streak = 0

    def _is_geometrically_plausible(self, fit: Optional[np.ndarray]) -> bool:
        if fit is None:
            return False
        return abs(float(fit[0])) <= self.max_a_px

    def _pixel_poly_to_metric(self, fit_px: np.ndarray) -> Tuple[float, float, float]:
        a_px, b_px, c_px = float(fit_px[0]), float(fit_px[1]), float(fit_px[2])
        a_m = a_px * self.xm_per_pix / (self.ym_per_pix ** 2)
        b_m = -(2.0 * a_px * self.y_bot + b_px) * self.xm_per_pix / self.ym_per_pix
        x_bot_px = a_px * (self.y_bot ** 2) + b_px * self.y_bot + c_px
        return a_m, b_m, x_bot_px

    def _metric_ab_to_pixel_poly(
        self, a_m: float, b_m: float, target_x_bot: float
    ) -> np.ndarray:
        a_px = (a_m * (self.ym_per_pix ** 2)) / self.xm_per_pix
        b_px = -(b_m * self.ym_per_pix) / self.xm_per_pix - 2.0 * a_px * self.y_bot
        c_px = target_x_bot - (a_px * (self.y_bot ** 2) + b_px * self.y_bot)
        return np.array([a_px, b_px, c_px], dtype=np.float64)

    def _ridge_polyfit_weighted(
        self,
        d: np.ndarray,
        x: np.ndarray,
        lambda_a: float = 40.0,
        lambda_b: float = 0.50,
    ) -> np.ndarray:
        w = np.exp(-d / 18.0)
        w_sum = float(np.sum(w))
        if w_sum <= 1e-8:
            return np.array([0.0, 0.0, float(np.median(x))], dtype=np.float64)
        w /= w_sum

        A = np.column_stack([d ** 2, d, np.ones_like(d)])
        Aw = A * w[:, None]
        reg = np.diag([lambda_a, lambda_b, 0.0])
        try:
            return np.linalg.solve(Aw.T @ A + reg, Aw.T @ x)
        except np.linalg.LinAlgError:
            return np.array([0.0, 0.0, float(np.median(x))], dtype=np.float64)

    def _offset_lane_normal_metric(
        self,
        fit_px: np.ndarray,
        signed_offset_m: float,
        max_dist_m: float = 18.0,
    ) -> Tuple[float, float, float]:
        y_top_obs = max(0.0, self.y_bot - (max(max_dist_m, 8.0) / self.ym_per_pix))
        ys = np.linspace(self.y_bot, y_top_obs, 28)
        xs = np.polyval(fit_px, ys)
        d = (self.y_bot - ys) * self.ym_per_pix
        x_m = (xs - self.ego_x) * self.xm_per_pix

        m_fit = self._ridge_polyfit_weighted(d, x_m, lambda_a=15.0, lambda_b=0.25)
        dx_dd = 2.0 * m_fit[0] * d + m_fit[1]
        norm = np.sqrt(1.0 + dx_dd ** 2)
        n_d = -dx_dd / norm
        n_x = 1.0 / norm

        d_off = d + signed_offset_m * n_d
        x_off = x_m + signed_offset_m * n_x
        valid = (d_off >= -1.0) & (d_off <= self.max_bev_dist_m + 2.0)

        a_s, b_s, x_s_bot = self._pixel_poly_to_metric(fit_px)
        if np.sum(valid) < 8:
            return a_s, b_s, x_s_bot + (signed_offset_m / self.xm_per_pix)

        off_fit = self._ridge_polyfit_weighted(
            d_off[valid], x_off[valid], lambda_a=20.0, lambda_b=0.30
        )
        a_off = float(np.clip(off_fit[0], -self.max_a_m, self.max_a_m))
        b_off = float(np.clip(off_fit[1], -0.42, 0.42))
        x_off_bot = self.ego_x + (float(off_fit[2]) / self.xm_per_pix)

        avg_a = 0.5 * (a_s + a_off)
        avg_b = 0.5 * (b_s + b_off)
        center_px = 0.5 * (x_s_bot + x_off_bot)
        return avg_a, avg_b, center_px

    def _robust_edge_fit_metric(
        self, d_m: np.ndarray, x_m: np.ndarray
    ) -> Optional[Tuple[float, float, float, float]]:
        if len(d_m) < 6 or (np.max(d_m) - np.min(d_m)) < 5.0:
            return None

        fit = self._ridge_polyfit_weighted(d_m, x_m)
        resid = np.abs(x_m - np.polyval(fit, d_m))
        inliers = resid < 0.70
        if np.sum(inliers) < 6:
            return None

        d_in, x_in = d_m[inliers], x_m[inliers]
        fit = self._ridge_polyfit_weighted(d_in, x_in)
        mad = float(np.median(np.abs(x_in - np.polyval(fit, d_in))))
        a_m = float(np.clip(fit[0], -self.max_a_m, self.max_a_m))
        b_m = float(np.clip(fit[1], -0.26, 0.26))
        span_end_m = float(np.max(d_in))
        return a_m, b_m, mad, span_end_m

    def _fit_virtual_from_road_mask(
        self, road_mask_bev: np.ndarray
    ) -> Tuple[float, float, float, float, float]:
        h, w = road_mask_bev.shape
        margin_y = max(6, int(round(h * 0.03)))
        ys = np.linspace(h - margin_y, margin_y, 28).astype(np.int32)
        split_gap_px = max(4, int(round(0.30 / self.xm_per_pix)))
        pad_px = 0.50 / self.xm_per_pix
        min_seg_px = int(1.8 / self.xm_per_pix)

        d_list: List[float] = []
        lx_m_list: List[float] = []
        rx_m_list: List[float] = []
        widths_m: List[float] = []
        prev_cx = self.ego_x

        for y in ys:
            road_xs = np.where(road_mask_bev[y, :] > 127)[0]
            if len(road_xs) < min_seg_px:
                continue

            splits = np.where(np.diff(road_xs) > split_gap_px)[0] + 1
            segments = np.split(road_xs, splits)

            containing = [s for s in segments if s[0] <= prev_cx <= s[-1]]
            if containing:
                best_seg = max(containing, key=len)
            else:
                best_seg = min(segments, key=lambda s: abs(0.5 * (s[0] + s[-1]) - prev_cx))

            lx, rx = float(best_seg[0]), float(best_seg[-1])
            seg_w_m = (rx - lx) * self.xm_per_pix
            if seg_w_m < 1.8:
                continue

            if len(widths_m) >= 4:
                near_w = float(np.median(widths_m[:4]))
                if seg_w_m > max(near_w * 1.85, near_w + 5.0):
                    break

            d_list.append((self.y_bot - float(y)) * self.ym_per_pix)
            lx_m_list.append((lx - self.ego_x) * self.xm_per_pix)
            rx_m_list.append((rx - self.ego_x) * self.xm_per_pix)
            widths_m.append(seg_w_m)
            prev_cx = float(np.clip(prev_cx, lx + pad_px, rx - pad_px))

        if len(d_list) < 6:
            return self._a_m * 0.85, self._b_m * 0.85, self.ego_x, 0.20, self.min_horizon_m

        d_arr = np.array(d_list, dtype=np.float64)
        lx_arr = np.array(lx_m_list, dtype=np.float64)
        rx_arr = np.array(rx_m_list, dtype=np.float64)
        med_w = float(np.median(widths_m))

        if med_w <= 5.2:
            c_arr = 0.5 * (lx_arr + rx_arr)
            center_fit = self._robust_edge_fit_metric(d_arr, c_arr)
            if center_fit is not None:
                a_m, b_m, mad, span_end_m = center_fit
                jump_m = float(np.percentile(np.abs(np.diff(c_arr)), 90))
                span_q = float(np.clip(span_end_m / 20.0, 0.0, 1.0))
                smooth_q = float(np.clip(np.exp(-mad / 0.35) * np.exp(-jump_m / 1.8), 0.12, 1.0))
                v_conf = float(np.clip(0.50 * span_q + 0.50 * smooth_q, 0.15, 0.90))
                return a_m, b_m, self.ego_x, v_conf, span_end_m
            return self._a_m * 0.85, self._b_m * 0.85, self.ego_x, 0.22, self.min_horizon_m

        l_res = self._robust_edge_fit_metric(d_arr, lx_arr)
        r_res = self._robust_edge_fit_metric(d_arr, rx_arr)

        scored = {}
        if r_res is not None:
            r_dist = abs(float(np.median(rx_arr[:5])))
            r_jump = float(np.percentile(np.abs(np.diff(rx_arr)), 90))
            scored["right"] = (
                r_res[2] + 0.08 * r_dist + 0.35 * r_jump,
                r_res[0], r_res[1], r_res[2], r_jump, r_res[3],
            )
        if l_res is not None:
            l_dist = abs(float(np.median(lx_arr[:5])))
            l_jump = float(np.percentile(np.abs(np.diff(lx_arr)), 90))
            scored["left"] = (
                l_res[2] + 0.08 * l_dist + 0.35 * l_jump,
                l_res[0], l_res[1], l_res[2], l_jump, l_res[3],
            )

        if not scored:
            return self._a_m * 0.85, self._b_m * 0.85, self.ego_x, 0.20, self.min_horizon_m

        if self._preferred_edge in scored:
            other = "left" if self._preferred_edge == "right" else "right"
            if other in scored and (scored[other][0] + 0.25) < scored[self._preferred_edge][0]:
                self._alt_edge_streak += 1
                if self._alt_edge_streak >= 3:
                    self._preferred_edge = other
                    self._alt_edge_streak = 0
            else:
                self._alt_edge_streak = 0
            _, a_m, b_m, mad, jump_m, span_end_m = scored[self._preferred_edge]
        else:
            self._preferred_edge = next(iter(scored))
            self._alt_edge_streak = 0
            _, a_m, b_m, mad, jump_m, span_end_m = scored[self._preferred_edge]

        span_q = float(np.clip(span_end_m / 20.0, 0.0, 1.0))
        smooth_q = float(np.clip(np.exp(-mad / 0.35) * np.exp(-jump_m / 1.8), 0.12, 1.0))
        v_conf = float(np.clip(0.50 * span_q + 0.50 * smooth_q, 0.15, 0.90))
        return a_m, b_m, self.ego_x, v_conf, span_end_m

    def _apply_smoothing(
        self,
        target_a: float,
        target_b: float,
        target_center_px: float,
        target_conf: float,
        target_horizon_m: float,
        mode: str,
    ) -> None:
        if not self._state_init:
            self._a_m = target_a
            self._b_m = target_b
            self._center_px = target_center_px
            self._conf_smoothed = target_conf
            self._horizon_m = target_horizon_m
            self._state_init = True
            return

        if mode == "VIRTUAL":
            max_da, max_db, max_dc_m = 0.0045, 0.025, 0.09
            alpha_a, alpha_b, alpha_c = 0.30, 0.30, 0.25
        elif mode == "PARTIAL":
            max_da, max_db, max_dc_m = 0.0065, 0.032, 0.09
            alpha_a, alpha_b, alpha_c = 0.42, 0.42, 0.32
        else:
            max_da, max_db, max_dc_m = 0.0080, 0.042, 0.11
            alpha_a, alpha_b, alpha_c = 0.50, 0.50, 0.38

        max_dc = max_dc_m / self.xm_per_pix
        da = float(np.clip(target_a - self._a_m, -max_da, max_da))
        db = float(np.clip(target_b - self._b_m, -max_db, max_db))
        dc = float(np.clip(target_center_px - self._center_px, -max_dc, max_dc))

        self._a_m += alpha_a * da
        self._b_m += alpha_b * db
        self._center_px += alpha_c * dc

        alpha_h = 0.42 if target_horizon_m < self._horizon_m else 0.20
        self._horizon_m = float(
            np.clip(
                self._horizon_m + alpha_h * (target_horizon_m - self._horizon_m),
                self.min_horizon_m,
                self.max_bev_dist_m,
            )
        )
        self._conf_smoothed = float(
            np.clip(0.35 * target_conf + 0.65 * self._conf_smoothed, 0.0, 1.0)
        )

    def update(
        self,
        det: LaneDetectionResult,
        road_mask_bev: Optional[np.ndarray] = None,
        yaw_rate: float = 0.0,
        speed_mps: float = 0.0,
    ) -> TrackedLaneState:
        self._frame_idx += 1

        # Freeze state & mode when stationary at traffic lights to prevent red-light swaying
        if self._state_init and self._frame_idx > 12 and speed_mps < 0.35 and abs(yaw_rate) < 0.03:
            half_w_px = (self.last_valid_width_m / 2.0) / self.xm_per_pix
            return TrackedLaneState(
                mode=self.current_mode,
                left_fit=self._metric_ab_to_pixel_poly(
                    self._a_m, self._b_m, self._center_px - half_w_px
                ),
                right_fit=self._metric_ab_to_pixel_poly(
                    self._a_m, self._b_m, self._center_px + half_w_px
                ),
                confidence=self._conf_smoothed,
                lane_width_px=self.last_valid_width_m / self.xm_per_pix,
                render_max_dist_m=self._horizon_m,
            )

        l_ok = (
            self._is_geometrically_plausible(det.left_fit)
            and det.left_confidence >= self.conf_thresh
        )
        r_ok = (
            self._is_geometrically_plausible(det.right_fit)
            and det.right_confidence >= self.conf_thresh
        )

        if l_ok and r_ok:
            a_l, b_l, _ = self._pixel_poly_to_metric(det.left_fit)
            a_r, b_r, _ = self._pixel_poly_to_metric(det.right_fit)
            if abs(a_l - a_r) > 0.018 or abs(b_l - b_r) > 0.24:
                err_l = abs(a_l - self._a_m) + 0.08 * abs(b_l - self._b_m)
                err_r = abs(a_r - self._a_m) + 0.08 * abs(b_r - self._b_m)
                if err_l <= err_r:
                    r_ok = False
                else:
                    l_ok = False

        max_base_shift_px = 0.38 / self.xm_per_pix

        if l_ok and r_ok:
            mode = "MARKED"
            a_l, b_l, lx_bot = self._pixel_poly_to_metric(det.left_fit)
            a_r, b_r, rx_bot = self._pixel_poly_to_metric(det.right_fit)
            delta_a = abs(a_l - a_r)
            delta_b = abs(b_l - b_r)

            raw_a = float(np.clip(0.5 * (a_l + a_r), -self.max_a_m, self.max_a_m))
            raw_b = float(np.clip(0.5 * (b_l + b_r), -0.45, 0.45))
            raw_center_px = float(
                np.clip(
                    0.5 * (lx_bot + rx_bot),
                    self.ego_x - max_base_shift_px,
                    self.ego_x + max_base_shift_px,
                )
            )

            parallel_q = float(np.exp(-(delta_a / 0.012) ** 2 - (delta_b / 0.16) ** 2))
            if parallel_q >= 0.70 and det.lane_width_m is not None and 3.1 <= det.lane_width_m <= 3.85:
                self.last_valid_width_m = float(
                    np.clip(0.90 * self.last_valid_width_m + 0.10 * det.lane_width_m, 3.1, 3.85)
                )

            det_conf = 0.5 * (det.left_confidence + det.right_confidence)
            raw_conf = float(np.clip(0.55 * det_conf + 0.45 * parallel_q, 0.15, 1.0))

            supported_d = (
                0.65 * min(det.left_max_dist_m, det.right_max_dist_m)
                + 0.35 * max(det.left_max_dist_m, det.right_max_dist_m)
                + 3.0
            )
            conf_cap = self.max_bev_dist_m * (0.35 + 0.65 * raw_conf)
            raw_horizon_m = float(
                np.clip(min(supported_d, conf_cap), self.min_horizon_m, self.max_bev_dist_m)
            )

        elif l_ok or r_ok:
            mode = "PARTIAL"
            if l_ok:
                raw_a, raw_b, c_est = self._offset_lane_normal_metric(
                    det.left_fit, +self.last_valid_width_m, max_dist_m=det.left_max_dist_m
                )
                s_conf, s_max_d, s_rmse = det.left_confidence, det.left_max_dist_m, det.left_rmse_m
            else:
                raw_a, raw_b, c_est = self._offset_lane_normal_metric(
                    det.right_fit, -self.last_valid_width_m, max_dist_m=det.right_max_dist_m
                )
                s_conf, s_max_d, s_rmse = det.right_confidence, det.right_max_dist_m, det.right_rmse_m

            blended_c = 0.55 * c_est + 0.45 * self._center_px
            raw_center_px = float(
                np.clip(blended_c, self.ego_x - max_base_shift_px, self.ego_x + max_base_shift_px)
            )

            fit_q = float(np.exp(-s_rmse / 0.25))
            temp_q = float(np.exp(-abs(raw_a - self._a_m) / 0.018))
            raw_conf = float(np.clip(0.60 * s_conf + 0.25 * fit_q + 0.15 * temp_q, 0.15, 0.92))

            supported_d = s_max_d + 1.5
            conf_cap = self.max_bev_dist_m * (0.30 + 0.58 * raw_conf)
            raw_horizon_m = float(np.clip(min(supported_d, conf_cap), self.min_horizon_m, 22.0))

            # Guard against intersection right-turn curb flares when driving straight
            if speed_mps > 1.5 and abs(yaw_rate) < 0.05 and s_max_d < 13.0 and abs(raw_a) > 0.012:
                raw_a *= 0.35
                raw_horizon_m = min(raw_horizon_m, 9.0)

        else:
            mode = "VIRTUAL"
            if road_mask_bev is not None:
                raw_a, raw_b, raw_center_px, raw_conf, span_end_m = self._fit_virtual_from_road_mask(
                    road_mask_bev
                )
            else:
                raw_a, raw_b, raw_center_px, raw_conf, span_end_m = (
                    self._a_m * 0.85, self._b_m * 0.85, self.ego_x, 0.20, self.min_horizon_m,
                )

            supported_d = span_end_m - 1.5
            conf_cap = self.max_bev_dist_m * (0.28 + 0.58 * raw_conf)
            raw_horizon_m = float(np.clip(min(supported_d, conf_cap), self.min_horizon_m, 21.0))

        # IMU kinematic curvature fusion
        if speed_mps > 2.0:
            a_imu = float(np.clip(yaw_rate / (2.0 * speed_mps), -self.max_a_m, self.max_a_m))
            if mode == "VIRTUAL":
                w_imu = float(np.clip(0.80 * (1.0 - raw_conf), 0.15, 0.75))
                raw_a = (1.0 - w_imu) * raw_a + w_imu * a_imu
                if abs(yaw_rate) > 0.08:
                    raw_horizon_m = max(raw_horizon_m, 10.5)
            elif mode == "PARTIAL":
                w_imu = float(np.clip(0.30 * (1.0 - raw_conf), 0.05, 0.25))
                raw_a = (1.0 - w_imu) * raw_a + w_imu * a_imu

        if mode != "MARKED" and abs(raw_a) > 0.018:
            raw_horizon_m = min(raw_horizon_m, 16.0)

        if mode != self.current_mode:
            needed = 5 if mode == "VIRTUAL" else 2
            if mode == self.pending_mode:
                self.mode_streak += 1
            else:
                self.pending_mode = mode
                self.mode_streak = 1
            if self.mode_streak >= needed:
                self.current_mode = mode
                self.mode_streak = 0
        else:
            self.mode_streak = 0

        self._apply_smoothing(
            raw_a, raw_b, raw_center_px, raw_conf, raw_horizon_m, self.current_mode
        )

        half_w_px = (self.last_valid_width_m / 2.0) / self.xm_per_pix
        smooth_left = self._metric_ab_to_pixel_poly(
            self._a_m, self._b_m, self._center_px - half_w_px
        )
        smooth_right = self._metric_ab_to_pixel_poly(
            self._a_m, self._b_m, self._center_px + half_w_px
        )

        return TrackedLaneState(
            mode=self.current_mode,
            left_fit=smooth_left,
            right_fit=smooth_right,
            confidence=self._conf_smoothed,
            lane_width_px=self.last_valid_width_m / self.xm_per_pix,
            render_max_dist_m=self._horizon_m,
        )
