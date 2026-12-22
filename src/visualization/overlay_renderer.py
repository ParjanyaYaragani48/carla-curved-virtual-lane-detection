from typing import Optional, Tuple
import cv2
import numpy as np
from src.perception.ipm import IPMTransformer
from src.tracking.virtual_lane_gen import TrackedLaneState


class OverlayRenderer:
    """Renders confidence-adaptive lane corridors clipped to the road mask, plus telemetry HUD."""

    MODE_COLORS = {
        "MARKED": ((0, 200, 0), (0, 255, 0)),       # Green (fill BGR, line BGR)
        "PARTIAL": ((0, 165, 255), (0, 215, 255)),  # Amber
        "VIRTUAL": ((200, 180, 0), (255, 255, 0)),  # Cyan
    }

    def __init__(self, ipm: IPMTransformer):
        self.ipm = ipm

    def _draw_dashed_poly(
        self,
        img: np.ndarray,
        fit: np.ndarray,
        color: Tuple[int, int, int],
        y_start: int = 0,
        thickness: int = 8,
    ) -> None:
        h, w = img.shape[:2]
        dash_len = 35
        gap_len = 25
        y = max(0, y_start)
        while y < h:
            y_end = min(y + dash_len, h - 1)
            ys = np.linspace(y, y_end, 10)
            xs = np.clip(np.polyval(fit, ys), 0, w - 1)
            pts = np.column_stack((xs, ys)).astype(np.int32).reshape((-1, 1, 2))
            cv2.polylines(img, [pts], False, color, thickness)
            y += dash_len + gap_len

    def _compute_smoothed_metrics(
        self, state: TrackedLaneState, h: int, w: int
    ) -> Tuple[Optional[float], Optional[float]]:
        if state.left_fit is None or state.right_fit is None:
            return None, None

        y_eval = h - 1
        lx = np.polyval(state.left_fit, y_eval)
        rx = np.polyval(state.right_fit, y_eval)
        lane_center_x = 0.5 * (lx + rx)
        lat_offset_m = ((w / 2.0) - lane_center_x) * self.ipm.xm_per_pix

        ploty = np.linspace(0, h - 1, 40)
        radii = []
        for fit in (state.left_fit, state.right_fit):
            fitx = np.polyval(fit, ploty)
            fit_cr = np.polyfit(ploty * self.ipm.ym_per_pix, fitx * self.ipm.xm_per_pix, 2)
            a, b = fit_cr[0], fit_cr[1]
            y_m = y_eval * self.ipm.ym_per_pix
            r = ((1 + (2 * a * y_m + b) ** 2) ** 1.5) / max(abs(2 * a), 1e-5)
            radii.append(min(r, 5000.0))

        return float(np.mean(radii)), float(lat_offset_m)

    def render(
        self,
        frame_bgr: np.ndarray,
        state: TrackedLaneState,
        fps: float,
        road_mask: Optional[np.ndarray] = None,
        fade_active: bool = False,
    ) -> np.ndarray:
        w_bev, h_bev = self.ipm.bev_size
        overlay_bev = np.zeros((h_bev, w_bev, 3), dtype=np.uint8)
        fill_color, line_color = self.MODE_COLORS.get(state.mode, ((0, 200, 0), (0, 255, 0)))

        # Truncate BEV rendering to the confidence-adaptive forward horizon
        horizon_px = int(round(state.render_max_dist_m / self.ipm.ym_per_pix))
        y_top = int(np.clip((h_bev - 1) - horizon_px, 0, h_bev - 30))
        ploty = np.linspace(y_top, h_bev - 1, max(20, h_bev - y_top))

        if state.left_fit is not None and state.right_fit is not None:
            left_x = np.polyval(state.left_fit, ploty)
            right_x = np.polyval(state.right_fit, ploty)

            pts_left = np.array([np.transpose(np.vstack([left_x, ploty]))])
            pts_right = np.array([np.flipud(np.transpose(np.vstack([right_x, ploty])))])
            pts = np.hstack((pts_left, pts_right)).astype(np.int32)
            cv2.fillPoly(overlay_bev, [pts], fill_color)

            for fit in (state.left_fit, state.right_fit):
                if state.mode == "VIRTUAL":
                    self._draw_dashed_poly(overlay_bev, fit, line_color, y_start=y_top, thickness=9)
                else:
                    fitx = np.clip(np.polyval(fit, ploty), 0, w_bev - 1)
                    l_pts = np.column_stack((fitx, ploty)).astype(np.int32).reshape((-1, 1, 2))
                    cv2.polylines(overlay_bev, [l_pts], False, line_color, 8)

            # Soft fade-out along the top ~28% of the horizon so the end tapers smoothly
            fade_weights = np.ones((h_bev, 1, 1), dtype=np.float32)
            fade_len = max(35, int((h_bev - 1 - y_top) * 0.28))
            y_fade_end = min(h_bev, y_top + fade_len)
            if y_fade_end > y_top:
                fade_weights[y_top:y_fade_end, 0, 0] = np.linspace(0.0, 1.0, y_fade_end - y_top)
            fade_weights[:y_top, 0, 0] = 0.0
            overlay_bev = (overlay_bev.astype(np.float32) * fade_weights).astype(np.uint8)

        unwarped = self.ipm.to_perspective(overlay_bev, (frame_bgr.shape[1], frame_bgr.shape[0]))
        if road_mask is not None:
            unwarped = cv2.bitwise_and(unwarped, unwarped, mask=road_mask)

        out = frame_bgr.copy()

        # Subtle drivable-area tint in VIRTUAL mode
        if state.mode == "VIRTUAL" and road_mask is not None:
            drivable_tint = np.zeros_like(out)
            drivable_tint[road_mask > 127] = (140, 90, 0)
            out = cv2.addWeighted(out, 1.0, drivable_tint, 0.18, 0)

        out = cv2.addWeighted(out, 1.0, unwarped, 0.40, 0)

        # Telemetry HUD bar
        r_c, lat_off = self._compute_smoothed_metrics(state, h_bev, w_bev)
        r_str = f"{r_c:.0f} m" if r_c is not None else "N/A"
        off_str = f"{lat_off:+.2f} m" if lat_off is not None else "N/A"

        hud_bg = out.copy()
        cv2.rectangle(hud_bg, (0, 0), (out.shape[1], 56), (18, 18, 18), -1)
        out = cv2.addWeighted(hud_bg, 0.72, out, 0.28, 0)

        badge_map = {
            "MARKED": "MARKED (CV)",
            "PARTIAL": "PARTIAL (1-LINE)",
            "VIRTUAL": "VIRTUAL + ROAD",
        }
        badge_text = badge_map.get(state.mode, state.mode)
        cv2.rectangle(out, (15, 10), (245, 46), line_color, -1)
        cv2.putText(out, badge_text, (24, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (15, 15, 15), 2)

        hud_text = (
            f"Conf: {state.confidence:.2f}  |  Len: {state.render_max_dist_m:.1f} m  |  "
            f"R_c: {r_str}  |  Offset: {off_str}  |  FPS: {fps:.1f}"
        )
        cv2.putText(out, hud_text, (262, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (245, 245, 245), 2)

        if fade_active:
            cv2.putText(
                out,
                "[SYNTHETIC FADE: ON]",
                (out.shape[1] - 285, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.62,
                (0, 140, 255),
                2,
            )

        return out
