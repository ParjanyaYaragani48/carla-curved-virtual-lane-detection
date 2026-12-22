import argparse
import time
import cv2
import numpy as np
from src.carla_interface.client import CarlaSession
from src.perception.ipm import IPMTransformer
from src.perception.lane_detector import CurvedLaneDetector, LaneDetectionResult
from src.utils.config_loader import load_yaml


def render_overlay(
    frame: np.ndarray,
    ipm: IPMTransformer,
    res: LaneDetectionResult,
    fps: float,
) -> np.ndarray:
    """Project detected BEV lane polynomials back onto the perspective frame."""
    h_bev, w_bev = ipm.bev_size[1], ipm.bev_size[0]
    overlay_bev = np.zeros((h_bev, w_bev, 3), dtype=np.uint8)
    ploty = np.linspace(0, h_bev - 1, h_bev)

    if res.left_fit is not None and res.right_fit is not None:
        left_x = np.polyval(res.left_fit, ploty)
        right_x = np.polyval(res.right_fit, ploty)

        pts_left = np.array([np.transpose(np.vstack([left_x, ploty]))])
        pts_right = np.array([np.flipud(np.transpose(np.vstack([right_x, ploty])))])
        pts = np.hstack((pts_left, pts_right)).astype(np.int32)
        cv2.fillPoly(overlay_bev, [pts], (0, 200, 0))

    # Draw lane centerlines
    for fit in (res.left_fit, res.right_fit):
        if fit is not None:
            fitx = np.polyval(fit, ploty)
            pts = np.column_stack((fitx, ploty)).astype(np.int32).reshape((-1, 1, 2))
            cv2.polylines(overlay_bev, [pts], False, (0, 255, 0), 8)

    unwarped = ipm.to_perspective(overlay_bev, (frame.shape[1], frame.shape[0]))
    blended = cv2.addWeighted(frame, 1.0, unwarped, 0.35, 0)

    # HUD
    r_str = f"{res.curvature_radius_m:.0f} m" if res.curvature_radius_m else "N/A"
    w_str = f"{res.lane_width_m:.2f} m" if res.lane_width_m else "N/A"
    hud = (
        f"FPS: {fps:.1f} | L-Conf: {res.left_confidence:.2f} | R-Conf: {res.right_confidence:.2f} "
        f"| R_c: {r_str} | Width: {w_str}"
    )
    cv2.rectangle(blended, (10, 10), (920, 50), (20, 20, 20), -1)
    cv2.putText(blended, hud, (20, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
    return blended


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 2: Live IPM + Marked Curved Lane Detection")
    parser.add_argument("--carla-cfg", default="configs/carla_config.yaml")
    parser.add_argument("--pipe-cfg", default="configs/pipeline_config.yaml")
    parser.add_argument("--map", default=None)
    args = parser.parse_args()

    carla_cfg = load_yaml(args.carla_cfg)
    pipe_cfg = load_yaml(args.pipe_cfg)

    ipm = IPMTransformer(pipe_cfg["ipm"])
    detector = CurvedLaneDetector(
        pipe_cfg["lane_detector"], ipm.xm_per_pix, ipm.ym_per_pix
    )
    session = CarlaSession(carla_cfg, map_override=args.map)

    show_bev = True
    show_trapezoid = False

    try:
        session.connect()
        session.spawn_ego_and_camera()
        print("[INFO] Controls: 'b' toggle BEV | 't' toggle IPM trapezoid | 'q' quit")

        prev_t = time.perf_counter()
        while True:
            _, frame = session.step_and_get_frame()
            now = time.perf_counter()
            fps = 1.0 / max(now - prev_t, 1e-6)
            prev_t = now

            bev = ipm.to_bev(frame)
            result = detector.detect(bev)

            vis = render_overlay(frame, ipm, result, fps)
            if show_trapezoid:
                vis = ipm.draw_trapezoid(vis)

            cv2.imshow("CARLA Phase 2 - Curved Lane Detection", vis)
            if show_bev:
                cv2.imshow("BEV Sliding Windows", result.debug_bev)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("b"):
                show_bev = not show_bev
                if not show_bev:
                    cv2.destroyWindow("BEV Sliding Windows")
            elif key == ord("t"):
                show_trapezoid = not show_trapezoid
    finally:
        cv2.destroyAllWindows()
        session.close()


if __name__ == "__main__":
    main()