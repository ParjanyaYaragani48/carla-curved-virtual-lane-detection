import argparse
import time
import cv2
from src.carla_interface.client import CarlaSession
from src.perception.ipm import IPMTransformer
from src.perception.lane_detector import CurvedLaneDetector
from src.perception.panoptic_net import PanopticPerception
from src.tracking.virtual_lane_gen import VirtualLaneGenerator
from src.utils.config_loader import load_yaml
from src.utils.degradation import simulate_faded_lanes
from src.visualization.overlay_renderer import OverlayRenderer
from src.visualization.video_recorder import VideoRecorder


def main() -> None:
    parser = argparse.ArgumentParser(
        description="YOLOPv2 + IMU Real-Time Curved & Virtual Lane Detection in CARLA"
    )
    parser.add_argument("--carla-cfg", default="configs/carla_config.yaml")
    parser.add_argument("--pipe-cfg", default="configs/pipeline_config.yaml")
    parser.add_argument("--map", default=None, help="Optional CARLA map override.")
    parser.add_argument("--record", default=None, help="Output MP4 path (e.g., outputs/demo.mp4).")
    parser.add_argument("--video-fps", type=float, default=18.0)
    args = parser.parse_args()

    carla_cfg = load_yaml(args.carla_cfg)
    pipe_cfg = load_yaml(args.pipe_cfg)
    lane_cfg = pipe_cfg["lane_detector"]
    track_cfg = pipe_cfg["tracking"]
    pan_cfg = pipe_cfg.get("panoptic", {})

    ipm = IPMTransformer(pipe_cfg["ipm"], camera_cfg=carla_cfg["camera"])
    detector = CurvedLaneDetector(lane_cfg, ipm.xm_per_pix, ipm.ym_per_pix)
    panoptic = PanopticPerception(
        weights_path=str(pan_cfg.get("weights_path", "weights/yolopv2.pt")),
        input_width=int(pan_cfg.get("input_width", 640)),
        input_height=int(pan_cfg.get("input_height", 384)),
        da_thresh=float(pan_cfg.get("da_thresh", 0.50)),
        ll_thresh=float(pan_cfg.get("ll_thresh", 0.35)),
        da_prob_ema=float(pan_cfg.get("da_prob_ema", 0.65)),
    )
    virtual_gen = VirtualLaneGenerator(
        xm_per_pix=ipm.xm_per_pix,
        ym_per_pix=ipm.ym_per_pix,
        nominal_lane_width_m=float(lane_cfg["nominal_lane_width_m"]),
        marked_conf_threshold=float(track_cfg["marked_conf_threshold"]),
        min_curve_radius_m=float(lane_cfg.get("min_curve_radius_m", 12.0)),
        bev_width=ipm.bev_size[0],
        bev_height=ipm.bev_size[1],
    )
    renderer = OverlayRenderer(ipm)
    session = CarlaSession(carla_cfg, map_override=args.map)

    cam_w = int(carla_cfg["camera"]["width"])
    cam_h = int(carla_cfg["camera"]["height"])
    recorder = VideoRecorder(args.record, frame_size=(cam_w, cam_h), fps=args.video_fps)

    fade_active = False
    show_bev = False
    show_trapezoid = False
    prev_road_mask = None

    try:
        session.connect()
        session.spawn_ego_and_camera()
        print(
            "[INFO] Controls: 'd' toggle synthetic fade | 'b' toggle BEV | "
            "'t' toggle IPM quad | 's' snapshot | 'q' quit"
        )

        prev_t = time.perf_counter()
        while True:
            frame_id, raw_frame = session.step_and_get_frame()
            yaw_rate, speed_mps, dt = session.get_ego_motion()
            now = time.perf_counter()
            fps = 1.0 / max(now - prev_t, 1e-6)
            prev_t = now

            # 1. Optional synthetic lane fading before panoptic inference
            if fade_active and prev_road_mask is not None:
                proc_frame = simulate_faded_lanes(raw_frame, prev_road_mask)
            else:
                proc_frame = raw_frame

            # 2. Single-pass synchronous YOLOPv2 (drivable road + lane lines)
            road_mask, lane_mask = panoptic.predict(proc_frame)
            prev_road_mask = road_mask

            # 3. Warp RGB, road mask, and lane mask into wide metric BEV
            bev = ipm.to_bev(proc_frame)
            road_mask_bev = ipm.to_bev(road_mask, is_mask=True)
            lane_mask_bev = ipm.to_bev(lane_mask, is_mask=True)

            # 4. IMU-warped BEV lane tracking + Ridge quadratic fit
            det = detector.detect(
                bev,
                road_mask_bev=road_mask_bev,
                lane_mask_bev=lane_mask_bev,
                yaw_rate=yaw_rate,
                speed_mps=speed_mps,
                dt=dt,
            )

            # 5. Dual/triple-branch state machine with IMU kinematic fusion
            state = virtual_gen.update(
                det,
                road_mask_bev=road_mask_bev,
                yaw_rate=yaw_rate,
                speed_mps=speed_mps,
            )

            # 6. Render confidence-adaptive road-clipped overlay + HUD
            vis = renderer.render(
                proc_frame, state, fps=fps, road_mask=road_mask, fade_active=fade_active
            )
            if show_trapezoid:
                vis = ipm.draw_trapezoid(vis)

            recorder.write(vis)
            cv2.imshow("CARLA YOLOPv2 + IMU Curved & Virtual Lane Detection", vis)
            if show_bev:
                cv2.imshow("BEV Debug", det.debug_bev)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("d"):
                fade_active = not fade_active
                print(f"[INFO] Synthetic lane fading: {'ON' if fade_active else 'OFF'}")
            elif key == ord("b"):
                show_bev = not show_bev
                if not show_bev:
                    cv2.destroyWindow("BEV Debug")
            elif key == ord("t"):
                show_trapezoid = not show_trapezoid
            elif key == ord("s"):
                recorder.save_snapshot(vis, frame_id, state.mode)
    finally:
        recorder.close()
        cv2.destroyAllWindows()
        session.close()


if __name__ == "__main__":
    main()
