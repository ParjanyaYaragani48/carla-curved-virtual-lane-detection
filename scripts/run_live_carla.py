import argparse
from email import parser
import time
import cv2
from src.carla_interface.client import CarlaSession
from src.perception.ipm import IPMTransformer
from src.perception.lane_detector import CurvedLaneDetector
from src.perception.road_segmenter import RoadSegmenter
from src.tracking.virtual_lane_gen import VirtualLaneGenerator
from src.utils.config_loader import load_yaml
from src.utils.degradation import simulate_faded_lanes
from src.visualization.overlay_renderer import OverlayRenderer
from src.visualization.video_recorder import VideoRecorder


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Road-First Real-Time Curved Lane Detection & Virtual Lane Rendering in CARLA"
    )
    parser.add_argument("--carla-cfg", default="configs/carla_config.yaml")
    parser.add_argument("--pipe-cfg", default="configs/pipeline_config.yaml")
    parser.add_argument("--map", default=None, help="Optional CARLA map override.")
    parser.add_argument("--record", default=None, help="Output MP4 path (e.g., outputs/demo.mp4).")
    parser.add_argument("--host", default=None, help="Override CARLA server host (e.g., 127.0.0.1).")
    parser.add_argument("--port", type=int, default=None, help="Override CARLA server port.")
    parser.add_argument("--headless", action="store_true", help="Disable OpenCV GUI windows (for headless Docker/recording).")
    parser.add_argument("--max-frames", type=int, default=0, help="Stop automatically after N frames (0 = run until quit).")
    parser.add_argument(
        "--video-fps",
        type=float,
        default=15.0,
        help="Target FPS written to the output MP4 header (match typical runtime FPS).",
    )
    args = parser.parse_args()

    carla_cfg = load_yaml(args.carla_cfg)
    if args.host:
        carla_cfg["server"]["host"] = args.host
    if args.port:
        carla_cfg["server"]["port"] = args.port
    pipe_cfg = load_yaml(args.pipe_cfg)
    lane_cfg = pipe_cfg["lane_detector"]
    track_cfg = pipe_cfg["tracking"]

    # Pinhole-calibrated wide metric BEV derived from CARLA camera intrinsics/extrinsics
    ipm = IPMTransformer(pipe_cfg["ipm"], camera_cfg=carla_cfg["camera"])
    detector = CurvedLaneDetector(lane_cfg, ipm.xm_per_pix, ipm.ym_per_pix)
    segmenter = RoadSegmenter(
        input_width=int(track_cfg["seg_input_width"]),
        input_height=int(track_cfg["seg_input_height"]),
    )
    virtual_gen = VirtualLaneGenerator(
        xm_per_pix=ipm.xm_per_pix,
        ym_per_pix=ipm.ym_per_pix,
        nominal_lane_width_m=float(lane_cfg["nominal_lane_width_m"]),
        marked_conf_threshold=float(track_cfg["marked_conf_threshold"]),
        min_curve_radius_m=float(lane_cfg.get("min_curve_radius_m", 12.0)),
        bev_width=ipm.bev_size[0],
        bev_height=ipm.bev_size[1],
        history_len=int(track_cfg.get("history_len", 5)),
    )
    renderer = OverlayRenderer(ipm)
    session = CarlaSession(carla_cfg, map_override=args.map)

    cam_w = int(carla_cfg["camera"]["width"])
    cam_h = int(carla_cfg["camera"]["height"])
    recorder = VideoRecorder(args.record, frame_size=(cam_w, cam_h), fps=args.video_fps)

    fade_active = False
    show_bev = False
    show_trapezoid = False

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
            now = time.perf_counter()
            fps = 1.0 / max(now - prev_t, 1e-6)
            prev_t = now

            # 1. Road-First: fetch latest smooth drivable road mask asynchronously
            road_mask = segmenter.submit_and_get_mask(raw_frame)

            # 2. Optional synthetic lane fading for unmarked-curve demo
            proc_frame = simulate_faded_lanes(raw_frame, road_mask) if fade_active else raw_frame

            # 3. Warp RGB frame and binary road mask into wide metric BEV
            bev = ipm.to_bev(proc_frame)
            road_mask_bev = ipm.to_bev(road_mask, is_mask=True)

            # 4. Run rotation-invariant CV lane detector inside the drivable road mask
            det = detector.detect(bev, road_mask_bev=road_mask_bev)

            # 5. Vehicle-anchored dual-branch tracking (MARKED CV vs. VIRTUAL road-boundary)
            state = virtual_gen.update(det, road_mask_bev=road_mask_bev)

            # 6. Render road-clipped overlay and telemetry HUD
            vis = renderer.render(
                proc_frame, state, fps=fps, road_mask=road_mask, fade_active=fade_active
            )
            if show_trapezoid:
                vis = ipm.draw_trapezoid(vis)

            recorder.write(vis)
            cv2.imshow("CARLA Road-First Curved & Virtual Lane Detection", vis)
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
        segmenter.close()
        recorder.close()
        cv2.destroyAllWindows()
        session.close()


if __name__ == "__main__":
    main()
