import argparse
import time
import cv2
from src.carla_interface.client import CarlaSession
from src.utils.config_loader import load_yaml


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify live CARLA RGB camera stream.")
    parser.add_argument("--config", default="configs/carla_config.yaml", help="Path to CARLA config.")
    parser.add_argument("--map", default=None, help="Optional map override (e.g., Town04, Town07).")
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    session = CarlaSession(cfg, map_override=args.map)

    try:
        session.connect()
        session.spawn_ego_and_camera()
        print("[INFO] Streaming live CARLA feed. Press 'q' to quit.")

        prev_time = time.perf_counter()
        while True:
            frame_id, frame = session.step_and_get_frame()
            now = time.perf_counter()
            fps = 1.0 / max(now - prev_time, 1e-6)
            prev_time = now

            cv2.putText(
                frame,
                f"Frame: {frame_id} | FPS: {fps:.1f}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 255, 0),
                2,
            )
            cv2.imshow("CARLA Phase 1 - Live Feed", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cv2.destroyAllWindows()
        session.close()


if __name__ == "__main__":
    main()