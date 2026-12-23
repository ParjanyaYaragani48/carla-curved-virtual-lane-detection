import queue
from typing import Any, Dict, Optional, Tuple
import carla
import numpy as np


class CarlaSession:
    """Manages CARLA 1.0 connection, ego vehicle, and front RGB camera stream."""

    def __init__(self, config: Dict[str, Any], map_override: Optional[str] = None):
        self.cfg = config
        self.map_name = map_override or self.cfg["world"]["default_map"]

        self.client: Optional[carla.Client] = None
        self.world: Optional[carla.World] = None
        self.original_settings: Optional[carla.WorldSettings] = None

        self.vehicle: Optional[carla.Actor] = None
        self.camera: Optional[carla.Sensor] = None
        self.image_queue: queue.Queue = queue.Queue(maxsize=4)

        self.imu_sensor = None
        self.latest_yaw_rate: float = 0.0

    def connect(self) -> None:
        """Connect to CARLA server, load map, and apply simulation settings."""
        srv = self.cfg["server"]
        self.client = carla.Client(srv["host"], srv["port"])
        self.client.set_timeout(srv["timeout"])

        self.world = self.client.get_world()
        current_map = self.world.get_map().name.split("/")[-1]
        if current_map != self.map_name:
            print(f"[CARLA] Loading map: {self.map_name} (current: {current_map})...")
            self.world = self.client.load_world(self.map_name)

        self.original_settings = self.world.get_settings()
        settings = self.world.get_settings()
        settings.synchronous_mode = srv["synchronous_mode"]
        settings.fixed_delta_seconds = srv["fixed_delta_seconds"]
        self.world.apply_settings(settings)

        weather_name = self.cfg["world"].get("weather", "ClearNoon")
        if hasattr(carla.WeatherParameters, weather_name):
            self.world.set_weather(getattr(carla.WeatherParameters, weather_name))

    def spawn_ego_and_camera(self) -> None:
        """Spawn ego vehicle and attach the calibrated front-facing RGB camera."""
        bp_lib = self.world.get_blueprint_library()

        # 1. Spawn Ego Vehicle
        ego_cfg = self.cfg["ego_vehicle"]
        vehicle_bp = bp_lib.find(ego_cfg["blueprint"])
        spawn_points = self.world.get_map().get_spawn_points()
        if not spawn_points:
            raise RuntimeError("No spawn points available on the current map.")

        spawn_idx = ego_cfg.get("spawn_index")
        spawn_tf = spawn_points[spawn_idx % len(spawn_points)] if spawn_idx is not None else spawn_points[0]

        self.vehicle = self.world.try_spawn_actor(vehicle_bp, spawn_tf)
        if self.vehicle is None:
            # Fallback to first free spawn point
            for tf in spawn_points:
                self.vehicle = self.world.try_spawn_actor(vehicle_bp, tf)
                if self.vehicle is not None:
                    break
        if self.vehicle is None:
            raise RuntimeError("Failed to spawn ego vehicle at any spawn point.")

        if ego_cfg.get("autopilot", True):
            self.vehicle.set_autopilot(True)

        # 2. Spawn Front RGB Camera
        cam_cfg = self.cfg["camera"]
        cam_bp = bp_lib.find("sensor.camera.rgb")
        cam_bp.set_attribute("image_size_x", str(cam_cfg["width"]))
        cam_bp.set_attribute("image_size_y", str(cam_cfg["height"]))
        cam_bp.set_attribute("fov", str(cam_cfg["fov"]))

        tf = cam_cfg["transform"]
        cam_transform = carla.Transform(
            carla.Location(x=tf["x"], y=tf["y"], z=tf["z"]),
            carla.Rotation(pitch=tf["pitch"], yaw=tf["yaw"], roll=tf["roll"]),
        )
        self.camera = self.world.spawn_actor(cam_bp, cam_transform, attach_to=self.vehicle)
        self.camera.listen(self._on_camera_frame)
        imu_bp = self.world.get_blueprint_library().find("sensor.other.imu")
        self.imu_sensor = self.world.spawn_actor(imu_bp, carla.Transform(), attach_to=self.vehicle)
        self.imu_sensor.listen(lambda data: setattr(self, "latest_yaw_rate", float(data.gyroscope.z)))

    def get_ego_motion(self) -> tuple[float, float, float]:
        """Return (yaw_rate_rad_s, forward_speed_mps, dt_s) for IMU/kinematic fusion."""
        if self.vehicle is None:
            return 0.0, 0.0, 0.05
        vel = self.vehicle.get_velocity()
        speed_mps = float((vel.x ** 2 + vel.y ** 2 + vel.z ** 2) ** 0.5)
        dt = float(self.cfg["server"].get("fixed_delta_seconds", 0.05))
        return self.latest_yaw_rate, speed_mps, dt
    
    def _on_camera_frame(self, image: carla.Image) -> None:
        """Callback to convert CARLA BGRA buffer to OpenCV BGR numpy array."""
        array = np.frombuffer(image.raw_data, dtype=np.uint8)
        array = array.reshape((image.height, image.width, 4))[:, :, :3].copy()

        # Keep queue fresh to prevent latency buildup
        if self.image_queue.full():
            try:
                self.image_queue.get_nowait()
            except queue.Empty:
                pass
        self.image_queue.put((image.frame, array))

    def step_and_get_frame(self, timeout: float = 2.0) -> Tuple[int, np.ndarray]:
        """Advance simulation (if synchronous) and return (frame_id, BGR_image)."""
        if self.cfg["server"]["synchronous_mode"]:
            self.world.tick()
        return self.image_queue.get(timeout=timeout)

    def close(self) -> None:
        """Restore world settings and destroy spawned actors."""
        if self.camera is not None:
            self.camera.stop()
            self.camera.destroy()
            self.camera = None
        if self.imu_sensor is not None:
            self.imu_sensor.stop()
            self.imu_sensor.destroy()
            self.imu_sensor = None
        if self.vehicle is not None:
            self.vehicle.destroy()
            self.vehicle = None
        if self.world is not None and self.original_settings is not None:
            self.world.apply_settings(self.original_settings)
        print("[CARLA] Session closed cleanly.")