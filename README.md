# Real-Time Curved Lane Detection & Virtual Lane Rendering

A real-time monocular ADAS perception pipeline that detects **curved lane markings**, identifies **faded, occluded, or missing paint**, and renders a smooth, **confidence-adaptive virtual lane corridor** aligned with true road curvature.

Designed around standard onboard automotive sensors (front RGB camera, 6-DOF IMU yaw rate, and vehicle speed) with **zero HD-map or simulator waypoint shortcuts**, the pipeline is validated in **CARLA 1.0 (UE5)** using **YOLOPv2 (ONNX Runtime CUDA / TensorRT FP16)**, analytic pinhole Bird's-Eye View (BEV) geometry, and kinematic sensor fusion.

## Demo Videos

Click any preview below to watch the full uncut run on YouTube:

| Town10HD_Opt (Urban Curves & Shadows) | Town12 (Mixed Roads & Intersections) | Town15 (Tight Curves & Foliage) |
| :---: | :---: | :---: |
| [![Town10HD_Opt Demo](https://img.youtube.com/vi/vTBGAPgj5VU/maxresdefault.jpg)](https://youtu.be/vTBGAPgj5VU) | [![Town12 Demo](https://img.youtube.com/vi/Aeq3tmgD4f0/maxresdefault.jpg)](https://youtu.be/Aeq3tmgD4f0) | [![Town15 Demo](https://img.youtube.com/vi/Cpre7a7GJg4/maxresdefault.jpg)](https://youtu.be/Cpre7a7GJg4) |
| [▶ Watch Full Run](https://youtu.be/vTBGAPgj5VU) | [▶ Watch Full Run](https://youtu.be/Aeq3tmgD4f0) | [▶ Watch Full Run](https://youtu.be/Cpre7a7GJg4) |

## Key Capabilities & Real-World Design Rationale

- **Panoptic Perception Over Brittle Thresholds (`YOLOPv2`):** Real-world lighting—harsh building shadows, dappled tree cover, worn asphalt, and glare—breaks hand-tuned color thresholds. A single-pass BDD100K-trained panoptic CNN predicts both drivable road surface and lane markings jointly, feeding into classical geometric fitting for strict physical interpretability.
- **Camera-Agnostic Metric BEV:** Computes the Perspective-to-BEV homography analytically from camera intrinsics and mounting pose (height, pitch, FOV), making the geometry directly portable to physical vehicles without manual trapezoid tuning.
- **Automotive IMU + Speed Fusion (No HD-Map Dependency):** Uses standard vehicle kinematics (yaw rate and forward speed, available over CAN in production cars) to warp tracking bands around tight curves, project curved virtual trajectories across unmarked intersections, and freeze estimates while stopped at traffic lights.
- **Confidence-Adaptive Lookahead Horizon:** Dynamically extends the rendered corridor (up to `26 m`) when lane support and parallelism are high, and smoothly retracts (down to `6 m`) during intersections or low-confidence segments—preventing far-field oscillation just like production LKA/LCC systems.
- **Deployment-Ready Inference:** Runs on ONNX Runtime (`TensorRT FP16` / `CUDA`) with vectorized BEV processing and asynchronous video recording, targeting real-time throughput on both desktop and embedded edge GPUs.

---

## System Architecture

```text
          Onboard Sensors (Front RGB Camera + IMU Yaw Rate + Vehicle Speed)
                                         │
                 ┌───────────────────────┴────────────────────────┐
                 ▼                                                ▼
   ┌───────────────────────────┐                   ┌─────────────────────────────┐
   │  Optional Synthetic Fade  │                   │     Onboard Kinematics      │
   │  (degradation.py, 'd')    │                   │   (yaw rate, speed, dt)     │
   └─────────────┬─────────────┘                   └──────────────┬──────────────┘
                 ▼                                                │
   ┌─────────────────────────────────────────┐                    │
   │   PanopticPerception (panoptic_net.py)  │                    │
   │   YOLOPv2.onnx (TensorRT FP16 / CUDA)   │                    │
   │   → Drivable road mask + Lane line mask │                    │
   └─────────────┬──────────────┬────────────┘                    │
                 │ road_mask    │ lane_mask                       │
                 │              ▼                                 │
                 │  ┌───────────────────────────────────────┐     │
                 ├─▶│        IPMTransformer (ipm.py)        │     │
                 │  │  Analytic pinhole metric BEV (20×26m) │     │
                 │  └───────────────────┬───────────────────┘     │
                 │                      ▼                         │
                 │  ┌───────────────────────────────────────┐     │
                 │  │  CurvedLaneDetector (lane_detector)   │◀────┤ Ego-motion warp
                 │  │  • Non-lane grid/stop-bar rejection   │     │
                 │  │  • Vectorized centerline extraction   │     │
                 │  │  • Distance-weighted Ridge polyfit    │     │
                 │  └───────────────────┬───────────────────┘     │
                 │                      ▼                         │
                 │  ┌───────────────────────────────────────┐     │
                 │  │ VirtualLaneGenerator (virtual_lane)   │◀────┘ Kinematic prior &
                 │  │  • MARKED / PARTIAL / VIRTUAL states  │       red-light freeze
                 │  │  • Metric normal offset & curb fit    │     
                 │  │  • Slew-rate EMA & adaptive horizon   │     
                 │  └───────────────────┬───────────────────┘     
                 │                      ▼                         
                 │  ┌───────────────────────────────────────┐     
                 └─▶│   OverlayRenderer (overlay_renderer)  │     
                    │  • Horizon crop + smooth tip fade     │
                    │  • Road-clipped perspective overlay   │
                    └───────────────────┬───────────────────┘
                                        ▼
                      Live Display + Async MP4 / PNG Recorder
```

---

## Repository Structure

```text
carla-curved-virtual-lane-detection/
├── assets/                                # Demo GIFs and sample snapshots
├── configs/
│   ├── carla_config.yaml                  # Simulator endpoint, weather, vehicle & camera pose
│   └── pipeline_config.yaml               # Metric BEV bounds, YOLOPv2 & tracker thresholds
├── docs/
│   └── methodology_and_limitations.md     # Math derivations, design rationale & real-world roadmap
├── scripts/
│   └── run_live_carla.py                  # Main live perception & recording entry point
├── src/
│   ├── carla_interface/client.py          # CARLA actor lifecycle, RGB stream & IMU/speed interface
│   ├── perception/
│   │   ├── ipm.py                         # Analytic pinhole Perspective <-> Metric BEV transform
│   │   ├── panoptic_net.py                # YOLOPv2 ONNX Runtime (TRT/CUDA) inference engine
│   │   └── lane_detector.py               # Vectorized BEV tracking, IMU warp & Ridge fitting
│   ├── tracking/virtual_lane_gen.py       # 3-state metric tracker, IMU fusion & adaptive horizon
│   ├── visualization/
│   │   ├── overlay_renderer.py            # Road-clipped, horizon-faded lane overlay & HUD
│   │   └── video_recorder.py              # Asynchronous background-thread MP4 & PNG exporter
│   └── utils/
│       ├── config_loader.py               # YAML configuration loader
│       └── degradation.py                 # Runtime synthetic lane-fading simulator
├── pyproject.toml                         # Editable package metadata
├── requirements.txt                       # Core Python dependencies
└── README.md
```

---

## Installation & Setup

### Prerequisites
- Ubuntu 24.04 LTS, NVIDIA RTX GPU with CUDA drivers, and Python 3.12
- CARLA 1.0 (UE5) Docker container and matching CARLA Python `.whl`

### 1. Launch CARLA 1.0 Server
Launching offscreen at low quality maximizes simulation throughput on dense maps:

```bash
docker run -d --name carla --rm --device=nvidia.com/gpu=all --net=host \
  carlasim/carla:1.0 bash CarlaUnreal.sh -RenderOffScreen -nosound -quality-level=Low
```

### 2. Install Package & Dependencies
```bash
git clone https://github.com/ParjanyaYaragani48/carla-curved-virtual-lane-detection.git
cd carla-curved-virtual-lane-detection

conda activate carla   # Environment with CARLA 1.0 Python 3.12 wheel installed
pip install -r requirements.txt
pip install --no-deps --no-build-isolation -e .
```

Match `onnxruntime-gpu` to your installed CUDA major version (`python3 -c "import torch; print(torch.version.cuda)"`):
- **CUDA 13.x:** `pip install "onnxruntime-gpu[cuda,cudnn]"`
- **CUDA 12.x:** `pip install --force-reinstall "onnxruntime-gpu==1.26.0"`

### 3. Model Weights
`PanopticPerception` automatically downloads `weights/YOLOPv2.onnx` (~149 MB) on first run. If your network interrupts Python downloads, fetch it manually with IPv4 `curl`:

```bash
mkdir -p weights
curl -4 -L --retry 5 --retry-delay 3 -C - \
  -o weights/YOLOPv2.onnx \
  "[https://github.com/Kazuhito00/YOLOPv2-ONNX-Sample/releases/download/v0.0.0/YOLOPv2.onnx](https://github.com/Kazuhito00/YOLOPv2-ONNX-Sample/releases/download/v0.0.0/YOLOPv2.onnx)"
```

---

## Usage & Interactive Controls

```bash
# Run on urban curves, shadows, and intersections
python3 scripts/run_live_carla.py --map Town10HD_Opt --record outputs/demo_town10hd.mp4

# Run on tight multi-lane and forested curves
python3 scripts/run_live_carla.py --map Town15 --record outputs/demo_town15.mp4
```

| CLI Flag / Key | Function |
| :--- | :--- |
| `--map <name>` | Override the default CARLA map (`Town10HD_Opt`, `Town15`, etc.). |
| `--record <path>` | Record annotated output asynchronously to an MP4 file. |
| `--video-fps <val>` | Set output MP4 header FPS (default `18.0`; match average HUD FPS). |
| **`d`** key | Toggle **synthetic lane fading** to test live `MARKED -> VIRTUAL` fallback on curves. |
| **`b`** key | Toggle **BEV Debug** window (zero overhead when closed). |
| **`t`** key | Toggle calibrated IPM ground-plane quad overlay. |
| **`s`** / **`q`** keys | Save PNG snapshot to `outputs/frames/` / quit cleanly. |

---

## Operational Modes & HUD Telemetry

| Mode | Visual Style | Trigger & Geometry Source |
| :--- | :--- | :--- |
| **`MARKED (CV)`** | Solid Green | Both lane lines pass support, width, and parallelism checks; coupled metric curvature. |
| **`PARTIAL (1-LINE)`** | Solid Amber | Single valid lane projected along its metric normal with curb-flare damping and light IMU stabilization. |
| **`VIRTUAL + ROAD`** | Dashed Cyan + Road Tint | No reliable lane paint; fuses drivable road-boundary curvature with the IMU kinematic turn prior. |

The HUD reports smoothed confidence (`Conf`), active lookahead distance (`Len` in meters), bumper radius of curvature (`R_c`), signed lateral offset (`Offset`), and live `FPS`.

---

## Methodology, Assumptions, Edge Cases & Future Work

- **Methodology:** Single-pass `YOLOPv2` panoptic perception extracts drivable area and lane markings; analytic pinhole IPM projects masks into a `20 m × 26 m` metric BEV (`400×360`); IMU-warped search bands and distance-weighted Ridge regression fit smooth curved lanes; a three-state tracker (`MARKED` / `PARTIAL` / `VIRTUAL`) fuses visual geometry with vehicle kinematics and dynamically scales lookahead distance with confidence.
- **Key Assumptions:** Assumes a locally planar road surface over `2–28 m`, calibrated fixed camera extrinsics, and onboard availability of vehicle speed and yaw rate (standard over automotive CAN).
- **Observed Edge Cases & Limitations:** Tested and mitigated harsh building/tree shadows, yellow cross-hatched box junctions, open unmarked intersections, corner curb flares, traffic-light jitter, and diverging turn pockets. Remaining limitations include uncompensated steep road grades/braking pitch, low-speed (`< 2 m/s`) open-junction turns from a stop, S-curve inflection points, and adverse rain/night generalization without fine-tuning.
- **Next Steps:** Evaluate on real-world driving datasets (BDD100K, CULane) and dashcam footage, deploy TensorRT FP16/INT8 on embedded automotive hardware (NVIDIA Jetson Orin/Xavier) with live CAN/IMU feeds during closed-track vehicle trials, add pitch-compensated IPM, and upgrade to clothoid splines.

For full mathematical derivations, edge-case details, and real-world validation plans, see [`docs/methodology_and_limitations.md`](docs/methodology_and_limitations.md).

## License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.
