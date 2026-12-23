# Real-Time Curved Lane Detection & Virtual Lane Rendering in CARLA (YOLOPv2 + IMU Fusion)

A real-time perception and sensor-fusion pipeline for **CARLA 1.0 (UE5)** that detects and tracks **curved lane markings**, identifies **missing, faded, or occluded markings**, and renders a smooth, geometrically consistent **confidence-adaptive virtual lane corridor** aligned with true road curvature.

Built on **Ubuntu 22.04** and **Python 3.12**, the system combines single-pass **YOLOPv2** panoptic perception (**ONNX Runtime CUDA / TensorRT FP16**), **analytic pinhole Bird's-Eye View (BEV) geometry**, **distance-weighted Ridge polynomial fitting**, and **CARLA IMU + ego-velocity fusion**—using purely onboard perception with zero HD-map or simulator waypoint shortcuts.

![Pipeline Demo - Marked Curves](assets/demo_marked_curve.gif)
![Pipeline Demo - Virtual Lane Fallback](assets/demo_virtual_lane.gif)

---

## Table of Contents

1. [Assignment Requirements Coverage](#1-assignment-requirements-coverage)
2. [Key Features & Engineering Highlights](#2-key-features--engineering-highlights)
3. [System Architecture](#3-system-architecture)
4. [Repository Structure & File-by-File Reference](#4-repository-structure--file-by-file-reference)
5. [Prerequisites & Installation From Scratch](#5-prerequisites--installation-from-scratch)
6. [Configuration Reference](#6-configuration-reference)
7. [Usage, CLI Arguments & Runtime Controls](#7-usage-cli-arguments--runtime-controls)
8. [Operational Modes & Telemetry HUD](#8-operational-modes--telemetry-hud)
9. [Real-Time Performance Optimizations](#9-real-time-performance-optimizations)
10. [Concise Summary: Methodology, Assumptions & Limitations](#10-concise-summary-methodology-assumptions--limitations)
11. [Troubleshooting](#11-troubleshooting)

> For mathematical derivations, coordinate transforms, IMU fusion equations, iterative engineering progression (v1 → v5), and detailed failure-mode analysis, see [`docs/methodology_and_limitations.md`](docs/methodology_and_limitations.md).

---

## 1. Assignment Requirements Coverage

| Requirement | Implementation Summary | Primary Modules |
| :--- | :--- | :--- |
| **1. Curved Lane Detection** | Single-pass **YOLOPv2** lane-line segmentation projected into an analytically calibrated wide metric BEV (`20 m × 26 m` at `400×360`), yellow box-junction & stop-bar suppression, vectorized $O(N)$ centerline extraction, **IMU ego-motion warped search bands**, and 2-pass normalized distance-weighted Ridge quadratic fitting. | `panoptic_net.py`, `ipm.py`, `lane_detector.py` |
| **2. Unmarked Road Handling** | Simultaneous **YOLOPv2** drivable-area segmentation (temporally smoothed + hole-filled) coupled with per-lane support, residual RMSE, lane-width, and pairwise parallelism checks to reliably detect faded, partial, or absent paint—plus a live synthetic lane-fading toggle (`d` key) for repeatable testing on any road. | `panoptic_net.py`, `lane_detector.py`, `virtual_lane_gen.py`, `degradation.py` |
| **3. Virtual Lane Rendering** | Three-state metric tracker (`MARKED` / `PARTIAL` / `VIRTUAL`) with bounded metric normal offsetting, sticky road-boundary curvature fitting, wide-intersection cutoff, **IMU kinematic curvature fusion** ($a_{\text{imu}} = \omega_z / (2v)$) across open turns, stationary red-light freeze, road-mask clipping, and a **confidence-adaptive lookahead horizon** with smooth tip fade-out. | `virtual_lane_gen.py`, `overlay_renderer.py` |
| **4. Engineering & Deliverables** | Clean modular package, GPU-accelerated ONNX/TensorRT inference, asynchronous MP4 recorder, PNG snapshot exporter, exhaustive `README.md`, and deep-dive `docs/methodology_and_limitations.md`. | Root, `docs/`, `video_recorder.py` |

---

## 2. Key Features & Engineering Highlights

- **Single-Pass Panoptic Perception (`YOLOPv2` via ONNX Runtime):** Replaces separate segmentation networks and brittle shadow/color thresholds with a single synchronous GPU forward pass outputting both drivable road and lane markings simultaneously—natively immune to building shadows, dappled palm fronds, painted arrows, and crosswalks.
- **Pure Onboard Sensing (Zero Ground-Truth Leakage):** Never queries CARLA's `carla.Map`, OpenDRIVE geometry, or semantic ground-truth cameras for lane inference; uses strictly the front RGB camera (`sensor.camera.rgb`), vehicle IMU (`sensor.other.imu`), ego speed, and calibrated camera intrinsics/extrinsics.
- **IMU + Ego-Speed Sensor Fusion:**
  - *Search-Band Ego-Motion Warping:* Rotates and translates previous frame lane polynomials into the current vehicle frame using $(\Delta s = v\Delta t, \Delta\psi = \omega_z\Delta t)$ so tracking bands follow tight curves without lagging.
  - *Kinematic Curvature Prior:* Fuses $a_{\text{imu}} = \frac{\omega_z}{2v}$ inversely with vision confidence in `PARTIAL` and `VIRTUAL` modes, maintaining smooth curved arcs across unmarked open intersections where no curbs exist.
  - *Stationary Red-Light Freeze:* Locks tracked geometry and mode while stopped at intersections ($v < 0.35\text{ m/s}, \vert{}\omega_z\vert{} < 0.03\text{ rad/s}$) to eliminate parked pixel jitter.
- **Pinhole-Calibrated Wide Metric BEV (`400×360`):** Analytically projects a `20 m` lateral × `26 m` forward ground plane (`5.0 cm/px` lateral, `7.2 cm/px` forward) directly from camera height, pitch, and FOV—preserving tight urban turns while running `4×` faster than `800×720`.
- **Confidence-Adaptive Lookahead Horizon:** Dynamically extends the rendered lane corridor (up to `26 m`) when lane support and parallelism are strong, and smoothly retracts (down to `6 m`) during intersections, sharp unconfirmed turns, or degraded visibility—tapering cleanly over the top `28%`.
- **Real-Time Systems Design:** Low-resolution (`320×180`) road-mask morphology and hole-filling, vectorized `np.bincount` centerline extraction, optional TensorRT FP16 engine caching, disabled UE5 camera post-processing, and background-thread MP4 video encoding.

---

## 3. System Architecture

```text
           CARLA 1.0 UE5 Docker (Synchronous Mode, RGB Camera + IMU + Ego Velocity)
                                               │
                     ┌─────────────────────────┴──────────────────────────┐
                     ▼ (Front RGB BGR, no post-proc)                      ▼ (Onboard Kinematics)
        ┌─────────────────────────────┐                     ┌───────────────────────────────┐
        │   Optional Synthetic Fade   │                     │   CarlaSession.get_ego_motion │
        │ (degradation.py, key 'd')   │                     │   (yaw_rate ω_z, speed v, dt) │
        └──────────────┬──────────────┘                     └───────────────┬───────────────┘
                       ▼                                                    │
        ┌──────────────────────────────────────────────┐                    │
        │     PanopticPerception (panoptic_net.py)     │                    │
        │  YOLOPv2.onnx (ONNX Runtime TRT FP16 / CUDA) │                    │
        │  • Single pass → seg (drivable) + ll (lanes) │                    │
        │  • Fast 2-ch σ(z1-z0) + Temporal EMA (0.65)  │                    │
        │  • 320×180 close + RETR_EXTERNAL hole fill   │                    │
        └──────────────┬────────────────┬──────────────┘                    │
                       │ road_mask      │ lane_mask                         │
                       │                ▼                                   │
                       │   ┌──────────────────────────────────────────┐     │
                       ├──▶│        IPMTransformer (ipm.py)           │     │
                       │   │  Analytic pinhole homography (400×360)   │     │
                       │   │  20 m lateral × 26 m forward metric BEV  │     │
                       │   └────────────────────┬─────────────────────┘     │
                       │                        ▼                           │
                       │   ┌──────────────────────────────────────────┐     │
                       │   │     CurvedLaneDetector (lane_detector)   │◀────┤ (Ego-Motion Warp)
                       │   │  • Yellow box-junction & stop-bar filter │     │
                       │   │  • Vectorized LUT area cleanup           │     │
                       │   │  • IMU-warped search-around-poly / SW    │     │
                       │   │  • O(N) bincount centerline collapse     │     │
                       │   │  • 2-pass normalized Ridge polyfit       │     │
                       │   └────────────────────┬─────────────────────┘     │
                       │                        │ LaneDetectionResult       │
                       │                        ▼                           │
                       │   ┌──────────────────────────────────────────┐     │
                       │   │   VirtualLaneGenerator (virtual_lane_gen)│◀────┘ (Kinematic Prior &
                       │   │  • Stationary red-light freeze           │        Red-Light Freeze)
                       │   │  • MARKED: parallel-checked coupled fit  │
                       │   │  • PARTIAL: bounded normal offset +      │
                       │   │    intersection curb-flare guard         │
                       │   │  • VIRTUAL: sticky curb Ridge fit +      │
                       │   │    intersection cutoff + IMU turn prior  │
                       │   │  • Slew-rate/EMA + adaptive horizon      │
                       │   └────────────────────┬─────────────────────┘
                       │                        │ TrackedLaneState
                       │                        ▼
                       │   ┌──────────────────────────────────────────┐
                       └──▶│      OverlayRenderer (overlay_renderer)  │
                           │  • Horizon crop + 28% linear tip fade    │
                           │  • Inverse IPM unwarp + road_mask clip   │
                           │  • Mode colors, drivable tint & HUD      │
                           └────────────────────┬─────────────────────┘
                                                ▼
                           OpenCV Display + Async VideoRecorder (MP4 / PNG)
```

---

## 4. Repository Structure & File-by-File Reference

```text
carla-curved-virtual-lane-detection/
├── assets/                                # README preview GIFs & representative screenshots
├── configs/
│   ├── carla_config.yaml                  # CARLA server, map, weather, ego vehicle & camera pose
│   └── pipeline_config.yaml               # Metric BEV bounds, YOLOPv2 thresholds & tracker settings
├── docs/
│   └── methodology_and_limitations.md     # Math derivations, IMU fusion, v1→v5 history & limits
├── outputs/                               # Gitignored runtime recordings & snapshots
│   └── frames/                            # Saved PNG snapshots ('s' key)
├── weights/                               # Gitignored; auto-populated with YOLOPv2.onnx & TRT cache
├── scripts/
│   └── run_live_carla.py                  # Main end-to-end live CARLA perception & recording script
├── src/
│   ├── __init__.py
│   ├── carla_interface/
│   │   ├── __init__.py
│   │   └── client.py                      # CarlaSession: actor lifecycle, RGB queue & IMU telemetry
│   ├── perception/
│   │   ├── __init__.py
│   │   ├── ipm.py                         # Analytic pinhole Perspective <-> Metric BEV homography
│   │   ├── panoptic_net.py                # YOLOPv2 ONNX Runtime (TRT/CUDA) panoptic perception
│   │   └── lane_detector.py               # Vectorized BEV lane tracking, IMU warp & Ridge fitting
│   ├── tracking/
│   │   ├── __init__.py
│   │   └── virtual_lane_gen.py            # 3-state metric tracker, IMU fusion & adaptive horizon
│   ├── visualization/
│   │   ├── __init__.py
│   │   ├── overlay_renderer.py            # Horizon-faded, road-clipped lane overlay & HUD
│   │   └── video_recorder.py              # Asynchronous background-thread MP4 writer & snapshots
│   └── utils/
│       ├── __init__.py
│       ├── config_loader.py               # YAML configuration loader
│       └── degradation.py                 # Runtime synthetic lane-fading simulator ('d' key)
├── .gitignore
├── pyproject.toml                         # Editable package metadata (`src*`)
├── requirements.txt                       # Core Python dependencies
└── README.md
```

### Detailed Module Breakdown

#### Configuration Files (`configs/`)
- **`configs/carla_config.yaml`** — Configures the CARLA RPC endpoint (`127.0.0.1:2000`), synchronous stepping (`fixed_delta_seconds: 0.05`), default map, weather (`ClearNoon`), ego blueprint (`vehicle.tesla.model3`), autopilot flag, and front RGB camera intrinsics/extrinsics (`1280×720` or `960×540`, `fov: 90.0°`, `x: 1.6 m`, `y: 0.0 m`, `z: 1.5 m`, `pitch: -5.0°`).
- **`configs/pipeline_config.yaml`** — Configures the half-resolution wide metric BEV (`400×360 px`, `x_fwd: 2.0–28.0 m`, `y_lat: ±10.0 m`), YOLOPv2 ONNX settings (`weights_path`, `640×384`, `da_thresh: 0.45`, `ll_thresh: 0.22`, `da_prob_ema: 0.65`), BEV sliding-window & geometric bounds (`min_curve_radius_m: 12.0`, lane width `2.5–4.8 m`), and tracking confidence threshold (`0.38`).

#### Core Source Packages (`src/`)
- **`src/carla_interface/client.py`** — Implements `CarlaSession`:
  - Connects to CARLA 1.0, loads the target map, sets synchronous mode and weather, and spawns the ego vehicle (automatically falling back across spawn points if occupied).
  - Spawns the front RGB camera with `enable_postprocess_effects = false` (sharper lane paint and lower UE5 GPU load), converts raw BGRA buffers via OpenCV SIMD `COLOR_BGRA2BGR`, and buffers frames in a bounded `queue.Queue(maxsize=4)` that drops stale frames.
  - Attaches `sensor.other.imu` to the ego vehicle and exposes `get_ego_motion()` returning `(yaw_rate_rad_s, forward_speed_mps, dt_s)`.
  - Cleanly stops/destroys camera, IMU, and vehicle actors and restores original world settings inside `close()`.
- **`src/perception/ipm.py`** — Implements `IPMTransformer`:
  - Derives exact Perspective-to-BEV (`M`) and inverse (`M_inv`) homographies analytically from camera height, downward pitch, horizontal FOV, and image dimensions (`_project_ground_point` + `_ground_to_bev`).
  - Produces true metric pixel scales (`xm_per_pix = 0.05 m/px`, `ym_per_pix ≈ 0.0722 m/px` at `400×360`) and provides `to_bev(frame, is_mask=False)`, `to_perspective(...)`, and `draw_trapezoid(...)`.
- **`src/perception/panoptic_net.py`** — Implements `PanopticPerception`:
  - Imports `torch` before `onnxruntime` and calls `ort.preload_dlls()` so bundled CUDA/cuDNN shared libraries resolve reliably for GPU execution.
  - Auto-downloads `weights/YOLOPv2.onnx` atomically (`.tmp` → final path) if absent and configures `TensorrtExecutionProvider` (FP16 with engine caching in `weights/trt_cache/`) → `CUDAExecutionProvider` → `CPUExecutionProvider`.
  - Runs a warmup discovery pass (`_discover_output_names`) to bind strictly to the 4D drivable-area (`seg`) and lane-line (`ll`) output nodes, skipping unused object-detection sequence outputs.
  - Letterboxes camera frames to `640×384`, computes fast 2-channel drivable probabilities via $\sigma(z_1 - z_0)$, applies temporal probability EMA (`0.65`), performs `(5, 5)` morphological closing and `cv2.RETR_EXTERNAL` internal hole-filling at `320×180` (eliminating box-junction/crosswalk bite-marks at `16×` lower cost), and returns full-resolution aligned `(road_mask, lane_mask)`.
- **`src/perception/lane_detector.py`** — Defines `LaneDetectionResult` and `CurvedLaneDetector`:
  - Scales all pixel margins, areas, and morphological kernels automatically from `xm_per_pix` and `ym_per_pix` so behavior is invariant across BEV resolutions.
  - `_clean_dl_mask_bev`: Suppresses yellow box-junction rows (`>= 4` yellow LAB-B runs across width, dilated vertically), gates loosely to the dilated road mask, removes horizontal stop bars, and filters tiny noise specks via a vectorized NumPy LUT over `connectedComponentsWithStats`.
  - `_warp_fit_ego_motion`: Transforms prior polynomials into the current ego frame using IMU `yaw_rate` and `speed_mps` before `_search_around_poly` (falling back to momentum-guided `_sliding_window_search` on missing sides).
  - `_collapse_to_centerline` & `_ridge_polyfit_px`: Collapses thick DL lane ribbons into crisp centerlines in $O(N)$ using `np.bincount`, then runs a 2-pass outlier-rejected normalized distance-weighted Ridge quadratic fit (`lambda_a = 12.0`, `lambda_b = 0.20`).
  - Enforces ego-side base bounds (`0.5–2.7 m`), lane-width bounds (`2.5–4.8 m`), coasts warped priors up to `4` frames across brief gaps, and only renders `debug_bev` graphics when `draw_debug=True`.
- **`src/tracking/virtual_lane_gen.py`** — Defines `TrackedLaneState` and `VirtualLaneGenerator`:
  - **Stationary Red-Light Freeze:** Holds current state and mode steady when `speed_mps < 0.35` and `|yaw_rate| < 0.03` (after initial 12-frame lock).
  - **`MARKED` mode:** Verifies pairwise parallelism (`|a_l - a_r| <= 0.018`, `|b_l - b_r| <= 0.24`), updates rolling width (`[3.1, 3.85] m`) only when `parallel_q >= 0.70`, couples curvature, and clamps bumper center within `±0.38 m`.
  - **`PARTIAL` mode:** Projects the surviving curved lane across the road along its true metric normal bounded strictly to `max_dist_m`, blends bumper center with prior state (`0.55 / 0.45`), damps intersection right-turn curb flares when driving straight (`|yaw_rate| < 0.05`, `s_max_d < 13 m`), and blends a light IMU stabilization prior (`5–25%`).
  - **`VIRTUAL` mode:** Scans `road_mask_bev` bottom-to-top with a wide-intersection cutoff (`seg_w_m > max(near_w * 1.85, near_w + 5.0)`), fits centerline curvature on narrow roads (`<= 5.2 m`) or a sticky cleanest curb edge on wide multi-lane roads (`3`-frame swap confirmation), fuses the IMU kinematic prior ($a_{\text{imu}} = \omega_z / (2v)$, weight `15–75%`), and extends the lookahead to `>= 10.5 m` during active open-intersection turns (`|yaw_rate| > 0.08`).
  - Applies mode-aware slew-rate limits, EMA smoothing, asymmetric mode hysteresis (`5` frames into `VIRTUAL`, `2` frames into `MARKED`/`PARTIAL`), and asymmetric lookahead horizon damping (retract `α = 0.42`, extend `α = 0.20`).
- **`src/visualization/overlay_renderer.py`** — Implements `OverlayRenderer`. Truncates BEV overlays to `render_max_dist_m`, applies a `28%` linear fade-out at the far tip, scales line thickness/dash lengths to BEV resolution, computes $R_c$ analytically without re-running `polyfit`, clips unwarped overlays to `road_mask`, tints drivable area subtly in `VIRTUAL` mode, and renders the HUD bar using an in-place top-strip blend.
- **`src/visualization/video_recorder.py`** — Implements `VideoRecorder` with a dedicated background daemon thread and bounded queue (`maxsize=32`) so MP4 encoding never blocks inference, plus `save_snapshot()` to `outputs/frames/`.
- **`src/utils/config_loader.py`** — Thin `yaml.safe_load` helper with explicit `FileNotFoundError` validation.
- **`src/utils/degradation.py`** — Implements `simulate_faded_lanes()`, erasing painted stripes inside an eroded road mask via local Gaussian-blurred asphalt replacement while leaving curbs intact.

#### Execution Script (`scripts/`)
- **`scripts/run_live_carla.py`** — End-to-end live runner connecting `CarlaSession`, `PanopticPerception`, `IPMTransformer`, `CurvedLaneDetector`, `VirtualLaneGenerator`, `OverlayRenderer`, and `VideoRecorder`, with CLI options and live keyboard controls.

---

## 5. Prerequisites & Installation From Scratch

### System Requirements
- **OS:** Ubuntu 22.04 LTS
- **GPU:** NVIDIA RTX-class GPU with CUDA drivers and NVIDIA Container Toolkit
- **Simulator:** CARLA 1.0 (UE5) Docker image
- **Python:** Python 3.12 (recommended inside a `conda` or `venv` environment) with the matching CARLA 1.0 `.whl` installed

### Step 1: Launch CARLA 1.0 Docker Container
For maximum FPS (especially on foliage-heavy maps like `Town15`), launch CARLA offscreen at `-quality-level=Low`:

```bash
docker run --privileged --gpus all --net=host \
  carlasim/carla:latest /bin/bash ./CarlaUE4.sh -RenderOffScreen -quality-level=Low
```

Verify available maps in your container:
```bash
python3 -c "import carla; c = carla.Client('127.0.0.1', 2000); c.set_timeout(10.0); print(c.get_available_maps())"
```

### Step 2: Clone Repository & Install Python Dependencies
```bash
git clone [https://github.com/](https://github.com/)ParjanyaYaragani48/carla-curved-virtual-lane-detection.git
cd carla-curved-virtual-lane-detection

# Activate your Python 3.12 environment (containing the CARLA 1.0 wheel)
conda activate carla

pip install --upgrade pip
pip install -r requirements.txt

# Install this repository in editable mode so `import src` works from any path
pip install --no-deps --no-build-isolation -e .
```

### Step 3: Match `onnxruntime-gpu` to Your CUDA Version
Check your PyTorch CUDA major version:
```bash
python3 -c "import torch; print('PyTorch CUDA:', torch.version.cuda)"
```
- **CUDA `13.x`** (e.g., CUDA 13.0–13.2):
  ```bash
  pip install "onnxruntime-gpu[cuda,cudnn]"
  ```
- **CUDA `12.x`** (e.g., CUDA 12.4–12.8):
  ```bash
  pip install --force-reinstall "onnxruntime-gpu==1.26.0"
  ```

### Step 4: Obtain `YOLOPv2.onnx` Weights
`PanopticPerception` automatically downloads `weights/YOLOPv2.onnx` (~149 MB) on first launch. If your network resets Python `urllib` connections to GitHub's CDN, pre-download it via IPv4 `curl` with auto-resume:

```bash
mkdir -p weights
curl -4 -L --retry 5 --retry-delay 3 -C - \
  -o weights/YOLOPv2.onnx \
  "[https://github.com/Kazuhito00/YOLOPv2-ONNX-Sample/releases/download/v0.0.0/YOLOPv2.onnx](https://github.com/Kazuhito00/YOLOPv2-ONNX-Sample/releases/download/v0.0.0/YOLOPv2.onnx)"
```

---

## 6. Configuration Reference

### `configs/carla_config.yaml`

| Key | Default | Description |
| :--- | :--- | :--- |
| `server.host` / `port` | `127.0.0.1` / `2000` | CARLA RPC host and port. |
| `server.timeout` | `15.0` | RPC client timeout (seconds). |
| `server.synchronous_mode` | `true` | Deterministic lockstep ticking between CARLA and Python. |
| `server.fixed_delta_seconds` | `0.05` | Simulation timestep (`20 Hz` simulated time per tick). |
| `world.default_map` | `Town10HD_Opt` | Default map if `--map` is omitted. |
| `world.weather` | `ClearNoon` | Preset attribute on `carla.WeatherParameters`. |
| `ego_vehicle.blueprint` / `autopilot` | `vehicle.tesla.model3` / `true` | Ego vehicle model and CARLA Traffic Manager autopilot. |
| `camera.width` / `height` / `fov` | `1280` / `720` / `90.0` | RGB camera resolution (`960×540` recommended for extra `Town15` FPS) and horizontal FOV. |
| `camera.transform` | `x=1.6, y=0.0, z=1.5, pitch=-5.0` | Mounting pose relative to ego center (meters / degrees). |

### `configs/pipeline_config.yaml`

| Section / Key | Default | Description |
| :--- | :--- | :--- |
| `ipm.bev_width` / `bev_height` | `400` / `360` | Metric BEV canvas dimensions (`5.0 cm/px` lateral, `7.2 cm/px` forward). |
| `ipm.x_fwd_min_m` / `x_fwd_max_m` | `2.0` / `28.0` | Forward ground distance span (`26 m` depth). |
| `ipm.y_lat_half_m` | `10.0` | Lateral half-width (`-10 m` to `+10 m`, `20 m` total width). |
| `panoptic.weights_path` | `weights/YOLOPv2.onnx` | Local path to the YOLOPv2 ONNX checkpoint. |
| `panoptic.input_width` / `input_height` | `640` / `384` | Model letterbox input dimensions. |
| `panoptic.da_thresh` / `ll_thresh` | `0.45` / `0.22` | Probability thresholds for drivable area and lane markings. |
| `panoptic.da_prob_ema` | `0.65` | Temporal EMA factor smoothing drivable-area boundaries. |
| `lane_detector.num_windows` / `window_margin` | `12` / `38` | Stacked sliding-window count and reference search margin. |
| `lane_detector.min_lane_pixels` / `min_pixels_recenter` | `80` / `15` | Base pixel counts (auto-scaled to BEV resolution). |
| `lane_detector.nominal_lane_width_m` | `3.5` | Initial fallback lane width (meters). |
| `lane_detector.min_lane_width_m` / `max_lane_width_m` | `2.5` / `4.8` | Geometric sanity bounds rejecting mismatched line pairs. |
| `lane_detector.min_curve_radius_m` | `12.0` | Tightest permitted curve radius (sets max quadratic curvature). |
| `tracking.marked_conf_threshold` | `0.38` | Minimum per-lane confidence required to accept a detected line. |

---

## 7. Usage, CLI Arguments & Runtime Controls

### Run on `Town10HD_Opt` (Urban Curves, Shadows & Intersections)
```bash
python3 scripts/run_live_carla.py --map Town10HD_Opt --record outputs/demo_town10hd.mp4
```

### Run on `Town15` (Tight Curves, Multi-Lane & Forest Roads)
```bash
python3 scripts/run_live_carla.py --map Town15 --record outputs/demo_town15.mp4
```

### CLI Arguments

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--carla-cfg` | `configs/carla_config.yaml` | Path to CARLA connection & camera YAML config. |
| `--pipe-cfg` | `configs/pipeline_config.yaml` | Path to BEV, YOLOPv2 & tracker YAML config. |
| `--map` | `None` (uses config) | Override CARLA map (e.g., `Town10HD_Opt`, `Town15`). |
| `--record` | `None` | Optional output MP4 path (recorded asynchronously). |
| `--video-fps` | `18.0` | Playback FPS header written to the MP4 file (match average HUD FPS). |

### Interactive Keyboard Controls

| Key | Action |
| :--- | :--- |
| **`d`** | Toggle **Synthetic Lane Fading ON/OFF** (erases lane paint inside the road mask to demonstrate live `MARKED → VIRTUAL` fallback on curves). |
| **`b`** | Toggle **BEV Debug Window** (`draw_debug` runs only while open, keeping normal inference zero-overhead). |
| **`t`** | Toggle **IPM Ground Quad Overlay** projecting the calibrated ground-plane reference rectangle onto the RGB frame. |
| **`s`** | Save current annotated frame as PNG inside `outputs/frames/`. |
| **`q`** | Quit cleanly, flush async MP4 writer, and destroy all CARLA vehicle/camera/IMU actors. |

---

## 8. Operational Modes & Telemetry HUD

| Mode Badge | Visual Style | Trigger Condition | Geometry Source |
| :--- | :--- | :--- | :--- |
| **`MARKED (CV)`** | Solid Green corridor | Both left and right YOLOPv2 lanes pass confidence (`≥ 0.38`), ego bounds, width sanity, and parallelism checks. | Coupled quadratic curvature from both lines; bumper anchor clamped within `±0.38 m` of ego center. |
| **`PARTIAL (1-LINE)`** | Solid Amber corridor | Exactly one lane passes validation (or the diverging line of a pair is rejected). | Surviving curved lane offset along its true metric normal (bounded to observed support), with curb-flare guard and light IMU stabilization. |
| **`VIRTUAL + ROAD`** | Dashed Cyan corridor + subtle teal road tint | Both lanes unavailable (unmarked road, open intersection, or synthetic fade active). | Curvature from YOLOPv2 drivable-area mask (centerline or sticky curb edge) fused with IMU kinematic prior $a_{\text{imu}} = \omega_z / (2v)$, anchored at ego center. |

**HUD Readouts:** `Conf` (smoothed geometric confidence `[0.00–1.00]`), `Len` (adaptive forward horizon `[6.0–26.0 m]`), `R_c` (bumper radius of curvature, capped at `5000 m`), `Offset` (signed lateral ego offset in meters), and `FPS` (real-time loop rate).

---

## 9. Real-Time Performance Optimizations

1. **CARLA UE5 Render Savings:** Launching with `-RenderOffScreen -quality-level=Low` and disabling camera `enable_postprocess_effects` cuts UE5 shading time substantially while making lane paint sharper. (Optionally setting `camera` to `960×540` cuts pixel readback by `44%` with no loss to `640×384` YOLOPv2 inference.)
2. **ONNX Runtime GPU / TensorRT FP16:** Binds only `seg` and `ll` output tensors (skipping unused object-detection copies) and automatically caches a TensorRT FP16 engine under `weights/trt_cache/` when TensorRT is present.
3. **Half-Res Metric BEV (`400×360`):** Cuts IPM warping and BEV mask memory bandwidth by `4×` while retaining `5 cm` lateral resolution.
4. **Low-Res Mask Post-Processing & Vectorized Detector:** Executes road-mask closing and contour hole-filling at `320×180` (`16×` fewer pixels), uses `np.bincount` for $O(N)$ centerline extraction and a vectorized LUT for connected-component filtering, and skips debug drawing unless the BEV window is open.
5. **Asynchronous Video Encoding:** Offloads `cv2.VideoWriter.write()` to a dedicated daemon thread so recording never stalls perception.

---

## 10. Concise Summary: Methodology, Assumptions & Limitations

### Methodology
The system fuses single-pass **YOLOPv2** panoptic perception (drivable area + lane lines) with **CARLA IMU yaw rate** and **ego speed** inside an analytically calibrated `20 m × 26 m` metric BEV. Lane masks are stripped of yellow box-junction grids, collapsed to centerlines via vectorized binning, tracked with IMU ego-motion warped search bands, and fitted via normalized distance-weighted Ridge quadratics. A three-state tracker (`MARKED`, `PARTIAL`, `VIRTUAL`) blends visual curvature with a kinematic IMU prior ($a_{\text{imu}} = \omega_z / (2v)$), freezes state at red lights, guards against intersection curb flares, and dynamically scales the rendered lookahead horizon with confidence.

### Key Assumptions & Observed Limitations
- **Planar Ground Homography:** Assumes flat local road geometry over `2–28 m` with rigid camera extrinsics (`z = 1.5 m`, `pitch = -5.0°`); steep hills or heavy braking pitch transients are not compensated by IMU pitch yet.
- **BDD100K → CARLA Domain Gap:** Pretrained YOLOPv2 has not seen UK/CARLA-style yellow cross-hatched box junctions (mitigated via LAB-B row suppression and internal road-mask hole filling) and was trained predominantly on real-world daytime/urban scenes; extreme rain or nighttime glare may reduce mask recall.
- **Single-GPU Contention:** Running UE5 rendering (`Town15`) and GPU neural inference synchronously on a single GPU couples total FPS to simulator scene complexity; dedicated perception hardware or TensorRT FP16 deployment unlocks `40–60+ FPS`.

---

## 11. Troubleshooting

| Issue | Likely Cause | Fix |
| :--- | :--- | :--- |
| `Active providers: ['CPUExecutionProvider']` (~5 FPS) | `onnxruntime-gpu` CUDA version mismatches installed CUDA/PyTorch. | Run `python3 -c "import torch; print(torch.version.cuda)"` and install `onnxruntime-gpu[cuda,cudnn]` (CUDA 13) or `onnxruntime-gpu==1.26.0` (CUDA 12). |
| `ConnectionResetError: [Errno 104]` downloading `YOLOPv2.onnx` | ISP/IPv6 TLS reset on GitHub CDN redirect. | Download via IPv4 `curl -4 -L -C -` (see Step 4 above) or browser into `weights/YOLOPv2.onnx`. |
| Low FPS on `Town15` even on GPU | UE5 Epic/default rendering saturating the same GPU. | Start CARLA with `-RenderOffScreen -quality-level=Low` and optionally set `camera` in `carla_config.yaml` to `960×540`. |
| `ModuleNotFoundError: No module named 'src'` | Editable package not installed in active env. | Run `pip install --no-deps --no-build-isolation -e .` from the repo root. |
| `RuntimeError: Map '...' not found` | Map not bundled in local CARLA 1.0 image. | Query `client.get_available_maps()` and pass `--map Town10HD_Opt` or `--map Town15`. |
| Recorded MP4 plays faster/slower than live | `--video-fps` header differs from actual runtime FPS. | Pass `--video-fps` matching your average HUD `FPS` readout. |
