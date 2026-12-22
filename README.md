# Real-Time Curved Lane Detection & Virtual Lane Rendering in CARLA

A real-time Computer Vision and ADAS perception pipeline that detects and tracks **curved lane markings**, identifies **missing, faded, or heavily occluded road markings**, and renders a smooth, geometrically consistent **confidence-adaptive virtual lane overlay** aligned with the road's actual curvature.

Developed and validated in **CARLA 1.0 (Docker)** on **Ubuntu 22.04** using pure front-facing RGB vision (no simulator waypoint/ground-truth shortcuts for lane inference).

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
9. [Concise Summary: Methodology, Assumptions & Limitations](#9-concise-summary-methodology-assumptions--limitations)
10. [Demo Assets & Recording Guide](#10-demo-assets--recording-guide)
11. [Troubleshooting](#11-troubleshooting)

> For full mathematical derivations, design trade-offs, iterative engineering history, and detailed failure-mode analysis, see [`docs/methodology_and_limitations.md`](docs/methodology_and_limitations.md).

---

## 1. Assignment Requirements Coverage

| Requirement | How It Is Implemented | Primary Modules |
| :--- | :--- | :--- |
| **1. Curved Lane Detection** | Pinhole-calibrated wide metric Bird's-Eye View (`20 m × 26 m`), isotropic elliptical Top-Hat color extraction (white & yellow), rotation-invariant shape filtering, crosswalk/stop-line rejection, momentum sliding windows, search-around-polynomial tracking, and normalized distance-weighted Ridge quadratic fitting. | `ipm.py`, `lane_detector.py` |
| **2. Unmarked Road Handling** | Continuous asynchronous drivable-road semantic segmentation (`SegFormer-B0` fine-tuned on Cityscapes, `class 0 = road`) paired with pixel-support, residual RMSE, parallelism/divergence, and lane-width checks to detect faded, partial, or completely absent markings—plus a runtime synthetic lane-fading simulator (`d` key) for repeatable testing. | `road_segmenter.py`, `lane_detector.py`, `virtual_lane_gen.py`, `degradation.py` |
| **3. Virtual Lane Rendering** | Three-state machine (`MARKED` / `PARTIAL` / `VIRTUAL`) with metric normal offset in single-line mode, sticky road-boundary curvature fitting in unmarked mode, wide-intersection truncation, vehicle-anchored bumper clamping, slew-rate/EMA smoothing, road-mask clipping, and **confidence-adaptive lookahead length** with smooth tip fade-out. | `virtual_lane_gen.py`, `overlay_renderer.py` |
| **4. Deliverables** | Modular Git repository, detailed `README.md`, deep-dive `docs/methodology_and_limitations.md`, MP4 demo recorder, and PNG snapshot exporter. | Root, `docs/`, `video_recorder.py` |

---

## 2. Key Features & Engineering Highlights

- **Road-First Dual-Branch Architecture:** Semantic drivable-road segmentation runs asynchronously in a background daemon thread so it gates classical CV *before* thresholding (blocking sidewalks, curbs, and parked cars) and clips rendered overlays *after* unwarping—without blocking the main tracking loop.
- **Pure Vision (Zero Ground-Truth Leakage):** Never queries CARLA's `carla.Map` waypoints, OpenDRIVE geometry, or semantic-camera ground truth for lane detection; relies solely on the `sensor.camera.rgb` stream and calibrated camera intrinsics/extrinsics.
- **Pinhole-Calibrated Wide Metric BEV:** Computes the homography analytically from camera height, pitch, FOV, and image dimensions across a `20 m` lateral × `26 m` forward ground region (`800 × 720 px`), preserving sharp urban curves that narrower trapezoids clip out.
- **Non-Lane Marking Rejection:** Suppresses wide sidewalks, horizontal stop bars, multi-stripe zebra crosswalks, and wide painted road stencils using isotropic Top-Hat morphology, horizontal run counting, and rotation-invariant `minAreaRect` filtering.
- **Geometric Stability & Anti-Jitter Design:**
  - Normalized distance-weighted Ridge regression prevents wild quadratic curvature spikes on short or sparse dashed segments.
  - Pairwise curvature/heading divergence checks reject lines hooked onto turn pockets or crosswalk edges.
  - Unified metric state smoothing (`(a_m, b_m, center_px)`) with mode-aware slew-rate limits eliminates independent left/right wobble.
  - Asymmetric mode hysteresis recovers quickly into marked/partial tracking (`3` frames) and transitions calmly into virtual mode (`6` frames).
- **Confidence-Adaptive Lookahead Horizon:** Dynamically extends the rendered lane corridor (up to `~26 m`) when lane support and parallelism are high, and smoothly retracts (down to `6 m`) during tight unconfirmed bends, heavy shadows, or intersections—with a linear fade-out over the top `28%` of the corridor.
- **Synthetic Lane Degradation Toggle:** Press `d` during live execution to realistically erase lane paint inside the eroded drivable-road mask while leaving curbs intact, allowing side-by-side validation of marked-to-virtual transitions on any curved road.

---

## 3. System Architecture

```text
                         CARLA 1.0 Docker (Synchronous Mode, 1280×720 RGB @ 90° FOV)
                                                      │
                                                      ▼
                                   ┌──────────────────────────────────────┐
                                   │     CarlaSession (client.py)         │
                                   │  BGR buffer + bounded Queue(max=4)   │
                                   └──────────────────┬───────────────────┘
                                                      │
                    ┌─────────────────────────────────┴─────────────────────────────────┐
                    ▼ (Daemon Thread, GPU FP16)                                         ▼ (Main Thread)
┌───────────────────────────────────────────┐                      ┌─────────────────────────────────────────┐
│        RoadSegmenter (SegFormer-B0)       │                      │    Optional Synthetic Lane Fading       │
│  384×216 → Softmax road prob (class 0)    │                      │    (degradation.py, toggled via 'd')    │
│  → Temporal probability EMA (α = 0.55)    │                      └────────────────────┬────────────────────┘
│  → Bilinear upsample → thresh > 0.5       │                                           │
│  → MORPH_CLOSE (7×7 ellipse)              │                                           ▼
└─────────────────────┬─────────────────────┘                      ┌─────────────────────────────────────────┐
                      │  road_mask (1280×720)                      │     IPMTransformer (ipm.py)             │
                      ├───────────────────────────────────────────▶│  Analytic pinhole homography            │
                      │                                            │  RGB → 800×720 BEV (INTER_LINEAR)       │
                      │                                            │  Mask → 800×720 BEV (INTER_NEAREST)     │
                      │                                            └────────────────────┬────────────────────┘
                      │                                                                 │
                      │                                                                 ▼
                      │                                            ┌─────────────────────────────────────────┐
                      │                                            │   CurvedLaneDetector (lane_detector.py) │
                      │                                            │  • Isotropic Top-Hat (HLS-L & LAB-B)    │
                      │                                            │  • Stop-line & crosswalk suppression    │
                      │                                            │  • minAreaRect shape filter             │
                      │                                            │  • 3×3 road-mask spatial gate           │
                      │                                            │  • Search-around-poly + momentum SW     │
                      │                                            │  • 2-pass Ridge fit + 4-frame coasting  │
                      │                                            └────────────────────┬────────────────────┘
                      │                                                                 │ LaneDetectionResult
                      │                                                                 ▼
                      │                                            ┌─────────────────────────────────────────┐
                      │                                            │ VirtualLaneGenerator (virtual_lane_gen) │
                      │                                            │  • Divergence & ego-width checks        │
                      │                                            │  • MARKED: coupled metric fit           │
                      │                                            │  • PARTIAL: metric normal offset        │
                      │                                            │  • VIRTUAL: sticky road-edge Ridge fit  │
                      │                                            │    + intersection width cutoff          │
                      │                                            │  • Slew-rate + EMA + asymmetric horizon │
                      │                                            │    + asymmetric hysteresis (3 / 6 fr)   │
                      │                                            └────────────────────┬────────────────────┘
                      │                                                                 │ TrackedLaneState
                      │                                                                 ▼
                      │                                            ┌─────────────────────────────────────────┐
                      └───────────────────────────────────────────▶│   OverlayRenderer (overlay_renderer.py) │
                         (Clips final unwarped overlay &           │  • Adaptive horizon crop + 28% fade     │
                          tints drivable area in VIRTUAL mode)     │  • Inverse IPM unwarp to 1280×720       │
                                                                   │  • Color-coded overlay + HUD telemetry  │
                                                                   └────────────────────┬────────────────────┘
                                                                                        │
                                                                                        ▼
                                                                   OpenCV Display + VideoRecorder (MP4 / PNG)
```

---

## 4. Repository Structure & File-by-File Reference

```text
carla-curved-virtual-lane-detection/
├── assets/                                # README preview GIFs, sample screenshots, architecture diagram
├── configs/
│   ├── carla_config.yaml                  # CARLA server, map, weather, ego vehicle & camera intrinsics
│   └── pipeline_config.yaml               # Metric BEV bounds, CV detector thresholds & tracking parameters
├── docs/
│   └── methodology_and_limitations.md     # Mathematical derivations, design evolution & failure analysis
├── outputs/                               # Gitignored runtime outputs
│   └── frames/                            # Saved PNG snapshots ('s' key)
├── scripts/
│   ├── run_live_carla.py                  # Primary entry point for the full real-time pipeline
│   ├── test_carla_feed.py                 # Phase 1 smoke test: verifies CARLA connection & RGB stream
│   └── test_phase2_lanes.py               # Phase 2 milestone script (legacy manual-trapezoid config)
├── src/
│   ├── __init__.py
│   ├── carla_interface/
│   │   ├── __init__.py
│   │   └── client.py                      # CarlaSession actor lifecycle & thread-safe camera queue
│   ├── perception/
│   │   ├── __init__.py
│   │   ├── ipm.py                         # Analytic pinhole Perspective <-> Metric BEV homography
│   │   ├── lane_detector.py               # Marked curved lane detector (Top-Hat + Ridge fit)
│   │   └── road_segmenter.py              # Async SegFormer-B0 Cityscapes drivable road segmenter
│   ├── tracking/
│   │   ├── __init__.py
│   │   ├── kalman_tracker.py              # Earlier polynomial Kalman filter (retained for reference)
│   │   └── virtual_lane_gen.py            # Dual/triple-branch state machine & adaptive-horizon tracker
│   ├── visualization/
│   │   ├── __init__.py
│   │   ├── overlay_renderer.py            # Horizon-faded, road-clipped lane overlay & telemetry HUD
│   │   └── video_recorder.py              # MP4 writer & PNG snapshot exporter
│   └── utils/
│       ├── __init__.py
│       ├── config_loader.py               # YAML configuration loader
│       └── degradation.py                 # Runtime synthetic lane-fading simulator
├── .gitignore
├── pyproject.toml                         # Editable install metadata so `src` resolves cleanly
├── requirements.txt                       # Python dependency specification
└── README.md
```

### Detailed Module Breakdown

#### Configuration Files (`configs/`)
- **`configs/carla_config.yaml`** — Defines CARLA server address (`127.0.0.1:2000`), timeout (`15.0 s`), synchronous stepping (`fixed_delta_seconds: 0.05`), default map (`Town10HD` or `Town15`), weather (`ClearNoon`), ego blueprint (`vehicle.tesla.model3`), autopilot flag, and front RGB camera intrinsics/extrinsics (`1280×720`, `fov: 90.0°`, `x: 1.6 m`, `y: 0.0 m`, `z: 1.5 m`, `pitch: -5.0°`).
- **`configs/pipeline_config.yaml`** — Defines wide metric BEV dimensions (`800×720 px`, `x_fwd: 2.0–28.0 m`, `y_lat: ±10.0 m`), morphological Top-Hat & sliding-window parameters, minimum curve radius (`12.0 m`), lane-width bounds (`2.5–4.8 m`), tracking confidence threshold (`0.38`), and SegFormer input resolution (`384×216`).

#### Core Source Packages (`src/`)
- **`src/carla_interface/client.py`** — Implements `CarlaSession`. Handles connecting to the CARLA 1.0 server, loading the requested map (optional safety check against `get_available_maps()`), applying synchronous world settings and weather, spawning the ego vehicle (falling back to the next free spawn point if the configured index is occupied) and front RGB camera, converting raw BGRA buffers into OpenCV BGR arrays inside `_on_camera_frame`, maintaining a bounded `queue.Queue(maxsize=4)` that drops stale frames to avoid latency buildup, ticking the simulation via `step_and_get_frame()`, and cleanly stopping/destroying actors and restoring original world settings in `close()`.
- **`src/perception/ipm.py`** — Implements `IPMTransformer`. Computes exact perspective-to-BEV (`M`) and BEV-to-perspective (`M_inv`) homography matrices directly from the pinhole camera model (`_project_ground_point` + `_ground_to_bev`), producing true metric scale factors (`xm_per_pix = 0.025 m/px`, `ym_per_pix ≈ 0.0361 m/px`). Provides `to_bev(frame, is_mask=False)` (uses `INTER_NEAREST` for masks, `INTER_LINEAR` for RGB), `to_perspective(...)`, and `draw_trapezoid(...)` for visual alignment checks.
- **`src/perception/road_segmenter.py`** — Implements `RoadSegmenter` wrapping `nvidia/segformer-b0-finetuned-cityscapes-512-1024` (Cityscapes class `0 = road`). Pre-allocates ImageNet normalization tensors on GPU (bypassing slower CPU `AutoImageProcessor`), runs FP16 inference on CUDA in a background daemon thread (`_worker_loop`), applies temporal exponential moving average smoothing (`prob_ema = 0.55`) to continuous softmax probabilities before upsampling bilinearly to `1280×720` (avoiding coarse `argmax` staircase edges), thresholds at `> 0.5`, and applies a `(7, 7)` elliptical closing. Performs a synchronous bootstrap on the first frame so `submit_and_get_mask()` always returns a valid mask immediately.
- **`src/perception/lane_detector.py`** — Defines the `LaneDetectionResult` dataclass and `CurvedLaneDetector`:
  - `_threshold_bev`: Isotropic elliptical Top-Hat on HLS Lightness (white lines) and LAB B-channel (yellow lines), horizontal `(35, 5)` opening to subtract stop lines, zebra-crosswalk row suppression (`>= 6` bright horizontal runs), and rotation-invariant `cv2.minAreaRect` connected-component filtering (`area >= 18`, `max_side >= 8.0`, `min_side <= 24.0`, aspect `>= 1.25`) to reject wide road stencils while keeping angled curved dashes.
  - `_sliding_window_search`: Constrained ego-corridor base histogram (`0.8–2.7 m` left/right of center) with `12` stacked windows and velocity/momentum updates to bridge gaps between dashes along curves.
  - `_search_around_poly`: Tracks pixels within a `±48 px` margin around each prior polynomial, triggering sliding-window re-acquisition only on the missing side when one line drops out.
  - `_ridge_polyfit_px` & `_fit_and_score`: 2-pass outlier-rejected (`< 14 px` residual) normalized distance-weighted Ridge quadratic fit in metric coordinates (`lambda_a = 1000.0`, `lambda_b = 3.0`), plus pixel-count, forward-span, inlier-ratio, and RMSE-based confidence scoring.
  - `detect`: Applies a light `(3, 3)` eroded road-mask spatial gate (removes sidewalks without clipping right-edge solid lines), checks ego-side base bounds (`0.4–3.0 m`), drops impossible lane widths (`2.5–4.8 m`), coasts search priors up to `4` frames across brief crosswalks/gaps, and draws observed-length fits on `debug_bev`.
- **`src/tracking/virtual_lane_gen.py`** — Defines the `TrackedLaneState` dataclass and `VirtualLaneGenerator`:
  - Converts between BEV pixel polynomials and forward-metric coordinates `(a_m, b_m, center_px)`.
  - **`MARKED` mode:** Verifies pairwise parallelism (`|a_l - a_r| <= 0.015`, `|b_l - b_r| <= 0.22`), couples left/right curvature, updates the rolling lane width (`2.8–4.4 m`), and clamps the base center within `±0.38 m` of ego center.
  - **`PARTIAL` mode:** Keeps the surviving lane (e.g., solid edge line) and reconstructs the missing opposite lane via true **metric normal offset** (`_offset_lane_normal_metric`) with Ridge damping and blended bumper handoff (`0.55` measured + `0.45` prior).
  - **`VIRTUAL` mode:** Scans the BEV road mask bottom-to-top, splits rows into contiguous drivable segments, stops before perpendicular intersections (`seg_w_m > max(near_w * 1.85, near_w + 5.0)`), fits centerline curvature on narrow roads (`<= 5.2 m`) or a **sticky** cleanest curb edge on wide multi-lane roads (`3`-frame swap confirmation), and derives genuine geometric confidence from span length, MAD residual, and edge continuity.
  - Applies mode-aware slew-rate clamping and EMA smoothing, asymmetric mode hysteresis (`6` frames into `VIRTUAL`, `3` frames into `MARKED`/`PARTIAL`), and asymmetric **confidence-adaptive lookahead horizon** damping (retract `α = 0.42`, extend `α = 0.18`).
- **`src/tracking/kalman_tracker.py`** — Standalone polynomial Kalman filter (`cv2.KalmanFilter(3, 3)`) with innovation gating built during an earlier iteration. Retained in the repository as an alternative smoother reference; the active pipeline uses the unified metric Ridge + slew-rate + EMA tracker in `virtual_lane_gen.py` for zero-overshoot coupling between curvature, bumper anchor, and horizon length.
- **`src/visualization/overlay_renderer.py`** — Implements `OverlayRenderer`. Truncates rendered lane polygons in BEV space at `render_max_dist_m`, applies a linear alpha fade-out across the top `28%` of the corridor, renders solid green (`MARKED`), solid amber (`PARTIAL`), or dashed cyan (`VIRTUAL`), unwarps back to `1280×720`, clips strictly with `road_mask` (preventing bleed onto curbs, foliage, or sky), adds a subtle teal drivable-area tint (`0.18`) in `VIRTUAL` mode, and renders the translucent HUD bar (`Mode`, `Conf`, `Len`, `R_c`, `Offset`, `FPS`, and synthetic-fade indicator).
- **`src/visualization/video_recorder.py`** — Implements `VideoRecorder` using OpenCV `mp4v` encoding and `save_snapshot()` saving frames to `outputs/frames/frame_<id>_<mode>.png`.
- **`src/utils/config_loader.py`** — Thin `yaml.safe_load` helper with explicit `FileNotFoundError` validation.
- **`src/utils/degradation.py`** — Implements `simulate_faded_lanes()`. Erodes `road_mask` with a `(25, 25)` ellipse so curbs stay untouched, extracts bright paint stripes via `(35, 5)` Top-Hat (`>= 18`), dilates `(9, 9)`, and replaces paint pixels with local `(51, 51)` Gaussian-blurred asphalt texture.

#### Execution Scripts (`scripts/`)
- **`scripts/run_live_carla.py`** — Canonical end-to-end entry point tying all modules together with CLI arguments and live keyboard controls.
- **`scripts/test_carla_feed.py`** — Minimal Phase 1 verification script that confirms CARLA Docker connectivity, actor spawning, and raw RGB streaming FPS.
- **`scripts/test_phase2_lanes.py`** — Early Phase 2 milestone script used to validate classical BEV sliding windows before switching to analytic pinhole IPM. *(Note: `configs/pipeline_config.yaml` now uses metric bounds instead of manual `src_points`/`dst_points`; pass `camera_cfg=carla_cfg["camera"]` to `IPMTransformer` if re-running this standalone script.)*

#### Build & Packaging Files
- **`pyproject.toml`** — Minimal `setuptools` package manifest (`include = ["src*"]`) enabling editable installation (`pip install -e .`) so scripts run directly from any directory or IDE run button without manually setting `PYTHONPATH`.
- **`requirements.txt`** — Lists core Python dependencies (`numpy`, `opencv-python`, `pyyaml`, `torch`, `torchvision`, plus `transformers` for SegFormer).
- **`.gitignore`** — Excludes `__pycache__/`, virtual environments, large `.mp4`/`.avi` recordings, temporary `outputs/frames/*.png` snapshots (while keeping `assets/` tracked), and IDE/OS metadata.

---

## 5. Prerequisites & Installation From Scratch

### System Requirements
- **OS:** Ubuntu 22.04 LTS
- **GPU:** NVIDIA RTX-class GPU with CUDA support and NVIDIA Container Toolkit installed (`nvidia-smi` working inside Docker)
- **Simulator:** CARLA 1.0 Docker image (locally available)
- **Python:** Python 3.12 (recommended inside a dedicated `conda` or `venv` environment) with the matching CARLA 1.0 `.whl` installed

### Step 1: Launch CARLA 1.0 Docker Container
Start your CARLA 1.0 Docker image with GPU passthrough and host networking (adjust the image tag to match your local installation):

```bash
docker run --privileged --gpus all --net=host -e DISPLAY=$DISPLAY \
  carlasim/carla:latest /bin/bash ./CarlaUE4.sh -RenderOffScreen
```
*(If running with a rendered simulator window instead of offscreen mode, omit `-RenderOffScreen` and ensure X11 forwarding is enabled via `xhost +local:docker`.)*

Verify which maps are installed in your CARLA container:
```bash
python3 -c "import carla; c = carla.Client('127.0.0.1', 2000); c.set_timeout(10.0); print(c.get_available_maps())"
```
*(Maps verified during development include `Town10HD` and `Town15`; note that some CARLA 1.0 Docker builds omit older maps such as `Town04` or `Town07`.)*

### Step 2: Clone Repository & Set Up Python Environment
```bash
git clone [https://github.com/](https://github.com/)<your-username>/carla-curved-virtual-lane-detection.git
cd carla-curved-virtual-lane-detection
```

Activate your Python 3.12 environment containing the CARLA 1.0 Python wheel (or create a fresh `venv` / `conda` environment and install your local `.whl`):

```bash
# Example using an existing conda environment:
conda activate carla

# Install dependencies
pip install --upgrade pip
pip install -r requirements.txt
pip install transformers>=4.40.0   # Ensure HuggingFace Transformers is installed if not in requirements.txt

# Install the CARLA 1.0 Python 3.12 wheel matching your Docker image (if not already installed):
# pip install /path/to/carla-1.0.x-cp312-cp312-linux_x86_64.whl

# Install this repository in editable mode so `import src` works cleanly everywhere
pip install -e .
```

### Step 3: Verify PyTorch CUDA & First-Run Model Download
```bash
python3 -c "import torch, carla, cv2, transformers; print('CUDA:', torch.cuda.is_available(), '| OpenCV:', cv2.__version__)"
```
On the first run of `run_live_carla.py`, `transformers` downloads **`nvidia/segformer-b0-finetuned-cityscapes-512-1024`** (~15 MB) and caches it under `~/.cache/huggingface/`. Subsequent runs load offline from cache.

### Step 4: Verify Live CARLA Connection (Optional Smoke Test)
```bash
python3 scripts/test_carla_feed.py --map Town10HD
```
Press `q` to confirm clean shutdown with no leftover vehicle/sensor actors.

---

## 6. Configuration Reference

### `configs/carla_config.yaml`

| Key | Default | Description |
| :--- | :--- | :--- |
| `server.host` / `port` | `127.0.0.1` / `2000` | CARLA RPC host and port. |
| `server.timeout` | `15.0` | RPC client timeout in seconds. |
| `server.synchronous_mode` | `true` | Locks simulator ticking to pipeline frames for deterministic stepping. |
| `server.fixed_delta_seconds` | `0.05` | Simulation timestep (`20 Hz` simulated time per tick). |
| `world.default_map` | `Town10HD` | Default map loaded if `--map` is not passed. |
| `world.weather` | `ClearNoon` | Any preset attribute on `carla.WeatherParameters`. |
| `ego_vehicle.blueprint` | `vehicle.tesla.model3` | Ego vehicle actor blueprint. |
| `ego_vehicle.autopilot` | `true` | Enables CARLA Traffic Manager autopilot. |
| `ego_vehicle.spawn_index` | `0` | Preferred spawn point index (falls back to first free point if blocked). |
| `camera.width` / `height` / `fov` | `1280` / `720` / `90.0` | RGB camera resolution and horizontal field of view (degrees). |
| `camera.transform` | `x=1.6, y=0.0, z=1.5, pitch=-5.0` | Mounting pose relative to ego center (meters / degrees). |

### `configs/pipeline_config.yaml`

| Section / Key | Default | Description |
| :--- | :--- | :--- |
| `ipm.bev_width` / `bev_height` | `800` / `720` | Output Bird's-Eye View pixel dimensions. |
| `ipm.x_fwd_min_m` / `x_fwd_max_m` | `2.0` / `28.0` | Forward ground range mapped into BEV (`26 m` depth). |
| `ipm.y_lat_half_m` | `10.0` | Half-width laterally (`-10 m` to `+10 m`, `20 m` total width). |
| `lane_detector.tophat_kernel_size` | `19` | Diameter (px) of isotropic elliptical Top-Hat kernel. |
| `lane_detector.white_tophat_min` | `24` | Minimum HLS-Lightness Top-Hat response for white markings. |
| `lane_detector.yellow_tophat_min` / `yellow_b_min` | `12` / `135` | Minimum LAB-B Top-Hat and raw B-channel floor for yellow markings. |
| `lane_detector.num_windows` / `window_margin` | `12` / `45` | Stacked sliding-window count and half-width (`~1.12 m` in BEV). |
| `lane_detector.min_pixels_recenter` / `min_lane_pixels` | `15` / `80` | Minimum pixels to update window center / attempt polynomial fit. |
| `lane_detector.nominal_lane_width_m` | `3.5` | Fallback lane width (meters) when no prior marked width exists. |
| `lane_detector.min_lane_width_m` / `max_lane_width_m` | `2.5` / `4.8` | Geometric sanity range rejecting mismatched/collapsed line pairs. |
| `lane_detector.min_curve_radius_m` | `12.0` | Tightest permitted curve radius (sets max quadratic coefficient `a`). |
| `tracking.marked_conf_threshold` | `0.38` | Per-lane minimum confidence required to accept a CV detection. |
| `tracking.history_len` | `5` | Retained for backward compatibility with config loaders. |
| `tracking.seg_input_width` / `seg_input_height` | `384` / `216` | Downscaled RGB resolution sent to SegFormer-B0. |

---

## 7. Usage, CLI Arguments & Runtime Controls

### Run on `Town15` (Urban Curves, Multi-Lane & Forest Roads)
```bash
python3 scripts/run_live_carla.py --map Town15 --record outputs/demo_town15.mp4
```

### Run on `Town10HD`
```bash
python3 scripts/run_live_carla.py --map Town10HD --record outputs/demo_town10hd.mp4
```

### CLI Arguments

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--carla-cfg` | `configs/carla_config.yaml` | Path to CARLA connection & camera YAML config. |
| `--pipe-cfg` | `configs/pipeline_config.yaml` | Path to BEV, detector & tracking YAML config. |
| `--map` | `None` (uses config) | Override CARLA map (e.g., `Town10HD`, `Town15`). |
| `--record` | `None` | Optional path to record output video as MP4 (`mp4v`). |
| `--video-fps` | `15.0` | FPS header written into the recorded MP4 (match typical runtime FPS to avoid fast-forward playback). |

### Interactive Keyboard Controls

| Key | Action |
| :--- | :--- |
| **`d`** | Toggle **Synthetic Lane Fading ON/OFF** (erases lane paint inside the road mask to demonstrate live `MARKED → VIRTUAL` fallback on curves). |
| **`b`** | Toggle **BEV Debug Window** showing filtered lane markings, sliding windows/search bands, and fitted yellow curves up to observed distance. |
| **`t`** | Toggle **IPM Ground Quad Overlay** projecting the calibrated ground-plane reference rectangle onto the perspective frame. |
| **`s`** | Save current annotated frame as PNG inside `outputs/frames/`. |
| **`q`** | Quit cleanly, release MP4 writer, stop the SegFormer background thread, and destroy CARLA actors. |

---

## 8. Operational Modes & Telemetry HUD

| Mode Badge | Color / Style | Trigger Condition | Geometry Source |
| :--- | :--- | :--- | :--- |
| **`MARKED (CV)`** | Solid Green corridor | Both left and right CV lanes pass confidence (`≥ 0.38`), ego bounds, width sanity (`2.5–4.8 m`), and parallelism checks. | Coupled quadratic curvature from both detected markings; bumper anchor clamped within `±0.38 m` of ego center. |
| **`PARTIAL (1-LINE)`** | Solid Amber corridor | Exactly one lane marking passes validation (or the diverging line of a pair is dropped). | Surviving curved marking projected across the road along its true metric normal by `last_valid_width_m`. |
| **`VIRTUAL + ROAD`** | Dashed Cyan corridor + subtle teal drivable-area tint | Neither lane passes validation (missing, faded, occluded, or synthetic fade active). | Curvature from SegFormer drivable-road mask (centerline for narrow roads, sticky curb edge for wide roads), anchored at ego center; stops before wide intersections. |

**HUD Readouts:**
- **`Conf`**: Smoothed geometric confidence `[0.00–1.00]` combining pixel support, forward span, residual RMSE, parallelism, or road-edge continuity.
- **`Len`**: Active forward rendering horizon in meters (`6.0 m` minimum up to `26.0 m` max BEV depth), tapering via a linear fade over the top `28%`.
- **`R_c`**: Estimated radius of curvature at the bumper reference plane (capped at `5000 m` for straight segments).
- **`Offset`**: Signed lateral ego offset from lane center (`+` right, `-` left).
- **`FPS`**: Instantaneous main-loop processing rate (typically `~12–15 FPS` on heavy UE5 `Town15` scenes alongside concurrent SegFormer inference).

---

## 9. Concise Summary: Methodology, Assumptions & Limitations

### Methodology
The pipeline couples **semantic road understanding** with **metric classical computer vision** in a Road-First Dual-Branch architecture. A background Cityscapes `SegFormer-B0` thread generates temporally smoothed drivable-road masks (`class 0`) that spatially gate BEV lane-marking extraction before thresholding and clip final overlays after unwarping. Classical CV detects white and yellow markings across an analytically calibrated `20 m × 26 m` metric BEV using isotropic Top-Hat filtering, crosswalk/stencil suppression, and normalized distance-weighted Ridge quadratic fitting. A three-state tracker (`MARKED`, `PARTIAL`, `VIRTUAL`) handles smooth degradation via metric normal offsetting, sticky road-boundary curvature fitting, slew-rate/EMA damping, asymmetric mode hysteresis, and a confidence-adaptive lookahead horizon.

### Key Assumptions
1. **Planar Local Road Surface:** The pinhole IPM homography assumes flat ground over the `2–28 m` forward window; steep crests, dips, or banked curves introduce perspective projection errors at long range.
2. **Rigidly Mounted Camera:** Fixed extrinsics (`z = 1.5 m`, `pitch = -5.0°`, zero roll) relative to the vehicle chassis; strong braking/acceleration pitch transients are not compensated by an IMU.
3. **Nominal Lane Width:** Defaults to `3.5 m` until valid dual-line observations update the running estimate within `[2.8 m, 4.4 m]`.
4. **Distinguishable Road Surface:** In `VIRTUAL` mode, SegFormer relies on visual contrast between drivable asphalt and adjacent curbs, sidewalks, barriers, or foliage.

### Observed Edge Cases & Limitations
- **Severe Dappled Shadows & Concrete Barriers:** Under sharp forest light-to-shadow transitions or adjacent gray jersey barriers, `SegFormer-B0` road boundaries can fluctuate; mitigated via temporal probability EMA, Ridge regularization, and dynamic horizon retraction.
- **T-Junctions & Wide Multi-Leg Intersections:** Opening into a perpendicular street causes abrupt road-mask widening; the intersection cutoff (`seg_w_m > max(near_w * 1.85, near_w + 5.0)`) truncates the virtual lane early, though complex roundabouts with islands can still reduce lookahead temporarily.
- **Hairpin Curves Beyond BEV Width:** Very tight turns exceeding the `±10 m` lateral BEV boundary or `R_c < 12 m` clamp at the minimum radius bound and shorten the virtual horizon.
- **Single-Frame Heavy Motion / Simulator Throughput:** Concurrent UE5 rendering (`Town15`) and PyTorch segmentation on one GPU yields roughly `12–15 FPS`; real-time embedded deployment would benefit from TensorRT FP16/INT8 export of the segmentation backbone.

---

## 10. Demo Assets & Recording Guide

To generate the submission video and README assets cleanly:
1. Record a **60–90 second clip** showing:
   - Marked straight and curved road tracking (`MARKED (CV)`, green, `Len ≈ 20–26 m`).
   - Single-line curved transition (`PARTIAL (1-LINE)`, amber).
   - Live toggle via **`d`** entering a curve (`VIRTUAL + ROAD`, dashed cyan following road curvature + drivable-area tint).
   - Press **`b`** briefly to show the BEV sliding-window / Ridge fit debug view.
2. Export representative snapshots with **`s`** into `outputs/frames/`, copy the best 2–3 frames into `assets/`, and optionally convert short highlights to GIF using `ffmpeg`:
   ```bash
   ffmpeg -ss 00:00:10 -t 6 -i outputs/demo_town15.mp4 \
     -vf "fps=10,scale=720:-1:flags=lanczos" assets/demo_marked_curve.gif
   ```
3. Match `--video-fps` to your average HUD `FPS` readout so playback runs at true `1×` speed.

---

## 11. Troubleshooting

| Issue | Likely Cause | Fix |
| :--- | :--- | :--- |
| `ModuleNotFoundError: No module named 'src'` | Running `scripts/*.py` without editable install. | Run `pip install -e .` from the repo root (or prefix with `PYTHONPATH=.`). |
| `RuntimeError: Map 'Town04' not found` | Map not bundled in your CARLA 1.0 Docker image. | Query `client.get_available_maps()` and pass `--map Town10HD` or `--map Town15`. |
| `ModuleNotFoundError: No module named 'transformers'` | `transformers` missing from environment. | Run `pip install transformers>=4.40.0`. |
| Recorded MP4 plays back too fast / slow | `--video-fps` header differs from actual runtime FPS. | Check HUD `FPS` and pass e.g. `--video-fps 13` when recording. |
| Slow startup on first run | Downloading SegFormer-B0 weights from HuggingFace. | Wait once for caching in `~/.cache/huggingface/`; offline thereafter. |
| Ghost vehicle stays in CARLA after crash | Script terminated with `SIGKILL` bypassing `finally`. | Restart the CARLA container or destroy lingering actors via CARLA client API. |
| `test_phase2_lanes.py` raises `KeyError: 'src_points'` | `pipeline_config.yaml` migrated to pinhole metric BEV. | Use `scripts/run_live_carla.py` (the active entry point). |
