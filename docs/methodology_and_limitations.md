# Technical Documentation: Methodology, Mathematical Derivations & Limitations

This document provides the complete mathematical formulation, sensor-fusion derivations, systems optimization analysis, iterative engineering history (v1 → v5), and failure-mode assessment for the **CARLA YOLOPv2 + IMU Curved & Virtual Lane Detection** pipeline.

---

## 1. Problem Formulation & Pure-Perception Constraints

Given a live front-facing monocular RGB stream ($1280 \times 720$ or $960 \times 540$, $\text{FOV}_h = 90^\circ$) and onboard vehicle kinematics (IMU yaw rate $\omega_z$ and vehicle speed $v$) in **CARLA 1.0**, the system must solve three coupled tasks in real time without accessing HD maps or OpenDRIVE ground-truth waypoints:

1. **Curved Lane Detection:** Recover smooth left and right lane polynomials across straight and tightly curved urban/rural roads under deep building shadows, dappled foliage, stop bars, crosswalks, road stencils, and yellow box junctions.
2. **Unmarked / Degraded Road Detection:** Reliably detect missing, faded, or occluded markings without single-frame mode ping-pong.
3. **Geometrically Consistent Virtual Lane Synthesis:** Infer drivable road geometry and render a vehicle-anchored, curvature-aligned virtual corridor whose forward length scales dynamically with confidence.

### Why IMU + Ego Speed (and Not Raw GPS/GNSS)?
- **IMU ($\omega_z$) + Speed ($v$)** directly observe the vehicle's instantaneous turning radius ($R = v / \omega_z$) and frame-to-frame planar displacement ($\Delta s = v\Delta t, \Delta\psi = \omega_z\Delta t$). This enables ego-motion compensation of tracking windows and a kinematic curvature fallback through unmarked intersections.
- **Raw GPS/GNSS alone** only reports past and current global positions—it cannot predict where a road bends $20\text{ m}$ ahead unless paired with an **HD Map / OpenDRIVE lookup**, which would violate a pure onboard perception formulation.

---

## 2. Analytic Pinhole IPM & Metric BEV Coordinate Frames

Rather than hand-tuning perspective trapezoid pixels, `IPMTransformer` (`src/perception/ipm.py`) computes the homography analytically from camera intrinsics and extrinsics.

### Coordinate Conventions
- **Vehicle-Forward Ground Frame ($z = 0$):**
  - $d$ (`x_fwd`): forward distance ahead of the camera optical center, mapped to $[2.0,\; 28.0]\text{ m}$.
  - $x_m$ (`y_right`): lateral offset from ego center (`+` right, `-` left), mapped to $[-10.0,\; +10.0]\text{ m}$.
  - Camera mounted at height $h = 1.5\text{ m}$ with downward tilt $\theta = -\text{pitch} = 5.0^\circ$.
- **Pinhole Ground-to-Image Projection $(u, v)$:**
  $$f = \frac{W / 2}{\tan(\text{FOV}_h / 2)}, \quad c_x = \frac{W}{2}, \quad c_y = \frac{H}{2}$$
  $$z_c = d \cos\theta + h \sin\theta, \quad y_c = -d \sin\theta + h \cos\theta, \quad x_c = x_m$$
  $$u = c_x + f \frac{x_c}{z_c}, \quad v = c_y + f \frac{y_c}{z_c}$$
- **Half-Resolution Wide Metric BEV Canvas ($400 \times 360$):**
  $$\Delta x = \frac{2 \times 10.0}{400} = 0.050\text{ m/px}, \quad \Delta y = \frac{28.0 - 2.0}{360} \approx 0.07222\text{ m/px}$$
  $$u_{\text{bev}} = \frac{x_m + 10.0}{\Delta x}, \quad v_{\text{bev}} = (H_{\text{bev}} - 1) - \frac{d - 2.0}{\Delta y}$$

Four non-collinear ground points $\{(28, \pm 3), (3, \pm 3)\}$ define exact Perspective-to-BEV (`M`) and inverse (`M_inv`) homographies. A `20 m` lateral span prevents tight curves from exiting the BEV frame, while `400×360` reduces warping and detector workload by `4×` compared to `800×720` while maintaining `5.0 cm/px` lateral resolution.

---

## 3. Single-Pass Panoptic Perception (`YOLOPv2` via ONNX Runtime)

### 3.1 Architectural Rationale
Earlier classical extractors (Top-Hat morphology, log-domain bilateral ridges, and local sunlit-envelope gating) suffered an unavoidable trade-off under UE5 dappled palm shadows: tightening rules to eliminate bright sunlit asphalt slits between fronds simultaneously erased real white paint crossed by narrow shadows. Replacing both `SegFormer-B0` and classical pixel thresholding with a single multi-task **YOLOPv2** model solves drivable-area segmentation and lane-line extraction jointly in one synchronous GPU forward pass (~6–10 ms), removing background-thread mask lag during rapid turns.

Because **PyTorch 2.16** removed legacy TorchScript frontend APIs (`torch.jit.load`), inference runs on the pre-exported **`YOLOPv2.onnx`** graph via **ONNX Runtime** (`TensorrtExecutionProvider` with FP16 engine caching when available, otherwise `CUDAExecutionProvider`).

### 3.2 Output Binding, Fast Probabilities & Low-Res Hole Filling (`panoptic_net.py`)
1. **Selective Output Binding:** `YOLOPv2.onnx` exports object-detection outputs as ONNX tensor sequences (Python `list`s). During a one-time warmup pass, `_discover_output_names()` locates the two 4D spatial heads (`seg` for drivable area, `ll` for lane lines) and passes only `[seg_name, ll_name]` to `session.run()`, skipping device-to-host copies of the unused detection head every frame.
2. **Exact 2-Channel Softmax Identity:** For the 2-channel drivable-area logits $(z_0, z_1)$, foreground road probability is computed directly as:
   $$P_{\text{road}} = \frac{e^{z_1}}{e^{z_0} + e^{z_1}} = \frac{1}{1 + \exp(-(z_1 - z_0))}$$
   cutting exponentiation and normalization overhead in half.
3. **Temporal Probability EMA & Hole Filling:**
   $$P_t = \alpha_p P^{\text{raw}}_t + (1 - \alpha_p) P_{t-1}, \quad \alpha_p = 0.65$$
   Because BDD100K lacks CARLA-style yellow cross-hatched box junctions, `YOLOPv2` can punch internal holes inside intersection road masks. Resizing $P_t$ to `320×180` (`16×` fewer pixels than `1280×720`), applying `(5, 5)` elliptical closing, and filling external contours (`cv2.RETR_EXTERNAL`, `min_area = 160`) eliminates jagged overlay cutouts while preserving crisp outer curb boundaries.
4. **Lane-Line Sensitivity:** Continuous lane probabilities are thresholded at `ll_thresh = 0.22` at model resolution (`~640×360`) and closed with `(3, 3)` before nearest-neighbor upsampling so short curved dashes stay intact.

---

## 4. Vectorized BEV Lane Extraction, IMU Warping & Ridge Fitting

### 4.1 Mask Cleanup (`lane_detector.py`)
All pixel margins, areas, and kernels scale dynamically from `xm_per_pix` and `ym_per_pix`:
- **Yellow Box-Junction Suppression:** Counts horizontal runs of saturated yellow pixels (`LAB-B >= 145`) per BEV row; rows with `>= 4` yellow runs are dilated vertically by `~0.90 m` and zeroed out in `binary_bev`.
- **Spatial Gate & Stop-Bar Removal:** Intersects `binary_bev` with a lightly dilated (`~0.18 m`) `road_mask_bev` (preserving solid right-curb lines) and subtracts wide horizontal openings (`1.12 m × 0.25 m`).
- **Vectorized Area Filtering:** Removes small isolated specks via a single NumPy lookup table indexed by `connectedComponentsWithStats` labels (zero Python label loops).

### 4.2 IMU Ego-Motion Warping of Search Priors
Between consecutive frames separated by $\Delta t$, the ego vehicle advances by $\Delta s = v \Delta t$ and rotates clockwise by $\Delta \psi = \omega_z \Delta t$ (matching CARLA's left-handed frame: `+X` forward, `+Y` right, clockwise-positive yaw). Before running `_search_around_poly`, each prior polynomial is sampled in metric coordinates $(d, x_m)$ and transformed into the new vehicle frame:

$$d' = (d - \Delta s)\cos(\Delta\psi) + x_m \sin(\Delta\psi)$$
$$x_m' = -(d - \Delta s)\sin(\Delta\psi) + x_m \cos(\Delta\psi)$$

Refitting the transformed points swings the `±0.95 m` search corridor *with* the car through sharp turns instead of lagging behind. If a lane drops out momentarily, its warped prior coasts up to `4` frames while sliding-window re-acquisition (`12` windows with lateral momentum) runs exclusively on the missing side.

### 4.3 Vectorized $O(N)$ Centerline Collapse & Distance-Weighted Ridge Regression
DL segmentation masks produce wide ribbons whose apparent width varies with distance. `_collapse_to_centerline` bins pixels every `~0.15 m` longitudinally and computes one centroid $(c_x, c_y)$ per bin in $O(N)$ via `np.bincount`.

Every fitted lane uses BEV pixel coordinates $x(y) = a_{\text{px}} y^2 + b_{\text{px}} y + c_{\text{px}}$ and forward-metric coordinates $x_m(d) = a_m d^2 + b_m d + c_m$ ($y_0 = H_{\text{bev}} - 1$):

$$a_m = a_{\text{px}} \frac{\Delta x}{\Delta y^2}, \qquad b_m = -(2 a_{\text{px}} y_0 + b_{\text{px}}) \frac{\Delta x}{\Delta y}$$

$$a_{\text{px}} = a_m \frac{\Delta y^2}{\Delta x}, \qquad b_{\text{px}} = -2 a_{\text{px}} y_0 - b_m \frac{\Delta y}{\Delta x}$$

To avoid ordinary least-squares curvature blow-up on short segments without flattening real 12 m curves, both the lane detector and virtual road-edge fitter solve a **normalized distance-weighted Ridge regression**:

$$\hat{\beta} = (A^\top W A + \Lambda)^{-1} A^\top W x_m, \qquad W = \mathrm{diag}\left(\frac{\exp(-d_i / \tau)}{\sum_j \exp(-d_j / \tau)}\right)$$

where $A_i = [d_i^2, d_i, 1]$ and $\Lambda = \mathrm{diag}(\lambda_a, \lambda_b, 0)$:
- **Calibration insight:** Because $\sum w_i = 1$, the effective quadratic leverage over a visible forward span of length $L$ scales as $\mathrm{Var}(d^2 \mid d, 1) \approx L^4 / 180$. Over a $12\text{ m}$ shadowed bend, leverage is $\approx 115$. Early prototypes using $\lambda_a = 1000\text{–}1800$ shrank real curvature by $>90\%$ ($\frac{115}{115 + 1000} \approx 0.10$). Tuning to **$\lambda_a = 12.0, \lambda_b = 0.20$** ($\tau = 22\text{ m}$) for CV fits and **$\lambda_a = 40.0, \lambda_b = 0.50$** ($\tau = 18\text{ m}$) for virtual curb fits retains `~88–90%` curvature at $12\text{ m}$ while strongly damping noisy $<6\text{ m}$ fragments.

Curvature radius at the bumper reference plane ($d = 0$) is computed analytically:
$$R_c = \frac{\left(1 + b_m^2\right)^{3/2}}{\left|2 a_m\right|}$$
Enforcing $R_{\min} = 12.0\text{ m}$ bounds $|a_m| \le \frac{1}{2 R_{\min}} \approx 0.0417\text{ m}^{-1}$.

---

## 5. Three-State Metric Tracker, IMU Fusion & Adaptive Horizon

### 5.1 Stationary Red-Light Freeze (`virtual_lane_gen.py`)
When the vehicle is stopped at a traffic light ($v < 0.35\text{ m/s}$ and $|\omega_z| < 0.03\text{ rad/s}$, after the first 12 initialization frames), `update()` holds the tracked state and mode constant—eliminating single-line noise swings and `PARTIAL ↔ VIRTUAL` flicker while parked.

### 5.2 Branch Selection & Geometry
1. **`MARKED` (Both lanes valid):**
   - Verifies pairwise parallelism ($|a_l - a_r| \le 0.018$, $|b_l - b_r| \le 0.24$). If one line hooks onto a turn pocket, the line closer to the prior curvature state survives and execution falls back to `PARTIAL`.
   - Averages curvature $(a_m, b_m)$, clamps bumper center within $\pm 0.38\text{ m}$ of `ego_x`, and updates the rolling lane width (`[3.1, 3.85] m`, `0.90` prior / `0.10` new) **only when `parallel_q >= 0.70`** so intersections never inflate lane width.
2. **`PARTIAL` (Single surviving lane):**
   - Projects points along the surviving curve—strictly bounded to its observed forward support `max_dist_m` (no extrapolation to 28 m)—along its **unit normal vector**:
     $$\mathbf{n}(d) = \frac{(-x_m'(d),\; 1)}{\sqrt{1 + x_m'(d)^2}}, \qquad (d_{\text{off}}, x_{\text{off}}) = (d, x_m) \pm W_{\text{lane}} \mathbf{n}(d)$$
   - Refits a Ridge quadratic (`lambda_a = 20.0`) to the offset points, blends bumper center (`0.55` measured + `0.45` prior) to avoid snapping, and applies an **intersection curb-flare guard**: if the car is driving straight ($v > 1.5\text{ m/s}, |\omega_z| < 0.05$) and a short line (`< 13 m`) suddenly flares sharply ($|a_m| > 0.012$), curvature is damped (`× 0.35`) and horizon pulled to `9.0 m`.
3. **`VIRTUAL` (Neither lane valid):**
   - Scans `28` horizontal rows of `road_mask_bev` bottom-to-top, tracking the contiguous segment containing `prev_cx`.
   - **Intersection cutoff:** Stops scanning when road width abruptly expands past $\max(1.85 \cdot W_{\text{near}}, W_{\text{near}} + 5.0\text{ m})$.
   - **Narrow vs. wide roads:** Uses road centerline curvature on narrow roads ($\text{median width} \le 5.2\text{ m}$) and a **sticky** cleanest curb edge on wide multi-lane roads (cost $= \text{MAD} + 0.08 \cdot \text{near\_dist} + 0.35 \cdot p_{90}(\Delta x)$, swapping sides only after beating the preferred edge by `> 0.25` for `3` consecutive frames).
   - Anchors the corridor strictly at `ego_x` and computes true geometric confidence from forward span, MAD residual, and edge continuity.

### 5.3 IMU Kinematic Curvature Prior
For a vehicle moving at speed $v > 2.0\text{ m/s}$ with yaw rate $\omega_z$, the instantaneous circular trajectory $x_m(d) \approx \frac{\kappa}{2} d^2$ has quadratic coefficient:

$$a_{\text{imu}} = \mathrm{clip}\left(\frac{\omega_z}{2 v},\; -a_{\max},\; +a_{\max}\right)$$

Because $a_{\text{imu}}$ reflects *current* turning rate rather than an upcoming curve visible $20\text{ m}$ ahead, blending is weighted inversely with vision confidence:
- **`MARKED`:** $w_{\text{imu}} = 0$ (dual-line vision leads curve entry).
- **`PARTIAL`:** $w_{\text{imu}} = \mathrm{clip}(0.30 (1 - c_{\text{vis}}),\; 0.05,\; 0.25)$.
- **`VIRTUAL`:** $w_{\text{imu}} = \mathrm{clip}(0.80 (1 - c_{\text{vis}}),\; 0.15,\; 0.75)$. Additionally, during active open-intersection turns ($|\omega_z| > 0.08\text{ rad/s}$), the display horizon is extended to at least `10.5 m` so the curved virtual arc remains clearly visible through the junction.

### 5.4 Smoothing, Hysteresis & Confidence-Adaptive Horizon

| Mode | Max `Δa_m` / frame | Max `Δb_m` / frame | Max `Δc_m` / frame | EMA `(α_a, α_b, α_c)` | Hysteresis to Enter | Max Horizon Cap |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`MARKED`** | `0.0080` | `0.042` | `0.11 m` | `(0.50, 0.50, 0.38)` | `2` frames | `26.0 m` |
| **`PARTIAL`** | `0.0065` | `0.032` | `0.09 m` | `(0.42, 0.42, 0.32)` | `2` frames | `22.0 m` |
| **`VIRTUAL`** | `0.0045` | `0.025` | `0.09 m` | `(0.30, 0.30, 0.25)` | `5` frames | `21.0 m` (`16.0 m` if `|a_m| > 0.018`) |

- **Asymmetric Horizon Damping:** Retraction responds faster ($\alpha_h = 0.42$) than extension ($\alpha_h = 0.20$), clamped within $[6.0,\; 26.0]\text{ m}$. `OverlayRenderer` multiplies the top `28%` of the active BEV corridor by a linear fade-out ramp so far-field uncertainty tapers smoothly rather than clipping abruptly.

---

## 6. Real-Time Systems & Performance Engineering

| Optimization | Target Bottleneck | Impact |
| :--- | :--- | :--- |
| **CARLA `-quality-level=Low` + `enable_postprocess_effects = false`** | UE5 Lumen/foliage shading on `Town15` | ~1.8–2× faster simulator tick + sharper paint contrast. |
| **ONNX Runtime CUDA / TensorRT FP16 + selective `[seg, ll]` outputs** | CPU fallback (~190 ms/frame) & unused detection head | Drops inference from ~190 ms → ~6–10 ms on RTX GPU. |
| **Half-res metric BEV (`400×360`)** | 4× perspective warps & pixel scans on `800×720` | 4× less BEV memory/compute with `5 cm/px` lateral accuracy. |
| **320×180 road-mask close + contour hole-fill** | Full-res `1280×720` morphology & contour extraction | 16× fewer pixels processed per frame. |
| **Vectorized `np.bincount` + LUT connected components** | Python `for`-loops over bins and labels | Reduces BEV lane fitting overhead to `< 2 ms`. |
| **Background-thread `VideoRecorder` + top-strip HUD blend** | Synchronous MP4 encoding & full-frame copies | Eliminates ~6–10 ms/frame I/O and memory stall. |

---

## 7. Iterative Engineering Progression (v1 → v5)

Empirical validation across CARLA `Town10HD_Opt` and `Town15` drove five architectural iterations:

| Iteration | Observed Failure Mode | Root Cause | Resolution Implemented |
| :--- | :--- | :--- | :--- |
| **v1: Global-Threshold BEV** | Missed shadowed lines; sidewalks hijacked histograms; collapsed on unmarked roads. | Global `L >= 195` threshold; unconstrained `argmax`; no drivable-area fallback. | Top-Hat morphology, ego-corridor histogram, Cityscapes `SegFormer-B0` fallback. |
| **v2: Sync Fallback + Manual Trapezoid** | Overlay ended ~12 m ahead; FPS halved on fallback; single-line width collapse. | Narrow manual trapezoid; synchronous CPU `AutoImageProcessor`; soft confidence penalty corrupted rolling width. | Direct GPU tensor normalization, hard width rejection, clamped rolling width. |
| **v3: Road-First Dual-Branch** | Tight left curves flattened; right-edge solid lines dropped; jagged curb edges. | `7 m` BEV cropped bends; `ym_per_pix` mis-calibrated; `15×15` erosion trimmed right paint; `argmax` resize created staircases. | Analytic pinhole `20 m × 26 m` BEV, async probability EMA + bilinear upsampling, `3×3` erosion, isotropic Top-Hat + `minAreaRect`. |
| **v4: Adaptive Horizon & Shadow-Invariant Classical** | Far-field extrapolation whipped into signs/cross-streets; palm-frond shadow paradox (killing sunlit slits erased shadowed paint). | Fixed `26 m` rendering; over-damped normalized Ridge (`lambda_a = 1000–1800`); fundamental fragility of hand-tuned pixel rules. | Confidence-adaptive horizon with tip fade, properly scaled Ridge (`12–40`), decision to move perception to learned multi-task CNN. |
| **v5: YOLOPv2 ONNX + IMU Fusion + Optimization (Final)** | Initial TorchScript incompatibility on PyTorch 2.16, CPU fallback (~5 FPS), box-junction holes, parked red-light jitter, `Town15` GPU load. | `torch.jit.load` removed in PyTorch 2.16; CUDA provider mismatch; BDD100K box-junction domain gap; full-res post-processing. | `YOLOPv2.onnx` on ORT CUDA/TRT, `320×180` hole-filling, box-junction row suppression, IMU warp + kinematic prior, red-light freeze, curb-flare guard, `400×360` vectorized BEV, async MP4 writer. |

---

## 8. Assumptions, Edge Cases & Detailed Limitations

1. **Planar Local Road Surface:** The static pinhole homography assumes flat asphalt across `2–28 m` with fixed pitch (`-5.0°`) and zero roll. Steep crests, dips, or aggressive braking pitch transients ($\pm 1.5^\circ$) shift far-field projections; compensating homography pitch directly from IMU orientation (`accelerometer` / `pitch`) would resolve this.
2. **BDD100K → CARLA UE5 Domain Gap:** `YOLOPv2` was trained on real-world BDD100K footage. While it generalizes strongly to CARLA asphalt, shadows, and dashed/double-yellow markings, unfamiliar markings such as CARLA's yellow cross-hatched box junctions require explicit geometric post-filtering (LAB-B run suppression + internal road-mask hole filling).
3. **Adverse Weather & Nighttime:** Validation focused on daytime (`ClearNoon`). Heavy rain reflections, dense fog, or dark nighttime scenes degrade monocular mask recall unless fine-tuned with weather-augmented CARLA/real datasets.
4. **Wide Unstructured Intersections & Roundabouts:** Inside open multi-leg junctions with no curbs or paint, camera-only curvature drops in confidence. IMU fusion bridges active turns (`a_imu`), but entering a turn from a dead stop ($v < 2.0\text{ m/s}$) keeps the corridor short (`6 m`) until forward velocity builds.
5. **Why a VLM Was Not Placed in the Real-Time Loop:** Vision-Language Models (3B–7B parameters) typically run at `1–4 FPS` (`250–800 ms` latency) and lack sub-pixel spatial precision for polynomial fitting or dense masks. A VLM is best reserved as a low-frequency (`~0.5 Hz`) asynchronous **scene supervisor** (e.g., flagging `"construction zone"` or `"wet road"`) rather than a frame-by-frame perception backbone.

---

## 9. Future Work & Production Roadmap

- **Fine-Tuned Multi-Weather Panoptic Weights:** Fine-tune `YOLOPv2` (or `TwinLiteNet+` / `CLRNet`) on multi-weather CARLA + real-world frames (`WetNoon`, `HardRainNoon`, `ClearSunset`, `Night`) to close the box-junction and weather domain gap without hand-crafted filters.
- **Clothoid / Cubic Spline Modeling:** Upgrade from 2nd-order polynomials ($x = a d^2 + b d + c$) to 3rd-order polynomials or arc-length-parameterized clothoids to capture S-curves and curve entry/exit inflection points accurately.
- **Pitch-Compensated Homography & CTRV EKF:** Feed IMU pitch/roll into dynamic IPM matrix updates and replace the mode-aware EMA smoother with a full Constant-Turn-Rate-and-Velocity (CTRV) Extended Kalman Filter for optimal uncertainty propagation under temporary lead-vehicle occlusion.
- **Offline Quantitative Benchmark Harness:** Build a standalone evaluation script (strictly separate from live inference) that queries CARLA OpenDRIVE waypoints (`map.get_waypoint()`) to report lateral RMSE (m), curvature radius error, mode-transition latency (frames), and drivable-area IoU across standardized weather and map suites.
