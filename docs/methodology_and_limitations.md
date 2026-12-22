# Technical Documentation: Methodology, Mathematical Derivations & Limitations

This document supplements the top-level `README.md` with the mathematical foundation, design rationale, iterative engineering history, parameter justification, edge-case analysis, and production roadmap for the CARLA Curved & Virtual Lane Detection pipeline.

---

## 1. Problem Formulation & Design Objectives

Given a live front-facing monocular RGB stream ($1280 \times 720$, $\text{FOV}_h = 90^\circ$) from an ego vehicle in **CARLA 1.0**, the system must solve three coupled sub-problems in real time without relying on HD maps or ground-truth simulator waypoints:

1. **Curved Lane Detection:** Recover smooth, accurate left/right lane geometry along curved road segments in the presence of dashed lines, shadows, glare, stop bars, zebra crosswalks, and painted arrows/stencils.
2. **Unmarked / Degraded Road Detection:** Identify loss of physical lane paint (missing, faded, or occluded markings) reliably without single-frame false mode switches.
3. **Geometrically Consistent Virtual Lane Synthesis:** Infer drivable road boundaries and project a curvature-aligned ego-lane corridor that remains anchored to the vehicle, ignores parking bays and side streets, and scales its display length dynamically with confidence.

---

## 2. Analytic Pinhole IPM & Metric Coordinate Frames

Rather than hand-tuning perspective trapezoid pixels, `IPMTransformer` (`src/perception/ipm.py`) derives the homography directly from camera intrinsics and extrinsics.

### Coordinate Conventions
- **Vehicle-Forward Ground Frame:**
  - $d$ (`x_fwd`): forward distance ahead of the camera optical center (meters), mapped to $[2.0,\; 28.0]\text{ m}$.
  - $x_m$ (`y_right`): lateral offset from ego center (`+` right, `-` left), mapped to $[-10.0,\; +10.0]\text{ m}$.
  - Ground plane assumed at $z = 0$, camera mounted at height $h = 1.5\text{ m}$ with downward tilt $\theta = -\text{pitch} = 5.0^\circ$.
- **Pinhole Projection to Image Coordinates $(u, v)$:**
  $$f = \frac{W / 2}{\tan(\text{FOV}_h / 2)}, \quad c_x = \frac{W}{2}, \quad c_y = \frac{H}{2}$$
  $$z_c = d \cos\theta + h \sin\theta, \quad y_c = -d \sin\theta + h \cos\theta, \quad x_c = x_m$$
  $$u = c_x + f \frac{x_c}{z_c}, \quad v = c_y + f \frac{y_c}{z_c}$$
- **Mapping to BEV Pixel Canvas ($800 \times 720$):**
  $$\Delta x = \frac{2 \times 10.0}{800} = 0.025\text{ m/px}, \quad \Delta y = \frac{28.0 - 2.0}{720} \approx 0.03611\text{ m/px}$$
  $$u_{\text{bev}} = \frac{x_m + 10.0}{\Delta x}, \quad v_{\text{bev}} = (H_{\text{bev}} - 1) - \frac{d - 2.0}{\Delta y}$$

Four non-collinear ground points $\{(28, \pm 3), (3, \pm 3)\}$ generate exact perspective-to-BEV (`M`) and inverse (`M_inv`) homographies. A `20 m` lateral width keeps tight curves inside the BEV frame instead of cropping them out as a narrower `7 m` trapezoid does.

---

## 3. Road-First Dual-Branch Perception Pipeline

### 3.1 Asynchronous Drivable-Road Segmentation (`road_segmenter.py`)
- **Model:** `nvidia/segformer-b0-finetuned-cityscapes-512-1024` (Cityscapes class `0 = road`). COCO-pretrained segmentation models are unsuitable because they lack a road class.
- **Why Asynchronous + GPU-Normalized:** Running HuggingFace's CPU `AutoImageProcessor` and full-resolution `1280×720` logit upsampling synchronously drops throughput from `~28 FPS` down to `~14 FPS` during fallback transitions. Moving ImageNet normalization to pre-allocated FP16 CUDA tensors, resizing input to `384×216`, and executing inference in a dedicated daemon thread decouples segmentation latency from the main tracking loop.
- **Eliminating Staircase Edges & Shadow Flicker:** Taking `argmax` at logit resolution (`1/4` input scale) produces blocky `13×13 px` steps along curbs when resized to `1280×720`. Instead, the worker applies a temporal EMA to the continuous softmax probability map:
  $$P_t = \alpha_p P^{\text{raw}}_t + (1 - \alpha_p) P_{t-1}, \quad \alpha_p = 0.55$$
  upsamples $P_t$ bilinearly to `1280×720`, thresholds at $0.5$, and closes small holes with a `7×7` elliptical kernel.

### 3.2 Rotation-Invariant Classical Lane Extraction (`lane_detector.py`)
1. **Isotropic Elliptical Top-Hat Filtering:**
   - Global lightness thresholds fail inside deep UE5 building shadows while lighting up sunlit sidewalks.
   - Horizontal rectangular Top-Hat kernels bias toward vertical straight lines and lose response on angled/curved segments.
   - An isotropic `19×19` elliptical Top-Hat extracts locally bright thin markings at **any curve orientation** on both HLS-Lightness (`≥ 24`, white lines) and LAB B-channel (`≥ 12` and raw `B ≥ 135`, yellow lines).
2. **Non-Lane Marking Suppression:**
   - *Horizontal stop bars:* Subtracted via `cv2.MORPH_OPEN` with a `(35, 5)` horizontal kernel.
   - *Zebra crosswalks:* Vectorized row-wise transition counting detects rows containing `≥ 6` separate bright horizontal runs and zeroes them out.
   - *Painted arrows, stencils & wide blocks:* Connected components are rotated via `cv2.minAreaRect`. Components must satisfy `area ≥ 18`, `max_side ≥ 8.0 px`, `min_side ≤ 24.0 px`, and `aspect_ratio ≥ 1.25`—preserving short angled dashes on curves while discarding wide square stencils without needing a center-lane blackout zone that would erase curved lines crossing image center.
3. **Minimal Road-Mask Spatial Gate:** Binary lane detections are ANDed with a lightly eroded (`3×3` ellipse) `road_mask_bev`. This removes sidewalks, curbs, and parked cars without eroding away solid white right-edge lane lines next to curbs (an issue encountered when using a `15×15` erosion kernel).
4. **Tracking & Prior Coasting:** When previous fits exist, `_search_around_poly` tracks pixels within `±48 px`. If only one line loses support, sliding-window re-acquisition runs **only for the missing side** (`12` windows, `±45 px` margin, momentum term `dx = 0.5 dx + 0.5 Δx` to bridge dashed gaps). Priors coast up to `4` missed frames across brief crosswalks before resetting.

---

## 4. Metric Polynomial Fitting, Ridge Regularization & Virtual Lane Math

### 4.1 Pixel-to-Metric Polynomial Conversion
Every fitted line uses the quadratic representation in BEV pixels $x(y) = a_{\text{px}} y^2 + b_{\text{px}} y + c_{\text{px}}$ and forward-metric coordinates $x_m(d) = a_m d^2 + b_m d + c_m$, with $y_0 = H_{\text{bev}} - 1$:

$$a_m = a_{\text{px}} \frac{\Delta x}{\Delta y^2}, \qquad b_m = -(2 a_{\text{px}} y_0 + b_{\text{px}}) \frac{\Delta x}{\Delta y}$$

$$a_{\text{px}} = a_m \frac{\Delta y^2}{\Delta x}, \qquad b_{\text{px}} = -2 a_{\text{px}} y_0 - b_m \frac{\Delta y}{\Delta x}$$

### 4.2 Distance-Weighted Ridge Regression
Ordinary least-squares `np.polyfit` amplifies noisy far-field observations quadratically and spikes wildly on short dashed segments. Both `CurvedLaneDetector` and `VirtualLaneGenerator` solve a normalized distance-weighted Ridge regression in metric space:

$$\hat{\beta} = (A^\top W A + \Lambda)^{-1} A^\top W x_m, \qquad W = \operatorname{diag}\!\left(\frac{\exp(-d_i / \tau)}{\sum_j \exp(-d_j / \tau)}\right)$$

where $A_i = [d_i^2, d_i, 1]$, $\Lambda = \operatorname{diag}(\lambda_a, \lambda_b, 0)$, and normalization keeps regularization strength invariant to sample count:
- **CV lane detector:** $\tau = 20\text{ m}$, $\lambda_a = 1000$, $\lambda_b = 3.0$ (2-pass with `< 14 px` inlier gate).
- **Virtual road-edge fitter:** $\tau = 18\text{ m}$, $\lambda_a = 1800$, $\lambda_b = 4.5$ (2-pass with `< 0.70 m` inlier gate).

Curvature radius at the bumper reference plane is computed analytically:
$$R_c = \frac{\left(1 + b_m^2\right)^{3/2}}{\left|2 a_m\right|}$$
With $R_{\min} = 12.0\text{ m}$, $|a_m| \le \frac{1}{2 R_{\min}} \approx 0.0417\text{ m}^{-1}$ (corresponding to $|a_{\text{px}}| \le 0.00217\text{ px}^{-1}$).

### 4.3 Three-State Mode Logic (`virtual_lane_gen.py`)

- **`MARKED` (Both lanes valid):**
  - Verifies ego-side bounds (`0.4–3.0 m` each side), width bounds (`2.5–4.8 m`), and pairwise parallelism (`|a_l - a_r| ≤ 0.015`, `|b_l - b_r| ≤ 0.22`). If the pair diverges (e.g., one line hooks onto a crosswalk or turn pocket), the line closer to the prior curvature state survives and the branch gracefully drops to `PARTIAL`.
  - Averages curvature $(a_m, b_m)$ so both edges bend identically, updates rolling width within `[2.8, 4.4] m` (`0.85` prior / `0.15` new), and clamps bumper center within `±0.38 m` of ego center.
- **`PARTIAL` (Single surviving lane):**
  - Offsetting a curved quadratic horizontally distorts lane width on sharp bends. Instead, points along the surviving curve are shifted along the **unit normal vector**:
    $$\mathbf{n}(d) = \frac{(-x_m'(d),\; 1)}{\sqrt{1 + x_m'(d)^2}}, \qquad (d_{\text{off}}, x_{\text{off}}) = (d, x_m) \pm W_{\text{lane}} \mathbf{n}(d)$$
  - A Ridge quadratic is refit to the shifted points, averaged with the surviving line's curvature, and bumper-blended (`0.55` estimate + `0.45` prior) to avoid snapping on `MARKED ↔ PARTIAL` transitions.
- **`VIRTUAL` (Both lanes unavailable):**
  - Scans `road_mask_bev` bottom-to-top (`32` rows), splitting each row into contiguous segments and tracking the segment containing `prev_cx`.
  - **Intersection cutoff:** Stops scanning when segment width abruptly expands past `max(1.85 × near_w, near_w + 5.0 m)`.
  - **Narrow vs. wide roads:** On narrow roads (`median width ≤ 5.2 m`), fits road centerline curvature. On wide multi-lane roads (`> 5.2 m`), tracks the **sticky** cleanest curb edge (score = $\text{MAD} + 0.08 \cdot \text{near\_dist} + 0.35 \cdot p_{90}(\Delta x)$), switching sides only if the alternate edge beats the current edge by `> 0.25` for `3` consecutive frames.
  - **Vehicle-anchored base:** Applies the inferred curvature $(a_m, b_m)$ strictly anchored at `ego_x`, preventing parking bays or opposing lanes from dragging the ego corridor sideways.

### 4.4 Smoothing, Hysteresis & Confidence-Adaptive Horizon

| Mode | Max `Δa_m` / frame | Max `Δb_m` / frame | Max `Δc_px` / frame | EMA `(α_a, α_b, α_c)` | Hysteresis to Enter | Max Horizon Cap |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`MARKED`** | `0.0048` | `0.036` | `4.5 px` | `(0.45, 0.48, 0.35)` | `3` frames | `26.0 m` |
| **`PARTIAL`** | `0.0038` | `0.028` | `3.5 px` | `(0.35, 0.40, 0.30)` | `3` frames | `22.0 m` |
| **`VIRTUAL`** | `0.0022` | `0.020` | `3.5 px` | `(0.22, 0.26, 0.25)` | `6` frames | `21.0 m` (`16.0 m` if `|a_m| > 0.018`) |

- **Adaptive Horizon Damping:** Target horizon combines observed forward support length and a confidence-scaled cap. Retraction responds faster (`α_h = 0.42`) than extension (`α_h = 0.18`), clamped to `[6.0, 26.0] m`. The renderer multiplies the top `28%` (minimum `35 px`) by a linear fade-out weight so uncertainty dissolves gently rather than clipping hard.
- *(Note: Slew-rate limits above are tuned for `~12–15 FPS` cadence observed on `Town15`; on lighter maps running at `~25–30 FPS`, scaling `max_d*` by `~0.6` preserves equivalent physical response speed.)*

---

## 5. Iterative Engineering Progression (Design Trade-Offs)

Key issues uncovered during empirical testing on CARLA `Town10HD` and `Town15` shaped the final architecture:

| Iteration | Observed Failure Mode | Architectural Root Cause | Resolution Implemented |
| :--- | :--- | :--- | :--- |
| **v1: Global-Threshold BEV** | Missed white lines in shadows; sidewalks hijacked histogram peaks; broke completely on dashes/absent lines. | Global `L >= 195` threshold and unconstrained `argmax`; no fallback branch. | Top-Hat morphology, ego-constrained histogram, Cityscapes `SegFormer-B0` fallback. |
| **v2: Sync Fallback + Manual Trapezoid** | Overlay stopped ~12 m ahead before curves bent; FPS halved (~29 → ~14.6 FPS) on `VIRTUAL` transitions; single-line collapse when both fits latched onto one edge. | Narrow/low manual trapezoid; synchronous CPU `AutoImageProcessor`; `0.3×` confidence penalty still passed `0.30` threshold, shrinking `last_valid_width_px`. | Direct GPU tensor normalization, hard width rejection, clamped rolling width `[2.8, 4.4] m`. |
| **v3: Road-First Dual-Branch** | Sidewalk/tree bleed eliminated, but tight left curves flattened out and `R_c` jumped wildly; right-edge solid lines dropped out. | `600 px` (`7 m` wide) BEV cropped sharp curves; `ym_per_pix` mis-calibrated; `15×15` road erosion clipped right edge; center-lane blackout cut curves; `argmax` resize caused staircase edges. | Analytic pinhole `20 m × 26 m` BEV (`800×720`), async daemon thread, bilinear softmax probability upsampling, `3×3` erosion, isotropic Top-Hat + `minAreaRect`. |
| **v4: Anchored Metric Ridge + Adaptive Horizon (Final)** | Occasional `MARKED ↔ VIRTUAL` ping-pong on curves; forest-shadow flicker swinging `R_c` (`159 m → 24 m`); far-field extrapolation whipping into signs/intersections. | No temporal smoothing on SegFormer probabilities; unregularized polyfits on short spans; hardcoded `0.80` virtual confidence; fixed `26 m` rendering regardless of support. | Probability EMA (`0.55`), normalized distance-weighted Ridge regression, metric normal `PARTIAL` mode, divergence check, sticky road edge, intersection cutoff, real geometric confidence & adaptive horizon with fade-out. |

---

## 6. Key Assumptions & Detailed Limitations

1. **Flat Ground-Plane Homography:** Dynamic vehicle pitch/roll under hard braking, speed bumps, or hilly terrain (`pitch` offset of even `±1.5°`) shifts far-field projections laterally and longitudinally. Adding IMU pitch compensation or dynamic vanishing-point pitch estimation would stabilize grades.
2. **Urban Marking Variability:** Non-standard painted hatching, bus-lane symbols, or temporary road-work cones adjacent to lane boundaries can survive `minAreaRect` filtering if their aspect ratio matches a dash. The residual inlier gate and divergence checks dampen single-frame spikes, though sustained parallel cones could mimic a lane edge.
3. **Wide Unstructured Intersections & Roundabouts:** When entering multi-leg intersections or circular aprons without clear lane paint, the road mask widens abruptly in all directions. The intersection cutoff reliably shortens the virtual overlay to prevent false projection across cross-traffic, trading lookahead distance for safety.
4. **Weather & Nighttime Generalization:** Development tests focused on `ClearNoon`. Wet asphalt reflections, heavy rain, fog, or low-light nighttime scenes degrade both Top-Hat contrast and Cityscapes-trained `SegFormer-B0` segmentation boundaries (since Cityscapes primarily contains daytime European driving scenes).
5. **Compute Bottleneck & Frame Rate:** On a single GPU concurrently running UE5 CARLA (`Town15`) and PyTorch `SegFormer-B0`, main-loop throughput averages roughly `~12–15 FPS`. Notice also that `synchronous_mode: true` with `fixed_delta_seconds: 0.05` ties simulation speed to loop rate rather than wall-clock time.
6. **Why a VLM Was Not Placed in the Real-Time Loop:** Vision-Language Models (e.g., 3B–7B parameter VLMs) typically operate at `1–4 FPS` with `250–800 ms` latency and lack sub-pixel spatial precision for polynomial coordinates or dense segmentation masks. A VLM would only fit as a low-frequency (`~0.5 Hz`) asynchronous **scene supervisor** tagging road context (e.g., `"construction zone"`, `"roundabout"`, `"faded markings"`) to adjust detector priors ahead of time.

---

## 7. Potential Next Steps & Production Roadmap

- **End-to-End Lane & Road Backbone:** Replace classical thresholding with a lightweight learned lane detector (e.g., `CLRNet`, `UFLD`, or multi-task `YOLOPv2` / `TwinLiteNet`) exported to **TensorRT FP16** for unified drivable-area + curved-lane inference at `40–60+ FPS`, including nighttime and wet-weather robustness.
- **Geometric Model Upgrade:** Migrate from 2nd-order polynomials ($x = ay^2 + by + c$) to **3rd-order polynomials** or **clothoid splines** parameterized by arc length to accurately represent S-curves, inflection points, and tight entry/exit spirals.
- **Quantitative Evaluation Harness:** Benchmark predicted lane polylines and road boundaries against CARLA OpenDRIVE ground-truth waypoints (`map.get_waypoint()`) strictly *inside an offline evaluation script* (never inside inference) to report lateral RMSE (m), mode-switch latency (frames), curvature error, and F1/IoU across `ClearNoon`, `WetNoon`, `HardRainNoon`, and `Sunset`.
- **Sensor Fusion & Ego-Motion Compensation:** Incorporate wheel-odometry/IMU yaw-rate and pitch ($\dot{\psi}, v_x, \theta$) into a true **Constant-Turn-Rate-and-Velocity (CTRV) Extended Kalman Filter** so tracked virtual curves remain temporally coherent during rapid turns and temporary full visual occlusions (e.g., lead vehicles blocking the road).
