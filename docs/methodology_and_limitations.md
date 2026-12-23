# Methodology, Mathematical Formulation & Limitations

This document details the technical design, mathematical models, engineering trade-offs, and real-world deployment path for the **Curved Lane Detection & Virtual Lane Rendering** pipeline.

---

## 1. Design Philosophy

Although developed and tested in **CARLA 1.0**, every architectural choice targets deployment on real road vehicles using standard production sensors:

1. **Zero Ground-Truth or HD-Map Reliance:** The pipeline never queries simulator waypoints or map databases. It uses only a front monocular camera, camera calibration parameters, a 6-DOF IMU (yaw rate), and vehicle speed (standard on automotive CAN buses).
2. **Hybrid Learned + Geometric Perception:** Pure classical edge/color detectors fail under real-world lighting variations (tree shadows, glare, faded asphalt), while pure end-to-end neural lane regressors can output geometrically inconsistent widths. Combining a real-world-trained panoptic CNN (`YOLOPv2` on BDD100K) with metric Bird's-Eye View (BEV) polynomial fitting delivers both visual resilience and interpretable geometry.
3. **Why IMU + Speed Instead of Raw GPS?** Raw GNSS only measures past and current global position and degrades in urban canyons or tunnels; it cannot predict upcoming curves without an HD map. By contrast, IMU yaw rate and wheel speed directly measure instantaneous turning curvature and frame-to-frame ego displacement, stabilizing perception through sharp turns, occlusions, and unmarked intersections.

---

## 2. Perception & Metric BEV Geometry

### 2.1 Analytic Pinhole IPM (`src/perception/ipm.py`)
Rather than hand-tuning perspective trapezoid pixels per vehicle, the Perspective-to-BEV homography is derived directly from camera intrinsics (image size $W \times H$, horizontal field of view $\theta_h$) and mounting extrinsics (height $h$, downward pitch $\phi$).

For a flat ground point at forward distance $d$ and lateral offset $x_m$ (`+` right, `-` left):

$$
f = \frac{W / 2}{\tan(\theta_h / 2)}, \qquad c_x = \frac{W}{2}, \qquad c_y = \frac{H}{2}
$$

$$
z_c = d \cos\phi + h \sin\phi, \qquad y_c = -d \sin\phi + h \cos\phi
$$

$$
u = c_x + f \frac{x_m}{z_c}, \qquad v = c_y + f \frac{y_c}{z_c}
$$

Projecting four ground-plane reference points over a wide **20 m lateral × 26 m forward** window ($d \in [2, 28]\text{ m}$, $x_m \in [-10, +10]\text{ m}$) onto a `400×360` BEV canvas yields true metric scales ($\Delta x = 0.050\text{ m/px}$, $\Delta y \approx 0.072\text{ m/px}$). The `20 m` width keeps tight urban bends inside the frame while `400×360` cuts warping overhead by `4×` compared to full-resolution BEV.

### 2.2 Single-Pass Panoptic Perception (`src/perception/panoptic_net.py`)
`YOLOPv2` runs synchronously in a single GPU pass via **ONNX Runtime** (`TensorRT FP16` with engine caching when available, otherwise `CUDA`), outputting aligned **drivable-area** and **lane-line** masks simultaneously:

- **Selective Output Binding:** Binds only the segmentation heads (`seg`, `ll`), skipping unused object-detection copies every frame.
- **Temporally Smoothed & Hole-Filled Road Mask:** Converts 2-channel road logits $(z_0, z_1)$ using the exact logistic identity:

$$
P_{\mathrm{road}} = \frac{1}{1 + \exp(-(z_1 - z_0))}
$$

A temporal exponential moving average ($P_t = \alpha P_t^{\mathrm{raw}} + (1 - \alpha) P_{t-1}$) stabilizes curb boundaries under shadows, and low-resolution contour hole-filling removes internal mask cutouts caused by unfamiliar intersection markings (such as cross-hatched yellow box junctions).

### 2.3 Vectorized BEV Extraction & Distance-Weighted Ridge Fitting (`src/perception/lane_detector.py`)
After warping both masks into BEV:
- **Non-Lane Marking Suppression:** Filters out multi-stripe yellow box junctions (common across Europe, the UK, and Asia), horizontal stop bars, and tiny noise specks using vectorized operations.
- **Centerline Collapse & Metric Ridge Fit:** Thick segmentation ribbons are collapsed to one centroid per longitudinal bin in $O(N)$ using `np.bincount`. Each lane is modeled as a quadratic $x_m(d) = a_m d^2 + b_m d + c_m$ fitted via 2-pass outlier-rejected, normalized distance-weighted Ridge regression:

$$
\hat{\beta} = (A^\top W A + \Lambda)^{-1} A^\top W x_m
$$

$$
W = \mathrm{diag}\left(\frac{\exp(-d_i / \tau)}{\sum_j \exp(-d_j / \tau)}\right), \qquad \Lambda = \mathrm{diag}(\lambda_a, \lambda_b, 0)
$$

Normalizing $W$ keeps regularization invariant to pixel density, while calibrating $\lambda_a$ to the span leverage preserves tight curves down to $R_{\min} = 12\text{ m}$ while damping noise on short fragments. Instantaneous bumper radius of curvature is computed analytically:

$$
R_c = \frac{(1 + b_m^2)^{3/2}}{\lvert 2 a_m \rvert}
$$

---

## 3. Sensor Fusion, Three-State Tracking & Adaptive Horizon

### 3.1 IMU Ego-Motion Search Warping
Between frames separated by $\Delta t$, vehicle speed $v$ and yaw rate $\omega_z$ define forward travel $\Delta s = v \Delta t$ and heading change $\Delta \psi = \omega_z \Delta t$. Prior lane polynomials are transformed into the current vehicle frame before pixel search so tracking bands swing *with* the vehicle through sharp turns:

$$
d' = (d - \Delta s)\cos(\Delta\psi) + x_m \sin(\Delta\psi)
$$

$$
x_m' = -(d - \Delta s)\sin(\Delta\psi) + x_m \cos(\Delta\psi)
$$

### 3.2 Three-State Logic & Kinematic Curvature Fusion (`src/tracking/virtual_lane_gen.py`)
1. **`MARKED`:** Both lane fits pass ego-corridor bounds, lane-width sanity, and pairwise parallelism checks. Curvature is coupled across both edges, and the rolling lane width updates only when parallelism is high.
2. **`PARTIAL`:** If one line is occluded or diverges (e.g., at a turn pocket), the surviving lane is offset along its **metric unit normal** strictly within its observed forward range:

$$
\mathbf{n}(d) = \frac{(-x_m'(d),\; 1)}{\sqrt{1 + x_m'(d)^2}}, \qquad (d_{\mathrm{off}}, x_{\mathrm{off}}) = (d, x_m) \pm W_{\mathrm{lane}} \mathbf{n}(d)
$$

An intersection curb-flare guard damps sudden right-edge flares when the IMU confirms straight driving.

3. **`VIRTUAL`:** When no paint is reliable, the tracker scans the drivable-area mask bottom-to-top, stops before abrupt width expansions at perpendicular intersections, and fits either centerline curvature (narrow roads) or a sticky cleanest curb edge (wide multi-lane roads) anchored to vehicle center.

When moving ($v > 2.0\text{ m/s}$), a kinematic curvature prior from the IMU is blended inversely with vision confidence in `PARTIAL` and `VIRTUAL` modes (leaving dual-line `MARKED` vision free to anticipate upcoming curves ahead of current steering):

$$
a_{\mathrm{imu}} = \mathrm{clip}\left(\frac{\omega_z}{2 v},\; -a_{\max},\; +a_{\max}\right)
$$

$$
a_{\mathrm{fused}} = (1 - w_{\mathrm{imu}}) a_{\mathrm{vis}} + w_{\mathrm{imu}} a_{\mathrm{imu}}
$$

- **Stationary Red-Light Freeze:** When $v < 0.35\text{ m/s}$ and $\lvert \omega_z \rvert < 0.03\text{ rad/s}$, state and mode are held constant to eliminate parked jitter.
- **Confidence-Adaptive Lookahead Horizon:** Target display distance scales with observed forward support and geometric confidence (retracting quickly on uncertainty, extending calmly on recovery), and `OverlayRenderer` tapers the far end smoothly via a linear fade-out while clipping the unwarped corridor to `road_mask`.

---

## 4. Iterative Design Evolution

| Stage | Key Limitation Observed | Architectural Upgrade |
| :--- | :--- | :--- |
| **Classical Color/Top-Hat BEV** | Shadow dropouts, false triggers on sunlit foliage slits, narrow BEV cropping tight bends. | Analytic `20 m × 26 m` pinhole IPM + drivable-road spatial gating. |
| **SegFormer-B0 + Classical CV** | Shadow/slit whack-a-mole; async background mask lag during rapid turns; far-field oscillation. | Confidence-adaptive horizon, distance-weighted Ridge fitting, metric normal `PARTIAL` mode. |
| **YOLOPv2 ONNX + IMU Fusion (Final)** | Initial TorchScript deprecation & CPU bottleneck; box-junction mask holes; open-intersection blindness. | ONNX Runtime GPU/TensorRT FP16, hole-filled drivable mask, IMU search warping + kinematic prior, red-light freeze, vectorized `400×360` BEV. |

---

## 5. Observed Edge Cases, Assumptions & Limitations

### Observed Edge Cases

| Real-World Edge Case | Observed Failure Behavior | Current Mitigation & Residual Behavior |
| :--- | :--- | :--- |
| **Harsh Building Shadows & Dappled Foliage** | Classical thresholding dropped shadowed solid paint and false-triggered on bright sunlit asphalt slits between tree fronds. | Resolved by single-pass `YOLOPv2` panoptic segmentation; under extreme contrast transitions, dashed-line recall can briefly dip into `PARTIAL` mode before recovering. |
| **Cross-Hatched Yellow Box Junctions** | Unfamiliar regional intersection markings punched internal holes in the drivable-area mask and triggered false lane segments. | Mitigated via `RETR_EXTERNAL` internal road-mask hole filling and multi-run yellow row suppression in BEV. |
| **Open Unmarked Intersections & Turning Aprons** | Curb geometry disappears mid-junction, while corner curb flares can pull a single-line fit sideways during straight traversal. | Handled via wide-intersection width cutoff, a straight-driving curb-flare guard, and IMU kinematic curvature fusion (`v > 2.0 m/s`). Residual limit: turning from a dead stop keeps the virtual horizon short (`~6 m`) until speed builds. |
| **Stationary Stops at Traffic Lights** | Minor frame-to-frame mask jitter while parked caused curvature oscillation and `PARTIAL` / `VIRTUAL` mode flicker. | Eliminated via a stationary state freeze (`v < 0.35 m/s` and yaw rate `< 0.03 rad/s`). |
| **Turn Pockets & Diverging Split Lanes** | One lane boundary hooks into a turn pocket while the other continues straight, distorting lane width and center offset. | Pairwise curvature/heading parallelism checks reject the diverging branch into `PARTIAL` mode, and rolling lane-width updates pause unless parallelism is high. |
| **Lead-Vehicle & Roadside Occlusion** | Close traffic temporarily hides lane markings and road edges ahead, shortening reliable lookahead. | The confidence-adaptive horizon retracts smoothly to the supported range and clips overlays to the drivable mask; heavy occlusion falls back to `PARTIAL` or `VIRTUAL` tracking. |

### Key Assumptions & Residual Limitations

1. **Planar Local Road Surface:** The static pinhole homography assumes flat road geometry over `2–28 m`. Steep hills, banked curves, or heavy braking pitch transients introduce far-field projection drift until compensated by live IMU pitch/roll.
2. **Weather & Nighttime Generalization:** Pretrained BDD100K weights generalize well to daytime urban and suburban roads, but severe rain reflections, dense fog, or nighttime headlamp glare can reduce mask recall without weather-augmented fine-tuning.
3. **2nd-Order Curve Geometry:** Quadratic polynomials accurately model single curves over `6–26 m` but cannot represent S-curve inflection points as faithfully as cubic or clothoid splines.

---

## 6. Future Work & Real-World Validation Roadmap

- **Real-World Dataset & Dashcam Evaluation:** Benchmark the perception and tracking pipeline offline on real-world driving datasets (BDD100K, CULane, TuSimple, KITTI) and uncalibrated/calibrated dashcam recordings across rain, night, construction zones, and faded rural roads.
- **Embedded Edge & HIL Benchmarking:** Export `YOLOPv2` (or `TwinLiteNet+` / `CLRNet`) to native **TensorRT FP16/INT8** on automotive edge hardware (e.g., NVIDIA Jetson Orin/Xavier) and validate end-to-end latency in a Hardware-in-the-Loop (HIL) loop.
- **Physical Vehicle & Closed-Track Testing:** Deploy on an instrumented test vehicle using a calibrated front monocular camera fused with real CAN-bus wheel speed and 6-DOF IMU telemetry to evaluate robustness against real camera vibration, suspension pitch, sun glare, and non-planar road grades.
- **Dynamic Pitch Compensation & Clothoid Splines:** Feed live IMU pitch/roll estimates into dynamic homography updates, upgrade 2nd-order polynomials to 3rd-order / clothoid splines for S-curves, and replace EMA smoothing with a full Constant-Turn-Rate-and-Velocity (CTRV) Extended Kalman Filter.
- **Offline Ground-Truth Metrics Harness:** Add a separate offline evaluation suite reporting lateral RMSE (m), curvature error, mode-transition latency, and drivable-area IoU across standardized weather and road profiles.
