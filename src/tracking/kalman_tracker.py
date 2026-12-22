from typing import Optional
import cv2
import numpy as np


class PolynomialKalmanFilter:
    """Kalman Filter with innovation gating and EMA post-smoothing for jitter-free curves."""

    def __init__(
        self,
        process_noise: float = 0.05,
        measurement_noise: float = 0.60,
        max_x_jump_px: float = 35.0,
        bev_height: int = 720,
    ):
        self.kf = cv2.KalmanFilter(3, 3)
        self.kf.transitionMatrix = np.eye(3, dtype=np.float32)
        self.kf.measurementMatrix = np.eye(3, dtype=np.float32)

        q_scale = np.array([5e-6, 5e-3, 15.0], dtype=np.float32) * process_noise
        r_scale = np.array([2e-6, 2e-3, 25.0], dtype=np.float32) * measurement_noise
        self.kf.processNoiseCov = np.diag(q_scale)
        self.kf.measurementNoiseCov = np.diag(r_scale)
        self.kf.errorCovPost = np.eye(3, dtype=np.float32)

        self.max_x_jump_px = max_x_jump_px
        self.y_eval = bev_height - 1
        self.initialized = False
        self.missed_frames = 0
        self.ema_state: Optional[np.ndarray] = None

    def update(self, measurement: Optional[np.ndarray]) -> Optional[np.ndarray]:
        """Predict next state; gate out sudden jumps; apply light EMA for butter-smooth rendering."""
        if measurement is not None:
            meas = np.asarray(measurement, dtype=np.float32).reshape(3, 1)

            if not self.initialized:
                self.kf.statePost = meas.copy()
                self.ema_state = meas.flatten().copy()
                self.initialized = True
                self.missed_frames = 0
                return self.ema_state.copy()

            predicted = self.kf.predict().flatten()

            # Innovation gate: reject physically impossible 1-frame lateral jumps
            pred_x_bot = np.polyval(predicted, self.y_eval)
            meas_x_bot = np.polyval(meas.flatten(), self.y_eval)
            if abs(meas_x_bot - pred_x_bot) > self.max_x_jump_px and self.missed_frames < 5:
                self.missed_frames += 1
                state = predicted
            else:
                self.missed_frames = 0
                state = self.kf.correct(meas).flatten()
        else:
            if not self.initialized:
                return None
            self.missed_frames += 1
            state = self.kf.predict().flatten()

        # Light EMA on top of Kalman state to remove micro-jitter
        alpha = 0.30
        self.ema_state = alpha * state + (1.0 - alpha) * self.ema_state
        return self.ema_state.copy()