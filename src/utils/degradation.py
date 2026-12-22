import cv2
import numpy as np


def simulate_faded_lanes(frame_bgr: np.ndarray, road_mask: np.ndarray) -> np.ndarray:
    """Erase lane markings inside the drivable road mask to simulate an unmarked/faded road."""
    # Erode road mask so curbs and road boundaries stay untouched
    erode_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
    inner_road = cv2.erode(road_mask, erode_kernel, iterations=1)

    # Detect bright lane-marking pixels inside the inner road region
    hls = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HLS)
    l_chan = hls[:, :, 1]
    tophat_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (35, 5))
    tophat = cv2.morphologyEx(l_chan, cv2.MORPH_TOPHAT, tophat_kernel)

    marking_mask = ((tophat >= 18) & (inner_road > 127)).astype(np.uint8) * 255
    dilate_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    marking_mask = cv2.dilate(marking_mask, dilate_kernel, iterations=1)

    # Replace marking pixels with local blurred asphalt texture
    blurred_road = cv2.GaussianBlur(frame_bgr, (51, 51), 0)
    degraded = frame_bgr.copy()
    degraded[marking_mask > 0] = blurred_road[marking_mask > 0]
    return degraded