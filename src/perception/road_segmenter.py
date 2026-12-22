import threading
from typing import Optional
import cv2
import numpy as np
import torch
from transformers import SegformerForSemanticSegmentation


class RoadSegmenter:
    """Asynchronous GPU-normalized Cityscapes SegFormer-B0 with temporal probability smoothing."""

    ROAD_CLASS_ID = 0  # Cityscapes class 0 = road

    def __init__(self, input_width: int = 384, input_height: int = 216, prob_ema: float = 0.55):
        self.input_size = (input_width, input_height)
        self.prob_ema = float(np.clip(prob_ema, 0.1, 1.0))
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.use_fp16 = self.device.type == "cuda"

        model_name = "nvidia/segformer-b1-finetuned-cityscapes-1024-1024"
        print(f"[RoadSegmenter] Loading {model_name} on {self.device}...")
        self.model = SegformerForSemanticSegmentation.from_pretrained(model_name).to(self.device)
        self.model.eval()
        if self.use_fp16:
            self.model.half()

        dtype = torch.float16 if self.use_fp16 else torch.float32
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=self.device, dtype=dtype).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=self.device, dtype=dtype).view(1, 3, 1, 1)

        self._prob_state: Optional[np.ndarray] = None
        self._close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))

        self._lock = threading.Lock()
        self._latest_frame: Optional[np.ndarray] = None
        self._latest_mask: Optional[np.ndarray] = None
        self._new_frame_event = threading.Event()
        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._worker_loop, daemon=True)
        self._thread.start()

    @torch.inference_mode()
    def _infer(self, frame_bgr: np.ndarray) -> np.ndarray:
        orig_h, orig_w = frame_bgr.shape[:2]
        resized_rgb = cv2.cvtColor(cv2.resize(frame_bgr, self.input_size), cv2.COLOR_BGR2RGB)

        tensor = torch.from_numpy(resized_rgb).to(self.device, non_blocking=True)
        tensor = tensor.permute(2, 0, 1).unsqueeze(0).to(self.mean.dtype) / 255.0
        tensor = (tensor - self.mean) / self.std

        logits = self.model(pixel_values=tensor).logits
        road_prob_small = torch.softmax(logits.float(), dim=1)[0, self.ROAD_CLASS_ID].cpu().numpy()

        # Temporal EMA on probability map (at low logit resolution = near-zero overhead)
        if self._prob_state is None or self._prob_state.shape != road_prob_small.shape:
            self._prob_state = road_prob_small
        else:
            self._prob_state = (
                self.prob_ema * road_prob_small + (1.0 - self.prob_ema) * self._prob_state
            )

        # Upsample smoothed probabilities BEFORE thresholding to keep edges crisp
        road_prob_up = cv2.resize(self._prob_state, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
        road_mask = (road_prob_up > 0.5).astype(np.uint8) * 255
        return cv2.morphologyEx(road_mask, cv2.MORPH_CLOSE, self._close_kernel)

    def _worker_loop(self) -> None:
        while not self._stop_event.is_set():
            if not self._new_frame_event.wait(timeout=0.1):
                continue
            self._new_frame_event.clear()

            with self._lock:
                frame = self._latest_frame
            if frame is None:
                continue

            mask = self._infer(frame)
            with self._lock:
                self._latest_mask = mask

    def submit_and_get_mask(self, frame_bgr: np.ndarray) -> np.ndarray:
        with self._lock:
            self._latest_frame = frame_bgr
            mask = self._latest_mask

        self._new_frame_event.set()
        if mask is None:
            mask = self._infer(frame_bgr)
            with self._lock:
                self._latest_mask = mask
        return mask

    def close(self) -> None:
        self._stop_event.set()
        self._new_frame_event.set()
        self._thread.join(timeout=2.0)
