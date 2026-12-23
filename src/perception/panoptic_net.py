import os
import urllib.request
from typing import Optional, Tuple
import cv2
import numpy as np
import torch  # Import before onnxruntime so bundled CUDA/cuDNN .so symbols load globally
import onnxruntime as ort


class PanopticPerception:
    """
    Optimized synchronous YOLOPv2 perception engine via ONNX Runtime (TensorRT FP16 / CUDA).
    Performs mask morphology and hole-filling at low resolution before upsampling.
    """

    DEFAULT_URL = (
        "https://github.com/Kazuhito00/YOLOPv2-ONNX-Sample/releases/download/v0.0.0/YOLOPv2.onnx"
    )

    def __init__(
        self,
        weights_path: str = "weights/YOLOPv2.onnx",
        input_width: int = 640,
        input_height: int = 384,
        da_thresh: float = 0.45,
        ll_thresh: float = 0.22,
        da_prob_ema: float = 0.65,
    ):
        if weights_path.endswith(".pt"):
            weights_path = os.path.join(os.path.dirname(weights_path) or "weights", "YOLOPv2.onnx")

        self.weights_path = weights_path
        self.in_w = int(input_width)
        self.in_h = int(input_height)
        self.da_thresh = float(da_thresh)
        self.ll_thresh = float(ll_thresh)
        self.da_prob_ema = float(np.clip(da_prob_ema, 0.1, 1.0))

        self._ensure_weights()

        if hasattr(ort, "preload_dlls"):
            try:
                ort.preload_dlls()
            except Exception:
                pass

        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        available = ort.get_available_providers()
        providers = []
        if "TensorrtExecutionProvider" in available:
            trt_cache = os.path.join(os.path.dirname(self.weights_path) or "weights", "trt_cache")
            os.makedirs(trt_cache, exist_ok=True)
            providers.append(
                (
                    "TensorrtExecutionProvider",
                    {
                        "trt_fp16_enable": True,
                        "trt_engine_cache_enable": True,
                        "trt_engine_cache_path": trt_cache,
                    },
                )
            )
        if "CUDAExecutionProvider" in available:
            providers.append(
                (
                    "CUDAExecutionProvider",
                    {
                        "cudnn_conv_algo_search": "HEURISTIC",
                        "do_copy_in_default_stream": True,
                    },
                )
            )
        providers.append("CPUExecutionProvider")

        print(f"[PanopticPerception] Loading {self.weights_path} with ONNX Runtime...")
        self.session = ort.InferenceSession(
            self.weights_path, sess_options=sess_opts, providers=providers
        )
        print(f"[PanopticPerception] Active providers: {self.session.get_providers()}")

        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        self.input_dtype = np.float16 if "float16" in inp.type else np.float32
        if len(inp.shape) == 4 and isinstance(inp.shape[2], int) and isinstance(inp.shape[3], int):
            self.in_h, self.in_w = int(inp.shape[2]), int(inp.shape[3])

        self.seg_name, self.ll_name = self._discover_output_names()
        self.active_output_names = [self.seg_name, self.ll_name]
        print(f"[PanopticPerception] Bound outputs -> seg: '{self.seg_name}', ll: '{self.ll_name}'")

        self._da_prob_state: Optional[np.ndarray] = None
        self._da_close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        self._ll_close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

    def _ensure_weights(self) -> None:
        if os.path.isfile(self.weights_path):
            return
        os.makedirs(os.path.dirname(self.weights_path) or ".", exist_ok=True)
        print(f"[PanopticPerception] Downloading YOLOPv2 ONNX weights to {self.weights_path}...")
        tmp_path = self.weights_path + ".tmp"
        urllib.request.urlretrieve(self.DEFAULT_URL, tmp_path)
        os.replace(tmp_path, self.weights_path)

    def _discover_output_names(self) -> Tuple[str, str]:
        output_meta = self.session.get_outputs()
        all_names = [m.name for m in output_meta]
        dummy = np.zeros((1, 3, self.in_h, self.in_w), dtype=self.input_dtype)
        warmup_outputs = self.session.run(all_names, {self.input_name: dummy})

        four_d = [
            (meta.name, arr)
            for meta, arr in zip(output_meta, warmup_outputs)
            if isinstance(arr, np.ndarray)
            and arr.ndim == 4
            and arr.shape[2] >= 64
            and arr.shape[3] >= 64
        ]

        seg_name, ll_name = None, None
        for name, _ in four_d:
            low = name.lower()
            if seg_name is None and any(k in low for k in ("seg", "da", "drive")):
                seg_name = name
            elif ll_name is None and any(k in low for k in ("ll", "lane")):
                ll_name = name

        if seg_name is None or ll_name is None:
            for name, arr in four_d:
                if arr.shape[1] == 2 and seg_name is None and name != ll_name:
                    seg_name = name
                elif arr.shape[1] == 1 and ll_name is None and name != seg_name:
                    ll_name = name

        if (seg_name is None or ll_name is None) and len(four_d) >= 2:
            seg_name, ll_name = four_d[-2][0], four_d[-1][0]

        if seg_name is None or ll_name is None:
            summary = [
                (m.name, type(a).__name__, getattr(a, "shape", None))
                for m, a in zip(output_meta, warmup_outputs)
            ]
            raise RuntimeError(f"Could not identify seg/lane outputs from YOLOPv2 ONNX: {summary}")

        return seg_name, ll_name

    def _letterbox(self, frame_bgr: np.ndarray) -> Tuple[np.ndarray, int, int, int, int]:
        orig_h, orig_w = frame_bgr.shape[:2]
        scale = min(self.in_w / float(orig_w), self.in_h / float(orig_h))
        new_w = int(round(orig_w * scale))
        new_h = int(round(orig_h * scale))

        resized = cv2.resize(frame_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        pad_w = self.in_w - new_w
        pad_h = self.in_h - new_h
        pad_left = pad_w // 2
        pad_right = pad_w - pad_left
        pad_top = pad_h // 2
        pad_bot = pad_h - pad_top

        padded = cv2.copyMakeBorder(
            resized, pad_top, pad_bot, pad_left, pad_right,
            cv2.BORDER_CONSTANT, value=(114, 114, 114),
        )
        return padded, pad_top, pad_bot, pad_left, pad_right

    @staticmethod
    def _to_prob_map(arr_chw: np.ndarray) -> np.ndarray:
        """Fast foreground probability conversion; avoids 2-channel exp/sum overhead."""
        arr_chw = arr_chw.astype(np.float32, copy=False)
        if arr_chw.shape[0] == 2:
            diff = np.clip(arr_chw[1] - arr_chw[0], -20.0, 20.0)
            return 1.0 / (1.0 + np.exp(-diff))
        if arr_chw.shape[0] > 2:
            shifted = arr_chw - np.max(arr_chw, axis=0, keepdims=True)
            exp_a = np.exp(shifted)
            return exp_a[1] / np.sum(exp_a, axis=0)
        ch = arr_chw[0]
        if float(ch.min()) < -1e-3 or float(ch.max()) > 1.001:
            return 1.0 / (1.0 + np.exp(-np.clip(ch, -20.0, 20.0)))
        return ch

    def _crop_letterbox(
        self, arr_4d: np.ndarray, pad_t: int, pad_b: int, pad_l: int, pad_r: int
    ) -> np.ndarray:
        _, _, out_h, out_w = arr_4d.shape
        t = int(round(pad_t * out_h / self.in_h))
        b = out_h - int(round(pad_b * out_h / self.in_h))
        l = int(round(pad_l * out_w / self.in_w))
        r = out_w - int(round(pad_r * out_w / self.in_w))
        return arr_4d[0, :, t:b, l:r]

    @staticmethod
    def _fill_internal_holes(mask: np.ndarray, min_area: float = 160.0) -> np.ndarray:
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return mask
        filled = np.zeros_like(mask)
        for cnt in contours:
            if cv2.contourArea(cnt) >= min_area:
                cv2.drawContours(filled, [cnt], -1, 255, thickness=cv2.FILLED)
        return filled

    def predict(self, frame_bgr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        orig_h, orig_w = frame_bgr.shape[:2]
        padded_bgr, pad_t, pad_b, pad_l, pad_r = self._letterbox(frame_bgr)
        rgb = cv2.cvtColor(padded_bgr, cv2.COLOR_BGR2RGB)

        inp_tensor = (
            np.transpose(rgb, (2, 0, 1))[None, ...].astype(self.input_dtype)
            * self.input_dtype(1.0 / 255.0)
        )
        seg_raw, ll_raw = self.session.run(self.active_output_names, {self.input_name: inp_tensor})

        da_prob_np = self._to_prob_map(self._crop_letterbox(seg_raw, pad_t, pad_b, pad_l, pad_r))
        ll_prob_np = self._to_prob_map(self._crop_letterbox(ll_raw, pad_t, pad_b, pad_l, pad_r))

        if self._da_prob_state is None or self._da_prob_state.shape != da_prob_np.shape:
            self._da_prob_state = da_prob_np
        else:
            self._da_prob_state = (
                self.da_prob_ema * da_prob_np + (1.0 - self.da_prob_ema) * self._da_prob_state
            )

        # Morphology + hole-fill at 320x180 (16x fewer pixels than 1280x720)
        da_small = cv2.resize(self._da_prob_state, (320, 180), interpolation=cv2.INTER_AREA)
        road_small = (da_small >= self.da_thresh).astype(np.uint8) * 255
        road_small = cv2.morphologyEx(road_small, cv2.MORPH_CLOSE, self._da_close_k)
        road_small = self._fill_internal_holes(road_small, min_area=160.0)
        road_mask = (
            cv2.resize(road_small, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR) > 127
        ).astype(np.uint8) * 255

        # Clean lane mask at native model resolution (~640x360), then fast nearest upsample
        lane_small = (ll_prob_np >= self.ll_thresh).astype(np.uint8) * 255
        lane_small = cv2.morphologyEx(lane_small, cv2.MORPH_CLOSE, self._ll_close_k)
        lane_mask = cv2.resize(lane_small, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)
        return road_mask, lane_mask
