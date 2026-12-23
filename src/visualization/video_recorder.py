import os
import queue
import threading
from typing import Optional, Tuple
import cv2
import numpy as np


class VideoRecorder:
    """Asynchronous MP4 recorder + PNG snapshot exporter so video encoding never blocks inference."""

    def __init__(self, output_path: Optional[str], frame_size: Tuple[int, int], fps: float = 20.0):
        self.output_path = output_path
        self.writer: Optional[cv2.VideoWriter] = None
        self._queue: Optional[queue.Queue] = None
        self._thread: Optional[threading.Thread] = None

        if output_path:
            os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            self.writer = cv2.VideoWriter(output_path, fourcc, fps, frame_size)
            self._queue = queue.Queue(maxsize=32)
            self._thread = threading.Thread(target=self._writer_loop, daemon=True)
            self._thread.start()
            print(f"[Recorder] Recording MP4 asynchronously to: {os.path.abspath(output_path)}")

    def _writer_loop(self) -> None:
        assert self._queue is not None and self.writer is not None
        while True:
            frame = self._queue.get()
            if frame is None:
                break
            self.writer.write(frame)

    def write(self, frame: np.ndarray) -> None:
        if self._queue is not None:
            self._queue.put(frame)

    @staticmethod
    def save_snapshot(frame: np.ndarray, frame_id: int, mode: str) -> str:
        os.makedirs("outputs/frames", exist_ok=True)
        path = f"outputs/frames/frame_{frame_id}_{mode.lower()}.png"
        cv2.imwrite(path, frame)
        print(f"[Recorder] Snapshot saved: {path}")
        return path

    def close(self) -> None:
        if self._queue is not None and self._thread is not None:
            self._queue.put(None)
            self._thread.join(timeout=5.0)
        if self.writer is not None:
            self.writer.release()
            self.writer = None
            print("[Recorder] Video saved and closed.")
