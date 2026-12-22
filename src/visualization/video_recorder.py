from pathlib import Path
from typing import Optional, Tuple
import cv2
import numpy as np


class VideoRecorder:
    """Records output frames to an MP4 file and saves PNG snapshots on demand."""

    def __init__(self, output_path: Optional[str], frame_size: Tuple[int, int], fps: float = 20.0):
        self.writer: Optional[cv2.VideoWriter] = None
        if output_path:
            path = Path(output_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            self.writer = cv2.VideoWriter(str(path), fourcc, fps, frame_size)
            print(f"[Recorder] Recording MP4 to: {path.resolve()}")

    def write(self, frame: np.ndarray) -> None:
        if self.writer is not None:
            self.writer.write(frame)

    def save_snapshot(self, frame: np.ndarray, frame_id: int, mode: str) -> Path:
        out_dir = Path("outputs/frames")
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / f"frame_{frame_id}_{mode.lower()}.png"
        cv2.imwrite(str(path), frame)
        print(f"[Recorder] Saved snapshot: {path}")
        return path

    def close(self) -> None:
        if self.writer is not None:
            self.writer.release()
            self.writer = None
            print("[Recorder] Video saved and closed.")