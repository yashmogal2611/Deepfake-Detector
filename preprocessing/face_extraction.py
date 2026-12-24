"""
Standalone video → face crops using MTCNN (facenet-pytorch) with OpenCV Haar fallback.

Primary detector: **MTCNN**. If import or initialization fails, uses **OpenCV Haar Cascade**
(``haarcascade_frontalface_default.xml``).

Sample rate: one frame per second (configurable). Primary face = **largest** bounding box.
Crops include a configurable margin.

Dependencies::

    pip install opencv-python
    pip install facenet-pytorch   # optional; enables MTCNN when available

Not integrated with training/inference; safe to import or run as ``python -m preprocessing.face_extraction``.
"""

from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

try:
    from facenet_pytorch import MTCNN
except ImportError as e:  # pragma: no cover - optional dependency
    MTCNN = None  # type: ignore[misc, assignment]
    _MTCNN_IMPORT_ERROR = e
else:
    _MTCNN_IMPORT_ERROR = None

logger = logging.getLogger(__name__)


@dataclass
class FaceExtractionConfig:
    """Configuration for :func:`extract_faces_from_video`."""

    output_dir: Path
    sample_fps: float = 1.0
    margin: float = 0.25
    min_face_size: int = 40
    image_size: int = 160
    save_format: str = "png"
    device: Optional[str] = None


def _iter_frames_at_fps(
    video_path: Path, sample_fps: float
) -> Iterator[Tuple[int, np.ndarray]]:
    """Yield (frame_index, bgr_frame) at approximately ``sample_fps`` frames per second."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")

    native_fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    if native_fps <= 0:
        native_fps = 30.0

    frame_idx = 0
    next_sample_time = 0.0
    dt = 1.0 / max(sample_fps, 1e-6)

    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        t = frame_idx / native_fps
        if t + 1e-6 >= next_sample_time:
            yield frame_idx, frame
            next_sample_time += dt
        frame_idx += 1

    cap.release()


def _to_numpy(x: Optional[object]) -> Optional[np.ndarray]:
    if x is None:
        return None
    if hasattr(x, "detach"):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def _largest_xyxy_box(boxes: np.ndarray) -> Optional[np.ndarray]:
    """Pick the box with largest area; boxes are (N, 4) as x1, y1, x2, y2."""
    if boxes is None or len(boxes) == 0:
        return None
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    return boxes[int(np.argmax(areas))]


def _haar_rects_to_xyxy(faces: np.ndarray) -> np.ndarray:
    """Convert Nx4 (x, y, w, h) from detectMultiScale to (N, 4) x1,y1,x2,y2."""
    if len(faces) == 0:
        return np.zeros((0, 4), dtype=float)
    out = np.empty((len(faces), 4), dtype=float)
    out[:, 0] = faces[:, 0]
    out[:, 1] = faces[:, 1]
    out[:, 2] = faces[:, 0] + faces[:, 2]
    out[:, 3] = faces[:, 1] + faces[:, 3]
    return out


def _try_init_mtcnn(config: FaceExtractionConfig) -> Optional[Any]:
    """Return an MTCNN instance, or None if import or construction fails."""
    if MTCNN is None:
        return None
    try:
        import torch

        device = config.device or ("cuda" if torch.cuda.is_available() else "cpu")
        return MTCNN(
            image_size=config.image_size,
            margin=0,
            min_face_size=config.min_face_size,
            device=device,
        )
    except Exception as e:
        logger.warning(
            "MTCNN initialization failed; falling back to OpenCV Haar Cascade. %s",
            e,
        )
        return None


def _load_haar_frontal_face_cascade() -> cv2.CascadeClassifier:
    xml_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    cascade = cv2.CascadeClassifier(xml_path)
    if cascade.empty():
        raise RuntimeError(
            f"Failed to load OpenCV Haar cascade (empty classifier): {xml_path}"
        )
    return cascade


def _detect_primary_face_haar(
    bgr: np.ndarray,
    cascade: cv2.CascadeClassifier,
    min_face_size: int,
) -> Optional[np.ndarray]:
    """Return largest face box as x1,y1,x2,y2 (float ndarray), or None."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    faces = cascade.detectMultiScale(
        gray,
        scaleFactor=1.05,
        minNeighbors=3,
        minSize=(min_face_size, min_face_size),
    )
    if faces is None or len(faces) == 0:
        return None
    xyxy = _haar_rects_to_xyxy(np.asarray(faces))
    return _largest_xyxy_box(xyxy)


def _expand_box_with_margin(
    box: np.ndarray, width: int, height: int, margin: float
) -> Tuple[int, int, int, int]:
    x1, y1, x2, y2 = box.astype(float)
    w, h = x2 - x1, y2 - y1
    mx = w * margin
    my = h * margin
    x1 -= mx
    y1 -= my
    x2 += mx
    y2 += my
    x1 = max(0, int(np.floor(x1)))
    y1 = max(0, int(np.floor(y1)))
    x2 = min(width - 1, int(np.ceil(x2)))
    y2 = min(height - 1, int(np.ceil(y2)))
    if x2 <= x1 or y2 <= y1:
        return x1, y1, max(x1 + 1, x2), max(y1 + 1, y2)
    return x1, y1, x2, y2


def extract_faces_from_video(
    video_path: Path | str,
    config: FaceExtractionConfig,
) -> list[Path]:
    """
    Extract one frame per ``config.sample_fps`` seconds, detect primary face, crop with margin, save.

    Uses MTCNN when available; otherwise OpenCV Haar Cascade. Primary face is the largest box.

    Returns paths of written image files (skipped frames are omitted from the list).
    """
    video_path = Path(video_path)
    config.output_dir.mkdir(parents=True, exist_ok=True)

    mtcnn = _try_init_mtcnn(config)
    cascade: Optional[cv2.CascadeClassifier] = None

    if mtcnn is not None:
        print(
            "[preprocessing.face_extraction] Face detector: MTCNN (facenet-pytorch)",
            flush=True,
        )
    else:
        if MTCNN is None and _MTCNN_IMPORT_ERROR is not None:
            logger.warning(
                "facenet-pytorch MTCNN not importable; using OpenCV Haar Cascade. %s",
                _MTCNN_IMPORT_ERROR,
            )
        cascade = _load_haar_frontal_face_cascade()
        print(
            "[preprocessing.face_extraction] Face detector: OpenCV Haar Cascade (fallback)",
            flush=True,
        )

    saved: list[Path] = []
    stem = video_path.stem
    fmt = config.save_format.lower().lstrip(".")
    if fmt not in ("png", "jpg", "jpeg", "webp"):
        fmt = "png"

    for frame_idx, bgr in _iter_frames_at_fps(video_path, config.sample_fps):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb)
        h, w = rgb.shape[:2]

        primary: Optional[np.ndarray]
        if mtcnn is not None:
            boxes, _probs = mtcnn.detect(pil)
            boxes_np = _to_numpy(boxes)
            if boxes_np is None or len(boxes_np) == 0:
                continue
            primary = _largest_xyxy_box(boxes_np)
        else:
            assert cascade is not None
            primary = _detect_primary_face_haar(bgr, cascade, config.min_face_size)

        if primary is None:
            continue

        x1, y1, x2, y2 = _expand_box_with_margin(primary, w, h, config.margin)
        crop = pil.crop((x1, y1, x2, y2))

        out_name = f"{stem}_frame_{frame_idx:06d}.{fmt}"
        out_path = config.output_dir / out_name
        crop.save(out_path)
        saved.append(out_path)

    return saved


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Extract cropped faces from a video (MTCNN if available, else Haar; ~1 fps)."
    )
    p.add_argument("video", type=Path, help="Path to input video file.")
    p.add_argument(
        "-o",
        "--output-dir",
        type=Path,
        required=True,
        help="Directory to write face crops.",
    )
    p.add_argument(
        "--sample-fps",
        type=float,
        default=1.0,
        help="Frames per second to sample (default: 1).",
    )
    p.add_argument(
        "--margin",
        type=float,
        default=0.25,
        help="Extra margin around face box as a fraction of face width/height (default: 0.25).",
    )
    p.add_argument("--min-face-size", type=int, default=40, help="MTCNN min_face_size (default: 40).")
    p.add_argument(
        "--format",
        default="png",
        choices=("png", "jpg", "jpeg", "webp"),
        help="Output image format (default: png).",
    )
    p.add_argument("--device", default=None, help="torch device, e.g. cuda or cpu (default: auto).")
    return p


def main() -> None:
    args = _build_arg_parser().parse_args()
    cfg = FaceExtractionConfig(
        output_dir=args.output_dir,
        sample_fps=args.sample_fps,
        margin=args.margin,
        min_face_size=args.min_face_size,
        save_format=args.format,
        device=args.device,
    )
    paths = extract_faces_from_video(args.video, cfg)
    print(f"Saved {len(paths)} face crops to {cfg.output_dir}")


if __name__ == "__main__":
    main()
