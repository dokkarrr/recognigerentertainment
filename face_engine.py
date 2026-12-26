"""
face_engine.py — High-Speed Neural Face Detection (YuNet) + 512-D ArcFace ResNet-50 (w600k_r50)

Uses OpenCV YuNet for 5-point landmark face detection and InsightFace's
ArcFace ResNet-50 (`w600k_r50.onnx`, trained on WebFace600K) via ONNX Runtime
for state-of-the-art 512-D L2-normalized face embeddings (zero C++ build tools needed).

Advanced Features:
  - Standard InsightFace 112x112 5-point similarity alignment
  - Anatomical face geometry filter (rejects YuNet false positives before embedding)
  - Small-face ROI bicubic upscaling & landmark refinement (< 112px faces)
  - Quality scoring (detection confidence + face size + Laplacian sharpness)
  - TRUE batched ONNX inference (`embed_aligned_batch`) for super-fast indexing & TTA
  - Thread-local YuNet detectors for lock-free parallel alignment across worker threads
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
import os
import threading
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

log = logging.getLogger("entface.engine")

YUNET_FILENAME = "face_detection_yunet_2023mar.onnx"
ARCFACE_FILENAME = "w600k_r50.onnx"
EMBEDDING_DIM = 512

YUNET_URLS = [
    "https://huggingface.co/opencv/face_detection_yunet/resolve/main/face_detection_yunet_2023mar.onnx",
    "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
]
ARCFACE_URLS = [
    "https://huggingface.co/public-data/insightface/resolve/main/models/buffalo_l/w600k_r50.onnx",
    "https://huggingface.co/lithiumice/insightface/resolve/main/models/buffalo_l/w600k_r50.onnx",
]

# Standard InsightFace / ArcFace 112x112 5-point reference landmarks
_ARCFACE_DST = np.array(
    [
        [38.2946, 51.6963],  # left eye
        [73.5318, 51.5014],  # right eye
        [56.0252, 71.7366],  # nose tip
        [41.5493, 92.3655],  # left mouth corner
        [70.7299, 92.2041],  # right mouth corner
    ],
    dtype=np.float32,
)

UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)

_INIT_LOCK = threading.Lock()
_SHARED_ORT_SESSION: ort.InferenceSession | None = None
_SHARED_ORT_INPUT: str = ""
_SHARED_ORT_PROVIDER: str = "CPUExecutionProvider"
_YUNET_PATH_CACHE: Path | None = None


@dataclass
class DetectedFace:
    bbox: np.ndarray
    normed_embedding: np.ndarray
    det_score: float = 1.0
    sharpness: float = 100.0
    quality: float = 1.0


def _download_model(urls: list[str], dest: Path, min_bytes: int = 10_000) -> Path:
    if dest.exists() and dest.stat().st_size > min_bytes:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tmp")
    last_err: Exception | None = None
    for url in urls:
        try:
            log.info("Downloading %s from %s ...", dest.name, url)
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=240) as resp:
                data = resp.read()
            if len(data) < min_bytes:
                raise RuntimeError(f"Downloaded file too small ({len(data)} bytes)")
            tmp.write_bytes(data)
            os.replace(tmp, dest)
            log.info("Saved %s (%.2f MB)", dest.name, len(data) / 1024 / 1024)
            return dest
        except Exception as exc:
            last_err = exc
            tmp.unlink(missing_ok=True)
    raise RuntimeError(f"Failed to download {dest.name}: {last_err}")


def _get_shared_arcface_session(models_dir: Path) -> tuple[ort.InferenceSession, str, str]:
    global _SHARED_ORT_SESSION, _SHARED_ORT_INPUT, _SHARED_ORT_PROVIDER
    if _SHARED_ORT_SESSION is not None:
        return _SHARED_ORT_SESSION, _SHARED_ORT_INPUT, _SHARED_ORT_PROVIDER
    with _INIT_LOCK:
        if _SHARED_ORT_SESSION is not None:
            return _SHARED_ORT_SESSION, _SHARED_ORT_INPUT, _SHARED_ORT_PROVIDER
        arc_path = _download_model(ARCFACE_URLS, models_dir / ARCFACE_FILENAME, min_bytes=50_000_000)
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.intra_op_num_threads = max(1, os.cpu_count() or 4)
        opts.inter_op_num_threads = 2
        opts.log_severity_level = 3

        avail = ort.get_available_providers()
        preferred = [p for p in ("CUDAExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider") if p in avail]
        if not preferred:
            preferred = ["CPUExecutionProvider"]

        sess = ort.InferenceSession(str(arc_path), sess_options=opts, providers=preferred)
        _SHARED_ORT_SESSION = sess
        _SHARED_ORT_INPUT = sess.get_inputs()[0].name
        _SHARED_ORT_PROVIDER = sess.get_providers()[0]
        log.info("Loaded 512-D ArcFace ResNet-50 (%s) on %s", ARCFACE_FILENAME, _SHARED_ORT_PROVIDER)
        return _SHARED_ORT_SESSION, _SHARED_ORT_INPUT, _SHARED_ORT_PROVIDER


def _get_yunet_path(models_dir: Path) -> Path:
    global _YUNET_PATH_CACHE
    if _YUNET_PATH_CACHE is not None and _YUNET_PATH_CACHE.exists():
        return _YUNET_PATH_CACHE
    with _INIT_LOCK:
        _YUNET_PATH_CACHE = _download_model(YUNET_URLS, models_dir / YUNET_FILENAME, min_bytes=10_000)
        return _YUNET_PATH_CACHE


def _l2_normalize_batch(mat: np.ndarray) -> np.ndarray:
    arr = np.asarray(mat, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    return arr / norms


def _valid_face_geometry(yunet_row: np.ndarray) -> bool:
    """Reject anatomically impossible YuNet false-positive detections before embedding."""
    fw, fh = float(yunet_row[2]), float(yunet_row[3])
    if fw <= 0 or fh <= 0:
        return False
    aspect = fh / fw
    if aspect < 0.55 or aspect > 2.4:
        return False
    le_x, le_y = float(yunet_row[4]), float(yunet_row[5])
    re_x, re_y = float(yunet_row[6]), float(yunet_row[7])
    nose_y = float(yunet_row[9])
    ml_y, mr_y = float(yunet_row[11]), float(yunet_row[13])

    eye_dist = float(np.hypot(re_x - le_x, re_y - le_y))
    if eye_dist < fw * 0.12 or eye_dist > fw * 0.85:
        return False
    eye_y = 0.5 * (le_y + re_y)
    mouth_y = 0.5 * (ml_y + mr_y)
    if mouth_y <= eye_y + fh * 0.08:
        return False
    if nose_y < eye_y - fh * 0.10 or nose_y > mouth_y + fh * 0.10:
        return False
    return True


def _align_face_112(bgr: np.ndarray, yunet_row: np.ndarray) -> np.ndarray | None:
    """Warp BGR image to standard 112x112 ArcFace aligned crop using YuNet's 5 landmarks."""
    if not _valid_face_geometry(yunet_row):
        return None
    pts = np.array(
        [
            [yunet_row[4], yunet_row[5]],
            [yunet_row[6], yunet_row[7]],
            [yunet_row[8], yunet_row[9]],
            [yunet_row[10], yunet_row[11]],
            [yunet_row[12], yunet_row[13]],
        ],
        dtype=np.float32,
    )
    M, _ = cv2.estimateAffinePartial2D(pts, _ARCFACE_DST, method=cv2.RANSAC, ransacReprojThreshold=100.0)
    if M is None:
        return None
    return cv2.warpAffine(bgr, M, (112, 112), flags=cv2.INTER_CUBIC, borderValue=0.0)


def _face_sharpness(bgr: np.ndarray, box: tuple[int, int, int, int]) -> float:
    x, y, w, h = box
    h_img, w_img = bgr.shape[:2]
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(w_img, x + w), min(h_img, y + h)
    if x1 - x0 < 12 or y1 - y0 < 12:
        return 0.0
    crop = bgr[y0:y1, x0:x1]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (96, 96), interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


class FaceEngine:
    """YuNet 5-point face detector + batched 512-D ArcFace ResNet-50 (w600k_r50) recognizer."""

    backend_name = "arcface_r50"

    def __init__(
        self,
        models_dir: Path = Path("data/models"),
        score_threshold: float = 0.72,
        nms_threshold: float = 0.3,
        max_side: int = 1280,
    ):
        self.models_dir = Path(models_dir)
        self.score_threshold = score_threshold
        self.nms_threshold = nms_threshold
        self.max_side = max_side
        self._tls = threading.local()
        self._session: ort.InferenceSession | None = None
        self._input_name: str = ""
        self._provider: str = "CPUExecutionProvider"

    def ensure_loaded(self) -> None:
        _get_yunet_path(self.models_dir)
        if self._session is None:
            self._session, self._input_name, self._provider = _get_shared_arcface_session(self.models_dir)

    def _get_thread_detector(self) -> cv2.FaceDetectorYN:
        det = getattr(self._tls, "detector", None)
        if det is None:
            yunet_path = _get_yunet_path(self.models_dir)
            det = cv2.FaceDetectorYN.create(
                str(yunet_path), "", (320, 320), self.score_threshold, self.nms_threshold, 5000
            )
            self._tls.detector = det
        return det

    def _resize_for_detection(self, bgr: np.ndarray, max_side: int | None = None) -> tuple[np.ndarray, float]:
        limit = max_side or self.max_side
        h, w = bgr.shape[:2]
        longest = max(h, w)
        if longest <= limit:
            return bgr, 1.0
        scale = limit / float(longest)
        resized = cv2.resize(bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        return resized, scale

    def _refine_small_face_112(
        self,
        det: cv2.FaceDetectorYN,
        bgr: np.ndarray,
        box: tuple[int, int, int, int],
    ) -> np.ndarray | None:
        fx, fy, fw, fh = box
        h_img, w_img = bgr.shape[:2]
        pad_x, pad_y = int(fw * 0.65), int(fh * 0.65)
        x0, y0 = max(0, fx - pad_x), max(0, fy - pad_y)
        x1, y1 = min(w_img, fx + fw + pad_x), min(h_img, fy + fh + pad_y)
        if x1 - x0 < 20 or y1 - y0 < 20:
            return None
        roi = bgr[y0:y1, x0:x1]
        up_scale = min(3.5, 200.0 / float(max(1, min(fw, fh))))
        if up_scale <= 1.25:
            return None
        up_w, up_h = int(roi.shape[1] * up_scale), int(roi.shape[0] * up_scale)
        up_roi = cv2.resize(roi, (up_w, up_h), interpolation=cv2.INTER_CUBIC)
        det.setInputSize((up_w, up_h))
        _, sub_faces = det.detect(up_roi)
        if sub_faces is None or len(sub_faces) == 0:
            return None
        cx, cy = up_w * 0.5, up_h * 0.5
        best_row = min(
            sub_faces,
            key=lambda r: (
                float(np.hypot((r[0] + r[2] * 0.5) - cx, (r[1] + r[3] * 0.5) - cy)) / max(1.0, up_w)
                - float(r[14]) * 0.5
            ),
        )
        if float(best_row[14]) < 0.68:
            return None
        return _align_face_112(up_roi, best_row)

    def align_largest_face_112(self, bgr: np.ndarray) -> np.ndarray | None:
        """Fast thread-safe alignment of the largest valid face in a portrait (for bulk DB indexing)."""
        if bgr is None or bgr.size == 0:
            return None
        img, _scale = self._resize_for_detection(bgr, max_side=640)
        h, w = img.shape[:2]
        if h < 20 or w < 20:
            return None
        det = self._get_thread_detector()
        det.setInputSize((w, h))
        _, faces = det.detect(img)
        if faces is None or len(faces) == 0:
            return None
        # Pick largest face by area * confidence
        best_row = max(faces, key=lambda r: float(r[2]) * float(r[3]) * float(r[14]))
        return _align_face_112(img, best_row)

    def embed_aligned_batch(
        self,
        aligned_bgr_list: list[np.ndarray],
        use_flip_tta: bool = False,
        batch_size: int = 32,
    ) -> np.ndarray:
        """
        TRUE batched 512-D ArcFace ONNX inference.
        Processes `batch_size` faces per forward pass for 5x-10x faster embedding.
        """
        if not aligned_bgr_list:
            return np.empty((0, EMBEDDING_DIM), dtype=np.float32)
        self.ensure_loaded()
        assert self._session is not None

        # Pre-convert all crops to NCHW float32 normalized [-1, 1]
        n = len(aligned_bgr_list)
        rgb_stack = np.stack(
            [cv2.cvtColor(crop, cv2.COLOR_BGR2RGB) for crop in aligned_bgr_list],
            axis=0,
        ).astype(np.float32)
        normed = (rgb_stack - 127.5) * (1.0 / 127.5)

        if use_flip_tta:
            flipped = normed[:, :, ::-1, :]
            combined = np.concatenate([normed, flipped], axis=0)
            nchw = np.ascontiguousarray(np.transpose(combined, (0, 3, 1, 2)))
            outs: list[np.ndarray] = []
            for start in range(0, len(nchw), batch_size):
                chunk = nchw[start : start + batch_size]
                outs.append(self._session.run(None, {self._input_name: chunk})[0])
            all_emb = _l2_normalize_batch(np.concatenate(outs, axis=0))
            return _l2_normalize_batch(all_emb[:n] + all_emb[n:])

        nchw = np.ascontiguousarray(np.transpose(normed, (0, 3, 1, 2)))
        outs = []
        for start in range(0, n, batch_size):
            chunk = nchw[start : start + batch_size]
            outs.append(self._session.run(None, {self._input_name: chunk})[0])
        return _l2_normalize_batch(np.concatenate(outs, axis=0))

    def get(
        self,
        bgr_image: np.ndarray,
        min_face_size: int = 24,
        min_sharpness: float = 12.0,
        max_faces: int = 12,
        use_flip_tta: bool = True,
    ) -> list[DetectedFace]:
        """Detect faces, refine small landmarks, and run batched 512-D ArcFace + flip TTA."""
        if bgr_image is None or bgr_image.size == 0:
            return []
        self.ensure_loaded()
        img, scale = self._resize_for_detection(bgr_image)
        h, w = img.shape[:2]
        if h < 20 or w < 20:
            return []

        det = self._get_thread_detector()
        det.setInputSize((w, h))
        _, faces = det.detect(img)
        if faces is None or len(faces) == 0:
            return []

        aligned_crops: list[np.ndarray] = []
        meta: list[tuple[np.ndarray, float, float, float]] = []

        for row in faces:
            fx, fy, fw, fh = float(row[0]), float(row[1]), float(row[2]), float(row[3])
            det_score = float(row[14])
            if fw < min_face_size or fh < min_face_size:
                continue
            box = (int(fx), int(fy), int(fw), int(fh))
            sharpness = _face_sharpness(img, box)
            if sharpness < min_sharpness and det_score < 0.85:
                continue

            aligned = None
            if min(fw, fh) < 112.0:
                aligned = self._refine_small_face_112(det, img, box)
            if aligned is None:
                aligned = _align_face_112(img, row)
            if aligned is None:
                continue

            sharp_norm = min(1.0, sharpness / 150.0)
            size_norm = min(1.0, min(fw, fh) / 112.0)
            quality = 0.50 * det_score + 0.30 * size_norm + 0.20 * sharp_norm
            orig_bbox = np.array(
                [fx / scale, fy / scale, (fx + fw) / scale, (fy + fh) / scale],
                dtype=np.float32,
            )
            aligned_crops.append(aligned)
            meta.append((orig_bbox, det_score, sharpness, quality))

        if not aligned_crops:
            return []

        embeddings = self.embed_aligned_batch(aligned_crops, use_flip_tta=use_flip_tta, batch_size=32)
        results = [
            DetectedFace(
                bbox=bbox,
                normed_embedding=emb,
                det_score=det_score,
                sharpness=sharpness,
                quality=quality,
            )
            for (bbox, det_score, sharpness, quality), emb in zip(meta, embeddings)
        ]
        results.sort(key=lambda f: (f.quality, f.det_score), reverse=True)
        return results[:max_faces]
