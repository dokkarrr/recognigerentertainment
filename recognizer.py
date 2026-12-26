"""
Entertainment Industry Face Recognition — Advanced 512-D ArcFace Image & Video Recognizer

Recognizes entertainment industry professionals (actors, actresses, directors, writers, etc.)
in:
  1. Local photos / screenshots AND online image URLs (.jpg, .png, .webp, .bmp)
  2. Offline local videos (.mp4, .mkv, .avi, .mov, .webm)
  3. Online video URLs (YouTube, Vimeo, direct MP4 URLs, and HLS .m3u8 streams)

Advanced Matching Features:
  - YuNet 5-point landmark alignment + 512-D ArcFace ResNet-50 (`w600k_r50.onnx`) + flip TTA
  - Small-face ROI upscaling & anatomical geometry + sharpness quality scoring
  - Vectorized top-K cosine similarity + cohort hubness rejection & distinct-person margin checks
  - Multi-frame face clustering + quality-weighted 512-D ArcFace centroid matching for videos
  - Direct parallel HLS (.m3u8) segment sampling (no need to download full videos)

Usage:
  python recognizer.py --image "https://example.com/photo.jpg"
  python recognizer.py --video clip.mp4 --interval 2.0
  python recognizer.py --url "https://www.youtube.com/watch?v=..." --interval 2.0
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import json
import logging
import os
import re
import subprocess
import tempfile
import urllib.parse
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
import requests

from face_engine import EMBEDDING_DIM, FaceEngine
from face_indexer import load_face_analyzer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("entface.recognizer")

# Cohort & margin thresholds tuned for 512-D ArcFace (w600k_r50)
HARD_MIN_SIM = 0.34
STRONG_MARGIN = 0.045
MIN_DISTINCT_MARGIN = 0.025
MAX_HUBNESS_BG10 = 0.48
MIN_COHORT_LIFT = 0.08
VIDEO_MIN_COHORT_LIFT = 0.11

UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)


@dataclass
class FaceMatch:
    tmdb_id: int | None
    name: str
    profession: str
    country: str
    imdb_id: str | None
    confidence: float
    bbox: tuple[int, int, int, int]
    profile_url: str | None = None
    local_photo: str | None = None
    top_works: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class VideoPersonAppearance:
    tmdb_id: int
    name: str
    profession: str
    country: str
    imdb_id: str | None
    best_confidence: float
    appearances: int
    timestamps_sec: list[float] = field(default_factory=list)
    profile_url: str | None = None
    local_photo: str | None = None
    top_works: list[dict[str, Any]] = field(default_factory=list)


def format_timestamp(seconds: float) -> str:
    total = int(round(seconds))
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}" if h > 0 else f"{m:02d}:{s:02d}"


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    v = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(v))
    return v / norm if norm > 1e-12 else v


class EntertainmentFaceRecognizer:
    """Fast vectorized 512-D ArcFace matcher with cohort hubness filtering & video clustering."""

    def __init__(
        self,
        data_dir: Path = Path("data"),
        threshold: float = 0.40,
        model_name: str = "w600k_r50",
    ):
        self.data_dir = data_dir
        self.threshold = threshold
        self.model_name = model_name
        self._analyzer: FaceEngine | None = None

        self.people_by_id: dict[int, dict[str, Any]] = {}
        self.tmdb_ids: np.ndarray = np.empty((0,), dtype=np.int64)
        self.embeddings: np.ndarray = np.empty((0, EMBEDDING_DIM), dtype=np.float32)
        self.index_backend: str | None = None
        self.reload_index()

    @staticmethod
    def _parse_person_entry(entry: dict[str, Any]) -> dict[str, Any] | None:
        if "slno,tmdb_id,imdb_id" in entry:
            ids = entry.get("slno,tmdb_id,imdb_id") or [None, None, None]
            npc = entry.get("name,profession,country") or ["Unknown", "Entertainment", "Unknown"]
            pob_bday = entry.get("place_of_birth,birthday") or [None, None]
            tid = ids[1] if len(ids) > 1 else None
            if tid is None:
                return None
            return {
                "sl_no": ids[0] if len(ids) > 0 else None,
                "tmdb_id": int(tid),
                "imdb_id": ids[2] if len(ids) > 2 else None,
                "name": npc[0] if len(npc) > 0 else "Unknown",
                "profession": npc[1] if len(npc) > 1 else "Entertainment",
                "country": npc[2] if len(npc) > 2 else "Unknown",
                "place_of_birth": pob_bday[0] if len(pob_bday) > 0 else None,
                "birthday": pob_bday[1] if len(pob_bday) > 1 else None,
                "profile_url": entry.get("profile_url"),
            }
        if "tmdb_id" in entry:
            return entry
        return None

    def reload_index(self) -> None:
        people_path = self.data_dir / "people.json"
        index_npz = self.data_dir / "face_index.npz"

        if people_path.exists():
            raw = json.loads(people_path.read_text(encoding="utf-8"))
            self.people_by_id = {}
            for entry in raw:
                if not isinstance(entry, dict):
                    continue
                parsed = self._parse_person_entry(entry)
                if parsed is not None:
                    self.people_by_id[int(parsed["tmdb_id"])] = parsed

        index_meta = self.data_dir / "face_index_meta.json"
        if index_meta.exists():
            try:
                meta = json.loads(index_meta.read_text(encoding="utf-8"))
                self.index_backend = meta.get("backend")
            except (json.JSONDecodeError, OSError):
                self.index_backend = None

        if index_npz.exists():
            loaded = np.load(index_npz)
            self.tmdb_ids = loaded["tmdb_ids"].astype(np.int64)
            self.embeddings = loaded["embeddings"].astype(np.float32)
            log.info(
                "Loaded face index: %d people ready for recognition (%s, %d-D).",
                len(self.tmdb_ids),
                self.index_backend or "arcface_r50",
                self.embeddings.shape[1] if self.embeddings.ndim == 2 else 0,
            )
        else:
            log.warning("Face index %s not found yet. Run face_indexer.py first.", index_npz)

    def _ensure_analyzer(self) -> FaceEngine:
        if self._analyzer is None:
            self._analyzer = load_face_analyzer(
                model_name=self.model_name,
                data_dir=self.data_dir,
                backend=self.index_backend,
            )
        return self._analyzer

    def match_embedding(
        self,
        normed_emb: np.ndarray,
        min_cohort_lift: float = MIN_COHORT_LIFT,
    ) -> tuple[int | None, float]:
        """
        Vectorized top-K cosine similarity with cohort hubness collapse rejection
        and distinct-person margin verification.
        """
        if len(self.embeddings) == 0:
            return None, 0.0
        emb = _l2_normalize(normed_emb)
        if self.embeddings.ndim != 2 or self.embeddings.shape[1] != emb.shape[0]:
            return None, 0.0

        sims = self.embeddings @ emb
        k_probe = min(len(sims), 15)
        if k_probe < len(sims):
            part_idx = np.argpartition(sims, -k_probe)[-k_probe:]
        else:
            part_idx = np.arange(len(sims))
        sorted_idx = part_idx[np.argsort(sims[part_idx])[::-1]]

        top1_idx = int(sorted_idx[0])
        top1_s = float(sims[top1_idx])
        top2_s = float(sims[int(sorted_idx[1])]) if len(sorted_idx) > 1 else 0.0
        bg_slice = sims[sorted_idx[1 : min(11, len(sorted_idx))]]
        bg10 = float(np.mean(bg_slice)) if len(bg_slice) > 0 else 0.0

        margin = top1_s - top2_s
        lift = top1_s - bg10

        # Reject non-face / misaligned hubness collapse
        if len(bg_slice) >= 5 and bg10 >= MAX_HUBNESS_BG10:
            return None, 0.0

        # Standard threshold or strong-margin rescue near threshold
        passes_sim = top1_s >= self.threshold or (
            top1_s >= HARD_MIN_SIM and margin >= STRONG_MARGIN and lift >= min_cohort_lift + 0.04
        )
        passes_margin = len(sorted_idx) < 2 or margin >= MIN_DISTINCT_MARGIN or top1_s >= 0.65
        passes_lift = len(bg_slice) < 3 or lift >= min_cohort_lift

        if passes_sim and passes_margin and passes_lift:
            return int(self.tmdb_ids[top1_idx]), top1_s
        return None, top1_s

    def _build_face_match(self, tid: int | None, score: float, bbox: tuple[int, int, int, int]) -> FaceMatch:
        if tid is not None and tid in self.people_by_id:
            p = self.people_by_id[tid]
            face_file = self.data_dir / "faces" / f"{tid}.jpg"
            local_photo = p.get("local_photo") or (str(face_file) if face_file.exists() else None)
            return FaceMatch(
                tmdb_id=tid,
                name=p.get("name", "Unknown"),
                profession=p.get("profession", "Entertainment"),
                country=p.get("country", "Unknown"),
                imdb_id=p.get("imdb_id"),
                confidence=round(score * 100.0, 1),
                bbox=bbox,
                profile_url=p.get("profile_url"),
                local_photo=local_photo,
                top_works=p.get("top_works", []),
            )
        return FaceMatch(
            tmdb_id=None,
            name="Unknown Person",
            profession="N/A",
            country="N/A",
            imdb_id=None,
            confidence=round(max(0.0, score) * 100.0, 1),
            bbox=bbox,
        )

    def recognize_frame(self, bgr_image: np.ndarray, use_flip_tta: bool = True) -> list[FaceMatch]:
        analyzer = self._ensure_analyzer()
        faces = analyzer.get(bgr_image, use_flip_tta=use_flip_tta)
        matches: list[FaceMatch] = []
        for face in faces:
            x1, y1, x2, y2 = [int(v) for v in face.bbox]
            tid, score = self.match_embedding(face.normed_embedding)
            matches.append(self._build_face_match(tid, score, (x1, y1, x2, y2)))
        matches.sort(key=lambda m: (m.tmdb_id is not None, m.confidence), reverse=True)
        return matches

    @staticmethod
    def annotate_image(bgr_image: np.ndarray, matches: list[FaceMatch]) -> np.ndarray:
        canvas = bgr_image.copy()
        for m in matches:
            x1, y1, x2, y2 = m.bbox
            color = (46, 204, 113) if m.tmdb_id is not None else (180, 180, 180)
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
            label = f"{m.name} ({m.profession}) {m.confidence:.0f}%" if m.tmdb_id else "Unknown"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
            y_top = max(0, y1 - th - 10)
            cv2.rectangle(canvas, (x1, y_top), (x1 + tw + 8, y_top + th + 10), color, -1)
            cv2.putText(
                canvas,
                label,
                (x1 + 4, y_top + th + 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (15, 15, 15),
                2,
                cv2.LINE_AA,
            )
        return canvas

    def recognize_image_url(self, image_url: str) -> tuple[np.ndarray, list[FaceMatch]]:
        headers = {
            "User-Agent": UA,
            "Accept": "image/avif,image/webp,image/apng,image/*,*/*;q=0.8",
        }
        resp = requests.get(image_url, headers=headers, timeout=30)
        resp.raise_for_status()
        if not resp.content:
            raise ValueError(f"Empty image response from URL: {image_url}")
        buf = np.frombuffer(resp.content, dtype=np.uint8)
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f"Could not decode image from URL: {image_url}")
        matches = self.recognize_frame(img, use_flip_tta=True)
        annotated = self.annotate_image(img, matches)
        return annotated, matches

    def recognize_image_file(self, image_path: Path | str) -> tuple[np.ndarray, list[FaceMatch]]:
        raw_str = str(image_path).strip()
        if raw_str.lower().startswith(("http://", "https://")):
            return self.recognize_image_url(raw_str)
        img = cv2.imdecode(np.fromfile(raw_str, dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f"Could not read image: {image_path}")
        matches = self.recognize_frame(img, use_flip_tta=True)
        annotated = self.annotate_image(img, matches)
        return annotated, matches

    def _cluster_and_match_video_faces(
        self,
        observations: list[tuple[float, np.ndarray, float]],
    ) -> list[VideoPersonAppearance]:
        """
        Clusters detected video faces by 512-D cosine similarity (>= 0.50) and identifies
        each cluster via its quality-weighted ArcFace centroid for high-accuracy video matching.
        """
        clusters: list[dict[str, Any]] = []
        for ts, emb, quality in observations:
            best_cl = None
            best_sim = 0.0
            for cl in clusters:
                sim = float(np.dot(cl["centroid"], emb))
                if sim > best_sim:
                    best_sim = sim
                    best_cl = cl
            if best_cl is not None and best_sim >= 0.50:
                best_cl["embs"].append(emb)
                best_cl["weights"].append(max(0.1, quality))
                best_cl["timestamps"].append(ts)
                w = np.array(best_cl["weights"], dtype=np.float32)[:, None]
                best_cl["centroid"] = _l2_normalize(np.sum(np.stack(best_cl["embs"]) * w, axis=0))
            else:
                clusters.append({
                    "embs": [emb],
                    "weights": [max(0.1, quality)],
                    "timestamps": [ts],
                    "centroid": emb.copy(),
                })

        found: dict[int, VideoPersonAppearance] = {}
        for cl in clusters:
            tid, score = self.match_embedding(cl["centroid"], min_cohort_lift=VIDEO_MIN_COHORT_LIFT)
            if tid is None or tid not in self.people_by_id:
                continue
            p = self.people_by_id[tid]
            face_file = self.data_dir / "faces" / f"{tid}.jpg"
            local_photo = p.get("local_photo") or (str(face_file) if face_file.exists() else None)
            conf = round(score * 100.0, 1)
            prev = found.get(tid)
            if prev is None:
                found[tid] = VideoPersonAppearance(
                    tmdb_id=tid,
                    name=p.get("name", "Unknown"),
                    profession=p.get("profession", "Entertainment"),
                    country=p.get("country", "Unknown"),
                    imdb_id=p.get("imdb_id"),
                    best_confidence=conf,
                    appearances=len(cl["timestamps"]),
                    timestamps_sec=sorted(cl["timestamps"]),
                    profile_url=p.get("profile_url"),
                    local_photo=local_photo,
                    top_works=p.get("top_works", []),
                )
            else:
                prev.appearances += len(cl["timestamps"])
                prev.best_confidence = max(prev.best_confidence, conf)
                prev.timestamps_sec = sorted(prev.timestamps_sec + cl["timestamps"])

        return sorted(found.values(), key=lambda x: (x.appearances, x.best_confidence), reverse=True)

    def recognize_video_file(
        self,
        video_path: Path | str,
        sample_interval_sec: float = 2.0,
        progress_cb: Callable[[int, int], None] | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> list[VideoPersonAppearance]:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError(f"Could not open video: {video_path}")

        analyzer = self._ensure_analyzer()
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        step = max(1, int(round(fps * sample_interval_sec)))

        observations: list[tuple[float, np.ndarray, float]] = []
        frame_idx = 0

        try:
            while True:
                if cancel_check and cancel_check():
                    break
                ret, frame = cap.read()
                if not ret:
                    break
                if frame_idx % step == 0:
                    ts = frame_idx / fps
                    for face in analyzer.get(frame, use_flip_tta=True):
                        observations.append((ts, face.normed_embedding, face.quality))
                    if progress_cb and total_frames > 0:
                        progress_cb(min(frame_idx, total_frames), total_frames)
                frame_idx += 1
        finally:
            cap.release()
            if progress_cb and total_frames > 0:
                progress_cb(total_frames, total_frames)

        return self._cluster_and_match_video_faces(observations)

    def _sample_hls_frames(self, m3u8_url: str, num_frames: int = 12) -> list[tuple[float, np.ndarray]]:
        """Download evenly spaced HLS (.m3u8) segments in parallel (supports .ts and fMP4 .m4s)."""
        headers = {"User-Agent": UA}
        resp = requests.get(m3u8_url, headers=headers, timeout=20)
        resp.raise_for_status()
        text = resp.text

        if "#EXT-X-STREAM-INF" in text:
            variants: list[tuple[int, str]] = []
            lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
            for i, ln in enumerate(lines):
                if ln.startswith("#EXT-X-STREAM-INF") and i + 1 < len(lines) and not lines[i + 1].startswith("#"):
                    res_m = re.search(r"RESOLUTION=\d+x(\d+)", ln)
                    bw_m = re.search(r"BANDWIDTH=(\d+)", ln)
                    score = int(res_m.group(1)) if res_m else (int(bw_m.group(1)) if bw_m else 0)
                    variants.append((score, urllib.parse.urljoin(m3u8_url, lines[i + 1])))
            if variants:
                preferred = [v for v in variants if 480 <= v[0] <= 720]
                chosen_url = max(preferred, key=lambda x: x[0])[1] if preferred else max(variants, key=lambda x: x[0])[1]
                m3u8_url = chosen_url
                text = requests.get(m3u8_url, headers=headers, timeout=20).text

        init_bytes = b""
        is_fmp4 = False
        map_m = re.search(r'#EXT-X-MAP:[^\n]*URI="([^"]+)"', text)
        if map_m:
            is_fmp4 = True
            try:
                init_bytes = requests.get(urllib.parse.urljoin(m3u8_url, map_m.group(1)), headers=headers, timeout=15).content
            except requests.RequestException:
                init_bytes = b""

        seg_urls = [
            urllib.parse.urljoin(m3u8_url, ln.strip())
            for ln in text.splitlines()
            if ln.strip() and not ln.strip().startswith("#")
        ]
        if not seg_urls:
            return []

        n = len(seg_urls)
        start_i = int(n * 0.05)
        end_i = max(start_i + 1, int(n * 0.95))
        step = max(1, (end_i - start_i) // (num_frames + 1))
        chosen = [(min(n - 1, start_i + step * (i + 1)), seg_urls[min(n - 1, start_i + step * (i + 1))]) for i in range(min(num_frames, n))]

        def _fetch(item: tuple[int, str]) -> tuple[int, bytes]:
            idx, u = item
            try:
                r = requests.get(u, headers=headers, timeout=15)
                return idx, (r.content if r.status_code == 200 else b"")
            except requests.RequestException:
                return idx, b""

        frames: list[tuple[float, np.ndarray]] = []
        seg_ext = ".mp4" if is_fmp4 else ".ts"
        with ThreadPoolExecutor(max_workers=6) as pool:
            fetched = list(pool.map(_fetch, chosen))

        with tempfile.TemporaryDirectory(prefix="entface_hls_") as tmpdir:
            for idx, raw in fetched:
                if not raw:
                    continue
                seg_path = os.path.join(tmpdir, f"seg_{idx}{seg_ext}")
                with open(seg_path, "wb") as fh:
                    if init_bytes:
                        fh.write(init_bytes)
                    fh.write(raw)
                cap = cv2.VideoCapture(seg_path)
                if cap.isOpened():
                    ok, fr = cap.read()
                    if ok and fr is not None:
                        frames.append((float(idx * 4), fr))
                    cap.release()
        return frames

    def recognize_online_video(
        self,
        url: str,
        sample_interval_sec: float = 2.0,
        progress_cb: Callable[[int, int], None] | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> list[VideoPersonAppearance]:
        """Analyzes an online video (HLS .m3u8 stream, YouTube/Vimeo via yt-dlp, or direct MP4 URL)."""
        if ".m3u8" in url.lower():
            log.info("Sampling HLS (.m3u8) stream segments in parallel: %s", url)
            analyzer = self._ensure_analyzer()
            frames = self._sample_hls_frames(url, num_frames=14)
            observations: list[tuple[float, np.ndarray, float]] = []
            for idx, (ts, frame) in enumerate(frames, start=1):
                if cancel_check and cancel_check():
                    break
                for face in analyzer.get(frame, use_flip_tta=True):
                    observations.append((ts, face.normed_embedding, face.quality))
                if progress_cb and frames:
                    progress_cb(idx, len(frames))
            return self._cluster_and_match_video_faces(observations)

        with tempfile.TemporaryDirectory(prefix="entface_vid_") as tmp_dir:
            out_template = str(Path(tmp_dir) / "video.%(ext)s")
            cmd = [
                "yt-dlp",
                "-f",
                "best[height<=720][ext=mp4]/best[height<=720]/best",
                "--no-playlist",
                "-o",
                out_template,
                url,
            ]
            log.info("Downloading online video via yt-dlp: %s", url)
            proc = subprocess.run(cmd, capture_output=True, text=True)
            files = list(Path(tmp_dir).glob("video.*")) if proc.returncode == 0 else []

            if not files:
                try:
                    resp = requests.get(url, headers={"User-Agent": UA}, stream=True, timeout=60)
                    ctype = (resp.headers.get("Content-Type") or "").lower()
                    if resp.status_code == 200 and ("video" in ctype or "octet-stream" in ctype):
                        direct_path = Path(tmp_dir) / "video.mp4"
                        with direct_path.open("wb") as fh:
                            for chunk in resp.iter_content(chunk_size=1024 * 256):
                                if chunk:
                                    fh.write(chunk)
                        if direct_path.stat().st_size > 0:
                            files = [direct_path]
                except requests.RequestException:
                    pass

            if not files:
                err_msg = proc.stderr.strip() or proc.stdout.strip() or "Could not download video."
                raise RuntimeError(f"Online video download failed: {err_msg}")
            return self.recognize_video_file(
                files[0],
                sample_interval_sec=sample_interval_sec,
                progress_cb=progress_cb,
                cancel_check=cancel_check,
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Recognize entertainment industry people in images or videos.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"), help="Data folder (default: ./data).")
    parser.add_argument("--threshold", type=float, default=0.40, help="Cosine similarity threshold (default: 0.40).")
    parser.add_argument("--image", type=str, default=None, help="Path or online URL (http/https) to an image/screenshot.")
    parser.add_argument("--video", type=Path, default=None, help="Path to an offline local video.")
    parser.add_argument("--url", type=str, default=None, help="Online video URL (YouTube, Vimeo, HLS .m3u8, direct MP4).")
    parser.add_argument("--interval", type=float, default=2.0, help="Frame sampling interval in seconds (default: 2.0).")
    args = parser.parse_args()

    rec = EntertainmentFaceRecognizer(data_dir=args.data_dir, threshold=args.threshold)

    if args.image:
        _annotated, matches = rec.recognize_image_file(args.image)
        if not matches:
            print("No faces detected in this image.")
        for i, m in enumerate(matches, start=1):
            db_img = m.local_photo or m.profile_url or "N/A"
            print(
                f"[{i}] {m.name} | {m.profession} | {m.country} | {m.confidence:.1f}% | "
                f"TMDB: {m.tmdb_id} | IMDb: {m.imdb_id} | DB Photo: {db_img}"
            )
    elif args.video:
        people = rec.recognize_video_file(args.video, sample_interval_sec=args.interval)
        for i, p in enumerate(people, start=1):
            ts_str = ", ".join(format_timestamp(t) for t in p.timestamps_sec[:6])
            db_img = p.local_photo or p.profile_url or "N/A"
            print(
                f"[{i}] {p.name} ({p.profession}, {p.country}) | {p.best_confidence:.1f}% | "
                f"Frames: {p.appearances} | At: {ts_str} | DB Photo: {db_img}"
            )
    elif args.url:
        people = rec.recognize_online_video(args.url, sample_interval_sec=args.interval)
        for i, p in enumerate(people, start=1):
            ts_str = ", ".join(format_timestamp(t) for t in p.timestamps_sec[:6])
            db_img = p.local_photo or p.profile_url or "N/A"
            print(
                f"[{i}] {p.name} ({p.profession}, {p.country}) | {p.best_confidence:.1f}% | "
                f"Frames: {p.appearances} | At: {ts_str} | DB Photo: {db_img}"
            )
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
