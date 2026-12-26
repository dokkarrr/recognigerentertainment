"""
Entertainment Industry Face Recognition — Image, Offline Video & Online Video Recognizer

Recognizes entertainment industry professionals (actors, actresses, directors, writers, etc.)
in:
  1. Photos / screenshots (.jpg, .png, .webp, .bmp)
  2. Offline local videos (.mp4, .mkv, .avi, .mov, .webm)
  3. Online video URLs (YouTube, Vimeo, social clips, direct URLs via yt-dlp)

Usage:
  python recognizer.py --image screenshot.jpg
  python recognizer.py --video clip.mp4 --interval 2.0
  python recognizer.py --url "https://www.youtube.com/watch?v=..." --interval 2.0
"""

from __future__ import annotations

import argparse
import json
import logging
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
import requests

from face_indexer import load_face_analyzer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("entface.recognizer")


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


class EntertainmentFaceRecognizer:
    """Fast cosine-similarity matcher over normalized 512-D ArcFace embeddings."""

    def __init__(
        self,
        data_dir: Path = Path("data"),
        threshold: float = 0.42,
        model_name: str = "buffalo_l",
    ):
        self.data_dir = data_dir
        self.threshold = threshold
        self.model_name = model_name
        self._analyzer: Any = None

        self.people_by_id: dict[int, dict[str, Any]] = {}
        self.tmdb_ids: np.ndarray = np.empty((0,), dtype=np.int64)
        self.embeddings: np.ndarray = np.empty((0, 0), dtype=np.float32)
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
                "Loaded face index: %d people ready for recognition (%s).",
                len(self.tmdb_ids),
                self.index_backend or "default",
            )
        else:
            log.warning("Face index %s not found yet. Run face_indexer.py first.", index_npz)

    def _ensure_analyzer(self) -> Any:
        if self._analyzer is None:
            self._analyzer = load_face_analyzer(
                model_name=self.model_name,
                data_dir=self.data_dir,
                backend=self.index_backend,
            )
        return self._analyzer

    def match_embedding(self, normed_emb: np.ndarray) -> tuple[int | None, float]:
        if len(self.embeddings) == 0:
            return None, 0.0
        emb = normed_emb.astype(np.float32)
        if self.embeddings.shape[1] != emb.shape[0]:
            return None, 0.0
        scores = self.embeddings @ emb
        best_idx = int(np.argmax(scores))
        best_score = float(scores[best_idx])
        eff_threshold = min(self.threshold, 0.36) if self.index_backend == "opencv_sface" else self.threshold
        if best_score >= eff_threshold:
            return int(self.tmdb_ids[best_idx]), best_score
        return None, best_score

    def recognize_frame(self, bgr_image: np.ndarray) -> list[FaceMatch]:
        analyzer = self._ensure_analyzer()
        faces = analyzer.get(bgr_image)
        matches: list[FaceMatch] = []

        for face in faces:
            x1, y1, x2, y2 = [int(v) for v in face.bbox]
            tid, score = self.match_embedding(face.normed_embedding)
            if tid is not None and tid in self.people_by_id:
                p = self.people_by_id[tid]
                face_file = self.data_dir / "faces" / f"{tid}.jpg"
                local_photo = p.get("local_photo") or (str(face_file) if face_file.exists() else None)
                matches.append(
                    FaceMatch(
                        tmdb_id=tid,
                        name=p.get("name", "Unknown"),
                        profession=p.get("profession", "Entertainment"),
                        country=p.get("country", "Unknown"),
                        imdb_id=p.get("imdb_id"),
                        confidence=round(score * 100.0, 1),
                        bbox=(x1, y1, x2, y2),
                        profile_url=p.get("profile_url"),
                        local_photo=local_photo,
                        top_works=p.get("top_works", []),
                    )
                )
            else:
                matches.append(
                    FaceMatch(
                        tmdb_id=None,
                        name="Unknown Person",
                        profession="N/A",
                        country="N/A",
                        imdb_id=None,
                        confidence=round(max(0.0, score) * 100.0, 1),
                        bbox=(x1, y1, x2, y2),
                    )
                )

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
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
            ),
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
        matches = self.recognize_frame(img)
        annotated = self.annotate_image(img, matches)
        return annotated, matches

    def recognize_image_file(self, image_path: Path | str) -> tuple[np.ndarray, list[FaceMatch]]:
        raw_str = str(image_path).strip()
        if raw_str.lower().startswith(("http://", "https://")):
            return self.recognize_image_url(raw_str)
        img = cv2.imdecode(np.fromfile(raw_str, dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f"Could not read image: {image_path}")
        matches = self.recognize_frame(img)
        annotated = self.annotate_image(img, matches)
        return annotated, matches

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

        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        step = max(1, int(round(fps * sample_interval_sec)))

        found: dict[int, VideoPersonAppearance] = {}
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
                    for m in self.recognize_frame(frame):
                        if m.tmdb_id is None:
                            continue
                        prev = found.get(m.tmdb_id)
                        if prev is None:
                            found[m.tmdb_id] = VideoPersonAppearance(
                                tmdb_id=m.tmdb_id,
                                name=m.name,
                                profession=m.profession,
                                country=m.country,
                                imdb_id=m.imdb_id,
                                best_confidence=m.confidence,
                                appearances=1,
                                timestamps_sec=[ts],
                                profile_url=m.profile_url,
                                local_photo=m.local_photo,
                                top_works=m.top_works,
                            )
                        else:
                            prev.appearances += 1
                            prev.best_confidence = max(prev.best_confidence, m.confidence)
                            prev.timestamps_sec.append(ts)
                    if progress_cb and total_frames > 0:
                        progress_cb(min(frame_idx, total_frames), total_frames)
                frame_idx += 1
        finally:
            cap.release()
            if progress_cb and total_frames > 0:
                progress_cb(total_frames, total_frames)

        results = sorted(found.values(), key=lambda x: (x.appearances, x.best_confidence), reverse=True)
        return results

    def recognize_online_video(
        self,
        url: str,
        sample_interval_sec: float = 2.0,
        progress_cb: Callable[[int, int], None] | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> list[VideoPersonAppearance]:
        """Downloads an online video (YouTube, Vimeo, direct URL, etc.) via yt-dlp to temp dir and analyzes it."""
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
                # Direct HTTP download fallback for raw video URLs (.mp4, .webm, .mov, etc.)
                try:
                    resp = requests.get(
                        url,
                        headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) EntFaceRec/1.0"},
                        stream=True,
                        timeout=60,
                    )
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
    parser.add_argument("--threshold", type=float, default=0.42, help="Cosine similarity threshold (default: 0.42).")
    parser.add_argument("--image", type=str, default=None, help="Path or online URL (http/https) to an image/screenshot.")
    parser.add_argument("--video", type=Path, default=None, help="Path to an offline local video.")
    parser.add_argument("--url", type=str, default=None, help="Online video URL (YouTube, Vimeo, direct URL).")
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
