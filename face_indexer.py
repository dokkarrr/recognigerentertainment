"""
Entertainment Industry Face Recognition — Face Embedding Indexer

Reads portraits from `data/faces/*.jpg` (auto-downloading missing portraits from
`profile_url` in `data/people.json`) and extracts L2-normalized face embeddings:
  - Uses InsightFace (`buffalo_l`, 512-D ArcFace) when installed
  - Automatically falls back to OpenCV YuNet + SFace (128-D ONNX) when InsightFace is not installed

Saves:
  - data/face_index.npz       : L2-normalized embedding matrix (N x D, float32) + tmdb_ids
  - data/face_index_meta.json : Index stats, backend & metadata

Incremental & resumable: skips people who are already indexed unless `--rebuild` is passed.

Usage:
  python face_indexer.py
  python face_indexer.py --limit 500
  python face_indexer.py --rebuild
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
import logging
import os
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("entface.indexer")

YUNET_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "face_detection_yunet/face_detection_yunet_2023mar.onnx"
)
SFACE_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "face_recognition_sface/face_recognition_sface_2021dec.onnx"
)


@dataclass
class DetectedFace:
    bbox: np.ndarray
    normed_embedding: np.ndarray


def _download_model(url: str, dest: Path) -> Path:
    if dest.exists() and dest.stat().st_size > 10_000:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    log.info("Downloading OpenCV face model %s ...", dest.name)
    resp = requests.get(url, stream=True, timeout=120)
    resp.raise_for_status()
    tmp = dest.with_suffix(".onnx.tmp")
    with tmp.open("wb") as fh:
        for chunk in resp.iter_content(chunk_size=1024 * 256):
            if chunk:
                fh.write(chunk)
    os.replace(tmp, dest)
    return dest


class OpenCVFaceAnalyzer:
    """Drop-in face detector + embedder using OpenCV YuNet + SFace ONNX (no C++ build tools needed)."""

    backend_name = "opencv_sface"

    def __init__(self, models_dir: Path = Path("data/models")):
        yunet_path = _download_model(YUNET_URL, models_dir / "face_detection_yunet_2023mar.onnx")
        sface_path = _download_model(SFACE_URL, models_dir / "face_recognition_sface_2021dec.onnx")
        self.detector = cv2.FaceDetectorYN.create(
            str(yunet_path), "", (320, 320), score_threshold=0.6, nms_threshold=0.3, top_k=5000
        )
        self.recognizer = cv2.FaceRecognizerSF.create(str(sface_path), "")

    def get(self, bgr_image: np.ndarray) -> list[DetectedFace]:
        if bgr_image is None or bgr_image.size == 0:
            return []
        h, w = bgr_image.shape[:2]
        # Scale down very large images for fast detection while preserving bbox coordinates
        scale = 1.0
        max_side = max(h, w)
        if max_side > 1280:
            scale = 1280.0 / max_side
            proc = cv2.resize(bgr_image, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        else:
            proc = bgr_image
        ph, pw = proc.shape[:2]
        self.detector.setInputSize((pw, ph))
        _, raw_faces = self.detector.detect(proc)
        if raw_faces is None or len(raw_faces) == 0:
            return []

        results: list[DetectedFace] = []
        for row in raw_faces:
            aligned = self.recognizer.alignCrop(proc, row)
            feat = self.recognizer.feature(aligned).flatten().astype(np.float32)
            norm = float(np.linalg.norm(feat))
            if norm <= 1e-8:
                continue
            feat /= norm
            x, y, bw, bh = row[0] / scale, row[1] / scale, row[2] / scale, row[3] / scale
            bbox = np.array([x, y, x + bw, y + bh], dtype=np.float32)
            results.append(DetectedFace(bbox=bbox, normed_embedding=feat))
        return results


def load_face_analyzer(
    model_name: str = "buffalo_l",
    det_size: tuple[int, int] = (640, 640),
    data_dir: Path = Path("data"),
    backend: str | None = None,
) -> Any:
    """Initializes InsightFace FaceAnalysis if available, otherwise OpenCV YuNet+SFace."""
    if backend != "opencv_sface":
        try:
            from insightface.app import FaceAnalysis

            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
            app = FaceAnalysis(name=model_name, providers=providers)
            app.prepare(ctx_id=0, det_size=det_size)
            app.backend_name = "insightface"
            return app
        except ImportError:
            if backend == "insightface":
                raise RuntimeError(
                    "Index was built with InsightFace, but insightface is not installed. "
                    "Run `python face_indexer.py --rebuild` to rebuild with OpenCV SFace, "
                    "or install insightface."
                )
            log.info("InsightFace not installed; using built-in OpenCV YuNet + SFace backend.")

    return OpenCVFaceAnalyzer(models_dir=data_dir / "models")


def _extract_person_info(entry: dict[str, Any]) -> tuple[int | None, str, str | None]:
    if "slno,tmdb_id,imdb_id" in entry:
        ids = entry.get("slno,tmdb_id,imdb_id") or []
        npc = entry.get("name,profession,country") or []
        tid = int(ids[1]) if len(ids) > 1 and ids[1] is not None else None
        name = str(npc[0]) if len(npc) > 0 and npc[0] else "Unknown"
        return tid, name, entry.get("profile_url")
    tid = int(entry["tmdb_id"]) if "tmdb_id" in entry and entry["tmdb_id"] is not None else None
    return tid, str(entry.get("name") or "Unknown"), entry.get("profile_url")


def _extract_id_and_name(entry: dict[str, Any]) -> tuple[int | None, str]:
    tid, name, _url = _extract_person_info(entry)
    return tid, name


def _save_index(
    index_npz: Path,
    index_meta: Path,
    existing_map: dict[int, np.ndarray],
    model_name: str,
    backend_name: str,
    total_people: int,
) -> dict[str, Any]:
    ids_arr = np.array(list(existing_map.keys()), dtype=np.int64)
    emb_arr = np.stack(list(existing_map.values()), axis=0).astype(np.float32)

    np.savez_compressed(index_npz, tmdb_ids=ids_arr, embeddings=emb_arr)
    meta = {
        "backend": backend_name,
        "model": model_name if backend_name == "insightface" else "yunet+sface",
        "embedding_dim": int(emb_arr.shape[1]),
        "indexed_people": int(len(ids_arr)),
        "total_people_in_db": int(total_people),
    }
    index_meta.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def _download_missing_portraits(
    candidates: list[tuple[int, Path, str, str | None]],
    workers: int = 16,
) -> int:
    need_dl = [(tid, p, url) for tid, p, _name, url in candidates if not (p.exists() and p.stat().st_size > 0) and url]
    if not need_dl:
        return 0

    log.info("Downloading %d missing portraits from profile_url into data/faces/...", len(need_dl))
    session = requests.Session()
    session.headers.update({"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) EntFaceRec/1.0"})
    retry = Retry(total=3, backoff_factor=0.4, status_forcelist=(429, 500, 502, 503, 504))
    adapter = HTTPAdapter(max_retries=retry, pool_connections=workers * 2, pool_maxsize=workers * 2)
    session.mount("https://", adapter)
    session.mount("http://", adapter)

    downloaded = 0

    def _dl_one(item: tuple[int, Path, str]) -> bool:
        _tid, dest, url = item
        try:
            resp = session.get(url, timeout=20)
            if resp.status_code != 200 or not resp.content:
                return False
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(resp.content)
            return True
        except requests.RequestException:
            return False

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for ok in pool.map(_dl_one, need_dl):
            if ok:
                downloaded += 1

    log.info("Downloaded %d/%d portraits.", downloaded, len(need_dl))
    return downloaded


def build_index(
    data_dir: Path = Path("data"),
    model_name: str = "buffalo_l",
    rebuild: bool = False,
    limit: int = 0,
    workers: int = 16,
    download_missing: bool = True,
) -> dict[str, Any]:
    people_path = data_dir / "people.json"
    faces_dir = data_dir / "faces"
    index_npz = data_dir / "face_index.npz"
    index_meta = data_dir / "face_index_meta.json"

    if not people_path.exists():
        raise FileNotFoundError(f"Missing {people_path}. Run collector.py first.")

    people = json.loads(people_path.read_text(encoding="utf-8"))

    # Determine backend first so we check dimension compatibility
    existing_backend: str | None = None
    if not rebuild and index_meta.exists():
        try:
            existing_backend = json.loads(index_meta.read_text(encoding="utf-8")).get("backend")
        except (json.JSONDecodeError, OSError):
            pass

    existing_map: dict[int, np.ndarray] = {}
    if not rebuild and index_npz.exists():
        loaded = np.load(index_npz)
        for tid, emb in zip(loaded["tmdb_ids"], loaded["embeddings"]):
            existing_map[int(tid)] = emb.astype(np.float32)
        log.info("Loaded %d existing face embeddings from %s.", len(existing_map), index_npz.name)

    candidates: list[tuple[int, Path, str, str | None]] = []
    for person in people:
        tid, name, profile_url = _extract_person_info(person)
        if tid is None or tid in existing_map:
            continue
        photo_path = faces_dir / f"{tid}.jpg"
        if (photo_path.exists() and photo_path.stat().st_size > 0) or (download_missing and profile_url):
            candidates.append((tid, photo_path, name, profile_url))
            if limit > 0 and len(candidates) >= limit:
                break

    if not candidates:
        log.info("All available portraits are already indexed (%d total).", len(existing_map))
        if existing_map:
            return json.loads(index_meta.read_text(encoding="utf-8")) if index_meta.exists() else {"indexed_people": len(existing_map)}
        return {"indexed_people": 0}

    analyzer = load_face_analyzer(model_name=model_name, data_dir=data_dir, backend=existing_backend)
    backend_name = getattr(analyzer, "backend_name", "insightface")

    # Process in chunks so downloads + embedding extraction checkpoint every 200 people
    chunk_size = 200
    added = 0
    no_face = 0
    processed = 0

    try:
        for start in range(0, len(candidates), chunk_size):
            chunk = candidates[start : start + chunk_size]
            if download_missing:
                _download_missing_portraits(chunk, workers=workers)

            for tid, photo_path, _name, _url in chunk:
                processed += 1
                if not (photo_path.exists() and photo_path.stat().st_size > 0):
                    no_face += 1
                    continue
                img = cv2.imdecode(np.fromfile(str(photo_path), dtype=np.uint8), cv2.IMREAD_COLOR)
                if img is None:
                    no_face += 1
                    continue
                faces = analyzer.get(img)
                if not faces:
                    no_face += 1
                    continue
                largest = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
                emb = largest.normed_embedding.astype(np.float32)
                if existing_map:
                    expected_dim = next(iter(existing_map.values())).shape[0]
                    if emb.shape[0] != expected_dim:
                        log.warning(
                            "Embedding dimension changed (%d -> %d); resetting index.",
                            expected_dim,
                            emb.shape[0],
                        )
                        existing_map.clear()
                existing_map[tid] = emb
                added += 1

                if processed % 50 == 0 or processed == len(candidates):
                    log.info(
                        "[%d/%d] Indexed %d new faces (skipped no-face: %d) | Total indexed: %d",
                        processed,
                        len(candidates),
                        added,
                        no_face,
                        len(existing_map),
                    )

            if existing_map:
                _save_index(index_npz, index_meta, existing_map, model_name, backend_name, len(people))
    except KeyboardInterrupt:
        log.warning("Interrupted — saving progress (%d indexed faces)...", len(existing_map))

    if not existing_map:
        log.warning("No face embeddings extracted. Make sure portraits exist in %s.", faces_dir)
        return {"indexed_people": 0}

    meta = _save_index(index_npz, index_meta, existing_map, model_name, backend_name, len(people))
    log.info("Saved %s (%d indexed faces, backend=%s).", index_npz.resolve(), len(existing_map), backend_name)
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Build face embedding index from portraits in data/people.json.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"), help="Data folder (default: ./data).")
    parser.add_argument("--model", type=str, default="buffalo_l", help="InsightFace model pack (default: buffalo_l).")
    parser.add_argument("--limit", type=int, default=0, help="Max new people to index in this run (0 = all).")
    parser.add_argument("--workers", type=int, default=16, help="Concurrent portrait download workers (default: 16).")
    parser.add_argument("--no-download", action="store_true", help="Only index already-downloaded data/faces/*.jpg files.")
    parser.add_argument("--rebuild", action="store_true", help="Recompute all embeddings from scratch.")
    args = parser.parse_args()
    build_index(
        data_dir=args.data_dir,
        model_name=args.model,
        rebuild=args.rebuild,
        limit=max(0, args.limit),
        workers=max(1, min(32, args.workers)),
        download_missing=not args.no_download,
    )


if __name__ == "__main__":
    main()
