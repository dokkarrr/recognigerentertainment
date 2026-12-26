"""
Entertainment Industry Face Recognition — Super-Fast Overlapped Pipeline 512-D ArcFace Indexer

Extracts L2-normalized 512-D ArcFace ResNet-50 embeddings (`w600k_r50.onnx` + YuNet 5-point
alignment) using a TRUE overlapped Producer-Consumer pipeline:
  - Producers (24-32 threads): Download/read portrait + decode + thread-local YuNet alignment
  - Consumer (main thread)   : Continuously runs batched 512-D ArcFace ONNX inference
                               while producers fetch & align the next batches simultaneously!

Supports `--in-memory` mode (zero disk writes for portraits — ideal for GitHub Actions).

Saves:
  - data/face_index.npz       : L2-normalized embedding matrix (N x 512, float32) + tmdb_ids
  - data/face_index_meta.json : Index stats, backend & metadata

Usage:
  python face_indexer.py
  python face_indexer.py --in-memory --workers 28 --batch-size 64
  python face_indexer.py --limit 1000 --rebuild
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import logging
from pathlib import Path
import queue
import threading
import time
from typing import Any

import cv2
import numpy as np
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from face_engine import EMBEDDING_DIM, FaceEngine

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("entface.indexer")

_SENTINEL = None


def load_face_analyzer(
    model_name: str = "w600k_r50",
    det_size: tuple[int, int] = (640, 640),
    data_dir: Path = Path("data"),
    backend: str | None = None,
) -> FaceEngine:
    """Initializes the shared YuNet + 512-D ArcFace ResNet-50 ONNX engine."""
    engine = FaceEngine(models_dir=data_dir / "models")
    engine.ensure_loaded()
    return engine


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
    total_people: int,
) -> dict[str, Any]:
    ids_arr = np.array(list(existing_map.keys()), dtype=np.int64)
    emb_arr = np.stack(list(existing_map.values()), axis=0).astype(np.float32)

    np.savez_compressed(index_npz, tmdb_ids=ids_arr, embeddings=emb_arr)
    meta = {
        "backend": "arcface_r50",
        "model": "yunet+w600k_r50",
        "embedding_dim": int(emb_arr.shape[1]),
        "indexed_people": int(len(ids_arr)),
        "total_people_in_db": int(total_people),
    }
    index_meta.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def build_index(
    data_dir: Path = Path("data"),
    model_name: str = "w600k_r50",
    rebuild: bool = False,
    limit: int = 0,
    workers: int = 24,
    batch_size: int = 64,
    checkpoint_every: int = 1000,
    download_missing: bool = True,
    in_memory: bool = False,
) -> dict[str, Any]:
    people_path = data_dir / "people.json"
    faces_dir = data_dir / "faces"
    index_npz = data_dir / "face_index.npz"
    index_meta = data_dir / "face_index_meta.json"

    if not people_path.exists():
        raise FileNotFoundError(f"Missing {people_path}. Run collector.py first.")

    people = json.loads(people_path.read_text(encoding="utf-8"))

    existing_map: dict[int, np.ndarray] = {}
    if not rebuild and index_npz.exists():
        meta_backend = None
        if index_meta.exists():
            try:
                meta_backend = json.loads(index_meta.read_text(encoding="utf-8")).get("backend")
            except (json.JSONDecodeError, OSError):
                pass
        loaded = np.load(index_npz)
        embs = loaded["embeddings"]
        if meta_backend == "arcface_r50" and embs.ndim == 2 and embs.shape[1] == EMBEDDING_DIM:
            for tid, emb in zip(loaded["tmdb_ids"], embs):
                existing_map[int(tid)] = emb.astype(np.float32)
            log.info("Loaded %d existing 512-D ArcFace embeddings from %s.", len(existing_map), index_npz.name)
        else:
            log.info("Upgrading index to 512-D ArcFace ResNet-50 (previous backend: %s)...", meta_backend)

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
            return _save_index(index_npz, index_meta, existing_map, len(people))
        return {"indexed_people": 0}

    engine = load_face_analyzer(model_name=model_name, data_dir=data_dir)
    if not in_memory:
        faces_dir.mkdir(parents=True, exist_ok=True)

    session = requests.Session()
    session.headers.update({"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) EntFaceRec/1.0"})
    retry = Retry(total=3, backoff_factor=0.3, status_forcelist=(429, 500, 502, 503, 504))
    adapter = HTTPAdapter(max_retries=retry, pool_connections=workers * 2, pool_maxsize=workers * 2)
    session.mount("https://", adapter)
    session.mount("http://", adapter)

    out_q: queue.Queue[tuple[int, np.ndarray | None] | None] = queue.Queue(maxsize=max(batch_size * 4, 256))
    stop_event = threading.Event()

    def _prep_one(item: tuple[int, Path, str, str | None]) -> None:
        if stop_event.is_set():
            return
        tid, photo_path, _name, url = item
        img: np.ndarray | None = None
        if photo_path.exists() and photo_path.stat().st_size > 0:
            img = cv2.imdecode(np.fromfile(str(photo_path), dtype=np.uint8), cv2.IMREAD_COLOR)
        elif download_missing and url:
            try:
                resp = session.get(url, timeout=15)
                if resp.status_code == 200 and resp.content:
                    if not in_memory:
                        photo_path.write_bytes(resp.content)
                    img = cv2.imdecode(np.frombuffer(resp.content, dtype=np.uint8), cv2.IMREAD_COLOR)
            except requests.RequestException:
                img = None
        aligned = engine.align_largest_face_112(img) if img is not None else None
        out_q.put((tid, aligned))

    def _producer_runner() -> None:
        try:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                list(pool.map(_prep_one, candidates))
        finally:
            out_q.put(_SENTINEL)

    t0 = time.perf_counter()
    added = 0
    no_face = 0
    processed = 0
    since_checkpoint = 0

    log.info(
        "Super-fast indexing %d portraits (workers=%d, batch_size=%d, in_memory=%s)...",
        len(candidates),
        workers,
        batch_size,
        in_memory,
    )

    prod_thread = threading.Thread(target=_producer_runner, daemon=True)
    prod_thread.start()

    batch_ids: list[int] = []
    batch_crops: list[np.ndarray] = []

    def _flush_batch() -> None:
        nonlocal added, since_checkpoint
        if not batch_crops:
            return
        embs = engine.embed_aligned_batch(batch_crops, use_flip_tta=False, batch_size=batch_size)
        for tid, emb in zip(batch_ids, embs):
            existing_map[tid] = emb
            added += 1
            since_checkpoint += 1
        batch_ids.clear()
        batch_crops.clear()

        if since_checkpoint >= checkpoint_every:
            _save_index(index_npz, index_meta, existing_map, len(people))
            since_checkpoint = 0
            elapsed = max(0.01, time.perf_counter() - t0)
            log.info(
                "[%d/%d] Checkpoint saved | Indexed: %d (no-face: %d) | %.1f img/s | Total: %d",
                processed,
                len(candidates),
                added,
                no_face,
                processed / elapsed,
                len(existing_map),
            )

    try:
        while True:
            item = out_q.get()
            if item is _SENTINEL:
                break
            tid, crop = item
            processed += 1
            if crop is None:
                no_face += 1
            else:
                batch_ids.append(tid)
                batch_crops.append(crop)
                if len(batch_crops) >= batch_size:
                    _flush_batch()

            if processed % 250 == 0 and since_checkpoint < checkpoint_every:
                elapsed = max(0.01, time.perf_counter() - t0)
                log.info(
                    "[%d/%d] Indexed %d new faces (no-face: %d) | %.1f img/s | Total: %d",
                    processed,
                    len(candidates),
                    added,
                    no_face,
                    processed / elapsed,
                    len(existing_map),
                )

        _flush_batch()
    except KeyboardInterrupt:
        stop_event.set()
        _flush_batch()
        log.warning("Interrupted — saving progress (%d indexed faces)...", len(existing_map))
    finally:
        prod_thread.join(timeout=5)

    if not existing_map:
        log.warning("No face embeddings extracted. Make sure portraits exist in %s.", faces_dir)
        return {"indexed_people": 0}

    meta = _save_index(index_npz, index_meta, existing_map, len(people))
    elapsed = max(0.01, time.perf_counter() - t0)
    log.info(
        "Saved %s (%d indexed 512-D ArcFace faces in %.1fs, %.1f img/s).",
        index_npz.resolve(),
        len(existing_map),
        elapsed,
        processed / elapsed,
    )
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Build super-fast overlapped 512-D ArcFace embedding index.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"), help="Data folder (default: ./data).")
    parser.add_argument("--model", type=str, default="w600k_r50", help="ArcFace ONNX model (default: w600k_r50).")
    parser.add_argument("--limit", type=int, default=0, help="Max new people to index in this run (0 = all).")
    parser.add_argument("--workers", type=int, default=24, help="Parallel download+alignment threads (default: 24).")
    parser.add_argument("--batch-size", type=int, default=64, help="ONNX ArcFace batch size (default: 64).")
    parser.add_argument("--checkpoint-every", type=int, default=1000, help="Save .npz checkpoint every N faces (default: 1000).")
    parser.add_argument("--in-memory", action="store_true", help="Stream portraits in RAM without saving data/faces/*.jpg (fastest for GitHub Actions).")
    parser.add_argument("--no-download", action="store_true", help="Only index already-downloaded data/faces/*.jpg files.")
    parser.add_argument("--rebuild", action="store_true", help="Recompute all embeddings from scratch.")
    args = parser.parse_args()
    build_index(
        data_dir=args.data_dir,
        model_name=args.model,
        rebuild=args.rebuild,
        limit=max(0, args.limit),
        workers=max(1, min(48, args.workers)),
        batch_size=max(1, min(128, args.batch_size)),
        checkpoint_every=max(100, args.checkpoint_every),
        download_missing=not args.no_download,
        in_memory=args.in_memory,
    )


if __name__ == "__main__":
    main()
