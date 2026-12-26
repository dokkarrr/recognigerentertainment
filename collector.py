"""
Entertainment Industry Face Recognition — Global People Collector

Collects ALL entertainment industry professionals from ALL countries
(actors, actresses, directors, writers, producers, cinematographers, composers, etc.)
using TMDB Daily Person Exports (public database) + TMDB Public API only.

Saves:
  - data/people.json        : Compact 4-line person metadata (slno, TMDB ID, IMDb ID, name, profession, country, birth, photo)
  - data/faces/{id}.jpg     : Downloaded portrait photos for face recognition indexing

Usage:
  python collector.py --count 500 --download-photos
  python collector.py --count 25000 --use-export --download-photos
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import gzip
import heapq
import json
import logging
import os
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import requests
from dotenv import load_dotenv
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("entface.collector")

TMDB_BASE_URL = "https://api.themoviedb.org/3"
TMDB_IMAGE_BASE = "https://image.tmdb.org/t/p/w500"
TMDB_EXPORT_URL_TEMPLATE = "https://files.tmdb.org/p/exports/person_ids_{date_str}.json.gz"

DEFAULT_TMDB_API_KEY = "2511af6b6a5c81cd5d6998c708120f71"
DEFAULT_TMDB_READ_ACCESS_TOKEN = (
    "eyJhbGciOiJIUzI1NiJ9.eyJhdWQiOiIyNTExYWY2YjZhNWM4MWNkNWQ2OTk4YzcwODEyMGY3MSIs"
    "Im5iZiI6MTY5MjczOTU5OC44MDQsInN1YiI6IjY0ZTUyODBlMDZmOTg0MDEyZDcwZTk2NyIsInNjb"
    "3BlcyI6WyJhcGlfcmVhZCJdLCJ2ZXJzaW9uIjoxfQ.azNwY_Fb2HZwGR6-GVy3JQMenQUSwUWPn2GmJr7e1l8"
)
TMDB_MAX_PAGE = 500


# ---------------------------------------------------------------------------
# Thread-safe HTTP Client (Pool size 80 -> zero urllib3 pool warnings)
# ---------------------------------------------------------------------------
class RateLimitedClient:
    def __init__(self, min_interval_sec: float = 0.02, headers: dict[str, str] | None = None):
        self.min_interval_sec = min_interval_sec
        self._last_req_ts = 0.0
        self._lock = threading.Lock()
        self.session = requests.Session()
        if headers:
            self.session.headers.update(headers)

        retry = Retry(
            total=6,
            backoff_factor=0.6,
            status_forcelist=(429, 500, 502, 503, 504),
            allowed_methods=("GET", "POST"),
        )
        adapter = HTTPAdapter(max_retries=retry, pool_connections=80, pool_maxsize=80)
        self.session.mount("https://", adapter)
        self.session.mount("http://", adapter)

    def _throttle(self) -> None:
        with self._lock:
            elapsed = time.monotonic() - self._last_req_ts
            if elapsed < self.min_interval_sec:
                time.sleep(self.min_interval_sec - elapsed)
            self._last_req_ts = time.monotonic()

    def get_json(self, url: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        self._throttle()
        resp = self.session.get(url, params=params, timeout=20)
        resp.raise_for_status()
        return resp.json()

    def download_file(self, url: str, dest: Path) -> bool:
        if dest.exists() and dest.stat().st_size > 0:
            return True
        try:
            resp = self.session.get(url, timeout=30)
            if resp.status_code != 200 or not resp.content:
                return False
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(resp.content)
            return True
        except requests.RequestException:
            return False


# ---------------------------------------------------------------------------
# Resumable People Store (data/people.json)
# ---------------------------------------------------------------------------
def parse_person_entry(entry: dict[str, Any]) -> dict[str, Any] | None:
    """Normalizes a person record from either the compact 4-line JSON format or legacy flat format."""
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
        return {
            "sl_no": entry.get("sl_no"),
            "tmdb_id": int(entry["tmdb_id"]),
            "imdb_id": entry.get("imdb_id"),
            "name": entry.get("name") or "Unknown",
            "profession": entry.get("profession") or "Entertainment",
            "country": entry.get("country") or "Unknown",
            "place_of_birth": entry.get("place_of_birth"),
            "birthday": entry.get("birthday"),
            "profile_url": entry.get("profile_url"),
        }
    return None


def format_people_json(records: Iterable[dict[str, Any]]) -> str:
    """Serializes people records into the compact 4-line-per-person valid JSON format."""
    blocks: list[str] = []
    for sl_no, rec in enumerate(records, start=1):
        line1 = json.dumps([sl_no, int(rec["tmdb_id"]), rec.get("imdb_id")], ensure_ascii=False)
        line2 = json.dumps(
            [rec.get("name") or "Unknown", rec.get("profession") or "Entertainment", rec.get("country") or "Unknown"],
            ensure_ascii=False,
        )
        line3 = json.dumps([rec.get("place_of_birth"), rec.get("birthday")], ensure_ascii=False)
        line4 = json.dumps(rec.get("profile_url"), ensure_ascii=False)
        block = (
            "  {\n"
            f'    "slno,tmdb_id,imdb_id": {line1},\n'
            f'    "name,profession,country": {line2},\n'
            f'    "place_of_birth,birthday": {line3},\n'
            f'    "profile_url": {line4}\n'
            "  }"
        )
        blocks.append(block)
    if not blocks:
        return "[]\n"
    return "[\n" + ",\n".join(blocks) + "\n]\n"


class PeopleStore:
    def __init__(self, output_dir: Path):
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.people_path = self.output_dir / "people.json"
        self.faces_dir = self.output_dir / "faces"
        self._lock = threading.Lock()
        self._dirty = False
        self.people: dict[int, dict[str, Any]] = self._load(self.people_path)

    @staticmethod
    def _load(path: Path) -> dict[int, dict[str, Any]]:
        if not path.exists():
            return {}
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(raw, list):
                loaded: dict[int, dict[str, Any]] = {}
                for entry in raw:
                    if not isinstance(entry, dict):
                        continue
                    parsed = parse_person_entry(entry)
                    if parsed is not None:
                        loaded[parsed["tmdb_id"]] = parsed
                return loaded
        except (json.JSONDecodeError, OSError, ValueError) as exc:
            log.warning("Could not load %s (%s); starting fresh.", path.name, exc)
        return {}

    @staticmethod
    def _atomic_write_text(path: Path, payload: str) -> None:
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(payload, encoding="utf-8")
        for attempt in range(5):
            try:
                os.replace(tmp, path)
                return
            except PermissionError:
                time.sleep(0.15 * (2**attempt))
        try:
            path.write_text(payload, encoding="utf-8")
        finally:
            tmp.unlink(missing_ok=True)

    def upsert(self, record: dict[str, Any]) -> None:
        with self._lock:
            self.people[int(record["tmdb_id"])] = record
            self._dirty = True

    def save(self) -> None:
        with self._lock:
            if not self._dirty or not self.people:
                return
            payload = format_people_json(self.people.values())
            self._atomic_write_text(self.people_path, payload)
            self._dirty = False


# ---------------------------------------------------------------------------
# TMDB + Wikidata Collector
# ---------------------------------------------------------------------------
def _extract_country(place_of_birth: str | None) -> str:
    if not place_of_birth:
        return "Unknown"
    parts = [p.strip() for p in place_of_birth.split(",") if p.strip()]
    return parts[-1] if parts else "Unknown"


def _extract_year(date_str: str | None) -> int | None:
    if date_str and len(date_str) >= 4 and date_str[:4].isdigit():
        return int(date_str[:4])
    return None


def _build_top_works(combined_credits: dict[str, Any], max_works: int = 15) -> list[dict[str, Any]]:
    """Extracts top notable works across both cast (acting) and crew (directing/writing/producing)."""
    seen: dict[tuple[str, int], dict[str, Any]] = {}

    for role_group, items in (
        ("cast", combined_credits.get("cast", [])),
        ("crew", combined_credits.get("crew", [])),
    ):
        for item in items:
            mtype = item.get("media_type")
            tid = item.get("id")
            if mtype not in {"movie", "tv"} or not tid:
                continue
            key = (mtype, int(tid))
            role_label = item.get("character") if role_group == "cast" else item.get("job")
            pop = float(item.get("popularity") or 0.0)
            year = _extract_year(item.get("release_date") or item.get("first_air_date"))
            title = item.get("title") or item.get("name") or "Unknown"

            prev = seen.get(key)
            if prev is None or pop > prev["_pop"]:
                seen[key] = {
                    "tmdb_id": int(tid),
                    "media_type": mtype,
                    "title": title,
                    "year": year,
                    "role": role_label or ("Actor" if role_group == "cast" else "Crew"),
                    "_pop": pop,
                }

    ranked = sorted(seen.values(), key=lambda x: (x["_pop"], x["year"] or 0), reverse=True)[:max_works]
    for w in ranked:
        w.pop("_pop", None)
    return ranked


class EntertainmentPeopleCollector:
    def __init__(self, api_key: str, read_access_token: str | None = None):
        self.api_key = api_key
        headers = {"Accept": "application/json"}
        if read_access_token:
            headers["Authorization"] = f"Bearer {read_access_token}"
        self.client = RateLimitedClient(min_interval_sec=0.02, headers=headers)

    def _params(self, extra: dict[str, Any] | None = None) -> dict[str, Any]:
        params = {"api_key": self.api_key, "language": "en-US"}
        if extra:
            params.update(extra)
        return params

    def download_person_export(self, cache_dir: Path, max_age_hours: int = 24) -> Path:
        cache_dir.mkdir(parents=True, exist_ok=True)
        export_path = cache_dir / "person_ids_export.json.gz"
        if export_path.exists() and export_path.stat().st_size > 0:
            if (time.time() - export_path.stat().st_mtime) < max_age_hours * 3600:
                log.info("Using cached TMDB daily export: %s", export_path.name)
                return export_path

        now_utc = datetime.now(timezone.utc)
        for days_back in range(4):
            date_str = (now_utc - timedelta(days=days_back)).strftime("%m_%d_%Y")
            url = TMDB_EXPORT_URL_TEMPLATE.format(date_str=date_str)
            log.info("Downloading TMDB daily person export (%s)...", date_str)
            try:
                resp = self.client.session.get(url, stream=True, timeout=90)
                if resp.status_code != 200:
                    continue
                tmp = export_path.with_suffix(".gz.tmp")
                with tmp.open("wb") as fh:
                    for chunk in resp.iter_content(chunk_size=1024 * 256):
                        if chunk:
                            fh.write(chunk)
                os.replace(tmp, export_path)
                return export_path
            except requests.RequestException as exc:
                log.warning("Export download failed for %s (%s)", date_str, exc)

        raise RuntimeError("Could not download TMDB Daily Person Export.")

    def discover_from_export(self, target_count: int, cache_dir: Path, skip_ids: set[int]) -> Iterable[int]:
        export_path = self.download_person_export(cache_dir)
        log.info("Scanning TMDB daily export for top %d new entertainment people worldwide...", target_count)

        def _iter_rows() -> Iterable[tuple[float, int]]:
            with gzip.open(export_path, "rt", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if obj.get("adult"):
                        continue
                    pid = obj.get("id")
                    if pid is None:
                        continue
                    pid_int = int(pid)
                    if pid_int in skip_ids:
                        continue
                    yield (float(obj.get("popularity") or 0.0), pid_int)

        top = heapq.nlargest(target_count, _iter_rows(), key=lambda x: x[0])
        for _pop, pid in top:
            yield pid

    def discover_popular(self, target_count: int, skip_ids: set[int]) -> Iterable[int]:
        endpoint = f"{TMDB_BASE_URL}/person/popular"
        yielded = 0
        seen: set[int] = set()
        for page in range(1, TMDB_MAX_PAGE + 1):
            data = self.client.get_json(endpoint, self._params({"page": page}))
            results = data.get("results", [])
            if not results:
                break
            for p in results:
                pid = int(p["id"])
                if pid in seen or pid in skip_ids:
                    continue
                seen.add(pid)
                yield pid
                yielded += 1
                if yielded >= target_count:
                    return

    def fetch_person_full(self, person_id: int) -> dict[str, Any]:
        return self.client.get_json(
            f"{TMDB_BASE_URL}/person/{person_id}",
            self._params({"append_to_response": "external_ids,images"}),
        )

    def resolve_tmdb_portrait_url(self, tmdb_data: dict[str, Any] | None) -> str | None:
        """Resolves a person's portrait URL strictly from TMDB (profile_path or images.profiles)."""
        if not tmdb_data:
            return None
        profile_path = tmdb_data.get("profile_path")
        if profile_path:
            return f"{TMDB_IMAGE_BASE}{profile_path}"
        for prof in (tmdb_data.get("images") or {}).get("profiles", []):
            fp = prof.get("file_path")
            if fp:
                return f"{TMDB_IMAGE_BASE}{fp}"
        return None


# ---------------------------------------------------------------------------
# Main Runner
# ---------------------------------------------------------------------------
@dataclass
class CollectConfig:
    count: int
    output_dir: Path
    download_photos: bool
    use_export: bool
    workers: int
    fix_missing_photos: bool = False


def repair_existing_missing_photos(
    collector: EntertainmentPeopleCollector,
    store: PeopleStore,
    download_photos: bool,
) -> tuple[int, int]:
    """Checks missing profile_url entries via TMDB only and removes any without a TMDB portrait."""
    missing = [rec for rec in store.people.values() if not rec.get("profile_url")]
    if not missing:
        return 0, 0

    log.info("Checking %d existing people missing profile_url via TMDB...", len(missing))
    repaired = 0
    removed = 0

    for rec in missing:
        pid = int(rec["tmdb_id"])
        name = rec.get("name") or "Unknown"
        tmdb_data: dict[str, Any] | None = None
        try:
            tmdb_data = collector.fetch_person_full(pid)
        except requests.RequestException:
            pass

        url = collector.resolve_tmdb_portrait_url(tmdb_data)
        if url:
            if download_photos and not collector.client.download_file(url, store.faces_dir / f"{pid}.jpg"):
                url = None

        if url:
            rec["profile_url"] = url
            if tmdb_data and not rec.get("imdb_id"):
                rec["imdb_id"] = (tmdb_data.get("external_ids") or {}).get("imdb_id") or tmdb_data.get("imdb_id")
            store.upsert(rec)
            repaired += 1
            log.info("  Fixed photo for %s (%d) via TMDB", name, pid)
        else:
            store.people.pop(pid, None)
            store._dirty = True
            removed += 1
            log.info("  Removed %s (%d): no TMDB portrait found", name, pid)

    store.save()
    return repaired, removed


def run_collect(cfg: CollectConfig) -> None:
    load_dotenv()
    api_key = os.getenv("TMDB_API_KEY") or DEFAULT_TMDB_API_KEY
    token = os.getenv("TMDB_READ_ACCESS_TOKEN") or DEFAULT_TMDB_READ_ACCESS_TOKEN

    collector = EntertainmentPeopleCollector(api_key=api_key, read_access_token=token)
    store = PeopleStore(cfg.output_dir)

    existing_repaired = 0
    existing_removed = 0
    if cfg.fix_missing_photos or any(not r.get("profile_url") for r in store.people.values()):
        existing_repaired, existing_removed = repair_existing_missing_photos(collector, store, cfg.download_photos)
        log.info("Existing DB photo check: repaired=%d, removed_no_pic=%d", existing_repaired, existing_removed)
        if cfg.count == 0:
            print("\n========== Entertainment People Summary ==========")
            print(f"  File              : {store.people_path.resolve()}")
            print(f"  Repaired (pic)    : {existing_repaired}")
            print(f"  Removed (no pic)  : {existing_removed}")
            print(f"  Total people now  : {len(store.people)}")
            print("==================================================\n")
            return

    start_total = len(store.people)
    skip_ids = set(store.people.keys())
    oversample_target = max(cfg.count, int(cfg.count * 1.4) + 50)
    use_export = cfg.use_export or (start_total + oversample_target) > (TMDB_MAX_PAGE * 20)

    if use_export:
        id_stream = iter(collector.discover_from_export(oversample_target, cfg.output_dir, skip_ids))
    else:
        id_stream = iter(collector.discover_popular(oversample_target, skip_ids))

    log.info(
        "Collecting %d new entertainment people WITH TMDB photos (current: %d -> target: %d, workers: %d)...",
        cfg.count,
        start_total,
        start_total + cfg.count,
        cfg.workers,
    )

    ok_count = 0
    skipped_no_photo = 0
    failed_count = 0
    photos_downloaded = 0

    def _process_batch_item(pid: int) -> tuple[dict[str, Any] | None, str]:
        try:
            data = collector.fetch_person_full(pid)
        except requests.RequestException as exc:
            log.warning("Failed person:%d (%s)", pid, exc)
            return None, "failed"

        name = data.get("name") or "Unknown"
        profession = data.get("known_for_department") or "Entertainment"
        pob = data.get("place_of_birth")
        country = _extract_country(pob)
        imdb_id = (data.get("external_ids") or {}).get("imdb_id") or data.get("imdb_id")
        profile_url = collector.resolve_tmdb_portrait_url(data)

        record = {
            "tmdb_id": pid,
            "imdb_id": imdb_id,
            "name": name,
            "profession": profession,
            "country": country,
            "place_of_birth": pob,
            "birthday": data.get("birthday"),
            "profile_url": profile_url,
        }

        if not profile_url:
            return record, "missing_photo"

        if cfg.download_photos:
            dest = store.faces_dir / f"{pid}.jpg"
            if not collector.client.download_file(profile_url, dest):
                return record, "missing_photo"

        return record, "tmdb"

    try:
        while ok_count < cfg.count:
            remaining_needed = cfg.count - ok_count
            batch_size = min(50, max(remaining_needed, 12))
            batch_pids: list[int] = []
            for _ in range(batch_size):
                try:
                    batch_pids.append(next(id_stream))
                except StopIteration:
                    break
            if not batch_pids:
                break

            with ThreadPoolExecutor(max_workers=cfg.workers) as pool:
                results = list(pool.map(_process_batch_item, batch_pids))

            for rec, status in results:
                if status == "failed" or rec is None:
                    failed_count += 1
                    continue
                if status == "missing_photo":
                    skipped_no_photo += 1
                    continue
                if ok_count >= cfg.count:
                    break
                store.upsert(rec)
                ok_count += 1
                if cfg.download_photos:
                    photos_downloaded += 1
                if ok_count % 25 == 0 or ok_count == cfg.count:
                    log.info(
                        "[%d/%d] Collected %s (%s, %s) | Photos: %d | Removed(no pic): %d",
                        ok_count,
                        cfg.count,
                        rec["name"],
                        rec["profession"],
                        rec["country"],
                        photos_downloaded,
                        skipped_no_photo,
                    )

            store.save()
    except KeyboardInterrupt:
        log.warning("Interrupted — saving progress...")
    finally:
        store.save()
        professions: dict[str, int] = {}
        countries: set[str] = set()
        for rec in store.people.values():
            prof = rec.get("profession") or "Other"
            professions[prof] = professions.get(prof, 0) + 1
            if rec.get("country") and rec["country"] != "Unknown":
                countries.add(rec["country"])

        total_removed = existing_removed + skipped_no_photo
        print("\n========== Entertainment People Summary ==========")
        print(f"  File              : {store.people_path.resolve()}")
        print(f"  Requested         : {cfg.count}")
        print(f"  People before     : {start_total}")
        print(f"  New collected     : {ok_count}")
        print(f"  Removed (no pic)  : {total_removed} (existing removed: {existing_removed}, new skipped: {skipped_no_photo})")
        if failed_count:
            print(f"  Failed (API err)  : {failed_count}")
        print(f"  Total people now  : {len(store.people)}")
        print(f"  Countries covered : {len(countries)}")
        print(f"  Photos downloaded : {photos_downloaded}")
        top_profs = sorted(professions.items(), key=lambda x: x[1], reverse=True)[:6]
        print(f"  Top professions   : {', '.join(f'{k}: {v}' for k, v in top_profs)}")
        print("==================================================\n")


def _prompt_count(default: int = 200) -> int:
    while True:
        try:
            raw = input(f"How many new people to extract? [default: {default}]: ").strip()
        except EOFError:
            return default
        if not raw:
            return default
        if raw.isdigit():
            return int(raw)
        print("Please enter a valid whole number (e.g. 50, 200, 1000).")


def parse_args() -> CollectConfig:
    parser = argparse.ArgumentParser(
        description="Collect global entertainment industry people using TMDB Public API & Daily Person Export."
    )
    parser.add_argument(
        "--count",
        type=int,
        default=None,
        help="Number of NEW people to collect. If omitted in terminal, prompts before running.",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("data"), help="Output directory (default: ./data).")
    parser.add_argument("--download-photos", action="store_true", help="Download portrait images into data/faces/.")
    parser.add_argument("--use-export", action="store_true", help="Use TMDB Daily Person Export (public database).")
    parser.add_argument("--fix-missing-photos", action="store_true", help="Check or prune existing people missing profile_url.")
    parser.add_argument("--workers", type=int, default=12, help="Concurrent worker threads (default: 12).")
    args = parser.parse_args()

    if args.count is None:
        count = _prompt_count(default=200) if sys.stdin.isatty() else 200
    else:
        count = max(0, args.count)

    return CollectConfig(
        count=count,
        output_dir=args.output_dir,
        download_photos=args.download_photos,
        use_export=args.use_export,
        workers=max(1, min(32, args.workers)),
        fix_missing_photos=args.fix_missing_photos,
    )


if __name__ == "__main__":
    run_collect(parse_args())
