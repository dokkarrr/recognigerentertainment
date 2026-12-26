# recognigerentertainment — Entertainment Industry Face Recognition

Recognize **actors, actresses, directors, writers, producers, and entertainment industry professionals from all countries** in:
- Screenshots & photos (`.jpg`, `.png`, `.webp`, `.bmp`)
- Offline local videos (`.mp4`, `.mkv`, `.avi`, `.mov`, `.webm`)
- Online videos (YouTube, Vimeo, social clips, direct URLs via `yt-dlp`)

## Project Structure
- `collector.py` — Collects global entertainment people (all professions & countries) from TMDB Daily Exports / TMDB API with automatic portrait fallback (**TMDB → TMDB Images → IMDb → Wikipedia → Wikidata P18**). Prompts interactively for how many new people to extract, guarantees every saved person has a portrait URL, and writes a compact 4-line JSON format to `data/people.json`.
- `face_indexer.py` — Extracts L2-normalized face embeddings into `data/face_index.npz` + `data/face_index_meta.json`. Automatically downloads missing portraits from `profile_url` and uses **InsightFace (`buffalo_l`)** when installed or falls back automatically to **OpenCV YuNet + SFace** (ONNX).
- `recognizer.py` — Multi-face recognition engine for images, offline videos, and online video URLs.
- `gui_app.py` — Dark-themed **PyQt6** desktop GUI with Image, Video (Offline + Online URL), and Database Collector/Indexer tabs.
- `.github/workflows/collect_and_index.yml` — GitHub Actions workflow to collect people, build embeddings, and commit updates automatically.

## `data/people.json` Format
```json
[
  {
    "slno,tmdb_id,imdb_id": [1, 190, "nm0000142"],
    "name,profession,country": ["Clint Eastwood", "Acting", "USA"],
    "place_of_birth,birthday": ["San Francisco, California, USA", "1930-05-31"],
    "profile_url": "https://image.tmdb.org/t/p/w500/8TwdCfeOZH7ucRlfLZ6wObxa7cO.jpg"
  }
]
```

## Quick Start (Desktop)
```powershell
pip install -r requirements.txt

# 1. Collect entertainment people (prompts for count if --count is omitted)
python collector.py --download-photos

# 2. Build or update the face recognition embedding index (incremental & resumable)
python face_indexer.py

# 3. Launch the PyQt6 Desktop GUI
python gui_app.py
```

## CLI Recognition (Headless)
```powershell
# Recognize faces in a screenshot/photo
python recognizer.py --image path/to/screenshot.jpg

# Recognize faces in an offline video
python recognizer.py --video path/to/movie_clip.mp4 --interval 2.0

# Recognize faces in an online video URL
python recognizer.py --url "https://www.youtube.com/watch?v=..." --interval 2.0
```
