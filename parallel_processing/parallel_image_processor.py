"""
Parallel Image Downloader & Processor
======================================
Python 3.14+ | ThreadPoolExecutor (I/O download) + ProcessPoolExecutor (CPU processing)

Install deps:
    pip install requests pillow
"""

import os
import time
import hashlib
import logging
import mimetypes
from pathlib import Path
from dataclasses import dataclass, field
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor, as_completed

import requests
from PIL import Image, ImageFilter, ImageOps, ExifTags

# ─────────────────────────────────────────────────────────────
# CONFIGURATION — edit this section
# ─────────────────────────────────────────────────────────────

IMAGE_URLS: list[str] = [
    # Add your URLs here:
    # "https://example.com/photo1.jpg",
    # "https://example.com/photo2.png",

    "https://images.unsplash.com/photo-1516117172878-fd2c41f4a759?w=1920&h=1080&fit=crop",
    "https://images.unsplash.com/photo-1532009324734-20a7a5813719?w=1920&h=1080&fit=crop",
    "https://images.unsplash.com/photo-1524429656589-6633a470097c?w=1920&h=1080&fit=crop",
    "https://images.unsplash.com/photo-1530224264768-7ff8c1789d79?w=1920&h=1080&fit=crop",
    "https://images.unsplash.com/photo-1564135624576-c5c88640f235?w=1920&h=1080&fit=crop",
    "https://images.unsplash.com/photo-1541698444083-023c97d3f4b6?w=1920&h=1080&fit=crop",
    "https://images.unsplash.com/photo-1522364723953-452d3431c267?w=1920&h=1080&fit=crop",
    "https://images.unsplash.com/photo-1493976040374-85c8e12f0c0e?w=1920&h=1080&fit=crop",
    "https://images.unsplash.com/photo-1530122037265-a5f1f91d3b99?w=1920&h=1080&fit=crop",
    "https://images.unsplash.com/photo-1516972810927-80185027ca84?w=1920&h=1080&fit=crop",
    "https://images.unsplash.com/photo-1550439062-609e1531270e?w=1920&h=1080&fit=crop",
    "https://images.unsplash.com/photo-1549692520-acc6669e2f0c?w=1920&h=1080&fit=crop",   
]


CONFIG = {
    # Directories
    "download_dir":     Path("downloads"),
    "output_dir":       Path("output"),

    # Parallelism (auto-scaled to your CPU count)
    "download_workers": min(16, (os.cpu_count() or 4) * 2),  # threads (I/O bound)
    "process_workers":  os.cpu_count() or 4,                  # processes (CPU bound)

    # Download settings
    "timeout":          30,       # seconds per request
    "max_retries":      3,        # with exponential back-off
    "chunk_size":       8_192,    # streaming chunk size in bytes

    # ── Processing toggles ────────────────────────────────
    "resize":           True,
    "resize_size":      (800, 800),   # max width × height, aspect-ratio preserved

    "convert_format":   True,
    "output_format":    "JPEG",       # JPEG | PNG | WEBP

    "grayscale":        False,
    "apply_filter":     False,
    "filter_type":      "SHARPEN",    # SHARPEN | BLUR | EDGE_ENHANCE | CONTOUR

    "extract_metadata": True,
    "jpeg_quality":     85,           # 1–95 (JPEG / WEBP)
}

# ─────────────────────────────────────────────────────────────
# LOGGING
# ─────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("pipeline.log", encoding="utf-8"),
    ],
)
log = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────
# DATA CLASSES
# ─────────────────────────────────────────────────────────────

@dataclass
class DownloadResult:
    url:        str
    success:    bool
    local_path: Path | None = None
    error:      str         = ""
    size_bytes: int         = 0


@dataclass
class ProcessResult:
    source_path:  Path
    success:      bool
    output_path:  Path | None = None
    error:        str         = ""
    metadata:     dict        = field(default_factory=dict)


# ─────────────────────────────────────────────────────────────
# STAGE 1 — DOWNLOAD  (ThreadPoolExecutor — I/O bound)
# ─────────────────────────────────────────────────────────────

def _filename_from_url(url: str) -> str:
    stem = Path(url.split("?")[0]).name or "image"
    uid  = hashlib.md5(url.encode()).hexdigest()[:8]
    return f"{Path(stem).stem}_{uid}{Path(stem).suffix}"


def download_image(url: str, dest_dir: Path, cfg: dict) -> DownloadResult:
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / _filename_from_url(url)

    for attempt in range(1, cfg["max_retries"] + 1):
        try:
            with requests.get(url, stream=True, timeout=cfg["timeout"]) as resp:
                resp.raise_for_status()

                ct = resp.headers.get("Content-Type", "")
                if not ct.startswith("image/"):
                    guessed, _ = mimetypes.guess_type(url)
                    if not (guessed and guessed.startswith("image/")):
                        return DownloadResult(url=url, success=False,
                                              error=f"Non-image content-type: {ct}")

                total = 0
                with open(dest, "wb") as fh:
                    for chunk in resp.iter_content(chunk_size=cfg["chunk_size"]):
                        fh.write(chunk)
                        total += len(chunk)

            log.info("✔ Downloaded  %s  (%d KB)", dest.name, total // 1024)
            return DownloadResult(url=url, success=True,
                                  local_path=dest, size_bytes=total)

        except Exception as exc:
            log.warning("Attempt %d/%d failed for %s: %s",
                        attempt, cfg["max_retries"], url, exc)
            time.sleep(2 ** attempt)   # exponential back-off

    return DownloadResult(url=url, success=False,
                          error=f"Failed after {cfg['max_retries']} attempts")


def download_all(urls: list[str], cfg: dict) -> list[DownloadResult]:
    with ThreadPoolExecutor(max_workers=cfg["download_workers"]) as pool:
        futures = {pool.submit(download_image, url, cfg["download_dir"], cfg): url
                   for url in urls}
        return [fut.result() for fut in as_completed(futures)]


# ─────────────────────────────────────────────────────────────
# STAGE 2 — PROCESS  (ProcessPoolExecutor — CPU bound)
# ─────────────────────────────────────────────────────────────

_FILTER_MAP = {
    "SHARPEN":      ImageFilter.SHARPEN,
    "BLUR":         ImageFilter.BLUR,
    "EDGE_ENHANCE": ImageFilter.EDGE_ENHANCE,
    "CONTOUR":      ImageFilter.CONTOUR,
}


def _extract_metadata(img: Image.Image) -> dict:
    meta = {"format": img.format, "mode": img.mode, "size": img.size}
    exif_raw = getattr(img, "_getexif", lambda: None)()
    if exif_raw:
        meta["exif"] = {ExifTags.TAGS.get(k, k): v for k, v in exif_raw.items()
                        if k in ExifTags.TAGS}
    return meta


def process_image(source_path: Path, output_dir: Path, cfg: dict) -> ProcessResult:
    """Runs in a worker process — must be picklable (no lambdas, no open files)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    try:
        with Image.open(source_path) as img:
            img.load()  # fully decode before leaving context manager

            metadata = _extract_metadata(img) if cfg["extract_metadata"] else {}

            # Normalize colour mode for JPEG output
            if img.mode in ("RGBA", "P") and cfg["output_format"] == "JPEG":
                img = img.convert("RGB")

            if cfg["grayscale"]:
                img = ImageOps.grayscale(img)

            if cfg["resize"]:
                img.thumbnail(cfg["resize_size"], Image.LANCZOS)

            if cfg["apply_filter"]:
                flt = _FILTER_MAP.get(cfg["filter_type"].upper())
                if flt:
                    img = img.filter(flt)

            # Build output path
            ext_map  = {"JPEG": ".jpg", "PNG": ".png", "WEBP": ".webp"}
            out_ext  = ext_map.get(cfg["output_format"], ".jpg") \
                       if cfg["convert_format"] else source_path.suffix
            out_path = output_dir / (source_path.stem + "_processed" + out_ext)

            save_kw: dict = {}
            if cfg["output_format"] in ("JPEG", "WEBP"):
                save_kw["quality"]   = cfg["jpeg_quality"]
            if cfg["output_format"] == "JPEG":
                save_kw["optimize"]  = True

            img.save(out_path,
                     format=cfg["output_format"] if cfg["convert_format"] else None,
                     **save_kw)

        log.info("✔ Processed   %s → %s", source_path.name, out_path.name)
        return ProcessResult(source_path=source_path, success=True,
                             output_path=out_path, metadata=metadata)

    except Exception as exc:
        log.error("✘ Process fail %s: %s", source_path.name, exc)
        return ProcessResult(source_path=source_path, success=False, error=str(exc))


def process_all(paths: list[Path], cfg: dict) -> list[ProcessResult]:
    with ProcessPoolExecutor(max_workers=cfg["process_workers"]) as pool:
        futures = {pool.submit(process_image, p, cfg["output_dir"], cfg): p
                   for p in paths}
        return [fut.result() for fut in as_completed(futures)]


# ─────────────────────────────────────────────────────────────
# PIPELINE
# ─────────────────────────────────────────────────────────────

def run_pipeline(urls: list[str]) -> None:
    if not urls:
        log.error("No URLs provided. Populate IMAGE_URLS at the top of the script.")
        return

    log.info("═" * 55)
    log.info("  Images           : %d", len(urls))
    log.info("  Download workers : %d (threads)", CONFIG["download_workers"])
    log.info("  Process  workers : %d (processes)", CONFIG["process_workers"])
    log.info("═" * 55)

    # Stage 1 — parallel download (network I/O)
    t0 = time.perf_counter()
    dl_results   = download_all(urls, CONFIG)
    t1 = time.perf_counter()
    ok_downloads = [r for r in dl_results if r.success]
    log.info("Download: %d/%d OK in %.1fs", len(ok_downloads), len(dl_results), t1 - t0)

    if not ok_downloads:
        log.error("Nothing downloaded — aborting.")
        return

    # Stage 2 — parallel processing (CPU)
    paths       = [r.local_path for r in ok_downloads if r.local_path]
    pr_results  = process_all(paths, CONFIG)
    t2 = time.perf_counter()
    ok_proc     = [r for r in pr_results if r.success]
    log.info("Process : %d/%d OK in %.1fs", len(ok_proc), len(pr_results), t2 - t1)

    # Final summary
    log.info("─" * 55)
    log.info("Total wall-clock time : %.2fs", t2 - t0)
    log.info("Output directory      : %s", CONFIG["output_dir"].resolve())

    for r in dl_results:
        if not r.success:
            log.warning("DL  FAIL  %s → %s", r.url, r.error)
    for r in pr_results:
        if not r.success:
            log.warning("PR  FAIL  %s → %s", r.source_path.name, r.error)


# ─────────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # if __name__ guard is REQUIRED for ProcessPoolExecutor on Windows/macOS
    run_pipeline(IMAGE_URLS)
