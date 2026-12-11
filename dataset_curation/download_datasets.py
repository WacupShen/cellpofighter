#!/usr/bin/env python3
"""
Resumable, Windows-friendly multimodal cell segmentation dataset downloader
for cellpofighter (RF-DETR-Seg Large generalist project).

Usage examples (Windows PowerShell / CMD):
  python dataset_curation/download_datasets.py --root C:\\RF_data --dry-run
  python dataset_curation/download_datasets.py --root C:\\RF_data --tier p0
  python dataset_curation/download_datasets.py --root C:\\RF_data --tier core
  python dataset_curation/download_datasets.py --root C:\\RF_data --only spacr_lcs,rfdetr_seg_large_pt
  python dataset_curation/download_datasets.py --root C:\\RF_data --status

Environment variables:
  HTTP_PROXY / HTTPS_PROXY : Optional proxy for corporate/campus networks
  HF_ENDPOINT              : Optional HuggingFace mirror (e.g. https://hf-mirror.com)
  HF_TOKEN                 : Optional HuggingFace token (not required for core datasets)
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import datetime as dt
import hashlib
import html.parser
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

USER_AGENT = "cellpofighter-downloader/1.0 (+https://github.com/WacupShen/cellpofighter)"
SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_CATALOG = SCRIPT_DIR / "dataset_sources.json"


def default_root_path() -> Path:
    if os.name == "nt":
        return Path(r"C:\RF_data")
    return Path.cwd() / "RF_data"


def format_bytes(n: Optional[int]) -> str:
    if n is None or n < 0:
        return "?"
    units = ["B", "KB", "MB", "GB", "TB"]
    v = float(n)
    for u in units:
        if v < 1024.0 or u == units[-1]:
            return f"{v:.1f} {u}"
        v /= 1024.0
    return f"{n} B"


def win_safe_path(p: Path) -> Path:
    """Apply extended-length path prefix on Windows when path exceeds 240 chars."""
    if os.name == "nt":
        s = str(p.resolve())
        if len(s) >= 240 and not s.startswith("\\\\?\\"):
            if s.startswith("\\\\"):
                return Path("\\\\?\\UNC\\" + s[2:])
            return Path("\\\\?\\" + s)
    return p


def file_hash(path: Path, algo: str) -> str:
    h = hashlib.new(algo)
    with open(win_safe_path(path), "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest().lower()


def verify_checksum(path: Path, md5: Optional[str] = None, sha256: Optional[str] = None) -> Tuple[bool, str]:
    if not path.exists():
        return False, "missing"
    if sha256:
        actual = file_hash(path, "sha256")
        if actual != sha256.lower():
            return False, f"sha256 mismatch (got {actual[:12]}, expected {sha256[:12]})"
    if md5:
        actual = file_hash(path, "md5")
        if actual != md5.lower():
            return False, f"md5 mismatch (got {actual[:12]}, expected {md5[:12]})"
    return True, "ok"


def http_get_json(url: str, timeout: int = 30, headers: Optional[Dict[str, str]] = None) -> Any:
    hdrs = {"User-Agent": USER_AGENT, "Accept": "application/json"}
    if headers:
        hdrs.update(headers)
    req = urllib.request.Request(url, headers=hdrs)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def download_file_resumable(
    url: str,
    dest: Path,
    *,
    expected_size: Optional[int] = None,
    md5: Optional[str] = None,
    sha256: Optional[str] = None,
    timeout: int = 60,
    retries: int = 4,
    verify: bool = True,
    headers: Optional[Dict[str, str]] = None,
    quiet: bool = False,
) -> Tuple[bool, str]:
    """Download a single URL to dest with HTTP Range resume and checksum check."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    safe_dest = win_safe_path(dest)

    # Already complete?
    if safe_dest.exists() and safe_dest.stat().st_size > 0:
        size_ok = expected_size is None or safe_dest.stat().st_size == expected_size
        if size_ok:
            if verify and (md5 or sha256):
                ok, msg = verify_checksum(dest, md5=md5, sha256=sha256)
                if ok:
                    if not quiet:
                        print(f"    [SKIP] {dest.name} (verified {format_bytes(safe_dest.stat().st_size)})")
                    return True, "cached_verified"
                print(f"    [WARN] {dest.name} failed checksum ({msg}); re-downloading...")
                safe_dest.unlink(missing_ok=True)
            else:
                if not quiet:
                    print(f"    [SKIP] {dest.name} ({format_bytes(safe_dest.stat().st_size)})")
                return True, "cached"

    part = dest.with_name(dest.name + ".part")
    safe_part = win_safe_path(part)

    for attempt in range(1, retries + 1):
        try:
            existing = safe_part.stat().st_size if safe_part.exists() else 0
            req_headers = {"User-Agent": USER_AGENT}
            if headers:
                req_headers.update(headers)
            if existing > 0:
                req_headers["Range"] = f"bytes={existing}-"

            req = urllib.request.Request(url, headers=req_headers)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                status = getattr(resp, "status", 200)
                if status == 206:
                    mode = "ab"
                    content_len = resp.headers.get("Content-Length")
                    total = existing + int(content_len) if content_len and content_len.isdigit() else expected_size
                else:
                    # Server ignored Range or fresh download
                    mode = "wb"
                    existing = 0
                    content_len = resp.headers.get("Content-Length")
                    total = int(content_len) if content_len and content_len.isdigit() else expected_size

                downloaded = existing
                t0 = time.monotonic()
                last_print = 0.0
                with open(safe_part, mode) as out:
                    while True:
                        chunk = resp.read(1024 * 256)
                        if not chunk:
                            break
                        out.write(chunk)
                        downloaded += len(chunk)
                        now = time.monotonic()
                        if not quiet and (now - last_print >= 1.5):
                            elapsed = max(now - t0, 1e-3)
                            speed = (downloaded - existing) / elapsed
                            pct = f"{100.0 * downloaded / total:5.1f}%" if total else "  ?  "
                            print(
                                f"\r    [DOWN] {dest.name}: {pct} ({format_bytes(downloaded)}/{format_bytes(total)}) "
                                f"@ {format_bytes(int(speed))}/s   ",
                                end="",
                                flush=True,
                            )
                            last_print = now

                if not quiet:
                    print(f"\r    [DONE] {dest.name}: {format_bytes(downloaded)}                                        ")

            if expected_size is not None and safe_part.stat().st_size != expected_size:
                raise IOError(
                    f"size mismatch for {dest.name}: got {safe_part.stat().st_size}, expected {expected_size}"
                )

            if verify and (md5 or sha256):
                ok, msg = verify_checksum(part, md5=md5, sha256=sha256)
                if not ok:
                    safe_part.unlink(missing_ok=True)
                    raise IOError(f"checksum failed for {dest.name}: {msg}")

            safe_part.replace(safe_dest)
            return True, "downloaded"

        except urllib.error.HTTPError as e:
            if e.code == 416 and safe_part.exists():
                # Requested range not satisfiable -> likely already finished or stale .part
                if expected_size and safe_part.stat().st_size == expected_size:
                    safe_part.replace(safe_dest)
                    return True, "downloaded"
                safe_part.unlink(missing_ok=True)
            msg = f"HTTP {e.code}: {e.reason}"
            if not quiet:
                print(f"\n    [RETRY {attempt}/{retries}] {dest.name} -> {msg}")
            if e.code in (401, 403, 404):
                if attempt >= 2:
                    return False, msg
        except Exception as e:
            msg = str(e)
            if not quiet:
                print(f"\n    [RETRY {attempt}/{retries}] {dest.name} -> {msg}")

        time.sleep(min(2 ** attempt, 15))

    return False, f"failed after {retries} retries"


def safe_extract_archive(archive_path: Path, extract_dir: Path) -> Tuple[bool, str]:
    """Safely extract .zip or .tar.* archive with Zip-Slip protection."""
    marker = extract_dir / f".extracted_{archive_path.name}.ok"
    if marker.exists():
        return True, "already_extracted"

    extract_dir.mkdir(parents=True, exist_ok=True)
    name_low = archive_path.name.lower()
    base_resolved = extract_dir.resolve()

    try:
        if name_low.endswith(".zip"):
            with zipfile.ZipFile(win_safe_path(archive_path), "r") as zf:
                members = zf.infolist()
                for info in members:
                    if info.is_dir():
                        continue
                    rel = Path(info.filename)
                    # Guard against path traversal
                    target = (extract_dir / rel).resolve()
                    try:
                        target.relative_to(base_resolved)
                    except ValueError:
                        continue
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with zf.open(info, "r") as src, open(win_safe_path(target), "wb") as dst:
                        shutil.copyfileobj(src, dst, length=1024 * 256)
        elif name_low.endswith((".tar.gz", ".tgz", ".tar.bz2", ".tar.xz", ".tar")):
            with tarfile.open(win_safe_path(archive_path), "r:*") as tf:
                for member in tf.getmembers():
                    if not member.isfile():
                        continue
                    target = (extract_dir / member.name).resolve()
                    try:
                        target.relative_to(base_resolved)
                    except ValueError:
                        continue
                    target.parent.mkdir(parents=True, exist_ok=True)
                    src = tf.extractfile(member)
                    if src is not None:
                        with src, open(win_safe_path(target), "wb") as dst:
                            shutil.copyfileobj(src, dst, length=1024 * 256)
        else:
            return True, "not_archive"

        marker.write_text(dt.datetime.now().isoformat(), encoding="utf-8")
        return True, "extracted"
    except Exception as e:
        return False, f"extract error: {e}"


class _HrefParser(html.parser.HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.hrefs: List[str] = []

    def handle_starttag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        if tag.lower() == "a":
            for k, v in attrs:
                if k.lower() == "href" and v:
                    self.hrefs.append(v)


def crawl_osf_folder(api_url: str, rel_prefix: str = "", timeout: int = 30) -> List[Dict[str, Any]]:
    """Recursively list all downloadable files in an OSF v2 storage folder."""
    files: List[Dict[str, Any]] = []
    next_url: Optional[str] = api_url
    while next_url:
        data = http_get_json(next_url, timeout=timeout)
        for item in data.get("data", []):
            attrs = item.get("attributes", {})
            kind = attrs.get("kind")
            name = attrs.get("name", "")
            if not name or name in (".DS_Store", "Thumbs.db"):
                continue
            rel_path = f"{rel_prefix}/{name}".lstrip("/")
            if kind == "folder":
                sub_url = item.get("relationships", {}).get("files", {}).get("links", {}).get("related", {}).get("href")
                if sub_url:
                    files.extend(crawl_osf_folder(sub_url, rel_path, timeout=timeout))
            elif kind == "file":
                dl_url = item.get("links", {}).get("download")
                if dl_url:
                    md5 = attrs.get("extra", {}).get("hashes", {}).get("md5")
                    files.append(
                        {
                            "rel_path": rel_path,
                            "url": dl_url,
                            "size_bytes": attrs.get("size"),
                            "md5": md5,
                        }
                    )
        next_url = data.get("links", {}).get("next")
    return files


def handle_direct(
    ds: Dict[str, Any],
    root: Path,
    *,
    extract: bool,
    delete_archives: bool,
    timeout: int,
    verify: bool,
) -> Tuple[str, str]:
    ds_id = ds["id"]
    if ds.get("target_subdir"):
        arch_dir = root / ds["target_subdir"]
    else:
        arch_dir = root / "archives" / ds_id
    ext_dir = root / "extracted" / ds_id

    errors: List[str] = []
    for f in ds.get("files", []):
        dest = arch_dir / f["filename"]
        ok, msg = download_file_resumable(
            f["url"],
            dest,
            expected_size=f.get("size_bytes"),
            md5=f.get("md5"),
            sha256=f.get("sha256"),
            timeout=timeout,
            verify=verify,
        )
        if not ok:
            errors.append(f"{f['filename']}: {msg}")
            continue

        if extract and ds.get("extract", False):
            if dest.suffix.lower() in (".zip", ".gz", ".tgz", ".tar", ".bz2", ".xz"):
                print(f"    [EXTRACT] {dest.name} -> {ext_dir}")
                eok, emsg = safe_extract_archive(dest, ext_dir)
                if not eok:
                    errors.append(f"{f['filename']}: {emsg}")
                elif delete_archives and emsg in ("extracted", "already_extracted"):
                    win_safe_path(dest).unlink(missing_ok=True)
            else:
                # Copy companion metadata files (e.g. JSON / XLSX / ReadMe) into extracted dir too
                ext_dir.mkdir(parents=True, exist_ok=True)
                dst_copy = ext_dir / dest.name
                if not dst_copy.exists():
                    shutil.copy2(win_safe_path(dest), win_safe_path(dst_copy))

    if errors:
        return "error", "; ".join(errors)
    return "ok", f"ready at {ext_dir if (extract and ds.get('extract')) else arch_dir}"


def handle_osf_folder(
    ds: Dict[str, Any],
    root: Path,
    *,
    compact_3d: bool,
    timeout: int,
    verify: bool,
    workers: int,
) -> Tuple[str, str]:
    ds_id = ds["id"]
    out_dir = root / "extracted" / ds_id
    all_tasks: List[Dict[str, Any]] = []

    for folder in ds.get("osf_folders", []):
        if compact_3d and folder.get("optional_large"):
            print(f"    [COMPACT-3D] Skipping optional large OSF folder: {folder['name']}")
            continue
        print(f"    [OSF-LIST] Enumerating {folder['name']} ...")
        try:
            listed = crawl_osf_folder(folder["api_url"], rel_prefix=folder["name"], timeout=timeout)
            print(f"    [OSF-LIST] Found {len(listed)} files in {folder['name']}")
            all_tasks.extend(listed)
        except Exception as e:
            return "error", f"OSF list failed ({folder['name']}): {e}"

    if not all_tasks:
        return "error", "no files discovered on OSF"

    errors: List[str] = []

    def _run_one(item: Dict[str, Any]) -> Tuple[bool, str, str]:
        dest = out_dir / Path(item["rel_path"])
        ok, msg = download_file_resumable(
            item["url"],
            dest,
            expected_size=item.get("size_bytes"),
            md5=item.get("md5"),
            timeout=timeout,
            verify=verify,
            quiet=(workers > 1),
        )
        return ok, item["rel_path"], msg

    done_cnt = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        futs = [ex.submit(_run_one, it) for it in all_tasks]
        for fut in concurrent.futures.as_completed(futs):
            ok, rel, msg = fut.result()
            done_cnt += 1
            if not ok:
                errors.append(f"{rel}: {msg}")
            elif done_cnt % 25 == 0 or done_cnt == len(all_tasks):
                print(f"    [OSF-PROGRESS] {ds_id}: {done_cnt}/{len(all_tasks)} files synced")

    if errors:
        return "error", f"{len(errors)}/{len(all_tasks)} files failed (first: {errors[0]})"
    return "ok", f"{len(all_tasks)} files ready at {out_dir}"


def handle_huggingface(
    ds: Dict[str, Any],
    root: Path,
    *,
    timeout: int,
    workers: int,
) -> Tuple[str, str]:
    ds_id = ds["id"]
    repo_id = ds["hf_repo_id"]
    repo_type = ds.get("hf_repo_type", "dataset")
    revision = ds.get("hf_revision", "main")
    out_dir = root / ds["target_subdir"] if ds.get("target_subdir") else (root / "extracted" / ds_id)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Prefer official huggingface_hub if available
    try:
        from huggingface_hub import snapshot_download  # type: ignore

        print(f"    [HF-HUB] snapshot_download({repo_id}@{revision[:12]}) -> {out_dir}")
        snapshot_download(
            repo_id=repo_id,
            repo_type=repo_type,
            revision=revision,
            local_dir=str(out_dir),
            max_workers=max(1, workers),
        )
        return "ok", f"HF snapshot ready at {out_dir}"
    except ImportError:
        print("    [HF-FALLBACK] huggingface_hub not installed; using stdlib HuggingFace REST tree API...")
    except Exception as e:
        print(f"    [HF-WARN] huggingface_hub failed ({e}); trying stdlib REST fallback...")

    endpoint = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    headers = {"Authorization": f"Bearer {token}"} if token else {}

    # Recursively list files via HF API tree endpoint
    prefix = "datasets/" if repo_type == "dataset" else ""
    files: List[Dict[str, Any]] = []

    def _walk_hf(subpath: str = "") -> None:
        encoded = urllib.parse.quote(subpath, safe="/")
        suffix = f"/{encoded}" if encoded else ""
        url = f"{endpoint}/api/{prefix}{repo_id}/tree/{revision}{suffix}"
        items = http_get_json(url, timeout=timeout, headers=headers)
        for it in items:
            t = it.get("type")
            p = it.get("path", "")
            if t == "directory":
                _walk_hf(p)
            elif t == "file":
                files.append(
                    {
                        "path": p,
                        "size": it.get("size"),
                        "sha256": (it.get("lfs") or {}).get("oid"),
                    }
                )

    try:
        _walk_hf("")
    except Exception as e:
        return "error", f"HF tree API failed: {e} (tip: pip install huggingface_hub)"

    print(f"    [HF-REST] Discovered {len(files)} files in {repo_id}@{revision[:12]}")
    errors: List[str] = []

    def _dl_hf(finfo: Dict[str, Any]) -> Tuple[bool, str, str]:
        rel = finfo["path"]
        url = f"{endpoint}/{prefix}{repo_id}/resolve/{revision}/{urllib.parse.quote(rel, safe='/')}"
        dest = out_dir / Path(rel)
        ok, msg = download_file_resumable(
            url,
            dest,
            expected_size=finfo.get("size"),
            sha256=finfo.get("sha256"),
            timeout=timeout,
            verify=bool(finfo.get("sha256")),
            headers=headers,
            quiet=(workers > 1),
        )
        return ok, rel, msg

    done = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        futs = [ex.submit(_dl_hf, fi) for fi in files]
        for fut in concurrent.futures.as_completed(futs):
            ok, rel, msg = fut.result()
            done += 1
            if not ok:
                errors.append(f"{rel}: {msg}")
            elif done % 100 == 0 or done == len(files):
                print(f"    [HF-PROGRESS] {ds_id}: {done}/{len(files)} files synced")

    if errors:
        return "error", f"{len(errors)}/{len(files)} HF files failed (first: {errors[0]})"
    return "ok", f"{len(files)} HF files ready at {out_dir}"


def handle_http_dir(
    ds: Dict[str, Any],
    root: Path,
    *,
    extract: bool,
    delete_archives: bool,
    timeout: int,
    verify: bool,
) -> Tuple[str, str]:
    ds_id = ds["id"]
    arch_dir = root / "archives" / ds_id
    ext_dir = root / "extracted" / ds_id
    arch_dir.mkdir(parents=True, exist_ok=True)

    # First download any extra_direct_files (e.g. BCCD reference)
    for f in ds.get("extra_direct_files", []):
        dest = arch_dir / f["filename"]
        ok, _ = download_file_resumable(f["url"], dest, timeout=timeout, verify=verify)
        if ok and extract:
            safe_extract_archive(dest, ext_dir / "reference")

    dir_url = ds["dir_url"]
    try:
        req = urllib.request.Request(dir_url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=min(timeout, 25)) as resp:
            body = resp.read().decode("utf-8", errors="ignore")
    except Exception as e:
        # Check if user already placed files manually
        existing = [p for p in arch_dir.glob("*") if p.is_file() and not p.name.startswith("BCCD")]
        if existing:
            if extract:
                for p in existing:
                    safe_extract_archive(p, ext_dir)
            return "ok", f"using {len(existing)} manually placed files in {arch_dir}"
        return (
            "manual_needed",
            f"Directory server timed out ({e}); please open {ds.get('portal_url')} in browser and save GT zip/rar into {arch_dir}",
        )

    parser = _HrefParser()
    parser.feed(body)
    links: List[Tuple[str, str]] = []
    for href in parser.hrefs:
        if href.startswith(("?", "/", "#")) or href in ("../", "./"):
            continue
        if href.lower().endswith((".zip", ".rar", ".7z", ".tar.gz", ".json", ".csv")):
            full_url = urllib.parse.urljoin(dir_url, href)
            fname = urllib.parse.unquote(Path(urllib.parse.urlparse(full_url).path).name)
            links.append((fname, full_url))

    if not links:
        return "manual_needed", f"No archive links parsed from {dir_url}; check {ds.get('portal_url')}"

    errors: List[str] = []
    for fname, full_url in links:
        dest = arch_dir / fname
        ok, msg = download_file_resumable(full_url, dest, timeout=timeout, verify=verify)
        if not ok:
            errors.append(f"{fname}: {msg}")
        elif extract and fname.lower().endswith((".zip", ".tar.gz", ".tgz")):
            eok, emsg = safe_extract_archive(dest, ext_dir)
            if not eok:
                errors.append(f"{fname}: {emsg}")
            elif delete_archives:
                win_safe_path(dest).unlink(missing_ok=True)

    if errors:
        return "error", "; ".join(errors)
    return "ok", f"downloaded {len(links)} files from {dir_url}"


def handle_kaggle(
    ds: Dict[str, Any],
    root: Path,
    *,
    extract: bool,
) -> Tuple[str, str]:
    ds_id = ds["id"]
    arch_dir = root / "archives" / ds_id
    ext_dir = root / "extracted" / ds_id
    arch_dir.mkdir(parents=True, exist_ok=True)

    # Check if user already manually placed zip files
    existing_zips = list(arch_dir.glob("*.zip"))
    if existing_zips:
        if extract:
            for z in existing_zips:
                safe_extract_archive(z, ext_dir)
        return "ok", f"found {len(existing_zips)} archive(s) in {arch_dir}"

    kaggle_bin = shutil.which("kaggle")
    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
    has_env = bool(os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"))
    if kaggle_bin and (kaggle_json.exists() or has_env):
        slug = ds["kaggle_slug"]
        cmd = [kaggle_bin, "datasets", "download", "-d", slug, "-p", str(arch_dir)]
        print(f"    [KAGGLE] Running: {' '.join(cmd)}")
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode == 0:
            if extract:
                for z in arch_dir.glob("*.zip"):
                    safe_extract_archive(z, ext_dir)
            return "ok", f"downloaded via Kaggle CLI ({slug})"
        return "manual_needed", f"Kaggle CLI failed ({proc.stderr.strip()[:120]}); download manually from {ds.get('portal_url')} into {arch_dir}"

    return (
        "manual_needed",
        f"Kaggle credentials not configured; download from {ds.get('portal_url')} into {arch_dir}",
    )


def handle_manual(ds: Dict[str, Any], root: Path, *, extract: bool) -> Tuple[str, str]:
    ds_id = ds["id"]
    arch_dir = root / "archives" / ds_id
    ext_dir = root / "extracted" / ds_id
    arch_dir.mkdir(parents=True, exist_ok=True)

    existing = [p for p in arch_dir.iterdir() if p.is_file() and not p.name.startswith(".")]
    if existing:
        if extract and ds.get("extract", False):
            for p in existing:
                if p.suffix.lower() in (".zip", ".gz", ".tgz", ".tar"):
                    print(f"    [EXTRACT] {p.name} -> {ext_dir}")
                    safe_extract_archive(p, ext_dir)
        return "ok", f"found {len(existing)} user-supplied file(s) in {arch_dir}"

    return (
        "manual_needed",
        f"Portal login/terms required: open {ds.get('portal_url')} and save into {arch_dir}",
    )


def check_dataset_status(ds: Dict[str, Any], root: Path) -> Tuple[str, int, str]:
    """Quick local presence check for --status."""
    ds_id = ds["id"]
    handler = ds["handler"]
    if handler == "local":
        lp = Path(ds.get("local_path", ""))
        return ("local_present" if lp.exists() else "local_unmounted"), 0, str(lp)

    if ds.get("target_subdir"):
        target = root / ds["target_subdir"]
    elif handler in ("osf_folder", "huggingface"):
        target = root / "extracted" / ds_id
    else:
        target = root / "extracted" / ds_id if (root / "extracted" / ds_id).exists() else (root / "archives" / ds_id)

    if not target.exists():
        arch = root / "archives" / ds_id
        if arch.exists() and any(arch.iterdir()):
            n = sum(1 for _ in arch.rglob("*") if _.is_file())
            return "archived_only", n, str(arch)
        return "missing", 0, str(target)

    files = [p for p in target.rglob("*") if p.is_file() and not p.name.startswith(".extracted_")]
    if not files:
        return "empty", 0, str(target)
    return "present", len(files), str(target)


def write_manual_checklist(root: Path, catalog: List[Dict[str, Any]], results: Dict[str, Tuple[str, str]]) -> Path:
    out_md = root / "MANUAL_DOWNLOADS.md"
    manual_items = [ds for ds in catalog if results.get(ds["id"], ("", ""))[0] == "manual_needed"]
    lines = [
        "# 需要手动/账号登录下载的数据集清单",
        "",
        f"生成时间：{dt.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"目标根目录：`{root}`",
        "",
        "以下数据集因官网要求**勾选科研条款**或**注册/登录账号**，脚本未绕过权限限制。请用浏览器下载对应压缩包放入指定目录后，重新运行一次 `download_datasets.py` 即可自动解压与校验：",
        "",
    ]
    if not manual_items:
        lines.append("> 所有选定数据集均已自动就绪或无需手动下载！")
    else:
        lines.append("| 数据集 ID | 优先级 | 模态 | 预计大小 | 官方下载页 | 请将压缩包放入此目录 |")
        lines.append("| :--- | :---: | :--- | :---: | :--- | :--- |")
        for ds in manual_items:
            dest_dir = root / "archives" / ds["id"]
            lines.append(
                f"| `{ds['id']}` | {ds['tier'].upper()} | {ds['modality']} | ~{ds['approx_size_mb']} MB | "
                f"{ds.get('portal_url', '')} | `{dest_dir}` |"
            )
        lines.append("")
        lines.append("## 逐项说明")
        for ds in manual_items:
            lines.append(f"- **`{ds['id']}`** ({ds['name']}): {ds.get('notes', '')}")
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_md


def select_datasets(
    all_ds: List[Dict[str, Any]],
    *,
    tier: str,
    only: Optional[str],
    skip: Optional[str],
    skip_large: bool,
) -> List[Dict[str, Any]]:
    if only:
        wanted = {x.strip() for x in only.split(",") if x.strip()}
        selected = [d for d in all_ds if d["id"] in wanted]
        unknown = wanted - {d["id"] for d in selected}
        if unknown:
            print(f"[WARN] Unknown dataset IDs ignored: {sorted(unknown)}")
    else:
        tier_map = {
            "base": {"base"},
            "p0": {"base", "p0"},
            "p1": {"p1"},
            "core": {"base", "p0", "p1"},
            "all": {"base", "p0", "p1", "backup"},
        }
        allowed = tier_map[tier]
        selected = [d for d in all_ds if d["tier"] in allowed]

    if skip:
        drop = {x.strip() for x in skip.split(",") if x.strip()}
        selected = [d for d in selected if d["id"] not in drop]

    if skip_large:
        selected = [d for d in selected if d.get("approx_size_mb", 0) <= 4000]

    return selected


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Download & verify cellpofighter multimodal cell segmentation datasets."
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=default_root_path(),
        help=r"Target storage root (default: C:\RF_data on Windows, ./RF_data on POSIX).",
    )
    parser.add_argument(
        "--catalog",
        type=Path,
        default=DEFAULT_CATALOG,
        help="Path to dataset_sources.json.",
    )
    parser.add_argument(
        "--tier",
        choices=["base", "p0", "p1", "core", "all"],
        default="core",
        help="Dataset tier to download: base (spacr+weights), p0 (base+P0), p1, core (base+P0+P1, default), all (+backup).",
    )
    parser.add_argument("--only", type=str, default=None, help="Comma-separated dataset IDs to download.")
    parser.add_argument("--skip", type=str, default=None, help="Comma-separated dataset IDs to skip.")
    parser.add_argument("--skip-large", action="store_true", help="Skip datasets > 4 GB (e.g. spacr_lcs, neurips22).")
    parser.add_argument(
        "--compact-3d",
        action="store_true",
        help="For 3D PlantSeg volumes, download only validation stacks (~418 MB instead of 2.25 GB).",
    )
    parser.add_argument("--no-extract", action="store_true", help="Download archives only; do not extract.")
    parser.add_argument("--delete-archives", action="store_true", help="Delete archives after successful extraction.")
    parser.add_argument("--skip-verify", action="store_true", help="Skip MD5/SHA256 checksum verification.")
    parser.add_argument("--workers", type=int, default=4, help="Parallel workers for OSF / HF file trees (default: 4).")
    parser.add_argument("--timeout", type=int, default=60, help="HTTP socket timeout in seconds (default: 60).")
    parser.add_argument("--dry-run", action="store_true", help="Print download plan and sizes without downloading.")
    parser.add_argument("--status", action="store_true", help="Inspect what is currently downloaded under --root.")
    args = parser.parse_args()

    catalog_data = json.loads(args.catalog.read_text(encoding="utf-8"))
    all_ds: List[Dict[str, Any]] = catalog_data["datasets"]
    root: Path = args.root.expanduser()

    if args.status:
        print(f"=== cellpofighter Dataset Status @ {root} ===")
        print(f"{'ID':<26} {'TIER':<7} {'HANDLER':<11} {'STATUS':<15} {'FILES':>7}  PATH")
        print("-" * 105)
        for ds in all_ds:
            st, cnt, p = check_dataset_status(ds, root)
            print(f"{ds['id']:<26} {ds['tier']:<7} {ds['handler']:<11} {st:<15} {cnt:>7}  {p}")
        return 0

    selected = select_datasets(
        all_ds,
        tier=args.tier,
        only=args.only,
        skip=args.skip,
        skip_large=args.skip_large,
    )

    total_auto_mb = sum(d.get("approx_size_mb", 0) for d in selected if d["handler"] not in ("manual", "kaggle", "local"))
    total_manual_mb = sum(d.get("approx_size_mb", 0) for d in selected if d["handler"] in ("manual", "kaggle"))

    print(f"=== cellpofighter Dataset Downloader ===")
    print(f"Target Root : {root}")
    print(f"Selected    : {len(selected)} datasets (tier={args.tier})")
    print(f"Est. Auto   : ~{total_auto_mb/1024:.2f} GB | Est. Auth/Manual: ~{total_manual_mb/1024:.2f} GB")
    print("-" * 96)
    print(f"{'ID':<26} {'TIER':<7} {'MODALITY':<18} {'HANDLER':<11} {'SIZE(MB)':>9}  NAME")
    print("-" * 96)
    for ds in selected:
        print(
            f"{ds['id']:<26} {ds['tier']:<7} {ds['modality']:<18} "
            f"{ds['handler']:<11} {ds.get('approx_size_mb', 0):>9}  {ds['name']}"
        )

    if args.dry_run:
        print("\n[DRY-RUN] No files were downloaded.")
        return 0

    root.mkdir(parents=True, exist_ok=True)
    reports_dir = root / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    results: Dict[str, Tuple[str, str]] = {}
    extract = not args.no_extract
    verify = not args.skip_verify

    for idx, ds in enumerate(selected, 1):
        ds_id = ds["id"]
        handler = ds["handler"]
        print(f"\n[{idx}/{len(selected)}] === {ds_id} ({ds['name']}) [handler={handler}] ===")
        if handler == "direct":
            st, msg = handle_direct(
                ds,
                root,
                extract=extract,
                delete_archives=args.delete_archives,
                timeout=args.timeout,
                verify=verify,
            )
        elif handler == "osf_folder":
            st, msg = handle_osf_folder(
                ds,
                root,
                compact_3d=args.compact_3d,
                timeout=args.timeout,
                verify=verify,
                workers=args.workers,
            )
        elif handler == "huggingface":
            st, msg = handle_huggingface(
                ds,
                root,
                timeout=args.timeout,
                workers=args.workers,
            )
        elif handler == "http_dir":
            st, msg = handle_http_dir(
                ds,
                root,
                extract=extract,
                delete_archives=args.delete_archives,
                timeout=args.timeout,
                verify=verify,
            )
        elif handler == "kaggle":
            st, msg = handle_kaggle(ds, root, extract=extract)
        elif handler == "manual":
            st, msg = handle_manual(ds, root, extract=extract)
        elif handler == "local":
            st, msg = "skipped_local", f"Local asset at {ds.get('local_path')}"
        else:
            st, msg = "error", f"Unknown handler: {handler}"

        results[ds_id] = (st, msg)
        print(f"    ==> [{st.upper()}] {msg}")

    # Write machine-readable reports + MANUAL_DOWNLOADS.md
    status_json = {
        "timestamp": dt.datetime.now().isoformat(),
        "root": str(root),
        "tier": args.tier,
        "results": {
            ds["id"]: {
                "name": ds["name"],
                "tier": ds["tier"],
                "modality": ds["modality"],
                "handler": ds["handler"],
                "status": results[ds["id"]][0],
                "detail": results[ds["id"]][1],
            }
            for ds in selected
        },
    }
    (reports_dir / "download_status.json").write_text(
        json.dumps(status_json, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    with open(reports_dir / "download_status.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["id", "tier", "modality", "handler", "status", "detail"])
        for ds in selected:
            st, msg = results[ds["id"]]
            w.writerow([ds["id"], ds["tier"], ds["modality"], ds["handler"], st, msg])

    manual_md = write_manual_checklist(root, selected, results)

    # Final summary
    ok_cnt = sum(1 for st, _ in results.values() if st == "ok")
    man_cnt = sum(1 for st, _ in results.values() if st == "manual_needed")
    err_cnt = sum(1 for st, _ in results.values() if st == "error")
    print("\n" + "=" * 80)
    print(f"Summary: OK={ok_cnt} | MANUAL_NEEDED={man_cnt} | ERROR={err_cnt}")
    print(f"Status report : {reports_dir / 'download_status.csv'}")
    print(f"Manual guide  : {manual_md}")
    print("=" * 80)
    return 0 if err_cnt == 0 else 2


if __name__ == "__main__":
    sys.exit(main())
