#!/usr/bin/env python3
"""
Automated 3-point dataset health check & cross-dataset duplicate scanner
for cellpofighter.

Checks each downloaded dataset under --root (default C:\\RF_data):
  1. Format & readability: image format, bit depth, channels, native shapes, corrupt files.
  2. Mask integrity: image/mask pairing, shape match, instance vs binary mask warning, empty rate.
  3. Scale & density: median equivalent cell diameter (px), P10-P90, cells/image,
     mapped directly to multimodal_dataset_registry.csv scale & density bins.
  4. Cross-dataset deduplication: exact content MD5 + 64-bit dHash near-duplicate scan
     (e.g. Cellpose nuclei vs DSB2018 / MoNuSeg, NeurIPS22 vs spacr_lcs).

Outputs lightweight reports (<100 KB) under <root>/reports/:
  - inspection_summary.csv   (directly alignable with multimodal_dataset_registry.csv)
  - inspection_summary.json  (full stats & warnings)
  - duplicates_report.csv    (cross-dataset exact & near-duplicate pairs)

Recommended dependencies on local machine:
  pip install numpy pillow tifffile
  (optional for 3D/tabular archives: h5py scipy pyarrow)
"""

from __future__ import annotations

import argparse
import collections
import csv
import datetime as dt
import hashlib
import json
import math
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

try:
    import numpy as np
except ImportError:
    print("[ERROR] numpy is required: pip install numpy pillow tifffile", file=sys.stderr)
    sys.exit(1)

try:
    from PIL import Image
except ImportError:
    Image = None  # type: ignore

try:
    import tifffile
except ImportError:
    tifffile = None  # type: ignore

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_CATALOG = SCRIPT_DIR / "dataset_sources.json"
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
MASK_KEYWORDS = ("mask", "masks", "label", "labels", "seg", "gt", "groundtruth", "ground_truth", "annot")


def default_root_path() -> Path:
    if os.name == "nt":
        return Path(r"C:\RF_data")
    return Path.cwd() / "RF_data"


def density_bin(objs_mean: Optional[float]) -> str:
    if objs_mean is None or math.isnan(objs_mean):
        return "待测"
    if objs_mean < 20.0:
        return "稀疏 (<20/图)"
    if objs_mean <= 100.0:
        return "中等 (20–100/图)"
    return "高密 (>100/图)"


def scale_bin(diam_px: Optional[float]) -> str:
    if diam_px is None or math.isnan(diam_px):
        return "待测"
    if diam_px < 25.0:
        return "极小 (<25 px)"
    if diam_px <= 60.0:
        return "中小 (25–60 px)"
    if diam_px <= 120.0:
        return "中大 (60–120 px)"
    return "大型 (>120 px)"


def read_image_array(path: Path) -> np.ndarray:
    ext = path.suffix.lower()
    if ext in (".tif", ".tiff") and tifffile is not None:
        arr = tifffile.imread(str(path))
        return np.asarray(arr)
    if Image is not None:
        with Image.open(path) as im:
            return np.asarray(im)
    if tifffile is not None:
        return np.asarray(tifffile.imread(str(path)))
    raise RuntimeError("Install pillow and tifffile: pip install pillow tifffile")


def to_grayscale_u8(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr)
    if a.ndim == 3:
        if a.shape[-1] in (2, 3, 4):
            a = a[..., :3].mean(axis=-1)
        elif a.shape[0] in (2, 3, 4):
            a = a[:3, ...].mean(axis=0)
        else:
            a = a[a.shape[0] // 2]
    elif a.ndim > 3:
        while a.ndim > 2:
            a = a[0]
    a = a.astype(np.float32, copy=False)
    lo, hi = float(np.percentile(a, 1.0)), float(np.percentile(a, 99.0))
    if hi <= lo:
        return np.zeros(a.shape, dtype=np.uint8)
    norm = np.clip((a - lo) / (hi - lo), 0.0, 1.0)
    return (norm * 255.0).astype(np.uint8)


def compute_dhash64(arr: np.ndarray) -> int:
    """Compute 64-bit difference hash (8x9 grayscale downsample)."""
    g = to_grayscale_u8(arr)
    if Image is not None:
        im = Image.fromarray(g).resize((9, 8), Image.Resampling.BILINEAR)
        small = np.asarray(im, dtype=np.int16)
    else:
        # Pure numpy nearest downsample fallback
        ys = np.linspace(0, max(g.shape[0] - 1, 0), 8).astype(int)
        xs = np.linspace(0, max(g.shape[1] - 1, 0), 9).astype(int)
        small = g[np.ix_(ys, xs)].astype(np.int16)
    diff = small[:, 1:] > small[:, :-1]
    bits = 0
    for b in diff.flatten():
        bits = (bits << 1) | int(bool(b))
    return bits


def hamming64(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def file_md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 256), b""):
            h.update(chunk)
    return h.hexdigest()


def is_mask_path(path: Path, rel_root: Path) -> bool:
    rel = path.relative_to(rel_root)
    parts_low = [p.lower() for p in rel.parts[:-1]]
    stem_low = path.stem.lower()
    if any(k in parts_low for k in ("masks", "mask", "labels", "label", "gt", "groundtruth", "seg")):
        return True
    if any(re.search(rf"(^|[_\-.]){k}([_\-.]|$)", p) for p in parts_low for k in ("mask", "label", "gt", "seg")):
        return True
    if any(
        stem_low.endswith(suf)
        for suf in ("_masks", "_mask", "_cp_masks", "_label", "_labels", "_seg", "_gt", "_flows")
    ):
        return True
    if stem_low.startswith("man_seg"):
        return True
    return False


def normalize_stem_for_match(stem: str) -> str:
    s = stem.lower()
    for suf in ("_cp_masks", "_masks", "_mask", "_labels", "_label", "_seg", "_gt", "_img", "_image"):
        if s.endswith(suf):
            s = s[: -len(suf)]
            break
    s = re.sub(r"^man_seg", "t", s)
    return s


def discover_pairs(root_dir: Path) -> Tuple[List[Tuple[Path, Optional[Path]]], Dict[str, int]]:
    """Heuristically pair 2D microscopy images and masks inside an extracted dataset folder."""
    all_imgs: List[Path] = []
    special_counts = collections.Counter()

    for p in root_dir.rglob("*"):
        if not p.is_file():
            continue
        if any(part.startswith(".") or part == "__MACOSX" for part in p.parts):
            continue
        ext = p.suffix.lower()
        if ext in IMAGE_EXTS:
            # Skip Cellpose flow visualizations or overlay previews
            low = p.stem.lower()
            if low.endswith(("_flows", "_outline", "_outlines", "_overlay")):
                continue
            all_imgs.append(p)
        elif ext in (".npy", ".h5", ".hdf5", ".mat", ".parquet"):
            special_counts[ext] += 1

    images: List[Path] = []
    masks: List[Path] = []
    for p in all_imgs:
        if is_mask_path(p, root_dir):
            masks.append(p)
        else:
            images.append(p)

    # Index masks by (parent_key, normalized_stem) and by normalized_stem globally
    mask_by_exact: Dict[Tuple[str, str], Path] = {}
    mask_by_stem: Dict[str, List[Path]] = collections.defaultdict(list)
    for m in masks:
        ns = normalize_stem_for_match(m.stem)
        mask_by_exact[(str(m.parent), ns)] = m
        mask_by_stem[ns].append(m)

    pairs: List[Tuple[Path, Optional[Path]]] = []
    for img in sorted(images):
        ns = normalize_stem_for_match(img.stem)
        matched: Optional[Path] = mask_by_exact.get((str(img.parent), ns))
        if matched is None:
            cands = mask_by_stem.get(ns, [])
            if len(cands) == 1:
                matched = cands[0]
            elif len(cands) > 1:
                # Pick closest relative ancestor
                img_parts = img.parts
                matched = max(
                    cands,
                    key=lambda c: sum(1 for a, b in zip(img_parts, c.parts) if a == b),
                )
        pairs.append((img, matched))

    return pairs, dict(special_counts)


def analyze_mask_array(mask: np.ndarray) -> Tuple[int, List[float], bool, float]:
    """
    Return (n_instances, eq_diameters_px, is_binary_only, fg_fraction).
    Supports 2D integer instance masks and RGB color-coded masks (e.g. BBBC039).
    """
    m = np.asarray(mask)
    if m.ndim == 3:
        if m.shape[-1] in (3, 4):
            # Could be RGB color-coded mask or replicated grayscale
            rgb = m[..., :3].astype(np.int64)
            encoded = rgb[..., 0] + (rgb[..., 1] << 8) + (rgb[..., 2] << 16)
            m = encoded
        elif m.shape[-1] == 1:
            m = m[..., 0]
        else:
            m = m[0]

    fg_pixels = int(np.count_nonzero(m > 0))
    total_pixels = max(int(m.size), 1)
    fg_frac = fg_pixels / total_pixels

    if fg_pixels == 0:
        return 0, [], False, 0.0

    vals, counts = np.unique(m, return_counts=True)
    nz = vals > 0
    vals = vals[nz]
    counts = counts[nz]
    if len(vals) == 0:
        return 0, [], False, fg_frac

    is_binary = len(vals) == 1 and int(vals[0]) in (1, 255, 65535)
    # Filter tiny 1-3 px artifacts when estimating diameters
    diams = [2.0 * math.sqrt(float(c) / math.pi) for c in counts if c >= 4]
    return int(len(vals)), diams, is_binary, fg_frac


def inspect_special_containers(root_dir: Path, max_samples: int = 30) -> Dict[str, Any]:
    """Summarize special container datasets (.npy PanNuke, .h5 PlantSeg, .mat Biophase ODT, .parquet MoNuSeg)."""
    info: Dict[str, Any] = {}

    # 1. PanNuke style images.npy / masks.npy
    npy_imgs = sorted(root_dir.rglob("*images*.npy"))
    if npy_imgs:
        total_n = 0
        shapes = collections.Counter()
        dtypes = collections.Counter()
        diams: List[float] = []
        objs_per_img: List[int] = []
        for ip in npy_imgs:
            try:
                arr = np.load(ip, mmap_mode="r")
                total_n += int(arr.shape[0])
                shapes[str(arr.shape[1:])] += int(arr.shape[0])
                dtypes[str(arr.dtype)] += int(arr.shape[0])
                # Look for sibling masks.npy
                mp_cands = list(ip.parent.parent.rglob("masks.npy")) if ip.parent.name.lower() == "images" else list(ip.parent.glob("*mask*.npy"))
                if mp_cands:
                    marr = np.load(mp_cands[0], mmap_mode="r")
                    step = max(1, len(marr) // max(1, max_samples // max(1, len(npy_imgs))))
                    for idx in range(0, len(marr), step):
                        sl = marr[idx]
                        # PanNuke masks are (H, W, 6) where channels 0..4 hold per-class instance IDs
                        if sl.ndim == 3 and sl.shape[-1] >= 5:
                            cnt = 0
                            for ch in range(5):
                                n_i, ds, _, _ = analyze_mask_array(sl[..., ch])
                                cnt += n_i
                                diams.extend(ds)
                            objs_per_img.append(cnt)
                        else:
                            n_i, ds, _, _ = analyze_mask_array(sl)
                            objs_per_img.append(n_i)
                            diams.extend(ds)
            except Exception as e:
                info.setdefault("warnings", []).append(f"npy read error {ip.name}: {e}")
        info["npy_summary"] = {
            "total_images": total_n,
            "top_shape": shapes.most_common(1)[0][0] if shapes else "",
            "top_dtype": dtypes.most_common(1)[0][0] if dtypes else "",
            "mean_objects": float(np.mean(objs_per_img)) if objs_per_img else None,
            "median_diam_px": float(np.median(diams)) if diams else None,
        }

    # 2. HDF5 (.h5) volumes (e.g. PlantSeg)
    h5_files = sorted(root_dir.rglob("*.h5")) + sorted(root_dir.rglob("*.hdf5"))
    if h5_files:
        h5_info: Dict[str, Any] = {"file_count": len(h5_files), "volumes": []}
        try:
            import h5py  # type: ignore

            diams = []
            objs = []
            for hp in h5_files[:6]:
                with h5py.File(hp, "r") as hf:
                    keys = list(hf.keys())
                    raw_shape = tuple(hf["raw"].shape) if "raw" in hf else None
                    raw_dtype = str(hf["raw"].dtype) if "raw" in hf else ""
                    h5_info["volumes"].append({"file": hp.name, "keys": keys, "raw_shape": raw_shape, "dtype": raw_dtype})
                    if "label" in hf:
                        lbl = hf["label"]
                        z_mid = lbl.shape[0] // 2
                        n_i, ds, _, _ = analyze_mask_array(lbl[z_mid])
                        objs.append(n_i)
                        diams.extend(ds)
            h5_info["mid_slice_mean_objects"] = float(np.mean(objs)) if objs else None
            h5_info["mid_slice_median_diam_px"] = float(np.median(diams)) if diams else None
        except ImportError:
            h5_info["note"] = "Install h5py (pip install h5py) to inspect PlantSeg .h5 volume shapes & masks."
        except Exception as e:
            h5_info["note"] = f"h5py inspect error: {e}"
        info["h5_summary"] = h5_info

    # 3. MATLAB (.mat) volumes (e.g. Biophase ODT)
    mat_files = sorted(root_dir.rglob("*.mat"))
    if mat_files:
        info["mat_summary"] = {
            "file_count": len(mat_files),
            "files": [{"name": p.name, "size_mb": round(p.stat().st_size / 1e6, 1)} for p in mat_files[:10]],
            "note": "MATLAB v7.3/HDF5 .mat 3D ODT volumes (RECON + maskODTSAS/maskCellpose); slice 2D focal planes during curation.",
        }

    # 4. Parquet files (e.g. HuggingFace RationAI/MoNuSeg)
    pq_files = sorted(root_dir.rglob("*.parquet"))
    if pq_files:
        pq_info: Dict[str, Any] = {"file_count": len(pq_files)}
        try:
            import pyarrow.parquet as pq  # type: ignore

            total_rows = sum(pq.ParquetFile(p).metadata.num_rows for p in pq_files)
            pq_info["total_rows"] = total_rows
        except ImportError:
            pq_info["note"] = "Install pyarrow (pip install pyarrow) to inspect HuggingFace parquet row counts."
        except Exception as e:
            pq_info["note"] = f"parquet inspect error: {e}"
        info["parquet_summary"] = pq_info

    return info


def inspect_dataset(
    ds_id: str,
    ds_dir: Path,
    *,
    max_samples: int,
    compute_hashes: bool,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Run 3-point health check on a single dataset directory."""
    if not ds_dir.exists():
        return {
            "id": ds_id,
            "path": str(ds_dir),
            "status": "missing",
            "check_result": "未下载",
        }, []

    pairs, special_counts = discover_pairs(ds_dir)
    special_info = inspect_special_containers(ds_dir, max_samples=max_samples or 40)

    n_total_imgs = len(pairs)
    n_paired = sum(1 for _, m in pairs if m is not None)

    sample_pairs = pairs
    if max_samples > 0 and len(pairs) > max_samples:
        # Deterministic evenly spaced subsample across sorted paths
        idxs = np.linspace(0, len(pairs) - 1, max_samples).astype(int)
        sample_pairs = [pairs[i] for i in idxs]

    shapes = collections.Counter()
    dtypes = collections.Counter()
    channels_ctr = collections.Counter()
    exts = collections.Counter()
    corrupt_cnt = 0
    shape_mismatch_cnt = 0
    binary_mask_cnt = 0
    empty_mask_cnt = 0
    objs_counts: List[int] = []
    all_diams: List[float] = []
    hash_records: List[Dict[str, Any]] = []

    for img_path, mask_path in sample_pairs:
        exts[img_path.suffix.lower()] += 1
        try:
            arr = read_image_array(img_path)
            shapes[str(arr.shape)] += 1
            dtypes[str(arr.dtype)] += 1
            ch = int(arr.shape[-1]) if (arr.ndim == 3 and arr.shape[-1] <= 4) else 1
            channels_ctr[ch] += 1
            if compute_hashes:
                hash_records.append(
                    {
                        "dataset": ds_id,
                        "rel_path": str(img_path.relative_to(ds_dir)),
                        "md5": file_md5(img_path),
                        "dhash": compute_dhash64(arr),
                    }
                )
        except Exception:
            corrupt_cnt += 1
            continue

        if mask_path is not None:
            try:
                marr = read_image_array(mask_path)
                if marr.shape[:2] != arr.shape[:2]:
                    shape_mismatch_cnt += 1
                n_i, diams, is_bin, _ = analyze_mask_array(marr)
                if n_i == 0:
                    empty_mask_cnt += 1
                if is_bin:
                    binary_mask_cnt += 1
                objs_counts.append(n_i)
                all_diams.extend(diams)
            except Exception:
                corrupt_cnt += 1

    # Merge metrics from special containers if no standard 2D pairs found
    median_diam: Optional[float] = float(np.median(all_diams)) if all_diams else None
    p10_diam: Optional[float] = float(np.percentile(all_diams, 10)) if all_diams else None
    p90_diam: Optional[float] = float(np.percentile(all_diams, 90)) if all_diams else None
    mean_objs: Optional[float] = float(np.mean(objs_counts)) if objs_counts else None
    est_total_cells: Optional[int] = (
        int(round(mean_objs * n_paired)) if (mean_objs is not None and n_paired > 0) else None
    )
    top_shape = shapes.most_common(1)[0][0] if shapes else ""
    top_dtype = dtypes.most_common(1)[0][0] if dtypes else ""
    top_ch = channels_ctr.most_common(1)[0][0] if channels_ctr else None

    if n_total_imgs == 0 and "npy_summary" in special_info:
        ns = special_info["npy_summary"]
        n_total_imgs = ns.get("total_images", 0)
        n_paired = n_total_imgs
        top_shape = ns.get("top_shape", "")
        top_dtype = ns.get("top_dtype", "")
        mean_objs = ns.get("mean_objects")
        median_diam = ns.get("median_diam_px")
        if mean_objs is not None:
            est_total_cells = int(round(mean_objs * n_total_imgs))
    elif n_total_imgs == 0 and "h5_summary" in special_info:
        hs = special_info["h5_summary"]
        median_diam = hs.get("mid_slice_median_diam_px")
        mean_objs = hs.get("mid_slice_mean_objects")
        top_shape = f"3D HDF5 ({hs.get('file_count', 0)} vols)"

    warnings: List[str] = []
    if corrupt_cnt > 0:
        warnings.append(f"corrupt_files={corrupt_cnt}")
    if shape_mismatch_cnt > 0:
        warnings.append(f"shape_mismatch={shape_mismatch_cnt}")
    if binary_mask_cnt > 0 and binary_mask_cnt >= max(1, len(objs_counts) // 2):
        warnings.append("binary_masks_detected(need_connected_components_or_review)")
    if median_diam is not None and median_diam < 10.0:
        warnings.append(f"VERY_SMALL_DIAMETER({median_diam:.1f}px < 10px floor)")
    if n_total_imgs > 0 and n_paired == 0:
        warnings.append("no_masks_auto_matched(check_folder_layout_or_coco_json)")

    # Determine overall 3-point check verdict
    if n_total_imgs == 0 and not special_counts:
        verdict = "目录为空"
    elif median_diam is not None and median_diam < 10.0:
        verdict = "未通过 (尺度过小)"
    elif corrupt_cnt > 0 or shape_mismatch_cnt > 0:
        verdict = "需复核 (坏图/尺寸不齐)"
    elif n_total_imgs > 0 and n_paired == 0 and not special_counts:
        verdict = "需复核 (未自动匹配Mask)"
    elif binary_mask_cnt > 0 and binary_mask_cnt >= max(1, len(objs_counts) // 2):
        verdict = "需复核 (二值Mask需拆分实例)"
    else:
        verdict = "通过"

    summary = {
        "id": ds_id,
        "path": str(ds_dir),
        "status": "inspected",
        "check_result": verdict,
        "total_images": n_total_imgs,
        "paired_masks": n_paired,
        "sampled_images": len(sample_pairs),
        "format_dtype": f"{top_dtype} / {top_ch}ch" if top_dtype and top_ch else top_dtype,
        "native_shape_top": top_shape,
        "shape_variants": len(shapes),
        "median_diameter_px": round(median_diam, 2) if median_diam is not None else "",
        "diam_p10_p90_px": (
            f"{p10_diam:.1f}–{p90_diam:.1f}" if (p10_diam is not None and p90_diam is not None) else ""
        ),
        "scale_tier": scale_bin(median_diam),
        "mean_cells_per_image": round(mean_objs, 2) if mean_objs is not None else "",
        "density_tier": density_bin(mean_objs),
        "est_total_cells": est_total_cells if est_total_cells is not None else "",
        "empty_mask_count": empty_mask_cnt,
        "binary_mask_count": binary_mask_cnt,
        "special_files": special_counts,
        "special_info": special_info,
        "warnings": "; ".join(warnings),
    }
    return summary, hash_records


def find_cross_dataset_duplicates(
    records: List[Dict[str, Any]], max_hamming: int = 4
) -> List[Dict[str, Any]]:
    """Detect exact MD5 duplicates and near-duplicate dHash pairs across DIFFERENT datasets."""
    dups: List[Dict[str, Any]] = []
    seen_pairs = set()

    # 1. Exact MD5 matches
    by_md5: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    for r in records:
        by_md5[r["md5"]].append(r)

    for md5_val, group in by_md5.items():
        if len(group) < 2:
            continue
        datasets = {g["dataset"] for g in group}
        if len(datasets) < 2:
            continue
        first = group[0]
        for other in group[1:]:
            if other["dataset"] == first["dataset"]:
                continue
            key = tuple(sorted([(first["dataset"], first["rel_path"]), (other["dataset"], other["rel_path"])]))
            if key in seen_pairs:
                continue
            seen_pairs.add(key)
            dups.append(
                {
                    "match_type": "exact_md5",
                    "hamming_dist": 0,
                    "dataset_a": first["dataset"],
                    "path_a": first["rel_path"],
                    "dataset_b": other["dataset"],
                    "path_b": other["rel_path"],
                }
            )

    # 2. Perceptual dHash near-duplicate scan using 4x16-bit pigeonhole buckets
    # For max_hamming <= 3, at least one of 4 16-bit chunks must match identically;
    # for max_hamming == 4, use 5x12-bit buckets (5*12=60 bits) so recall is ~99% at O(N) speed.
    buckets: List[Dict[int, List[int]]] = [collections.defaultdict(list) for _ in range(5)]
    for idx, r in enumerate(records):
        dh = r["dhash"]
        for b in range(5):
            chunk = (dh >> (b * 12)) & 0xFFF
            buckets[b][chunk].append(idx)

    for idx, r in enumerate(records):
        dh = r["dhash"]
        cand_idxs = set()
        for b in range(5):
            chunk = (dh >> (b * 12)) & 0xFFF
            for j in buckets[b][chunk]:
                if j > idx:
                    cand_idxs.add(j)
        for j in cand_idxs:
            other = records[j]
            if other["dataset"] == r["dataset"]:
                continue
            dist = hamming64(dh, other["dhash"])
            if dist <= max_hamming:
                key = tuple(sorted([(r["dataset"], r["rel_path"]), (other["dataset"], other["rel_path"])]))
                if key in seen_pairs:
                    continue
                seen_pairs.add(key)
                dups.append(
                    {
                        "match_type": "dhash_near",
                        "hamming_dist": dist,
                        "dataset_a": r["dataset"],
                        "path_a": r["rel_path"],
                        "dataset_b": other["dataset"],
                        "path_b": other["rel_path"],
                    }
                )

    return dups


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run 3-point health check & cross-dataset dedup scan on downloaded cellpofighter datasets."
    )
    parser.add_argument("--root", type=Path, default=default_root_path(), help=r"Dataset root (default: C:\RF_data).")
    parser.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG, help="Path to dataset_sources.json.")
    parser.add_argument("--only", type=str, default=None, help="Comma-separated dataset IDs to inspect.")
    parser.add_argument(
        "--max-samples",
        type=int,
        default=200,
        help="Max image/mask pairs sampled per dataset for speed (0 = scan every single image; default: 200).",
    )
    parser.add_argument("--no-dedup", action="store_true", help="Skip MD5/dHash cross-dataset duplicate scan.")
    parser.add_argument("--hamming", type=int, default=4, help="Max dHash Hamming distance for near-duplicates (default: 4).")
    parser.add_argument(
        "--lab-qpi-dir",
        type=Path,
        default=None,
        help=r"Optional local path to Lab MesoQPI folder (e.g. F:\2026_MesoQPI\image) to include in report.",
    )
    args = parser.parse_args()

    root = args.root.expanduser()
    reports_dir = root / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    catalog = json.loads(args.catalog.read_text(encoding="utf-8"))["datasets"]
    targets: List[Tuple[str, Path]] = []

    only_set = {x.strip() for x in args.only.split(",") if x.strip()} if args.only else None

    for ds in catalog:
        ds_id = ds["id"]
        if ds["handler"] == "local" or ds["role"] == "Model_Weights":
            continue
        if only_set and ds_id not in only_set:
            continue
        if ds.get("target_subdir"):
            p = root / ds["target_subdir"]
        else:
            p = root / "extracted" / ds_id
            if not p.exists():
                p = root / "archives" / ds_id
        targets.append((ds_id, p))

    if args.lab_qpi_dir is not None:
        targets.append(("lab_mesoqpi_ood", args.lab_qpi_dir.expanduser()))

    print(f"=== cellpofighter 3-Point Dataset Inspection @ {root} ===")
    print(f"Targets: {len(targets)} | max_samples/dataset: {args.max_samples or 'ALL'} | dedup: {not args.no_dedup}")
    print("-" * 108)

    summaries: List[Dict[str, Any]] = []
    all_hashes: List[Dict[str, Any]] = []

    for ds_id, ds_dir in targets:
        print(f"Inspecting {ds_id:<26} ({ds_dir}) ...", end=" ", flush=True)
        summary, hashes = inspect_dataset(
            ds_id,
            ds_dir,
            max_samples=args.max_samples,
            compute_hashes=not args.no_dedup,
        )
        summaries.append(summary)
        all_hashes.extend(hashes)
        if summary["status"] == "missing":
            print("MISSING")
        else:
            print(
                f"{summary['check_result']} | imgs={summary['total_images']} paired={summary['paired_masks']} "
                f"diam={summary['median_diameter_px']}px ({summary['scale_tier']}) "
                f"cells/img={summary['mean_cells_per_image']}"
            )
            if summary.get("warnings"):
                print(f"    [WARN] {summary['warnings']}")

    dups: List[Dict[str, Any]] = []
    if not args.no_dedup and len(all_hashes) >= 2:
        print(f"\nScanning {len(all_hashes)} sampled images for cross-dataset duplicates (MD5 + dHash<={args.hamming})...")
        dups = find_cross_dataset_duplicates(all_hashes, max_hamming=args.hamming)
        print(f"Found {len(dups)} cross-dataset duplicate/near-duplicate pairs.")

    # Save CSV summary
    csv_cols = [
        "id",
        "status",
        "check_result",
        "total_images",
        "paired_masks",
        "sampled_images",
        "format_dtype",
        "native_shape_top",
        "shape_variants",
        "median_diameter_px",
        "diam_p10_p90_px",
        "scale_tier",
        "mean_cells_per_image",
        "density_tier",
        "est_total_cells",
        "empty_mask_count",
        "binary_mask_count",
        "warnings",
    ]
    csv_path = reports_dir / "inspection_summary.csv"
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=csv_cols, extrasaction="ignore")
        w.writeheader()
        for row in summaries:
            w.writerow(row)

    # Save full JSON
    json_path = reports_dir / "inspection_summary.json"
    json_path.write_text(
        json.dumps(
            {
                "timestamp": dt.datetime.now().isoformat(),
                "root": str(root),
                "max_samples": args.max_samples,
                "datasets": summaries,
                "duplicate_pair_count": len(dups),
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    # Save duplicates CSV
    dup_path = reports_dir / "duplicates_report.csv"
    with open(dup_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["match_type", "hamming_dist", "dataset_a", "path_a", "dataset_b", "path_b"],
        )
        w.writeheader()
        for d in dups:
            w.writerow(d)

    print("\n" + "=" * 80)
    print(f"Saved inspection CSV  : {csv_path}")
    print(f"Saved inspection JSON : {json_path}")
    print(f"Saved duplicates CSV  : {dup_path}")
    print("Tip: Push or upload these tiny files from reports/ back to the cloud session to update the registry & quota sheet.")
    print("=" * 80)
    return 0


if __name__ == "__main__":
    sys.exit(main())
