#!/usr/bin/env python
"""
RF-DETR-Seg trained with Cellpose-SAM's augmentation on spaCR light-microscopy sources.

    python run.py build      # part 1: clean the labels, build the dataset (only what is missing; --rebuild forces it)
    python run.py train      # part 2: fine-tune COCO-pretrained RF-DETR-Seg Large   (--smoke first: a 2-epoch test)
    python run.py infer      # part 3: predict whole fields at native resolution, metrics, pictures
    python run.py baseline   # stock Cellpose-SAM (cpsam) on the same fields -- run this one in the cellpose env

Run selection, the same for every part (defaults in config.py):
    --train bbbc009_dic bbbc030_dic   training sources; equal weights, or SOURCE:WEIGHT (e.g. bbbc030_dic:2)
    --test ctc_dic_hela               cross-dataset test sources
    --scope test_only | all           which fields of the test sources infer/baseline evaluate
    --run NAME                        run name (default seglarge__<train sources>)

Settings are in config.py. What each part does is in README.md.
"""
import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import sys
import socket
import time
from collections import OrderedDict
from pathlib import Path

import cv2
import numpy as np

import config as C

STORE_VERSION = 3
DATASET_VERSION = 2
SPLITS = ("train", "valid", "test")
SPLIT_ALIASES = {"train": "train", "training": "train", "valid": "valid", "val": "valid", "validation": "valid",
                 "test": "test", "testing": "test"}
IMAGE_EXTS = (".tif", ".tiff", ".png")
IMAGENET_MEAN = (0.485, 0.456, 0.406)   # RF-DETR's input normalization (its pretrained DINOv2 backbone needs it)
IMAGENET_STD = (0.229, 0.224, 0.225)
QUERIES = {"nano": 100, "small": 100, "medium": 200, "large": 200}   # most cells RF-DETR-Seg can output per tile
BLOCK = {"nano": 12, "small": 24, "medium": 24, "large": 24}        # TILE must be a multiple of this
IOU_THRESHOLDS = tuple(round(0.5 + 0.05 * i, 2) for i in range(10))  # 0.50 .. 0.95


def log(*a):
    print(*a, flush=True)


# =============================================================================================
# command line and run selection
# =============================================================================================
def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="part", required=True)

    def common(sp):
        sp.add_argument("--train", nargs="+", default=None, metavar="SOURCE[:WEIGHT]",
                        help="training sources (default: config.TRAIN_SOURCES)")
        sp.add_argument("--test", nargs="+", default=None, metavar="SOURCE",
                        help="cross-dataset test sources (default: config.TEST_SOURCES)")
        sp.add_argument("--scope", choices=["test_only", "all"], default=None,
                        help="fields of the test sources to evaluate (default: config.TEST_SCOPE)")
        sp.add_argument("--run", default=None, help="run name (default: seglarge__<train sources>)")
        sp.add_argument("--work", type=Path, default=None, help=f"output folder (default: {C.WORK})")
        sp.add_argument("--data", type=Path, default=None, help=f"spaCR folder (default: {C.DATA_ROOT})")
        sp.add_argument("--store", type=Path, default=None,
                        help=f"folder holding store/ (default: {C.STORE_BASE}, shared by the folds of a modality)")

    b = sub.add_parser("build", help="part 1: store + dataset")
    common(b)
    b.add_argument("--rebuild", action="store_true", help="rebuild even if up to date")
    b.add_argument("--store-only", action="store_true", help="only clean and store the fields (no torch needed)")

    t = sub.add_parser("train", help="part 2: train")
    common(t)
    t.add_argument("--gpu", default=None, help="GPU index (leave out under SLURM)")
    t.add_argument("--smoke", action="store_true", help="2 epochs on 32 samples / 6 valid tiles, to test the setup")
    t.add_argument("--resume", action="store_true", help="continue the run from its last.ckpt")
    t.add_argument("--overwrite", action="store_true", help="delete an existing run folder of the same name")
    t.add_argument("--epochs", type=int, default=None)
    t.add_argument("--batch", type=int, default=None)
    t.add_argument("--accum", type=int, default=None)
    t.add_argument("--model", choices=sorted(QUERIES), default=None, help=argparse.SUPPRESS)   # testing
    t.add_argument("--from-scratch", action="store_true", help=argparse.SUPPRESS)              # testing
    t.add_argument("--cpu", action="store_true", help=argparse.SUPPRESS)                       # testing
    t.add_argument("--workers", type=int, default=None, help=argparse.SUPPRESS)

    i = sub.add_parser("infer", help="part 3: predict and evaluate")
    common(i)
    i.add_argument("--gpu", default=None, help="GPU index (leave out under SLURM)")
    i.add_argument("--checkpoint", type=Path, default=None, help="default: runs/<run>/checkpoint_best_total.pth")
    i.add_argument("--oracle", action="store_true",
                   help="self-test without a model: every tile's ground truth stands in for the predictions")
    i.add_argument("--cpu", action="store_true", help="run on the CPU (slow)")
    i.add_argument("--max-fields", type=int, default=None, help=argparse.SUPPRESS)

    bl = sub.add_parser("baseline", help="stock Cellpose-SAM on the same fields (cellpose env)")
    common(bl)
    bl.add_argument("--gpu", default=None, help="GPU index (leave out under SLURM)")
    bl.add_argument("--cpu", action="store_true", help="run on the CPU (slow)")
    bl.add_argument("--max-fields", type=int, default=None, help=argparse.SUPPRESS)
    return p.parse_args(argv)


def parse_sources(items):
    out = {}
    for it in items:
        name, _, w = it.partition(":")
        out[name] = float(w) if w else 1.0
        if out[name] <= 0:
            raise SystemExit(f"--train {it}: the weight must be > 0")
    return out


def short_hash(obj, n=8):
    return hashlib.sha1(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:n]


class Sel:
    """The run selection: sources, weights, scope, run name and folders."""

    def __init__(self, a):
        self.work = (a.work or C.WORK).expanduser().resolve()
        self.data = (a.data or C.DATA_ROOT).expanduser().resolve()
        self.store_base = (a.store or C.STORE_BASE or self.work).expanduser().resolve()
        if not (self.data / "splits.csv").exists():
            raise SystemExit(f"No spaCR data at {self.data} (splits.csv missing). Set DATA_ROOT in config.py or use --data.")
        self.train = parse_sources(a.train) if a.train else {k: float(v) for k, v in C.TRAIN_SOURCES.items()}
        self.test = list(a.test) if a.test else list(C.TEST_SOURCES)
        self.scope = a.scope or C.TEST_SCOPE
        if self.scope not in ("test_only", "all"):
            raise SystemExit(f"scope must be test_only or all, not {self.scope!r}")
        both = set(self.train) & set(self.test)
        if both:
            raise SystemExit(f"{sorted(both)} is both a training and a test source; a cross-dataset test needs "
                             f"sources the model never trains on.")
        weights = sorted(set(self.train.values()))
        tag = "+".join(sorted(self.train))
        if len(weights) > 1:
            tag += "__w" + short_hash(self.train, 6)
        if len(tag) > 100:                                  # many sources: keep folder names short (Windows: 260)
            tag = f"{len(self.train)}sources_" + short_hash(self.train, 8)
        self.run = a.run or C.RUN_NAME or f"seg{C.MODEL}__{tag}"
        self.run_dir = self.work / "runs" / self.run

    def describe(self):
        return (f"train {', '.join(f'{k} (weight {v:g})' for k, v in self.train.items())} | test "
                f"{', '.join(self.test)} ({self.scope}) | run {self.run}")


# =============================================================================================
# reading and writing images
# =============================================================================================
def _tifffile():
    try:
        import tifffile
        return tifffile
    except ImportError:
        return None


def imread(path: Path) -> np.ndarray:
    tf = _tifffile()
    if path.suffix.lower() in (".tif", ".tiff") and tf is not None:
        return tf.imread(str(path))
    a = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if a is None:
        raise IOError(f"cannot read {path}")
    if a.ndim == 3 and a.shape[-1] in (3, 4):
        a = a[..., [2, 1, 0]]                       # OpenCV gives BGR(A); return RGB like tifffile
    return a


def imwrite_tif(path: Path, a: np.ndarray):
    tf = _tifffile()
    if tf is not None:
        tf.imwrite(str(path), a, compression="zlib")
    elif not cv2.imwrite(str(path), a):
        raise IOError(f"cannot write {path}")


def source_settings(source):
    s = dict(C.SOURCE_DEFAULTS)
    s.update(C.SOURCE_SETTINGS.get(source, {}))
    if s["pieces"] not in ("split", "keep", "largest"):
        raise SystemExit(f"SOURCE_SETTINGS[{source!r}]['pieces'] must be split, keep or largest")
    if s["rgb"] not in (None, "r", "g", "b", "average"):
        raise SystemExit(f"SOURCE_SETTINGS[{source!r}]['rgb'] must be r, g, b, average or None")
    return s


def read_image(path: Path, rgb=None):
    """Any dtype -> float32 2-D field + info. An RGB file whose channels are identical (bbbc030) is one channel;
    for other RGB files `rgb` says which channel (r/g/b) or 'average'; None stops with a message."""
    a = np.squeeze(imread(path))
    info = {"dtype": str(a.dtype), "raw_shape": "x".join(map(str, a.shape)), "rgb": "no"}
    if a.ndim == 3:
        if a.shape[-1] in (3, 4):
            ch = [a[..., i] for i in range(3)]
        elif a.shape[0] in (3, 4):
            ch = [a[i] for i in range(3)]
        else:
            raise ValueError(f"image has shape {a.shape}: not a single 2-D field")
        if all(np.array_equal(ch[0], c) for c in ch[1:]):
            a, info["rgb"] = ch[0], "equal_channels"
        elif rgb is None:
            raise SystemExit(f"{path.name}: the R, G, B channels differ. Say how to make one grey image in "
                             f"config.SOURCE_SETTINGS[<source>]['rgb'] (r, g, b or average).")
        elif rgb == "average":
            a, info["rgb"] = np.mean(np.stack(ch).astype(np.float64), axis=0), "average"
        else:
            a, info["rgb"] = ch["rgb".index(rgb)], f"channel_{rgb}"
    elif a.ndim != 2:
        raise ValueError(f"image has shape {a.shape}: not a single 2-D field")
    img = a.astype(np.float32)
    bad = ~np.isfinite(img)
    info["n_nonfinite"] = int(bad.sum())
    if bad.any():
        img[bad] = float(np.median(img[~bad])) if (~bad).any() else 0.0
    return img, info, a.dtype


def read_mask(path: Path) -> np.ndarray:
    m = np.squeeze(imread(path))
    if m.ndim != 2:
        raise ValueError(f"mask has shape {m.shape}: expected 2-D instance labels")
    if np.issubdtype(m.dtype, np.floating):
        if not np.all(np.isfinite(m)) or not np.all(m == np.round(m)):
            raise ValueError("mask contains non-integer values")
    m = m.astype(np.int64)
    if m.min() < 0:
        raise ValueError("mask contains negative values")
    return m


def normalize_field(img: np.ndarray, p1: float, p99: float) -> np.ndarray:
    """Cellpose normalize99: (x - p1) / (p99 - p1), never clipped."""
    if p99 - p1 > 1e-3:
        return ((img - p1) / (p99 - p1)).astype(np.float32)
    return np.zeros_like(img, np.float32)


def display_u8(x: np.ndarray) -> np.ndarray:
    return (np.clip(x, 0, 1) * 255 + 0.5).astype(np.uint8)


# =============================================================================================
# label helpers (numpy + OpenCV only)
# =============================================================================================
def label_groups(lab: np.ndarray):
    """For every label id > 0: (id, flat pixel indices)."""
    flat = lab.ravel()
    nz = np.flatnonzero(flat)
    if nz.size == 0:
        return []
    vals = flat[nz]
    order = np.argsort(vals, kind="stable")
    nz, vals = nz[order], vals[order]
    ids, starts, counts = np.unique(vals, return_index=True, return_counts=True)
    return [(int(k), nz[s:s + n]) for k, s, n in zip(ids, starts, counts)]


def pieces(idx: np.ndarray, W: int):
    """8-connected pieces of one label given its flat pixel indices: (row0, col0, piece-label image, sizes)."""
    r, c = np.divmod(idx, W)
    r0, c0 = int(r.min()), int(c.min())
    sub = np.zeros((int(r.max()) - r0 + 1, int(c.max()) - c0 + 1), np.uint8)
    sub[r - r0, c - c0] = 1
    _, cc = cv2.connectedComponents(sub, connectivity=8)
    sizes = np.bincount(cc.ravel())[1:]
    return r0, c0, cc, sizes


def clean_labels(raw: np.ndarray, crumb_frac=0.0, pieces_mode="split"):
    """Clean the labels of one field and renumber the cells 1..N.
      - a whole label whose largest piece (8-connected) is < max(MIN_PIECE_PX, crumb_frac x the field's median cell
        area) is a crumb: deleted
      - extra pieces of a label smaller than MIN_PIECE_PX: deleted
      - other extra pieces: pieces_mode "split" -> pieces >= max(SPLIT_MIN_PX, crumb threshold) become their own
        cells, smaller ones are deleted (V1); "keep" -> they stay part of the cell; "largest" -> deleted
    Returns (labels int32, stats, removed bool image, from_split bool image)."""
    H, W = raw.shape
    per = []
    for k, idx in label_groups(raw):
        per.append((k,) + pieces(idx, W))
    big = [int(s_.max()) for (_, _, _, _, s_) in per if s_.max() >= C.MIN_PIECE_PX]
    med = float(np.median(big)) if big else 0.0
    thr = max(float(C.MIN_PIECE_PX), crumb_frac * med)
    out = np.zeros((H, W), np.int32)
    removed = np.zeros((H, W), bool)
    from_split = np.zeros((H, W), bool)
    st = dict(n_labels_raw=len(per), crumb_threshold_px=round(thr, 1), n_crumb_labels=0, crumb_label_px=0,
              n_crumb_pieces=0, crumb_piece_px=0, n_labels_trimmed=0, trimmed_px=0, n_labels_split=0,
              n_cells_from_split=0, n_cells_multipiece=0)
    nid = 0
    for k, r0, c0, cc, sizes in per:
        view = (slice(r0, r0 + cc.shape[0]), slice(c0, c0 + cc.shape[1]))
        order = list(np.argsort(-sizes, kind="stable"))
        if sizes[order[0]] < thr:
            st["n_crumb_labels"] += 1
            st["crumb_label_px"] += int(sizes.sum())
            removed[view][cc > 0] = True
            continue
        main, extra = order[0], order[1:]
        crumbs = [j for j in extra if sizes[j] < C.MIN_PIECE_PX]
        rest = [j for j in extra if sizes[j] >= C.MIN_PIECE_PX]
        for j in crumbs:
            st["n_crumb_pieces"] += 1
            st["crumb_piece_px"] += int(sizes[j])
            removed[view][cc == j + 1] = True
        if pieces_mode == "split":                       # a split-off cell must also pass the crumb threshold
            separate = [j for j in rest if sizes[j] >= max(C.SPLIT_MIN_PX, thr)]
            trimmed = [j for j in rest if sizes[j] < max(C.SPLIT_MIN_PX, thr)]
            kept_with_cell = []
        elif pieces_mode == "keep":
            separate, trimmed, kept_with_cell = [], [], rest
        else:
            separate, trimmed, kept_with_cell = [], rest, []
        if trimmed:
            st["n_labels_trimmed"] += 1
            for j in trimmed:
                st["trimmed_px"] += int(sizes[j])
                removed[view][cc == j + 1] = True
        nid += 1
        out[view][cc == main + 1] = nid
        for j in kept_with_cell:
            out[view][cc == j + 1] = nid
        if kept_with_cell:
            st["n_cells_multipiece"] += 1
        if separate:
            st["n_labels_split"] += 1
            from_split[view][cc == main + 1] = True
            for j in separate:
                nid += 1
                st["n_cells_from_split"] += 1
                out[view][cc == j + 1] = nid
                from_split[view][cc == j + 1] = True
    return out, st, removed, from_split


def cellpose_diameter(areas: np.ndarray) -> float:
    """cellpose.utils.diameters: median(sqrt(area)) / (sqrt(pi) / 2), over all cells."""
    if len(areas) == 0:
        return 0.0
    return float(np.median(np.sqrt(areas)) / (np.sqrt(np.pi) / 2))


def edges(lab: np.ndarray) -> np.ndarray:
    e = np.zeros(lab.shape, bool)
    d = lab[:-1] != lab[1:]
    e[:-1] |= d
    e[1:] |= d
    d = lab[:, :-1] != lab[:, 1:]
    e[:, :-1] |= d
    e[:, 1:] |= d
    return e & (lab > 0)


def put_header(bgr, lines, scale=0.5):
    h = 8 + 20 * len(lines)
    head = np.zeros((h, bgr.shape[1], 3), np.uint8)
    for i, t in enumerate(lines):
        cv2.putText(head, t, (5, 18 + 20 * i), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([head, bgr])


def grid_image(pics, path, cols=4, max_width=3000):
    if not pics:
        return
    Wm = max(p.shape[1] for p in pics)
    pics = [np.pad(p, ((0, 6), (0, Wm - p.shape[1] + 6), (0, 0))) for p in pics]
    Hm = max(p.shape[0] for p in pics)
    pics = [np.pad(p, ((0, Hm - p.shape[0]), (0, 0), (0, 0))) for p in pics]
    while len(pics) % cols:
        pics.append(np.zeros_like(pics[0]))
    big = np.vstack([np.hstack(pics[i:i + cols]) for i in range(0, len(pics), cols)])
    s = min(1.0, max_width / big.shape[1])
    if s < 1:
        big = cv2.resize(big, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(path), big)


# =============================================================================================
# PART 1a - store: every field of a source, labels cleaned, measured (numpy + OpenCV only)
# =============================================================================================
STORE_FIELDS = ["key", "name", "source", "split", "group", "H", "W", "dtype", "rgb", "n_nonfinite", "p1", "p99",
                "n_cells", "diameter", "diameter_from", "coverage", "n_border_cells", "n_labels_raw",
                "crumb_threshold_px", "n_crumb_labels", "crumb_label_px", "n_crumb_pieces", "crumb_piece_px",
                "n_labels_trimmed", "trimmed_px", "n_labels_split", "n_cells_from_split", "n_cells_multipiece",
                "image", "labels"]


def read_splits(data: Path):
    f = data / "splits.csv"
    if not f.exists():
        raise SystemExit(f"{f} not found - is --data / config.DATA_ROOT the spaCR folder?")
    with open(f, newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows or "name" not in rows[0] or "split" not in rows[0] or "source" not in rows[0]:
        raise SystemExit(f"{f}: expected columns name, source, split")
    return rows


def find_file(folder: Path, name: str):
    for e in IMAGE_EXTS:
        p = folder / f"{name}{e}"
        if p.exists():
            return p
    return None


def store_dir(sel, source):
    return sel.store_base / "store" / source


def store_signature(sel, source):
    sp = sel.data / "splits.csv"
    return {"version": STORE_VERSION, "data": str(sel.data), "splits_bytes": sp.stat().st_size if sp.exists() else 0,
            "settings": {k: getattr(C, k) for k in ("MIN_PIECE_PX", "SPLIT_MIN_PX", "P_LOW", "P_HIGH")},
            "source_settings": source_settings(source)}


def store_up_to_date(sel, source):
    f = store_dir(sel, source) / "store_info.json"
    if not f.exists() or not (store_dir(sel, source) / "fields.csv").exists():
        return False
    try:
        return json.loads(f.read_text())["signature"] == store_signature(sel, source)
    except Exception:
        return False


def store_info_signature(sel, source):
    return json.loads((store_dir(sel, source) / "store_info.json").read_text())["signature"]


def load_fields(sel, source):
    with open(store_dir(sel, source) / "fields.csv", newline="") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        for k in ("H", "W", "n_cells", "n_border_cells"):
            r[k] = int(r[k])
        for k in ("p1", "p99", "diameter", "coverage"):
            r[k] = float(r[k])
    return rows


def ensure_store(sel, sources, rebuild=False):
    for s in sources:
        if rebuild or not store_up_to_date(sel, s):
            build_store(sel, s)
        else:
            log(f"store/{s}: up to date")


def build_store(sel, source):
    """Clean and store every field of one source. Built in a temporary folder and then renamed, so jobs of several
    folds can share the store (a job that finds it already built by another job uses that one)."""
    final = store_dir(sel, source)
    final.parent.mkdir(parents=True, exist_ok=True)
    d = final.parent / f".{source}.building-{socket.gethostname()}-{os.getpid()}"
    log(f"store/{source}: building from {sel.data}")
    ss = source_settings(source)
    rows = [r for r in read_splits(sel.data) if r["source"] == source]
    if not rows:
        raise SystemExit(f"source {source!r} has no row in {sel.data / 'splits.csv'}")
    if d.exists():
        shutil.rmtree(d)
    for sub in ("images", "labels", "audit/overlays"):
        (d / sub).mkdir(parents=True)
    out, problems, files = [], [], {}
    t0 = time.time()
    for r in sorted(rows, key=lambda r: r["name"]):
        name = r["name"]
        key = name[len(source) + 2:] if name.startswith(source + "__") else name
        split = SPLIT_ALIASES.get(str(r["split"]).strip().lower())
        if split is None:
            problems.append(f"{name}: unknown split {r['split']!r} - not used")
            continue
        ip, mp = find_file(sel.data / "images" / source, name), find_file(sel.data / "masks" / source, name)
        if ip is None or mp is None:
            problems.append(f"{name}: {'image' if ip is None else 'mask'} file missing - not used")
            continue
        img, info, dtype = read_image(ip, ss["rgb"])
        raw = read_mask(mp)
        if raw.shape != img.shape:
            problems.append(f"{name}: image {img.shape} and mask {raw.shape} differ - not used")
            continue
        lab, st, removed, from_split = clean_labels(raw, ss["crumb_frac"], ss["pieces"])
        p1, p99 = (float(v) for v in np.percentile(img, (C.P_LOW, C.P_HIGH)))
        areas = np.bincount(lab.ravel())[1:]
        areas = areas[areas > 0]
        border = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
        H, W = lab.shape
        if np.issubdtype(dtype, np.integer) and info["rgb"] != "average" and info["n_nonfinite"] == 0:
            store_img = img.astype(dtype)                       # exact: integers are exact in float32 up to 2^24
        else:
            store_img = img
        imwrite_tif(d / "images" / f"{key}.tif", np.ascontiguousarray(store_img))
        imwrite_tif(d / "labels" / f"{key}.tif", lab.astype(np.uint16 if lab.max() < 65536 else np.uint32))
        rec = dict(key=key, name=name, source=source, split=split, group=r.get("group", ""), H=H, W=W,
                   dtype=info["dtype"], rgb=info["rgb"], n_nonfinite=info["n_nonfinite"], p1=round(p1, 6),
                   p99=round(p99, 6), n_cells=int(len(areas)), diameter=round(cellpose_diameter(areas), 3),
                   diameter_from="field", coverage=round(float((lab > 0).mean()), 4),
                   n_border_cells=int(np.count_nonzero(border)), image=f"store/{source}/images/{key}.tif",
                   labels=f"store/{source}/labels/{key}.tif", **st)
        out.append(rec)
        files[key] = (ip, mp)
        if len(out) % 500 == 0:
            log(f"  {len(out)} fields ({time.time() - t0:.0f} s)")
    if not out:
        raise SystemExit(f"store/{source}: no usable field. " + "; ".join(problems[:5]))
    diam_ok = [r["diameter"] for r in out if r["n_cells"] > 0 and r["split"] == "train"]
    src_med = 30.0  # neutral fallback; selected training fields are handled by the wrapper
    for r in out:
        if r["n_cells"] == 0:
            r["diameter"], r["diameter_from"] = round(src_med, 3), "source_median (no cells)"
    with open(d / "fields.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=STORE_FIELDS)
        w.writeheader()
        for r in out:
            w.writerow({k: r[k] for k in STORE_FIELDS})
    flagged = write_store_summary(d, source, out, problems, sel)
    # overlays: STORE_OVERLAYS fields spread over the source + every flagged field (labels cleaned again)
    pick = sorted(set(evenly(len(out), C.STORE_OVERLAYS)) | {i for i, r in enumerate(out) if r["key"] in flagged})
    pics = []
    for i in pick:
        r = out[i]
        ip, mp = files[r["key"]]
        img, _, _ = read_image(ip, ss["rgb"])
        lab, _, removed, from_split = clean_labels(read_mask(mp), ss["crumb_frac"], ss["pieces"])
        pic = store_overlay(img, lab, removed, from_split, r["p1"], r["p99"], r)
        cv2.imwrite(str(d / "audit" / "overlays" / f"{r['key']}.png"), pic)
        if len(pics) < 24:
            pics.append(pic)
    grid_image(pics, d / "audit" / "overlays_first24.png", cols=4)
    (d / "store_info.json").write_text(json.dumps({"signature": store_signature(sel, source), "n_fields": len(out),
                                                   "built": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=2))
    # publish
    if store_up_to_date(sel, source):
        shutil.rmtree(d, ignore_errors=True)
        log(f"store/{source}: another job built it meanwhile - using that one")
        return
    if final.exists():
        old = final.parent / f".{source}.old-{socket.gethostname()}-{os.getpid()}"
        os.rename(final, old)
        os.rename(d, final)
        shutil.rmtree(old, ignore_errors=True)
    else:
        try:
            os.rename(d, final)
        except OSError:
            if not store_up_to_date(sel, source):
                raise
            shutil.rmtree(d, ignore_errors=True)
    log(f"store/{source}: {len(out)} fields in {time.time() - t0:.0f} s -> {final / 'audit' / 'summary.txt'}")


def evenly(n, k):
    """Indices of min(n, k) items spread evenly over n (deterministic)."""
    if n <= 0 or k <= 0:
        return []
    if k >= n:
        return list(range(n))
    return [int(v) for v in np.round(np.linspace(0, n - 1, k)).astype(int)]


def store_overlay(img, lab, removed, from_split, p1, p99, rec, max_w=1100):
    g = display_u8(normalize_field(img, p1, p99))
    s = min(1.0, max_w / lab.shape[1])
    if s < 1:
        size = (int(round(lab.shape[1] * s)), int(round(lab.shape[0] * s)))
        g = cv2.resize(g, size, interpolation=cv2.INTER_AREA)
        lab = cv2.resize(lab.astype(np.float32), size, interpolation=cv2.INTER_NEAREST).astype(np.int32)
        removed = cv2.resize(removed.astype(np.uint8) * 255, size, interpolation=cv2.INTER_AREA) > 0   # keep crumbs
        from_split = cv2.resize(from_split.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0
    bgr = cv2.merge([g, g, g])
    pic = bgr.copy()
    e = edges(lab)
    pic[e] = (0, 255, 255)                                   # yellow: cell outline
    pic[e & from_split] = (0, 0, 255)                        # red: cell made from an extra piece of a label
    pic[cv2.dilate(removed.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0] = (255, 0, 255)   # magenta: deleted
    both = np.hstack([bgr, np.full((bgr.shape[0], 4, 3), 255, np.uint8), pic])
    return put_header(both, [f"{rec['source']} {rec['key']} ({rec['split']}): {rec['n_cells']} cells, diameter "
                             f"{rec['diameter']:.1f} px, coverage {rec['coverage']:.2f}",
                             f"deleted: {rec['n_crumb_labels']} crumb labels (< {rec['crumb_threshold_px']} px), "
                             f"{rec['n_crumb_pieces']} crumb pieces, {rec['n_labels_trimmed']} trimmed; split: "
                             f"+{rec['n_cells_from_split']}; multi-piece cells: {rec['n_cells_multipiece']}",
                             "image | yellow = cell, red = cell from a split label, magenta = deleted"])


def write_store_summary(d, source, out, problems, sel):
    L = []
    w = L.append
    w(f"STORE AUDIT - {source}")
    w("=" * 100)
    w(f"data: {sel.data}")
    w(f"fields: {len(out)}   " + ", ".join(f"{s} {sum(r['split'] == s for r in out)}" for s in SPLITS))
    shapes = sorted({f"{r['H']}x{r['W']}" for r in out})
    w(f"image sizes (HxW): {', '.join(shapes[:6])}{' ...' if len(shapes) > 6 else ''}")
    w(f"dtypes: {', '.join(sorted({r['dtype'] for r in out}))};  RGB files: "
      + ", ".join(f"{k} {sum(r['rgb'] == k for r in out)}" for k in sorted({r['rgb'] for r in out})))
    nf = sum(r["n_nonfinite"] > 0 for r in out)
    if nf:
        w(f"WARNING: {nf} fields had NaN/inf pixels (replaced by the median)")
    for s in SPLITS:
        g = [r for r in out if r["split"] == s]
        if not g:
            continue
        n = np.array([r["n_cells"] for r in g])
        dm = np.array([r["diameter"] for r in g if r["n_cells"] > 0])
        cov = np.array([r["coverage"] for r in g])
        w(f"  {s:5s}: {len(g):4d} fields, {n.sum():6d} cells, cells/field {n.min()}-{int(np.median(n))}-{n.max()} "
          f"(min-median-max), diameter {dm.min() if dm.size else 0:.1f}-{np.median(dm) if dm.size else 0:.1f}-"
          f"{dm.max() if dm.size else 0:.1f} px, coverage {cov.min():.2f}-{np.median(cov):.2f}-{cov.max():.2f}")
    w("")
    ss = source_settings(source)
    w(f"Label cleaning (settings for this source: rgb={ss['rgb']}, pieces={ss['pieces']}, crumb_frac={ss['crumb_frac']}):")
    tot = lambda k: sum(int(r[k]) for r in out)
    w(f"  labels in the masks: {tot('n_labels_raw')};  cells kept: {tot('n_cells')}")
    w(f"  whole labels deleted as crumbs: {tot('n_crumb_labels')} ({tot('crumb_label_px')} px); thresholds "
      f"{min(float(r['crumb_threshold_px']) for r in out):.0f}-{max(float(r['crumb_threshold_px']) for r in out):.0f} px")
    w(f"  extra pieces < {C.MIN_PIECE_PX} px deleted: {tot('n_crumb_pieces')} ({tot('crumb_piece_px')} px)")
    w(f"  labels with 2+ pieces >= {C.MIN_PIECE_PX} px: split into several cells {tot('n_labels_split')} "
      f"(+{tot('n_cells_from_split')} cells), extra pieces deleted {tot('n_labels_trimmed')} ({tot('trimmed_px')} px), "
      f"kept as one multi-piece cell {tot('n_cells_multipiece')}")
    worst = sorted(out, key=lambda r: -int(r["n_crumb_labels"]))[:5]
    if worst and int(worst[0]["n_crumb_labels"]):
        w("  most crumbs: " + ", ".join(f"{r['key']} {r['n_crumb_labels']}" for r in worst if int(r['n_crumb_labels'])))
    zero = [r["key"] for r in out if r["n_cells"] == 0]
    if zero:
        w(f"  fields without cells: {len(zero)}: {', '.join(zero[:20])}{' ...' if len(zero) > 20 else ''} "
          f"(diameter = source median)")
    odd = [r for r in out if r["n_cells"] > 0 and r["coverage"] < 0.25 * np.median([x["coverage"] for x in out])]
    if odd:
        w(f"  fields with unusually low coverage ({len(odd)}; check their overlay): "
          + ", ".join(f"{r['key']} ({r['n_cells']} cells, {r['coverage']:.2f})" for r in odd[:20])
          + (" ..." if len(odd) > 20 else ""))
    if problems:
        w("")
        w(f"PROBLEMS ({len(problems)}):")
        L.extend("  " + p for p in problems)
    w("")
    w(f"Overlays ({C.STORE_OVERLAYS} fields spread over the source + the fields listed above): "
      f"{store_dir(sel, source) / 'audit' / 'overlays'}")
    (d / "audit" / "summary.txt").write_text("\n".join(L) + "\n")
    return {r["key"] for r in odd[:20]} | set(zero[:20])


# =============================================================================================
# Cellpose-SAM augmentation (torch, CPU). Geometry and degradations follow cellpose's own code:
#   transforms.random_rotate_and_resize and denoise.add_noise (cellpose 4.2.1.1, BSD-3-Clause,
#   Copyright (c) 2020 Howard Hughes Medical Institute; MouseLand/cellpose). Re-implemented here for
#   instance masks, one image at a time and per-cell scaling; checked against cellpose (README).
# =============================================================================================
def inverse_affine(angle, tx, ty, scale):
    """torchvision.transforms.functional._get_inverse_affine_matrix with center 0 and no shear."""
    rot = math.radians(angle)
    a, b, c, d = math.cos(rot), -math.sin(rot), math.sin(rot), math.cos(rot)
    m = [x / scale for x in (d, -b, 0.0, -c, a, 0.0)]
    m[2] += m[0] * (-tx) + m[1] * (-ty)
    m[5] += m[3] * (-tx) + m[4] * (-ty)
    return m


def affine_grid(H, W, T, m):
    """torchvision _functional_tensor._gen_affine_grid: normalized sampling grid (1, T, T, 2). float64, as in cellpose
    (its matrix entries are float64, so torch builds a float64 grid and samples in double precision)."""
    import torch
    theta = torch.tensor([float(v) for v in m], dtype=torch.float64).reshape(1, 2, 3)
    base = torch.empty(1, T, T, 3, dtype=torch.float64)
    lin = torch.linspace(-T * 0.5 + 0.5, T * 0.5 + 0.5 - 1, steps=T)
    base[..., 0].copy_(lin)
    base[..., 1].copy_(lin.unsqueeze(-1))
    base[..., 2].fill_(1)
    rescaled = theta.transpose(1, 2) / torch.tensor([0.5 * W, 0.5 * H], dtype=torch.float64)
    return base.view(1, T * T, 3).bmm(rescaled).view(1, T, T, 2)


def warp_image(img: np.ndarray, grid, flip: bool):
    """Bilinear, outside the field = 0, exactly as torchvision _apply_grid_transform(..., 'bilinear', fill=0)."""
    import torch
    from torch.nn.functional import grid_sample
    x = torch.from_numpy(np.ascontiguousarray(img, dtype=np.float32))[None, None].to(grid.dtype)
    if flip:
        x = x.flip(-1)
    x = torch.cat([x, torch.ones_like(x)], 1)
    y = grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    return (y[0, 0] * y[0, 1]).numpy().astype(np.float32)


def warp_labels(lab: np.ndarray, grid, flip: bool) -> np.ndarray:
    """The image's operator applied to every cell: each cell's bilinear soft mask (times the same fill mask), and a
    pixel belongs to the cell whose soft value is largest if it is >= 0.5. Computed from the 4 neighbours only."""
    if flip:
        lab = lab[:, ::-1]
    H, W = lab.shape
    g = grid[0].numpy()
    px = ((g[..., 0] + 1.0) * W - 1.0) / 2.0          # grid_sample's unnormalization (align_corners=False)
    py = ((g[..., 1] + 1.0) * H - 1.0) / 2.0
    x0, y0 = np.floor(px).astype(np.int64), np.floor(py).astype(np.int64)
    fx, fy = px - x0, py - y0
    Ls, Ws = [], []
    for dy, dx, wgt in ((0, 0, (1 - fx) * (1 - fy)), (0, 1, fx * (1 - fy)), (1, 0, (1 - fx) * fy), (1, 1, fx * fy)):
        yy, xx = y0 + dy, x0 + dx
        inb = (yy >= 0) & (yy < H) & (xx >= 0) & (xx < W)
        Ls.append(np.where(inb, lab[np.clip(yy, 0, H - 1), np.clip(xx, 0, W - 1)], 0))
        Ws.append(np.where(inb, wgt, 0.0))
    L, Wt = np.stack(Ls), np.stack(Ws)
    fill = Wt.sum(0)
    S = (L[:, None] == L[None, :]).astype(np.float32) * Wt[None, :]
    S = S.sum(1) * fill[None]
    S[L == 0] = -1.0
    best = S.argmax(0)
    val = np.take_along_axis(S, best[None], 0)[0]
    out = np.take_along_axis(L, best[None], 0)[0]
    return np.where(val >= 0.5, out, 0).astype(np.int32)


def filter_cells(lab_t: np.ndarray, full_area: np.ndarray, scale: float) -> np.ndarray:
    """Drop slivers (visible part < MIN_PIECE_PX_TILE or < MIN_VISIBLE_FRAC of the whole cell), renumber 1..n."""
    a = np.bincount(lab_t.ravel(), minlength=len(full_area))
    lut = np.zeros(len(a), np.int32)
    n = 0
    for k in range(1, len(a)):
        if a[k] >= C.MIN_PIECE_PX_TILE and a[k] >= C.MIN_VISIBLE_FRAC * full_area[k] * scale ** 2:
            n += 1
            lut[k] = n
    return lut[lab_t]


def _gauss1d(sigma, xr):
    import torch
    k = torch.arange(-xr + 1, xr, dtype=torch.float32)
    if sigma <= 0:
        g = torch.zeros_like(k)
        g[xr - 1] = 1.0
        return g
    g = torch.exp(-k ** 2 / (2 * torch.tensor(sigma, dtype=torch.float32) ** 2))
    return g / g.sum()


def gaussian_blur(x, sigma_y, sigma_x):
    """cellpose add_noise's Gaussian filter (support max(8, 2*int(sigma_y)), zero padding), done as two 1-D passes."""
    import torch
    from torch.nn.functional import conv2d
    xr = max(8, int(sigma_y) * 2)
    g0 = _gauss1d(sigma_y, xr)
    g1 = g0 if sigma_x == sigma_y else _gauss1d(sigma_x, xr)
    x = conv2d(x, g0.view(1, 1, -1, 1), padding=(xr - 1, 0))
    return conv2d(x, g1.view(1, 1, 1, -1), padding=(0, xr - 1))


def img_norm(x):
    """cellpose denoise.img_norm: 1st percentile -> 0, 99th -> 1 (if the range is > 1e-3)."""
    import torch
    q = torch.quantile(x.reshape(-1), torch.tensor([0.01, 0.99], dtype=x.dtype))
    if float(q[1] - q[0]) > 1e-3:
        x = (x - q[0]) / (q[1] - q[0])
    return x


def downsample_up(x, ds_y, ds_x):
    """cellpose add_noise downsampling: keep every ds-th row/column (x[::ds, ::ds]) and resize back bilinearly.
    ds may be non-integer when DEGRADE_RELATIVE scales it; rows/cols floor(k*ds) are kept then."""
    import torch
    from torch.nn.functional import interpolate
    H, W = x.shape[-2:]
    iy = torch.from_numpy(np.floor(np.arange(0, H, ds_y)).astype(np.int64)) if ds_y > 1 else torch.arange(H)
    ix = torch.from_numpy(np.floor(np.arange(0, W, ds_x)).astype(np.int64)) if ds_x > 1 else torch.arange(W)
    small = x[..., iy, :][..., ix]
    return interpolate(small, size=(H, W), mode="bilinear")


def degrade(x, kind, d_cp, r, rng, gen):
    """One image of cellpose denoise.add_noise with the Cellpose3 preset `kind`.
    d_cp: cell diameter in Cellpose-SAM pixels; r: our pixels per Cellpose-SAM pixel (1 = Cellpose's numbers).
    Blur widths and the downsampling factor are multiplied by r, so a cell is as blurred/pixelated as in Cellpose."""
    import torch
    p = C.DEGRADATIONS[kind]
    poisson, blur, down, beta, gblur = p["poisson"], p["blur"], p["downsample"], p["beta"], p["gblur"]
    iso, uniform = p["iso"], p["uniform_blur"]
    info = {}
    ds = int(rng.integers(2, C.DS_MAX + 1)) if rng.random() < down else 1
    do_blur = (rng.random() < blur) or ds > 1
    if do_blur:
        if uniform and iso:
            xr = rng.random()
            if ds > 1:
                xr = ds / 2.0 / gblur
            s0 = d_cp / 30.0 * gblur * (1 / gblur + (1 - 1 / gblur) * xr)
            s1 = s0
        elif not iso:
            xr = rng.random()
            if ds > 1:
                xr = float(np.clip(ds / gblur + rng.random() * 0.7 - 0.35, 0.05, 1.5))
            s0 = d_cp / 30.0 * gblur * xr
            s1 = s0 / 10.0
        else:
            xrand = float(np.clip(rng.exponential(1.0) * 0.5, 0.1, 1.0)) * gblur
            s0 = d_cp / 30.0 * 5.0 * xrand
            s1 = s0
        s0, s1 = s0 * r, s1 * r
        x = gaussian_blur(x, s0, s1)
        info.update(sigma_y=round(s0, 2), sigma_x=round(s1, 2))
    if ds > 1:
        x = downsample_up(x, ds * r, ds * r if iso else 1)
        info["downsample"] = round(ds * r, 2)
    if rng.random() < poisson:
        pscale = max(1.0, float(rng.gamma(4.0, 1.0 / beta)))
        x = torch.poisson(pscale * x.clamp(min=0.0), generator=gen)
        info["poisson_scale"] = round(pscale, 1)
    return img_norm(x), info


def augment(img, lab, full_area, diam, rng, gen, T=None):
    """One training sample from one field (normalized float image, labels 1..N). Returns (x T x T float32, labels
    T x T int32, info). Order as Cellpose-SAM: rotate/flip/resize/crop -> invert -> degrade -> brightness/contrast."""
    import torch
    T = T or C.TILE
    H, W = lab.shape
    best, empties = None, 0
    for attempt in range(1, 21):
        u = rng.random()
        d = C.D_MIN * (C.D_MAX / C.D_MIN) ** u                # cell diameter in the tile
        d_cp = C.CP_D_MIN * (C.CP_D_MAX / C.CP_D_MIN) ** u    # the cell at the same place in Cellpose-SAM's range
        scale = d / diam
        angle = float(np.float32(360 * rng.random() - 180))
        dyx = np.maximum(0, np.array([H * scale - T, W * scale - T])).astype(np.float32)
        flip = rng.random() > 0.5
        tr = dyx * rng.random(2).astype(np.float32) - dyx * 0.5   # as cellpose: (tx, ty) = (tr[0], tr[1])
        grid = affine_grid(H, W, T, inverse_affine(angle, float(tr[0]), float(tr[1]), scale))
        lab_t = filter_cells(warp_labels(lab, grid, flip), full_area, scale)
        n = int(lab_t.max())
        draw = (n, u, d, d_cp, scale, angle, flip, grid, lab_t)
        if n > C.MAX_CELLS_PER_TILE:                       # more cells than RF-DETR can output: redraw
            if best is None or n < best[0]:
                best = draw
            continue
        if n == 0 and empties < C.EMPTY_REDRAWS:           # optional (Cellpose-SAM: off)
            empties += 1
            best = best if best is not None and best[0] <= C.MAX_CELLS_PER_TILE else draw
            continue
        best = draw
        break
    n, u, d, d_cp, scale, angle, flip, grid, lab_t = best   # after 20 draws: the one with the fewest cells
    x = torch.from_numpy(warp_image(img, grid, flip))[None, None]
    info = dict(d=round(d, 1), scale=round(scale, 3), angle=round(angle, 1), flip=bool(flip), attempts=attempt,
                n_cells=int(lab_t.max()))
    info["invert"] = bool(rng.random() < C.P_INVERT)
    if info["invert"]:
        x = 1.0 - x
    v, kind = rng.random(), None
    for k, pk in C.DEGRADE_PROB.items():
        if v < pk:
            kind = k
            break
        v -= pk
    info["degradation"] = kind or "none"
    if kind:
        r = d / d_cp if C.DEGRADE_RELATIVE else 1.0
        x, dinfo = degrade(x, kind, d_cp if C.DEGRADE_RELATIVE else d, r, rng, gen)
        info.update(dinfo)
    f = 2.0 ** rng.uniform(-C.CONTRAST_LOG2, C.CONTRAST_LOG2)
    shift = C.BRIGHTNESS_SD * rng.standard_normal()
    m = x.mean()
    x = (x - m) * f + m + shift
    info.update(contrast=round(f, 3), brightness=round(shift, 3))
    return x[0, 0].numpy().astype(np.float32), lab_t, info


def to_model_input(x: np.ndarray):
    """Grey image (unclipped, Cellpose units) -> RF-DETR input: 3 equal channels, ImageNet mean/std."""
    import torch
    t = torch.from_numpy(np.ascontiguousarray(x, np.float32))[None].repeat(3, 1, 1)
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    return (t - mean) / std


def target_from_labels(lab_t, image_id, label_value, T):
    """RF-DETR target for a tile: boxes as normalized cxcywh (what RF-DETR's Normalize produces), bool masks."""
    import torch
    n = int(lab_t.max())
    masks = np.zeros((n, T, T), bool)
    boxes = np.zeros((n, 4), np.float32)
    area = np.zeros(n, np.float32)
    for k in range(1, n + 1):
        m = lab_t == k
        masks[k - 1] = m
        ys, xs = np.nonzero(m)
        x0, y0, x1, y1 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
        boxes[k - 1] = ((x0 + x1) / 2 / T, (y0 + y1) / 2 / T, (x1 - x0) / T, (y1 - y0) / T)
        area[k - 1] = m.sum()
    return {"boxes": torch.from_numpy(boxes), "labels": torch.full((n,), int(label_value), dtype=torch.int64),
            "image_id": image_id, "area": torch.from_numpy(area), "iscrowd": torch.zeros(n, dtype=torch.int64),
            "masks": torch.from_numpy(masks), "orig_size": torch.tensor([T, T]), "size": torch.tensor([T, T])}


class _FieldCache:
    """Fields (normalized image, labels, cell areas) read from the store, kept up to FIELD_CACHE_MB (least recently
    used dropped first), so large sources (LIVECell, DeepSea) do not fill the memory of every data-loading worker."""

    def __init__(self, base, max_mb=None):
        self.base = Path(base)
        self.cache = OrderedDict()
        self.bytes = 0
        self.max = (C.FIELD_CACHE_MB if max_mb is None else max_mb) * 2 ** 20

    def get(self, f):
        k = f["uid"]
        if k in self.cache:
            self.cache.move_to_end(k)
            return self.cache[k]
        img = imread(self.base / f["image"]).astype(np.float32)
        lab = imread(self.base / f["labels"]).astype(np.int32)
        v = (normalize_field(img, f["p1"], f["p99"]), lab, np.bincount(lab.ravel()))
        nb = sum(a.nbytes for a in v)
        while self.cache and self.bytes + nb > self.max:
            _, old = self.cache.popitem(last=False)
            self.bytes -= sum(a.nbytes for a in old)
        self.cache[k] = v
        self.bytes += nb
        return v


class CellposeTrainTransform:
    """Replaces RF-DETR's training transform. Each training entry RF-DETR loads is only a slot of a source (a tiny
    placeholder image); this draws a random training field of that source (as Cellpose-SAM: random image within the
    dataset), takes it from the store, draws a fresh Cellpose-SAM augmentation and returns the 504 x 504 sample.
    Random numbers: a per-process generator seeded from torch's per-worker seed."""

    def __init__(self, table_path, store_base):
        t = json.loads(Path(table_path).read_text())
        self.visit_dir = t.get("visit_dir")
        self._visit_handle = None
        self.fields = t["fields"]
        self.by_source = t["sources"]
        self.slot_source = {int(k): v for k, v in t["images"].items()}
        self.store_base = str(store_base)
        self._cache = None
        self._pid = None
        self.calls = 0

    def __getstate__(self):
        state = dict(self.__dict__)
        state.update(_cache=None, _pid=None, _visit_handle=None)
        return state

    def _setup(self):
        import torch
        if self._pid != os.getpid():
            self._pid = os.getpid()
            self._rng = np.random.default_rng([int(torch.initial_seed()) % (2 ** 63)])
            self._gen = torch.Generator().manual_seed(int(self._rng.integers(2 ** 62)))
            self._cache = _FieldCache(self.store_base)

    def sample(self, source):
        self._setup()
        uids = self.by_source[source]
        f = self.fields[uids[int(self._rng.integers(len(uids)))]]
        if self.visit_dir:
            if self._visit_handle is None:
                Path(self.visit_dir).mkdir(parents=True, exist_ok=True)
                self._visit_handle = (Path(self.visit_dir) / f"worker_{os.getpid()}.jsonl").open("a", encoding="utf8", buffering=1)
            self._visit_handle.write(json.dumps({"uid": f["uid"], "source": source}) + "\n")
        x, lab, area = self._cache.get(f)
        xt, lab_t, info = augment(x, lab, area, f["diameter"], self._rng, self._gen)
        return f, xt, lab_t, info

    def __call__(self, img, target):
        self.calls += 1
        iid = int(target["image_id"].reshape(-1)[0])
        _, xt, lab_t, _ = self.sample(self.slot_source[iid])
        lv = int(target["labels"][0]) if len(target["labels"]) else 0
        return to_model_input(xt), target_from_labels(lab_t, target["image_id"], lv, C.TILE)


class FloatTileTransform:
    """Replaces RF-DETR's validation transform: reads the unclipped float tile (not the 8-bit PNG) and applies the
    same input normalization; boxes become normalized cxcywh as RF-DETR's Normalize does. Masks stay as decoded."""

    def __init__(self, table_path, work):
        t = json.loads(Path(table_path).read_text())
        self.tiles = {int(k): v for k, v in t["images"].items()}
        self.work = Path(work)

    def __call__(self, img, target):
        import torch
        x = imread(self.work / self.tiles[int(target["image_id"].reshape(-1)[0])]).astype(np.float32)
        h, w = x.shape
        target = dict(target)
        b = target["boxes"]
        cxcywh = torch.stack([(b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2, b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]], 1)
        target["boxes"] = cxcywh / torch.tensor([w, h, w, h], dtype=torch.float32)
        return to_model_input(x), target


# =============================================================================================
# PART 1b - dataset for one train-source selection: weighted training fields + validation tiles
# =============================================================================================
def dataset_settings(sel):
    sig = {s: json.loads((store_dir(sel, s) / "store_info.json").read_text())["signature"] for s in sel.train}
    return {"version": DATASET_VERSION, "train": sel.train, "stores": sig,
            "settings": {k: getattr(C, k) for k in ("TILE", "SAMPLES_PER_EPOCH", "EVAL_DIAMETERS",
                                                     "EVAL_TILES_PER_SCALE", "MIN_PIECE_PX_TILE", "MIN_VISIBLE_FRAC",
                                                     "MAX_CELLS_PER_TILE", "SEED", "MAX_VALID_FIELDS_PER_SOURCE",
                                                     "VALID_HOLDOUT_FRAC")}}


def field_roles(sel):
    """Per training source: the fields used for training, for validation, and as in-domain test.
    Validation = the source's spaCR 'valid' fields, at most MAX_VALID_FIELDS_PER_SOURCE (spread evenly). Only if no
    training source has a 'valid' field at all, VALID_HOLDOUT_FRAC of each source's 'train' fields (at least 1, never
    all; spread evenly) become validation fields instead (they are then not trained on)."""
    fields = {s: load_fields(sel, s) for s in sorted(sel.train)}
    holdout = not any(f["split"] == "valid" for fs in fields.values() for f in fs)
    roles = {}
    for s, fs in fields.items():
        tr = [f for f in fs if f["split"] == "train"]
        va = [f for f in fs if f["split"] == "valid"]
        te = [f for f in fs if f["split"] == "test"]
        if holdout and len(tr) > 1:
            k = min(len(tr) - 1, max(1, int(round(C.VALID_HOLDOUT_FRAC * len(tr)))))
            idx = set(evenly(len(tr), k))
            va = [f for i, f in enumerate(tr) if i in idx]
            tr = [f for i, f in enumerate(tr) if i not in idx]
        n_valid_all = len(va)
        va = [va[i] for i in evenly(len(va), C.MAX_VALID_FIELDS_PER_SOURCE)]
        roles[s] = dict(train=tr, valid=va, test=te, n_valid_all=n_valid_all,
                        valid_from="held-out train fields" if holdout else "spaCR valid split")
    return roles


def dataset_dir(sel):
    name = "+".join(sorted(sel.train))
    if len(name) > 100:                                     # many sources: keep folder names short (Windows: 260)
        name = f"{len(sel.train)}sources"
    return sel.work / "datasets" / (name + "__" + short_hash(dataset_settings(sel)))


def dataset_ok(ds):
    rep = ds / "check_report.txt"
    return rep.exists() and "RESULT: OK" in rep.read_text()


def ensure_dataset(sel, rebuild=False, rebuild_store=None):
    ensure_store(sel, list(sel.train), rebuild=rebuild if rebuild_store is None else rebuild_store)
    ds = dataset_dir(sel)
    if not rebuild and dataset_ok(ds):
        log(f"dataset {ds.name}: up to date")
        return ds
    build_dataset(sel, ds)
    return ds


def allocate(total, weights, keys):
    """Largest-remainder split of `total` by weights (deterministic)."""
    w = np.array([weights[k] for k in keys], float)
    raw = total * w / w.sum()
    n = np.floor(raw).astype(int)
    for i in np.argsort(-(raw - n), kind="stable")[: total - n.sum()]:
        n[i] += 1
    return dict(zip(keys, n.tolist()))


def coco_annotations(lab, image_id, start_id):
    from pycocotools import mask as mask_util
    anns = []
    h, w = lab.shape
    for k in range(1, int(lab.max()) + 1):
        m = lab == k
        if not m.any():
            continue
        rle = mask_util.encode(np.asfortranarray(m.astype(np.uint8)))
        rle["counts"] = rle["counts"].decode("ascii")
        anns.append({"id": start_id + len(anns), "image_id": image_id, "category_id": 1, "iscrowd": 0,
                     "segmentation": {"size": [int(h), int(w)], "counts": rle["counts"]},
                     "area": float(mask_util.area(rle)), "bbox": [float(v) for v in mask_util.toBbox(rle)]})
    return anns


def coco_file(images, anns, desc):
    return {"info": {"description": desc}, "images": images, "annotations": anns,
            "categories": [{"id": 1, "name": "cell", "supercategory": "none"}]}


def build_dataset(sel, ds):
    log(f"dataset {ds.name}: building")
    t0 = time.time()
    if ds.exists():
        shutil.rmtree(ds)
    (ds / "train").mkdir(parents=True)
    (ds / "valid").mkdir()
    rng = np.random.default_rng(C.SEED)

    # ---- training: SAMPLES_PER_EPOCH slots split between sources by weight. A slot is a tiny placeholder image for
    #      RF-DETR's loader; the transform draws a random training field of the slot's source each time.
    roles = field_roles(sel)
    per_source = allocate(C.SAMPLES_PER_EPOCH, sel.train, sorted(sel.train))
    table = {"fields": {}, "sources": {}, "images": {}}
    for s in sorted(sel.train):
        if not roles[s]["train"]:
            raise SystemExit(f"{s} has no 'train' field")
        table["sources"][s] = []
        for f in roles[s]["train"]:
            uid = f"{s}__{f['key']}"
            table["fields"][uid] = dict(uid=uid, source=s, key=f["key"], image=f["image"], labels=f["labels"],
                                        p1=f["p1"], p99=f["p99"], diameter=f["diameter"], H=f["H"], W=f["W"],
                                        n_cells=f["n_cells"])
            table["sources"][s].append(uid)
    slots = [s for s in sorted(sel.train) for _ in range(per_source[s])]
    rng.shuffle(slots)
    proxy = np.zeros((32, 32), np.int32)
    proxy[:4, :4] = 1
    cv2.imwrite(str(ds / "train" / "_slot.png"), np.zeros((32, 32), np.uint8))
    images, anns = [], []
    for i, s in enumerate(slots, start=1):
        images.append({"id": i, "file_name": "_slot.png", "height": 32, "width": 32})
        anns += coco_annotations(proxy, i, len(anns) + 1)
        table["images"][str(i)] = s
    (ds / "train" / "_annotations.coco.json").write_text(json.dumps(coco_file(images, anns, "training slots")))
    (ds / "train" / "_cellpose_fields.json").write_text(json.dumps(table, indent=1))
    entries = slots

    # ---- validation tiles at fixed cell diameters, each centred on a different cell, no augmentation
    vimages, vanns, vtable, vrows = [], [], {"images": {}}, []
    skipped = {}
    for s in sorted(sel.train):
        for f in roles[s]["valid"]:
            img = normalize_field(imread(sel.store_base / f["image"]).astype(np.float32), f["p1"], f["p99"])
            lab = imread(sel.store_base / f["labels"]).astype(np.int32)
            area = np.bincount(lab.ravel())
            for d in C.EVAL_DIAMETERS:
                for t, (x, lt, info) in enumerate(render_eval_tiles(img, lab, area, f["diameter"], d)):
                    if lt.max() > C.MAX_CELLS_PER_TILE:       # too dense at this cell size (as in training: redrawn)
                        skipped[s] = skipped.get(s, 0) + 1
                        continue
                    iid = len(vimages) + 1
                    name = f"{s}__{f['key']}__d{d}_t{t}"
                    imwrite_tif(ds / "valid" / f"{name}.tif", x.astype(np.float32))
                    cv2.imwrite(str(ds / "valid" / f"{name}.png"), display_u8(x))
                    vimages.append({"id": iid, "file_name": f"{name}.png", "height": C.TILE, "width": C.TILE})
                    vanns += coco_annotations(lt, iid, len(vanns) + 1)
                    vtable["images"][str(iid)] = f"datasets/{ds.name}/valid/{name}.tif"
                    vrows.append(dict(image_id=iid, name=name, source=s, key=f["key"], split=f["split"], d=d, **info))
    if not vimages:
        raise SystemExit("None of the training sources has a 'valid' field; RF-DETR needs validation tiles.")
    (ds / "valid" / "_annotations.coco.json").write_text(json.dumps(coco_file(vimages, vanns, "validation tiles")))
    (ds / "valid" / "_cellpose_tiles.json").write_text(json.dumps(vtable, indent=1))
    with open(ds / "valid_tiles.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(vrows[0]))
        w.writeheader()
        w.writerows(vrows)

    info = {"settings": dataset_settings(sel), "n_train_entries": len(entries), "n_train_fields": len(table["fields"]),
            "samples_per_source": per_source, "n_valid_tiles": len(vimages),
            "valid_fields": {s: dict(used=len(r["valid"]), available=r["n_valid_all"], source=r["valid_from"])
                             for s, r in roles.items()},
            "valid_tiles_skipped_too_many_cells": skipped,
            "n_valid_cells": len(vanns), "built": time.strftime("%Y-%m-%d %H:%M:%S")}
    (ds / "dataset_info.json").write_text(json.dumps(info, indent=2))
    log(f"  {len(table['fields'])} training fields, {len(entries)} samples per epoch "
        f"({', '.join(f'{k} {v}' for k, v in per_source.items())}); {len(vimages)} validation tiles from "
        + ", ".join(f"{s} {len(r['valid'])} of {r['n_valid_all']} {r['valid_from']}" for s, r in roles.items()))
    if skipped:
        log(f"  validation tiles left out (more than {C.MAX_CELLS_PER_TILE} cells): "
            + ", ".join(f"{k} {v}" for k, v in skipped.items()))
    check_dataset(sel, ds)
    write_previews(sel, ds)
    log(f"dataset {ds.name}: done in {time.time() - t0:.0f} s -> {ds}")


def render_eval_tiles(img, lab, area, diam, d):
    """EVAL_TILES_PER_SCALE tiles with cells of diameter d, centred on evenly chosen cells; no rotation, flip or
    degradation; same warp and same padding as training."""
    H, W = lab.shape
    scale = d / diam
    ids = [k for k in range(1, len(area)) if area[k] > 0]
    out = []
    for t in range(C.EVAL_TILES_PER_SCALE):
        if ids:
            k = ids[min(len(ids) - 1, int((t + 0.5) * len(ids) / C.EVAL_TILES_PER_SCALE))]
            ys, xs = np.nonzero(lab == k)
            cy, cx = ys.mean(), xs.mean()
        else:
            cy, cx = (H - 1) / 2, (W - 1) / 2
        tx, ty = -scale * (cx - W / 2 + 0.5), -scale * (cy - H / 2 + 0.5)
        grid = affine_grid(H, W, C.TILE, inverse_affine(0.0, tx, ty, scale))
        lt = filter_cells(warp_labels(lab, grid, False), area, scale)
        out.append((warp_image(img, grid, False), lt, dict(scale=round(scale, 4), center_y=round(float(cy), 1),
                                                           center_x=round(float(cx), 1), n_cells=int(lt.max()))))
    return out


def check_dataset(sel, ds):
    """Independent read-back with pycocotools (and RF-DETR's own loader if installed). Ends with RESULT: OK."""
    from pycocotools import mask as mask_util
    L, bad = [], []
    w = L.append
    # training slots: placeholder entries, one per sample of an epoch; the fields come from the store
    t = json.loads((ds / "train" / "_cellpose_fields.json").read_text())
    d = json.loads((ds / "train" / "_annotations.coco.json").read_text())
    if not (ds / "train" / "_slot.png").exists():
        bad.append("train: _slot.png missing")
    if len(d["images"]) != C.SAMPLES_PER_EPOCH:
        bad.append(f"train has {len(d['images'])} slots, expected {C.SAMPLES_PER_EPOCH}")
    per = {}
    for im in d["images"]:
        src = t["images"].get(str(im["id"]))
        if src not in t["sources"]:
            bad.append(f"train slot {im['id']}: no source")
            continue
        per[src] = per.get(src, 0) + 1
    missing = [u for u, f in t["fields"].items()
               if not (sel.store_base / f["image"]).exists() or not (sel.store_base / f["labels"]).exists()]
    if missing:
        bad.append(f"train: {len(missing)} fields missing in the store, e.g. {missing[0]}")
    w(f"train: {len(d['images'])} slots per epoch (each a fresh {C.TILE}-px sample of a random training field of its "
      f"source): " + ", ".join(f"{k} {v} slots / {len(t['sources'][k])} fields" for k, v in sorted(per.items())))
    # validation tiles
    for split in ("valid",):
        d = json.loads((ds / split / "_annotations.coco.json").read_text())
        by_img = {}
        for a in d["annotations"]:
            by_img.setdefault(a["image_id"], []).append(a)
        n_cells, sizes = [], {}
        for im in d["images"]:
            fn = im["file_name"]
            p = ds / split / fn
            if not p.exists():
                bad.append(f"{split}: missing {fn}")
                continue
            sizes[fn] = cv2.imread(str(p), cv2.IMREAD_UNCHANGED).shape[:2]
            if sizes[fn] != (im["height"], im["width"]):
                bad.append(f"{split}: {fn} is {sizes[fn]}, json says {(im['height'], im['width'])}")
            anns = by_img.get(im["id"], [])
            n_cells.append(len(anns))
            occ = np.zeros((im["height"], im["width"]), np.int32)
            for a in anns:
                m = mask_util.decode(a["segmentation"]).astype(bool)
                if m.sum() != a["area"]:
                    bad.append(f"{split} {fn}: annotation {a['id']} area {a['area']} != {m.sum()} pixels")
                bb = [float(v) for v in mask_util.toBbox(a["segmentation"])]
                if any(abs(x - y) > 1e-6 for x, y in zip(bb, a["bbox"])):
                    bad.append(f"{split} {fn}: annotation {a['id']} bbox mismatch")
                occ += m
            if occ.max() > 1:
                bad.append(f"{split} {fn}: cells overlap")
        n_cells = np.array(n_cells)
        w(f"{split}: {len(d['images'])} {C.TILE}-px tiles; {len(d['annotations'])} cells, cells per tile "
          f"{n_cells.min()}-{int(np.median(n_cells))}-{n_cells.max()}, {int((n_cells == 0).sum())} without cells")
        if n_cells.max() > C.MAX_CELLS_PER_TILE:
            bad.append(f"valid: a tile has {n_cells.max()} cells > MAX_CELLS_PER_TILE")
    v = json.loads((ds / "valid" / "_cellpose_tiles.json").read_text())
    for k, p in v["images"].items():
        if not (sel.work / p).exists():
            bad.append(f"valid tile {k}: {p} missing")
    # RF-DETR's own loader
    try:
        from rfdetr.datasets.coco import CocoDetection
        for split in ("valid",):
            dd = json.loads((ds / split / "_annotations.coco.json").read_text())
            dset = CocoDetection(ds / split, ds / split / "_annotations.coco.json", transforms=None, include_masks=True,
                                 remap_category_ids=True)
            for idx in np.linspace(0, len(dset) - 1, min(10, len(dset))).astype(int):
                img, tg = dset[int(idx)]
                iid = int(tg["image_id"].reshape(-1)[0])
                ours = [a for a in dd["annotations"] if a["image_id"] == iid]
                ms = tg["masks"].numpy()
                if len(ours) != len(ms) or any((mask_util.decode(a["segmentation"]).astype(bool) != m).any()
                                               for a, m in zip(ours, ms)):
                    bad.append(f"{split} image {iid}: RF-DETR's loader gives different masks")
        w("RF-DETR CocoDetection: masks identical on 10 sampled validation tiles")
    except ImportError:
        w("RF-DETR not installed here: its loader was not checked")
    w("")
    if bad:
        w(f"PROBLEMS ({len(bad)}):")
        L.extend("  " + b for b in bad[:50])
        w("RESULT: FAILED")
    else:
        w("RESULT: OK")
    (ds / "check_report.txt").write_text("\n".join(L) + "\n")
    log("\n".join("  " + x for x in L))
    if bad:
        raise SystemExit(f"dataset check failed - see {ds / 'check_report.txt'}")


def sample_picture(x, lab_t, lines, size=252):
    g = display_u8(x)
    e = edges(lab_t)
    bgr = cv2.merge([g, g, g])
    bgr[e] = (0, 255, 255)
    bgr = cv2.resize(bgr, (size, size), interpolation=cv2.INTER_AREA)
    return put_header(bgr, lines, scale=0.38)


def write_aug_preview(sel, ds, dest, n=24, n_stats=None):
    """dest/aug_preview.png: n training samples exactly as the model gets them (shown clipped to 0..1 for display
    only); dest/aug_stats.txt: per source, n_stats samples -> share without any cell, cells per sample, redraws."""
    tr = CellposeTrainTransform(ds / "train" / "_cellpose_fields.json", sel.store_base)
    tr._pid = os.getpid()
    import torch
    tr._rng = np.random.default_rng(C.SEED + 1)
    tr._gen = torch.Generator().manual_seed(C.SEED + 1)
    tr._cache = _FieldCache(sel.store_base)
    slots = [tr.slot_source[k] for k in sorted(tr.slot_source)]
    if n_stats is None:                                     # ~1,000 samples in all, 50-200 per source
        n_stats = max(50, min(200, 1000 // max(1, len(tr.by_source))))
    pics = []
    for i in evenly(len(slots), n):
        f, xt, lt, info = tr.sample(slots[i])
        pics.append(sample_picture(xt, lt, [f"{f['source'][:10]} {f['key'][:16]}", f"d={info['d']:.0f} {info['n_cells']} "
                                            f"cells inv={int(info['invert'])}", f"{info['degradation']} c={info['contrast']:.2f}"]))
    grid_image(pics, dest / "aug_preview.png", cols=6)
    L = [f"Training samples drawn with the current settings ({n_stats} per source; EMPTY_REDRAWS={C.EMPTY_REDRAWS}, "
         f"MAX_CELLS_PER_TILE={C.MAX_CELLS_PER_TILE})"]
    for src in sorted(tr.by_source):
        cells, redrawn, small, big = [], 0, [], []
        for _ in range(n_stats):
            _, _, _, info = tr.sample(src)
            cells.append(info["n_cells"])
            redrawn += info["attempts"] > 1
            (small if info["d"] < math.sqrt(C.D_MIN * C.D_MAX) else big).append(info["n_cells"] == 0)
        c = np.array(cells)
        L.append(f"  {src:34s} without any cell {np.mean(c == 0):5.1%} (cells smaller / larger than "
                 f"{math.sqrt(C.D_MIN * C.D_MAX):.0f} px: {np.mean(small or [0]):.0%} / {np.mean(big or [0]):.0%}); "
                 f"cells per sample {c.min()}-{int(np.median(c))}-{c.max()} (min-median-max); redrawn {redrawn}")
    (dest / "aug_stats.txt").write_text("\n".join(L) + "\n")
    log("\n".join(L))


def write_previews(sel, ds, n=24):
    """aug_preview.png + aug_stats.txt (see write_aug_preview); valid_preview.png: the first validation tiles."""
    write_aug_preview(sel, ds, ds, n)
    v = json.loads((ds / "valid" / "_annotations.coco.json").read_text())
    vt = json.loads((ds / "valid" / "_cellpose_tiles.json").read_text())
    from pycocotools import mask as mask_util
    pics = []
    for im in [v["images"][i] for i in evenly(len(v["images"]), 12)]:
        x = imread(sel.work / vt["images"][str(im["id"])])
        lt = np.zeros((C.TILE, C.TILE), np.int32)
        for k, a in enumerate([a for a in v["annotations"] if a["image_id"] == im["id"]], start=1):
            lt[mask_util.decode(a["segmentation"]).astype(bool)] = k
        pics.append(sample_picture(x, lt, [im["file_name"][:34], f"{int(lt.max())} cells"]))
    grid_image(pics, ds / "valid_preview.png", cols=6)


# =============================================================================================
# PART 2 - training
# =============================================================================================
_PATCH_CALLS = {"train": 0, "val": 0, "backend": None}


def install_patch(ds_dir: Path, work: Path, store_base: Path):
    """Make RF-DETR build our transforms: Cellpose-SAM augmentation for training, float tiles for validation."""
    import rfdetr.datasets.coco as rc
    if getattr(rc, "_cellpose_patched", False):
        return
    original = rc.make_coco_transforms_square_div_64

    def patched(image_set, resolution, *a, **k):
        if int(resolution) != C.TILE:
            raise RuntimeError(f"RF-DETR asked for resolution {resolution}, TILE is {C.TILE}")
        if image_set == "train":
            _PATCH_CALLS["train"] += 1
            return CellposeTrainTransform(ds_dir / "train" / "_cellpose_fields.json", store_base)
        if image_set == "val":
            _PATCH_CALLS["val"] += 1
            return FloatTileTransform(ds_dir / "valid" / "_cellpose_tiles.json", work)
        return original(image_set, resolution, *a, **k)

    rc.make_coco_transforms_square_div_64 = patched
    rc.make_coco_transforms = patched
    rc._cellpose_patched = True

    # RF-DETR can also augment on the GPU (Kornia, after each batch reaches the GPU) - that would come on top of
    # ours. We request augmentation_backend="torchvision", which never does that; this makes sure of it.
    from rfdetr.training.module_data import RFDETRDataModule
    original_kornia = RFDETRDataModule._setup_kornia_pipeline

    def no_gpu_augmentation(self):
        original_kornia(self)
        _PATCH_CALLS["backend"] = str(getattr(self, "_resolved_augmentation_backend", None))
        if getattr(self, "_kornia_pipeline", None) is not None:
            raise RuntimeError("RF-DETR built its GPU (Kornia) augmentation pipeline, which would add its own "
                               "augmentation to the Cellpose-SAM samples. Stopping.")

    RFDETRDataModule._setup_kornia_pipeline = no_gpu_augmentation


def preflight(ds_dir: Path):
    """Build the datasets with RF-DETR's own builder (as model.train() will) and check that they use our
    transforms and give what RF-DETR expects."""
    import torch
    from rfdetr.datasets.coco import build_roboflow_from_coco
    ns = argparse.Namespace(dataset_dir=str(ds_dir), square_resize_div_64=True, segmentation_head=True,
                            multi_scale=False, expanded_scales=False, patch_size=12, num_windows=2, aug_config=None,
                            scale_jitter=True, augmentation_backend="torchvision", use_grouppose_keypoints=False,
                            num_keypoints_per_class=[], keypoint_flip_pairs=[])
    for split, cls in (("train", CellposeTrainTransform), ("val", FloatTileTransform)):
        dset = build_roboflow_from_coco(split, ns, C.TILE)
        if not isinstance(dset._transforms, cls):
            raise SystemExit(f"PREFLIGHT FAILED: RF-DETR's {split} dataset does not use {cls.__name__} "
                             f"(got {type(dset._transforms).__name__}). This rfdetr version builds its transforms "
                             f"differently; use rfdetr=={C.RFDETR_VERSION}.")
        for i in (0, len(dset) - 1):
            img, tg = dset[i]
            ok = (isinstance(img, torch.Tensor) and tuple(img.shape) == (3, C.TILE, C.TILE) and img.dtype == torch.float32
                  and tg["masks"].shape[1:] == (C.TILE, C.TILE) and len(tg["boxes"]) == len(tg["masks"])
                  and (len(tg["boxes"]) == 0 or (float(tg["boxes"].min()) >= 0 and float(tg["boxes"].max()) <= 1.0001)))
            if not ok:
                raise SystemExit(f"PREFLIGHT FAILED: {split} sample {i} has the wrong format")
        log(f"  preflight {split}: RF-DETR's builder uses {cls.__name__}; {len(dset)} samples, format OK")


def make_smoke_dataset(ds: Path, dst: Path, n_train=32, n_valid=6):
    if dst.exists():
        shutil.rmtree(dst)
    for split, n, table in (("train", n_train, "_cellpose_fields.json"), ("valid", n_valid, "_cellpose_tiles.json")):
        (dst / split).mkdir(parents=True)
        d = json.loads((ds / split / "_annotations.coco.json").read_text())
        imgs = d["images"][:n]
        keep = {im["id"] for im in imgs}
        for fn in {im["file_name"] for im in imgs}:
            shutil.copy(ds / split / fn, dst / split / fn)
        d["images"], d["annotations"] = imgs, [a for a in d["annotations"] if a["image_id"] in keep]
        (dst / split / "_annotations.coco.json").write_text(json.dumps(d))
        shutil.copy(ds / split / table, dst / split / table)
    return dst


def rfdetr_version():
    try:
        from importlib.metadata import version
        return version("rfdetr")
    except Exception:
        return "?"


def draft_train_unused(sel, a):
    if a.gpu is not None and not a.cpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = a.gpu
    n_cpu = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    workers = a.workers if a.workers is not None else max(0, min(C.NUM_WORKERS, n_cpu - 1))
    ver = rfdetr_version()
    if ver != C.RFDETR_VERSION:
        raise SystemExit(f"rfdetr {ver} is installed; this code replaces RF-DETR's training transform and was written "
                         f"and tested for rfdetr=={C.RFDETR_VERSION}. Install that version.")
    import torch
    import rfdetr
    from rfdetr import RFDETRSegLarge, RFDETRSegMedium, RFDETRSegNano, RFDETRSegSmall
    model_name = a.model or C.MODEL
    log(f"{sel.describe()}\nCUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', '(not set)')}, {n_cpu} CPUs "
        f"-> {workers} data-loading workers, rfdetr {ver}, torch {torch.__version__}")
    if C.TILE % BLOCK[model_name]:
        raise SystemExit(f"TILE={C.TILE} is not a multiple of {BLOCK[model_name]} (Seg {model_name}).")
    if C.MAX_CELLS_PER_TILE > 0.7 * QUERIES[model_name]:
        raise SystemExit(f"MAX_CELLS_PER_TILE={C.MAX_CELLS_PER_TILE} is too many for Seg {model_name} "
                         f"({QUERIES[model_name]} outputs); use {int(0.7 * QUERIES[model_name])}.")
    if not a.cpu and not torch.cuda.is_available():
        raise SystemExit("PyTorch sees no GPU (check the environment / CUDA_VISIBLE_DEVICES).")

    ds = ensure_dataset(sel)
    run, out = sel.run, sel.run_dir
    epochs = a.epochs or C.EPOCHS
    batch, accum = a.batch or C.BATCH, a.accum or C.ACCUM
    lr_drop = C.LR_DROP_EPOCH
    if a.smoke:
        out = out.parent / (run + "_smoke")
        epochs, batch, accum, lr_drop = 2, min(4, batch), 1, 2
    if a.resume:
        if not (out / "last.ckpt").exists():
            raise SystemExit(f"--resume: {out / 'last.ckpt'} not found.")
    elif out.exists() and any(out.iterdir()):
        if not (a.overwrite or a.smoke):
            raise SystemExit(f"{out} already contains a run. Use --resume to continue it, --overwrite to replace it, "
                             f"or --run NAME for a new one.")
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)
    data_dir = make_smoke_dataset(ds, out / "smoke_data") if a.smoke else ds

    install_patch(data_dir, sel.work, sel.store_base)
    preflight(data_dir)
    write_aug_preview(sel, ds, out)                       # with the settings of this run

    settings = dict(run=run, selection=dict(train=sel.train, test=sel.test), dataset=str(ds), data_dir=str(data_dir),
                    model=f"RFDETRSeg{model_name.capitalize()}", resolution=C.TILE, epochs=epochs, batch_size=batch,
                    grad_accum_steps=accum, lr=C.LR, lr_encoder=C.LR_ENCODER, lr_scheduler="step",
                    lr_drop_epoch=lr_drop, multi_scale=False, augmentation_backend="torchvision", num_workers=workers, seed=C.SEED, smoke=a.smoke,
                    pretrained=not a.from_scratch,
                    config={k: getattr(C, k) for k in dir(C) if k.isupper() and k not in ("HERE",)},
                    versions=dict(rfdetr=ver, torch=torch.__version__, cuda=torch.version.cuda,
                                  python=sys.version.split()[0]),
                    slurm_job_id=os.environ.get("SLURM_JOB_ID"), started=time.strftime("%Y-%m-%d %H:%M:%S"))
    sf = out / ("run_settings_resume.json" if a.resume else "run_settings.json")
    sf.write_text(json.dumps(settings, indent=2, default=str))
    if not a.resume:
        (out / "run_settings.json").write_text(json.dumps(settings, indent=2, default=str))

    cls = {"nano": RFDETRSegNano, "small": RFDETRSegSmall, "medium": RFDETRSegMedium, "large": RFDETRSegLarge}[model_name]
    model = cls(resolution=C.TILE, **({"pretrain_weights": None} if a.from_scratch else {}))
    log(f"Run {out}\n  Seg {model_name} at {C.TILE}, {epochs} epochs x {C.SAMPLES_PER_EPOCH if not a.smoke else 32} "
        f"samples, batch {batch} x accum {accum}, lr {C.LR} / encoder {C.LR_ENCODER}, lr x0.1 after epoch {lr_drop}, "
        f"multi-scale off, Cellpose-SAM augmentation")
    import importlib.util
    _PATCH_CALLS.update(train=0, val=0)                 # count only what model.train() builds (not the preflight)
    t0 = time.time()
    model.train(
        dataset_dir=str(data_dir),
        output_dir=str(out),
        epochs=epochs,
        batch_size=batch,
        grad_accum_steps=accum,
        lr=C.LR,
        lr_encoder=C.LR_ENCODER,
        lr_scheduler="step",
        lr_scheduler_kwargs={"lr_drop": lr_drop},
        multi_scale=False,
        augmentation_backend="torchvision",     # never RF-DETR's GPU augmentation (see install_patch)
        num_workers=workers,
        seed=C.SEED,
        device="cpu" if a.cpu else "cuda",
        tensorboard=importlib.util.find_spec("tensorboard") is not None,
        progress_bar="tqdm" if sys.stdout.isatty() else None,
        notes={"run": run, "train": sel.train, "dataset": ds.name, "augmentation": "cellpose-sam"},
        **({"resume": str(out / "last.ckpt")} if a.resume else {}),
    )
    hours = (time.time() - t0) / 3600
    if _PATCH_CALLS["train"] == 0 or _PATCH_CALLS["val"] == 0:
        raise SystemExit("RF-DETR did not build our training/validation transform - the run did NOT use the Cellpose "
                         "augmentation. Do not use it.")
    log(f"RF-DETR's own augmentation: none (data backend {_PATCH_CALLS['backend']}, Cellpose-SAM transform built "
        f"{_PATCH_CALLS['train']}x, validation transform {_PATCH_CALLS['val']}x)")
    best = out / "checkpoint_best_total.pth"
    log(f"\nFinished in {hours:.2f} h. Best checkpoint: {best} ({'OK' if best.exists() else 'MISSING'})")
    mf = out / "metrics.csv"
    if mf.exists():
        with open(mf, newline="") as fh:
            rows = [r for r in csv.DictReader(fh) if r.get("val/segm_mAP_50_95")]
        if rows:
            log("Validation per epoch (mask mAP on the validation tiles):")
            for r in rows:
                log(f"  epoch {r.get('epoch', '?'):>4s}  segm mAP50-95 {float(r['val/segm_mAP_50_95']):.4f}  "
                    f"mAP50 {float(r.get('val/segm_mAP_50') or 'nan'):.4f}")
            b = max(rows, key=lambda r: float(r["val/segm_mAP_50_95"]))
            log(f"Best val/segm_mAP_50_95 = {float(b['val/segm_mAP_50_95']):.4f} at epoch {b.get('epoch')}")
    settings.update(finished=time.strftime("%Y-%m-%d %H:%M:%S"), hours=round(hours, 3))
    sf.write_text(json.dumps(settings, indent=2, default=str))
    if a.smoke:
        log("\nSmoke test passed. Now run the same command without --smoke.")


# =============================================================================================
# PART 3 - inference at native resolution and evaluation
# =============================================================================================
def eval_fields(sel, max_fields=None):
    """(group, field) pairs: the validation fields of the training sources (the same ones RF-DETR validated on),
    their spaCR test fields (in-domain test), and the cross test fields."""
    ensure_store(sel, list(sel.train) + list(sel.test))
    roles = field_roles(sel)
    out = []
    for s in sorted(sel.train):
        out += [("valid", f) for f in roles[s]["valid"]]
        out += [("in_domain_test", f) for f in roles[s]["test"]]
    for s in sel.test:
        fs = load_fields(sel, s)
        out += [("cross_test", f) for f in fs if sel.scope == "all" or f["split"] == "test"]
    if max_fields:
        keep, seen = [], {}
        for g, f in out:
            k = (g, f["source"])
            seen[k] = seen.get(k, 0) + 1
            if seen[k] <= max_fields:
                keep.append((g, f))
        out = keep
    return out


def starts_1d(n, w, overlap):
    if n <= w:
        return [0]
    o = min(overlap, w - 1)
    k = max(2, math.ceil((n - o) / (w - o)))
    return [int(round(v)) for v in np.linspace(0, n - w, k)]


def owned_ranges(starts, w):
    b = [-math.inf] + [(starts[i] + starts[i - 1] + w) / 2.0 for i in range(1, len(starts))] + [math.inf]
    return [(b[i], b[i + 1]) for i in range(len(starts))]


def plan_windows(H, W):
    ys, xs = starts_1d(H, C.TILE, C.TILE_OVERLAP), starts_1d(W, C.TILE, C.TILE_OVERLAP)
    oy, ox = owned_ranges(ys, C.TILE), owned_ranges(xs, C.TILE)
    return [(y0, x0, oy[i], ox[j]) for i, y0 in enumerate(ys) for j, x0 in enumerate(xs)]


def cut(a, y0, x0):
    """TILE x TILE window of a 2-D array at (y0, x0); outside the array = 0 (as the training padding)."""
    T = C.TILE
    out = np.zeros((T, T), a.dtype)
    h, w = min(T, a.shape[0] - y0), min(T, a.shape[1] - x0)
    out[:h, :w] = a[y0:y0 + h, x0:x0 + w]
    return out


class Predictor:
    """RF-DETR forward pass on unclipped float tiles. Same steps as RFDETR.predict() (ImageNet normalization ->
    model -> postprocess) without predict()'s [0, 1] input check; tested to give predict()'s results on [0, 1] input."""

    def __init__(self, a, checkpoint):
        import torch
        from rfdetr import RFDETR
        self.torch = torch
        self.cuda = (not a.cpu) and torch.cuda.is_available()
        if not a.cpu and not self.cuda:
            raise SystemExit("PyTorch sees no GPU. Use --cpu to run on the CPU (slow).")
        dev = "cuda" if self.cuda else "cpu"
        try:
            self.model = RFDETR.from_checkpoint(str(checkpoint), device=dev)
        except Exception as e:
            log(f"  safe checkpoint loading failed ({type(e).__name__}); loading with trust_checkpoint=True "
                f"(this run's own checkpoint)")
            self.model = RFDETR.from_checkpoint(str(checkpoint), device=dev, trust_checkpoint=True)
        res = int(self.model.model.resolution)
        if res != C.TILE:
            raise SystemExit(f"The checkpoint works at {res} px, TILE = {C.TILE}.")
        self.name = type(self.model).__name__
        # rfdetr 1.11 keeps the weights on the CPU until predict() moves them (lazy device placement); this code calls
        # the network directly, so it does the same move here, with RF-DETR's own helper when it exists
        try:
            from rfdetr.detr import _move_model_context_to_device
            _move_model_context_to_device(self.model.model)
        except ImportError:
            pass
        self.device = torch.device(self.model.model.device)
        if self.device.type == "cuda" and self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        self.model.model.model.to(self.device)
        on = {p.device for p in self.model.model.model.parameters()}
        if on != {self.device}:
            raise SystemExit(f"model weights are on {on}, inputs would go to {self.device}")
        log(f"  model on {self.device}")
        self.time, self.tiles = 0.0, 0

    def __call__(self, tiles):
        """tiles: list of TILE x TILE float32 -> per tile list of (score, bool mask)."""
        torch = self.torch
        out = []
        net = self.model.model.model
        net.eval()
        for i in range(0, len(tiles), C.INFER_BATCH):
            x = torch.stack([to_model_input(t) for t in tiles[i:i + C.INFER_BATCH]]).to(self.device)
            if self.cuda:
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.no_grad():
                pr = net(x)
                if isinstance(pr, tuple):
                    pr = {"pred_logits": pr[1], "pred_boxes": pr[0], **({"pred_masks": pr[2]} if len(pr) == 3 else {})}
                sizes = torch.tensor([[C.TILE, C.TILE]] * x.shape[0], device=self.device)
                res = self.model.model.postprocess(pr, target_sizes=sizes, score_threshold=C.SCORE_FLOOR)
            if self.cuda:
                torch.cuda.synchronize()
            self.time += time.perf_counter() - t0
            self.tiles += x.shape[0]
            for r in res:
                if "masks" not in r or len(r["scores"]) == 0:
                    out.append([])
                    continue
                sc, ms = r["scores"].cpu().numpy(), r["masks"].cpu().numpy().astype(bool)
                ms = ms.reshape(len(sc), C.TILE, C.TILE)
                out.append([(float(s), m) for s, m in zip(sc, ms) if s >= C.SCORE_FLOOR])
        return out


def predict_field(pred, img, lab, oracle=False):
    """All kept detections of one field: (score, row0, col0, bool crop) in field pixels. A detection is kept only by
    the window whose owned part holds its centre, so a cell cut by one window's edge comes from the neighbouring
    window, in which it is whole."""
    H, W = img.shape
    wins = plan_windows(H, W)
    if oracle:
        per = [[(1.0, cut(lab, y0, x0) == k) for k in np.unique(cut(lab, y0, x0)) if k > 0] for y0, x0, _, _ in wins]
    else:
        per = pred([cut(img, y0, x0) for y0, x0, _, _ in wins])
    dets = []
    for (y0, x0, (oy0, oy1), (ox0, ox1)), found in zip(wins, per):
        for score, m in found:
            m = m[:max(0, min(C.TILE, H - y0)), :max(0, min(C.TILE, W - x0))]   # drop the padding
            if not m.any():
                continue
            ys, xs = np.nonzero(m)
            cy, cx = y0 + ys.mean(), x0 + xs.mean()
            if oy0 <= cy < oy1 and ox0 <= cx < ox1:
                r0, r1, c0, c1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
                dets.append((score, y0 + r0, x0 + c0, m[r0:r1, c0:c1]))
    return dets, len(wins)


def paint(dets, shape, thr):
    """Label image from detections >= thr: highest score first; a mask keeping < MIN_KEEP_FRAC of its pixels
    duplicates a better one and is dropped; each cell is reduced to its largest 8-connected piece (>= MIN_CELL_PX)."""
    lab = np.zeros(shape, np.int32)
    nid = 0
    for score, y, x, b in sorted((d for d in dets if d[0] >= thr), key=lambda d: -d[0]):
        reg = lab[y:y + b.shape[0], x:x + b.shape[1]]
        free = b & (reg == 0)
        if free.sum() < C.MIN_KEEP_FRAC * b.sum():
            continue
        nid += 1
        reg[free] = nid
    out = np.zeros(shape, np.int32)
    k2 = 0
    for k, idx in label_groups(lab):
        r0, c0, cc, sizes = pieces(idx, shape[1])
        j = int(np.argmax(sizes))
        if sizes[j] < C.MIN_CELL_PX:
            continue
        k2 += 1
        out[r0:r0 + cc.shape[0], c0:c0 + cc.shape[1]][cc == j + 1] = k2
    return out


def relabel(lab):
    """Consecutive ids 1..N (Cellpose's metrics assume them)."""
    ids = np.unique(lab)
    ids = ids[ids > 0]
    lut = np.zeros(int(lab.max()) + 1, np.int32)
    lut[ids] = np.arange(1, len(ids) + 1)
    return lut[lab]


def iou_matrix(gt, pr):
    """cellpose.metrics._intersection_over_union, rows/cols 1.. (background removed)."""
    ng, npr = int(gt.max()), int(pr.max())
    ov = np.bincount(gt.ravel().astype(np.int64) * (npr + 1) + pr.ravel(), minlength=(ng + 1) * (npr + 1))
    ov = ov.reshape(ng + 1, npr + 1).astype(np.float64)
    a_pr, a_gt = ov.sum(0, keepdims=True), ov.sum(1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        iou = ov / (a_pr + a_gt - ov)
    iou[np.isnan(iou)] = 0.0
    return iou[1:, 1:]


def match(gt, pr):
    """Cellpose's matching (metrics._true_positive) at every IoU threshold, plus the matched pairs at 0.5."""
    from scipy.optimize import linear_sum_assignment
    gt, pr = relabel(gt), relabel(pr)
    ng, npr = int(gt.max()), int(pr.max())
    tp = {th: 0 for th in IOU_THRESHOLDS}
    pairs = (np.zeros(0, int), np.zeros(0, int), np.zeros(0))
    if ng and npr:
        iou = iou_matrix(gt, pr)
        n_min = min(iou.shape)
        for th in IOU_THRESHOLDS:
            costs = -(iou >= th).astype(float) - iou / (2 * n_min)
            ti, pi = linear_sum_assignment(costs)
            ok = iou[ti, pi] >= th
            tp[th] = int(ok.sum())
            if th == 0.5:
                pairs = (ti[ok] + 1, pi[ok] + 1, iou[ti[ok], pi[ok]])
    return {"n_gt": ng, "n_pr": npr, "tp": tp, "gt_ids": pairs[0], "pr_ids": pairs[1], "ious": pairs[2],
            "gt": gt, "pr": pr}


def scores(n_gt, n_pr, tp, ious):
    """precision, recall, F1, Cellpose error rate (FP+FN)/(TP+FN), Cellpose AP = TP/(TP+FP+FN), mean IoU, PQ."""
    t5 = tp[0.5]
    fp, fn = n_pr - t5, n_gt - t5
    ap = {th: (t / (t + (n_pr - t) + (n_gt - t)) if (n_gt + n_pr) else float("nan")) for th, t in tp.items()}
    miou = float(np.mean(ious)) if len(ious) else float("nan")
    return dict(n_gt=n_gt, n_pred=n_pr, tp=t5, fp=fp, fn=fn,
                precision=t5 / n_pr if n_pr else float("nan"), recall=t5 / n_gt if n_gt else float("nan"),
                f1=2 * t5 / (n_gt + n_pr) if (n_gt + n_pr) else float("nan"),
                error_rate=(fp + fn) / n_gt if n_gt else float("nan"),
                ap50=ap[0.5], ap75=ap[0.75], ap50_95=float(np.nanmean(list(ap.values()))),
                miou=miou, pq=(float(np.sum(ious)) / (t5 + 0.5 * fp + 0.5 * fn)) if (t5 + fp + fn) else float("nan"))


def pooled(ms):
    tp = {th: sum(m["tp"][th] for m in ms) for th in IOU_THRESHOLDS}
    s = scores(sum(m["n_gt"] for m in ms), sum(m["n_pr"] for m in ms), tp,
               np.concatenate([m["ious"] for m in ms]) if ms else np.zeros(0))
    per = [scores(m["n_gt"], m["n_pr"], m["tp"], m["ious"]) for m in ms]
    s["fields"] = len(ms)
    s["ap50_mean_per_field"] = float(np.nanmean([p["ap50"] for p in per])) if per else float("nan")
    s["error_rate_mean_per_field"] = float(np.nanmean([p["error_rate"] for p in per])) if per else float("nan")
    return s


METRIC_COLS = ["n_gt", "n_pred", "tp", "fp", "fn", "precision", "recall", "f1", "error_rate", "ap50", "ap75",
               "ap50_95", "miou", "pq"]
HEAD = "  cells true   pred  precis recall  F1@.5  error  AP50   AP75  AP50-95 mIoU   PQ"


def fmt(s):
    return (f"{int(s['n_gt']):6d} {int(s['n_pred']):6d}  {s['precision']:.3f}  {s['recall']:.3f}  {s['f1']:.3f}  "
            f"{s['error_rate']:.3f}  {s['ap50']:.3f}  {s['ap75']:.3f}  {s['ap50_95']:.3f}  {s['miou']:.3f}  "
            f"{s['pq']:.3f}")


def overlay(img_norm, m, header):
    g = display_u8(img_norm)
    base = cv2.merge([g, g, g])
    gt, pr = m["gt"], m["pr"]
    a = base.copy()
    a[edges(gt)] = (0, 255, 255)
    b = base.copy()
    matched = np.isin(pr, m["pr_ids"])
    missed = (gt > 0) & ~np.isin(gt, m["gt_ids"])
    e = edges(pr)
    b[e & matched] = (0, 255, 0)
    b[e & ~matched] = (0, 0, 255)
    b[edges(np.where(missed, gt, 0))] = (255, 0, 255)
    sep = np.full((base.shape[0], 4, 3), 255, np.uint8)
    pic = np.hstack([base, sep, a, sep, b])
    s = min(1.0, 2400 / pic.shape[1])
    if s < 1:
        pic = cv2.resize(pic, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    return put_header(pic, header)


def write_csv(path, rows):
    if not rows:
        return
    keys = list(rows[0])
    for r in rows[1:]:
        keys += [k for k in r if k not in keys]
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()})


class Evaluator:
    """Metrics, label images and pictures of one method, one field at a time (nothing kept but the counts).
    Overlays: OVERLAYS_PER_SOURCE fields per group and source, spread evenly; overlays_<group>.png shows 12."""

    def __init__(self, out, title, thr_info, fields):
        self.out, self.title, self.thr_info = out, title, thr_info
        (out / "pred_labels").mkdir(parents=True, exist_ok=True)
        (out / "overlays").mkdir(exist_ok=True)
        self.rows, self.by, self.pics, self.seen = [], {}, {}, {}
        count, gcount = {}, {}
        for g, f in fields:
            count[(g, f["source"])] = count.get((g, f["source"]), 0) + 1
            gcount[g] = gcount.get(g, 0) + 1
        self.pick = {k: set(evenly(n, C.OVERLAYS_PER_SOURCE)) for k, n in count.items()}
        self.gpick = {g: set(evenly(n, 12)) for g, n in gcount.items()}

    def add(self, g, f, img, gt, pr):
        m = match(gt, pr)
        s = scores(m["n_gt"], m["n_pr"], m["tp"], m["ious"])
        self.rows.append(dict(group=g, source=f["source"], key=f["key"], split=f["split"], diameter=f["diameter"], **s))
        self.by.setdefault((g, f["source"]), []).append(m)
        self.by.setdefault((g, "ALL"), []).append(m)
        tag = f"{g}__{f['source']}__{f['key']}"
        imwrite_tif(self.out / "pred_labels" / f"{tag}.tif", m["pr"].astype(np.uint16 if m["pr"].max() < 65536 else np.uint32))
        i = self.seen.get((g, f["source"]), 0)
        j = self.seen.get(g, 0)
        self.seen[(g, f["source"])], self.seen[g] = i + 1, j + 1
        if i in self.pick[(g, f["source"])] or j in self.gpick[g]:
            pic = overlay(img, m, [f"{self.title} | {g}: {f['source']} {f['key']}",
                                   f"cells {s['n_gt']} true / {s['n_pred']} predicted, F1@0.5 {s['f1']:.3f}, error "
                                   f"{s['error_rate']:.3f}, mean IoU {s['miou']:.3f}  {self.thr_info}",
                                   "image | ground truth | prediction: green matched, red false positive, magenta missed"])
            if i in self.pick[(g, f["source"])]:
                cv2.imwrite(str(self.out / "overlays" / f"{tag}.png"), pic)
            if j in self.gpick[g]:
                self.pics.setdefault(g, []).append(pic)
        m.pop("gt")
        m.pop("pr")

    def finish(self):
        write_csv(self.out / "metrics_per_field.csv", self.rows)
        pool = [dict(group=g, source=src, **pooled(ms)) for (g, src), ms in sorted(self.by.items())]
        write_csv(self.out / "metrics_pooled.csv", pool)
        for g, ps in self.pics.items():
            grid_image(ps, self.out / f"overlays_{g}.png", cols=2)
        return self.rows, pool


def infer(sel, a):
    if a.gpu is not None and not a.cpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = a.gpu
    rs = sel.run_dir / "run_settings.json"
    if rs.exists():
        s = json.loads(rs.read_text())
        if s.get("selection", {}).get("train") and s["selection"]["train"] != sel.train:
            log(f"note: run {sel.run} was trained on {s['selection']['train']} (used for valid / in-domain fields)")
            sel.train = {k: float(v) for k, v in s["selection"]["train"].items()}
    if a.oracle:
        name, pred = "oracle_selftest", None
    else:
        ck = (a.checkpoint or sel.run_dir / "checkpoint_best_total.pth").expanduser().resolve()
        if not ck.exists():
            raise SystemExit(f"{ck} not found - train first, or pass --run / --checkpoint.")
        pred = Predictor(a, ck)
        name = sel.run
    fields = eval_fields(sel, a.max_fields)
    if not any(g == "valid" for g, _ in fields):
        raise SystemExit("No valid field among the training sources - needed to choose the score threshold.")
    out = sel.work / "results" / name / f"test_{'+'.join(sel.test)}__{sel.scope}"
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    log(f"{sel.describe()}\n{'ORACLE self-test (ground truth instead of a model)' if a.oracle else 'model ' + pred.name}"
        f" -> {out}")
    log("fields: " + ", ".join(f"{g} {sum(x == g for x, _ in fields)}" for g in ("valid", "in_domain_test", "cross_test")))

    def load(f):
        img = normalize_field(imread(sel.store_base / f["image"]).astype(np.float32), f["p1"], f["p99"])
        return img, imread(sel.store_base / f["labels"]).astype(np.int32)

    # 1) valid fields: detections (all >= SCORE_FLOOR) kept for the score-threshold sweep
    t0 = time.time()
    vdata, ntiles = {}, {}
    for g, f in fields:
        if g == "valid":
            img, gt = load(f)
            dets, ntiles[(f["source"], f["key"])] = predict_field(pred, img, gt, a.oracle)
            vdata[(f["source"], f["key"])] = (gt, dets)

    # 2) score threshold: best pooled F1 at IoU 0.5 on the valid fields
    sweep = []
    for thr in sorted(set(C.SCORE_GRID) | {0.5}):
        ms = [match(gt, paint(dets, gt.shape, thr)) for gt, dets in vdata.values()]
        sweep.append(dict(threshold=thr, **pooled(ms)))
    write_csv(out / "threshold_sweep_valid.csv", sweep)
    cand = [s for s in sweep if s["threshold"] in C.SCORE_GRID]
    chosen = 0.5 if a.oracle else max(cand, key=lambda s: (round(s["f1"], 4), -abs(s["threshold"] - 0.5)))["threshold"]
    log(f"score threshold chosen on the valid fields: {chosen:.2f}")

    # 3) every field, one at a time: labels at the chosen threshold and at 0.5 (+ the Cellpose-SAM baseline)
    bdir = sel.work / "baseline" / C.CELLPOSE_MODEL / "pred_labels"
    have = [(g, f) for g, f in fields if (bdir / f"{f['source']}__{f['key']}.tif").exists()]
    sf = bdir.parent / "store_signatures.json"
    sigs = json.loads(sf.read_text()) if sf.exists() else {}
    stale = sorted({f["source"] for _, f in have if sigs.get(f["source"]) != store_info_signature(sel, f["source"])})
    if stale:
        log(f"note: the Cellpose-SAM baseline of {', '.join(stale)} was predicted from an older build of the store "
            f"(label cleaning / channel settings changed) - run the baseline again to include it.")
        have = [(g, f) for g, f in have if f["source"] not in stale]
    use_base = len(have) == len(fields)
    ev = {"chosen": Evaluator(out, name, f"(score >= {chosen:.2f})", fields),
          "fixed_0.5": Evaluator(out / "at_threshold_0.5", name, "(score >= 0.50)", fields)}
    evb = (Evaluator(out / f"baseline_{C.CELLPOSE_MODEL}", f"Cellpose-SAM ({C.CELLPOSE_MODEL})", "(stock model)", fields)
           if use_base else None)
    for n, (g, f) in enumerate(fields, start=1):
        k = (f["source"], f["key"])
        if k in vdata:
            gt, dets = vdata.pop(k)
            img = load(f)[0]
        else:
            img, gt = load(f)
            dets, ntiles[k] = predict_field(pred, img, gt, a.oracle)
        ev["chosen"].add(g, f, img, gt, paint(dets, gt.shape, chosen))
        ev["fixed_0.5"].add(g, f, img, gt, paint(dets, gt.shape, 0.5))
        if evb:
            evb.add(g, f, img, gt, imread(bdir / f"{f['source']}__{f['key']}.tif").astype(np.int32))
        if n % 200 == 0:
            log(f"  {n} of {len(fields)} fields ({time.time() - t0:.0f} s)")
    log(f"predicted and evaluated {len(fields)} fields in {time.time() - t0:.0f} s")
    res = {k: e.finish() for k, e in ev.items()}
    base = evb.finish() if evb else None
    write_infer_summary(sel, a, out, name, pred, chosen, res, base, fields, ntiles, len(have))
    log((out / "summary.txt").read_text())


def write_infer_summary(sel, a, out, name, pred, chosen, res, base, fields, ntiles, n_base):
    L = []
    w = L.append
    w(f"RESULTS - {name}  (scope {sel.scope})")
    w("=" * 110)
    w(sel.describe())
    if pred is not None:
        w(f"model {pred.name}, native resolution (no resizing), {C.TILE}-px windows overlapping by >= {C.TILE_OVERLAP} px")
    w("fields: " + ", ".join(f"{g} {sum(x == g for x, _ in fields)}" for g in ("valid", "in_domain_test", "cross_test")))
    w(f"score threshold: {chosen:.2f} (best pooled F1@0.5 on the valid fields); results at 0.5 in at_threshold_0.5/")
    w("")
    w("Definitions (Cellpose's matching: one-to-one assignment, IoU >= threshold; cells pooled over the fields):")
    w("  precision = TP/predicted, recall = TP/true, F1 = 2TP/(true+predicted)")
    w("  error = (FP+FN)/(TP+FN) (Cellpose-SAM paper), APxx = TP/(TP+FP+FN) at IoU xx (Cellpose 'average precision'),")
    w("  AP50-95 = mean over IoU 0.50:0.05:0.95, mIoU = mean IoU of the matched cells, PQ = F1 x mIoU")
    tables = [("RF-DETR", res["chosen"], f"score >= {chosen:.2f}, chosen on the valid fields")]
    if abs(chosen - 0.5) > 1e-9:
        tables.append(("RF-DETR", res["fixed_0.5"], "score >= 0.50, fixed"))
    if base:
        tables.append((f"Cellpose-SAM {C.CELLPOSE_MODEL}", base, "stock model, paper's test settings"))
    for title, (rows, pool), rule in tables:
        w("")
        w(f"{title} ({rule})")
        w(f"  {'group':15s} {'source':22s} fields" + HEAD + "   AP50/field error/field")
        for p in pool:
            w(f"  {p['group']:15s} {p['source']:22s} {p['fields']:4d}  " + fmt(p)
              + f"   {p['ap50_mean_per_field']:.3f}     {p['error_rate_mean_per_field']:.3f}")
    w("")
    w(f"CROSS TEST per field (score >= {chosen:.2f})")
    w(f"  {'source / field':40s}" + HEAD)
    cross = [r for r in res["chosen"][0] if r["group"] == "cross_test"]
    for r in cross[:60]:
        w(f"  {(r['source'] + ' ' + r['key'])[:40]:40s}" + fmt(r))
    if len(cross) > 60:
        w(f"  ... {len(cross) - 60} more fields in metrics_per_field.csv")
    if base is None:
        w("")
        w(f"Cellpose-SAM baseline: {n_base} of {len(fields)} fields available (up to date) in "
          f"{sel.work / 'baseline' / C.CELLPOSE_MODEL} - run 'python run.py baseline' in the cellpose env, then this "
          f"step again, to add it.")
    if pred is not None and pred.tiles:
        w("")
        w(f"Speed: {pred.tiles} tiles in {pred.time:.1f} s = {1000 * pred.time / pred.tiles:.0f} ms per tile "
          f"(batch {C.INFER_BATCH}, model + postprocess incl. mask upsampling)")
    w("")
    w(f"Pictures: {out / 'overlays'}  (image | ground truth | prediction), overlays_<group>.png")
    (out / "summary.txt").write_text("\n".join(L) + "\n")


# =============================================================================================
# baseline: stock Cellpose-SAM (run in the cellpose env)
# =============================================================================================
def baseline(sel, a):
    if a.gpu is not None and not a.cpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = a.gpu
    try:
        from cellpose import models
        from cellpose.version import version as cp_version
    except ImportError:
        raise SystemExit("cellpose is not installed here - run this part in the cellpose env (README).")
    import torch
    gpu = (not a.cpu) and torch.cuda.is_available()
    if not a.cpu and not gpu:
        raise SystemExit("PyTorch sees no GPU. Use --cpu to run on the CPU (slow).")
    fields = eval_fields(sel, a.max_fields)
    out = sel.work / "baseline" / C.CELLPOSE_MODEL
    (out / "pred_labels").mkdir(parents=True, exist_ok=True)
    model = models.CellposeModel(gpu=gpu, pretrained_model=C.CELLPOSE_MODEL)
    if Path(str(model.pretrained_model)).name != C.CELLPOSE_MODEL:     # cellpose falls back to its default silently
        raise SystemExit(f"cellpose loaded {model.pretrained_model}, not {C.CELLPOSE_MODEL}; check the cellpose version.")
    log(f"Cellpose {cp_version}, model {C.CELLPOSE_MODEL}, {'GPU' if gpu else 'CPU'}; {len(fields)} fields")
    t_all, rows = 0.0, []
    for g, f in fields:
        img = imread(sel.store_base / f["image"]).astype(np.float32)
        t0 = time.perf_counter()
        masks = model.eval(img, diameter=None, flow_threshold=C.CP_FLOW_THRESHOLD,
                           cellprob_threshold=C.CP_CELLPROB_THRESHOLD, tile_overlap=C.CP_TILE_OVERLAP,
                           bsize=C.CP_BSIZE)[0]
        dt = time.perf_counter() - t0
        t_all += dt
        imwrite_tif(out / "pred_labels" / f"{f['source']}__{f['key']}.tif", masks.astype(np.uint16))
        gt = imread(sel.store_base / f["labels"]).astype(np.int32)
        m = match(gt, masks.astype(np.int32))
        s = scores(m["n_gt"], m["n_pr"], m["tp"], m["ious"])
        rows.append(dict(group=g, source=f["source"], key=f["key"], seconds=round(dt, 3), **s))
        if len(fields) <= 100 or len(rows) % 100 == 0:
            log(f"  {len(rows)}/{len(fields)} {g} {f['source']} {f['key']}: {s['n_pred']} cells, F1@0.5 {s['f1']:.3f} "
                f"({dt:.1f} s)")
    write_csv(out / f"metrics_per_field__{sel.run}__test_{'+'.join(sel.test)}__{sel.scope}.csv", rows)
    sf = out / "store_signatures.json"                  # which build of each store the labels were predicted from
    sigs = json.loads(sf.read_text()) if sf.exists() else {}
    for src in {f["source"] for _, f in fields}:
        sigs[src] = store_info_signature(sel, src)
    sf.write_text(json.dumps(sigs, indent=2))
    (out / "baseline_info.json").write_text(json.dumps(dict(cellpose=cp_version, model=C.CELLPOSE_MODEL,
                                                            weights=str(model.pretrained_model), gpu=gpu,
                                                            flow_threshold=C.CP_FLOW_THRESHOLD,
                                                            cellprob_threshold=C.CP_CELLPROB_THRESHOLD,
                                                            tile_overlap=C.CP_TILE_OVERLAP, bsize=C.CP_BSIZE,
                                                            seconds=round(t_all, 1)), indent=2))
    log(f"Done ({t_all:.0f} s). Labels in {out / 'pred_labels'}; run 'python run.py infer' (rfdetr env) to get the "
        f"side-by-side tables.")


# =============================================================================================
def draft_cli_unused(argv=None):
    a = parse_args(argv)
    sel = Sel(a)
    if a.part == "build":
        log(sel.describe())
        ensure_store(sel, list(sel.train) + list(sel.test), rebuild=a.rebuild)
        if not a.store_only:
            ds = ensure_dataset(sel, rebuild=a.rebuild, rebuild_store=False)     # the stores were just done
            log(f"\nCheck: {sel.store_base / 'store'}/<source>/audit/summary.txt and overlays/, {ds / 'check_report.txt'}, "
                f"{ds / 'aug_preview.png'}, {ds / 'valid_preview.png'}")
    elif a.part == "train":
        train(sel, a)
    elif a.part == "infer":
        infer(sel, a)
    elif a.part == "baseline":
        baseline(sel, a)


if __name__ == "__main__":
    raise SystemExit("Use learning_curve.py; the unguarded draft CLI is disabled.")
