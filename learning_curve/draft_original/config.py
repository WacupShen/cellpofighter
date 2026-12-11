"""
Every setting of run.py, in one place.

run.py has four parts:  build  (dataset, only what is missing)  ->  train  ->  infer   (+ baseline: stock Cellpose-SAM)
The run selection (which sources to train on and test on) can also be given on the command line; see README.md.
All sizes are in pixels.
"""
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _find_data():
    """The first Data/spacr_lcs found going up from this folder (V2/Data/spacr_lcs for V2/Training_run1/<MOD>/<fold>)."""
    for p in (HERE, *HERE.parents):
        if (p / "Data" / "spacr_lcs" / "splits.csv").exists():
            return p / "Data" / "spacr_lcs"
    return HERE.parents[2] / "Data" / "spacr_lcs"


# =============================================================================================
# Folders
# =============================================================================================
DATA_ROOT = _find_data()          # spaCR download: images/<source>/, masks/<source>/, splits.csv
WORK = HERE / "work"              # what this fold writes: datasets/, runs/, results/, baseline/
STORE_BASE = HERE.parent / "shared"   # store/<source>/ (cleaned fields), shared by the folds of one modality

# =============================================================================================
# Run selection (command line: --train, --test, --scope, --run)
# =============================================================================================
# TRAIN_SOURCES: source -> sampling weight. Each epoch's samples are split between the sources by weight (Cellpose-SAM:
# hand-set weight per dataset). Training uses the spaCR 'train' fields; RF-DETR picks its best epoch on the 'valid'
# fields (see VALID_HOLDOUT_FRAC); the spaCR 'test' fields of these sources are reported as in-domain test.
# TEST_SOURCES: cross-dataset test, sources the model never trains on.
TRAIN_SOURCES = {
    "ctc_bf_musc_brightfield": 1.0,
    "revvity_brightfield": 1.0,
    "yeast_microstructures_brightfield": 1.0,
    "yeaz_brightfield": 1.0,
}
TEST_SOURCES = ["ctc_bf_hsc_brightfield"]
TEST_SCOPE = "test_only"         # "test_only": the spaCR 'test' fields of TEST_SOURCES; "all": every field of them
RUN_NAME = None                  # None -> "seglarge__<train sources>"

# =============================================================================================
# Label cleaning (native pixels; build -> store)
# =============================================================================================
MIN_PIECE_PX = 20        # a piece of a label smaller than this is an annotation crumb and is deleted
SPLIT_MIN_PX = 100       # pieces="split": an extra piece >= this (and >= the crumb threshold) becomes its own cell

# Per-source handling (anything not listed uses SOURCE_DEFAULTS):
#   rgb:        an RGB file whose channels differ -> one grey image: "r", "g", "b" or "average".
#               None = stop and ask (an RGB file with identical channels is always just one channel).
#   pieces:     a label made of several separate pieces: "split" (big pieces become their own cells, small ones
#               are deleted; V1; right for masks that re-use label values), "keep" (all pieces >= MIN_PIECE_PX stay
#               one cell; right for a cell cut in two by an overlapping neighbour), "largest" (only the largest piece)
#   crumb_frac: a whole label smaller than this fraction of the field's median cell area is a crumb and is deleted
SOURCE_DEFAULTS = {"rgb": None, "pieces": "keep", "crumb_frac": 0.0}     # pieces: your choice "keep as one cell"
SOURCE_SETTINGS = {
    "bbbc009_dic": {"crumb_frac": 0.04},            # labels of 1-99 px next to cells of ~3,000 px; real cells >= 174 px
    "revvity_brightfield": {"rgb": "g"},            # R = G, B is a different image -> G (change to "b" or "average")
}

# =============================================================================================
# Intensity: Cellpose normalization, (x - p1) / (p99 - p1) of the whole field, never clipped
# =============================================================================================
P_LOW = 1.0
P_HIGH = 99.0

# =============================================================================================
# Online augmentation (Cellpose-SAM whole-dataset recipe, adapted to RF-DETR-Seg Large at 504 px)
# =============================================================================================
TILE = 504               # RF-DETR-Seg Large resolution; every training sample is a TILE x TILE crop
D_MIN = 30.0             # cell diameter in the tile, log-uniform in [D_MIN, D_MAX] (Cellpose-SAM: 7.5-120 in 256 px)
D_MAX = 240.0
CP_D_MIN = 7.5           # Cellpose-SAM's range; used to keep degradations as strong relative to the cell as in
CP_D_MAX = 120.0         #   Cellpose-SAM (same position in the range -> same pixelation per cell)
P_INVERT = 0.25          # x -> 1 - x
DEGRADE_PROB = {         # per image; the rest (50%) gets no degradation. Cellpose-SAM: exactly 32 of 256 per type
    "poisson": 0.125, "blur": 0.125, "downsample": 0.125, "aniso": 0.125,
}
DEGRADATIONS = {         # Cellpose3 --noise_type presets (cellpose 3.1.1 denoise.py), probabilities inside kept at 0.8
    "poisson":    dict(poisson=0.8, blur=0.0, downsample=0.0, beta=0.7,  gblur=1.0,  iso=True,  uniform_blur=False),
    "blur":       dict(poisson=0.8, blur=0.8, downsample=0.0, beta=0.1,  gblur=10.0, iso=True,  uniform_blur=True),
    "downsample": dict(poisson=0.8, blur=0.8, downsample=0.8, beta=0.03, gblur=5.0,  iso=True,  uniform_blur=True),
    "aniso":      dict(poisson=0.8, blur=0.8, downsample=0.8, beta=0.1,  gblur=10.5, iso=False, uniform_blur=False),
}
DS_MAX = 7               # downsampling factor 2..DS_MAX (Cellpose3)
DEGRADE_RELATIVE = True  # True: blur width and downsampling factor scaled per cell to Cellpose-SAM's strength (your
                         #   choice B); False: Cellpose's pixel numbers as they are (milder for our larger cells)
BRIGHTNESS_SD = 0.2      # mean shift ~ N(0, 0.2)
CONTRAST_LOG2 = 2.0      # contrast factor 2^U(-2, 2) = 0.25 .. 4
MIN_PIECE_PX_TILE = 15   # in a tile: a cell whose visible part is smaller than this is dropped ...
MIN_VISIBLE_FRAC = 0.15  # ... or whose visible part is < 15% of the whole cell (slivers cut by the tile edge; V1)
MAX_CELLS_PER_TILE = 140 # RF-DETR-Seg Large outputs at most 200 cells per tile; a draw with more cells is redrawn
EMPTY_REDRAWS = 0        # Cellpose-SAM: 0 (a crop without any cell is used as it is). > 0: such a crop is redrawn up to
                         #   this many times (sparse sources like bbbc030 give many empty crops; see aug_preview)
SAMPLES_PER_EPOCH = 800  # Cellpose-SAM: 800 images per GPU per epoch; split between sources by weight, each sample
                         #   from a random training field of its source (as Cellpose-SAM)
FIELD_CACHE_MB = 1500    # per data-loading worker: fields kept in memory (least recently used dropped)

# =============================================================================================
# Validation tiles (RF-DETR picks its best epoch by mask mAP on these)
# =============================================================================================
EVAL_DIAMETERS = (40, 80, 160)   # cell diameter in the tile
EVAL_TILES_PER_SCALE = 2         # per valid field and diameter, each centred on a different cell (a tile with more than
                                 #   MAX_CELLS_PER_TILE cells is left out, as such crops are redrawn in training)
MAX_VALID_FIELDS_PER_SOURCE = 20 # at most this many valid fields per source (spread evenly): RF-DETR's validation tiles
                                 #   and part 3's "valid" group / score threshold. LIVECell has 1019, DeepSea 740.
VALID_HOLDOUT_FRAC = 0.2         # only if NO training source has a spaCR 'valid' field (e.g. bbbc009 + HeLa): this share
                                 #   of each source's 'train' fields (at least 1, never all) becomes validation

# =============================================================================================
# Training: RF-DETR's documented defaults except augmentation and multi-scale (off)
# =============================================================================================
MODEL = "large"          # RF-DETR-Seg Large (504 px, at most 200 cells per tile)
EPOCHS = 100             # RF-DETR default
BATCH = 16               # RF-DETR docs: A100 -> batch 16, accumulation 1 (effective batch 16)
ACCUM = 1
LR = 1e-4                # RF-DETR default
LR_ENCODER = 1.5e-4      # RF-DETR default
LR_DROP_EPOCH = 100      # RF-DETR default 'step' schedule: lr x0.1 after this many epochs. 100 of 100 = no drop.
                         #   (V1 used 75% of the epochs.) Optimizer, weight decay, EMA etc. stay RF-DETR defaults.
NUM_WORKERS = 8          # data-loading processes (capped by the CPUs the job has, minus one)
SEED = 0
RFDETR_VERSION = "1.11.2"  # the code replaces RF-DETR's training transform; it was written and tested for this version

# =============================================================================================
# Inference (native resolution, no resizing)
# =============================================================================================
TILE_OVERLAP = 252       # windows of TILE px overlap by at least this much (>= largest trained cell, 240 px), so
                         #   every cell is whole in the window that owns it
SCORE_FLOOR = 0.05       # detections below this score are never kept
SCORE_GRID = tuple(round(0.05 * i, 2) for i in range(1, 20))   # thresholds tried on the valid fields (0.05 .. 0.95)
MIN_KEEP_FRAC = 0.5      # stitching: a mask keeping < 50% of its pixels after better-scored masks is a duplicate
MIN_CELL_PX = 15         # predicted cells smaller than this are dropped (Cellpose eval default min_size = 15)
INFER_BATCH = 8          # tiles per model call
OVERLAYS_PER_SOURCE = 24 # part 3 pictures: at most this many fields per group and source (all metrics use all fields)
STORE_OVERLAYS = 48      # part 1 pictures: at most this many fields per source (+ every field the audit flags)

# =============================================================================================
# Baseline: stock Cellpose-SAM, test settings of the paper
# =============================================================================================
CELLPOSE_MODEL = "cpsam"
CP_FLOW_THRESHOLD = 0.4
CP_CELLPROB_THRESHOLD = 0.0
CP_TILE_OVERLAP = 0.1
CP_BSIZE = 256
