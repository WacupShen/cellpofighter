# RF-DETR-Seg Large with Cellpose-SAM augmentation (spaCR light microscopy), V2 / Training_run1

Leave-one-dataset-out: every fold trains on all sources but one and tests on the one left out (cross-dataset
test), within one imaging modality (DIC, BF, PHC) or across all 14 sources (All). The code is the same in every fold
folder; only the run selection in `config.py` differs.

| File | Purpose |
|---|---|
| `config.py` | every setting, in one place, each with a comment; `TRAIN_SOURCES` / `TEST_SOURCES` define the fold |
| `run.py` | the code. Part 1 `build`, part 2 `train`, part 3 `infer`, plus `baseline` (stock Cellpose-SAM) |
| `run.sbatch` | the SLURM job for every step: `sbatch run.sbatch build / train / resume / infer / baseline / all` |
| `../submit_all.sh` | (in the modality folder) submits every fold of the modality at once |
| `setup_cellpose_env.sh` | makes the `cellpose` conda env (run once, by hand, on the login node) |
| `requirements.txt` | what the `rfdetr` env needs |
| `tests/test_vs_cellpose.py` | compares the augmentation and the metrics with cellpose itself (cellpose env) |

## 1. Folder layout

```
V2/
  Data/spacr_lcs/                       the spaCR download (only read): images/<source>/, masks/<source>/, splits.csv
  Training_run1/
    Example/                            template (default selection bbbc009 + bbbc030 -> HeLa)
    DIC/  BF/  PHC/  All/               one folder per modality (All: every source)
      submit_all.sh
      shared/store/<source>/            part 1: cleaned fields of every source of the modality, audit/summary.txt,
                                        overlays (shared by the folds of this folder, built once)
      Test_<source>/                    one fold: tests on <source>, trains on the other sources of the folder
        config.py  run.py  run.sbatch  README.md ...
        work/
          datasets/<train sources>__<hash>/   part 1: what RF-DETR reads (3.1), aug_preview.png, aug_stats.txt
          runs/<run>/                   part 2: checkpoint_best_total.pth, metrics.csv, run_settings.json
          results/<run>/test_<test source>__<scope>/   part 3: summary.txt, csv tables, label images, overlays
          baseline/cpsam/               stock Cellpose-SAM predictions
```

`config.py` finds `Data/spacr_lcs` by going up from its own folder, so copy `V2/` to the server as it is (or set
`DATA_ROOT` / use `--data PATH`).

| Modality | Folds (test source; the others train) |
|---|---|
| DIC | bbbc009_dic, bbbc030_dic, ctc_dic_hela |
| BF | ctc_bf_hsc_brightfield, ctc_bf_musc_brightfield, revvity_brightfield, yeast_microstructures_brightfield, yeaz_brightfield |
| PHC | ctc_phc_psc, ctc_phc_u373, deepsea_phase, livecell_phase, yeaz_phase |
| All | bbbc009_dic, ctc_bf_hsc_brightfield, ctc_phc_psc; each trains on the other 13 of the 14 sources above plus qpi_phase_adherent |

Samples per epoch: 800 in DIC/BF/PHC (split equally between the training sources); 2,600 in All (200 per source, as
in BF/PHC, your choice), so an All fold trains ~3x longer and its job asks for 2 days. All folds have short run names
(`seglarge__all_except_<test source>`); a dataset folder of more than a few sources is named `<n>sources__<hash>`
(Windows paths are limited to 260 characters).

## 2. How to run

### 2.1 Environments

* `rfdetr` env (you have it): rfdetr 1.11.2. `run.py train` stops if another rfdetr version is installed, because the
  code replaces RF-DETR's training transform and was written and tested for 1.11.2. Check with
  `pip install -r requirements.txt` (nothing new is installed if everything is there).
* `cellpose` env (only for the baseline): `bash setup_cellpose_env.sh` once, on the login node. It installs
  cellpose 4.2.1.1, prints the version (`python -m cellpose --version`) and whether PyTorch sees a GPU, and downloads the
  `cpsam` weights to `~/.cellpose/models/`.
* Pretrained RF-DETR weights: the first training downloads `rf-detr-seg-large.pt` (COCO) to `~/.roboflow/models/`
  (or `$RF_HOME`). If the compute nodes have no internet, download it once on the login node:
  `conda activate rfdetr; python -c "from rfdetr import RFDETRSegLarge; RFDETRSegLarge(resolution=504)"`.

### 2.2 One fold

```bash
cd V2/Training_run1/PHC/Test_livecell_phase
sbatch run.sbatch build      # part 1. Then LOOK at ../shared/store/*/audit/summary.txt + overlays/,
                             #   work/datasets/*/check_report.txt (must end "RESULT: OK"), aug_preview.png, aug_stats.txt
sbatch run.sbatch train      # smoke test (minutes) -> training (hours) -> part 3
sbatch run.sbatch baseline   # optional: stock Cellpose-SAM on the same fields, then part 3 again with both models
cat work/results/*/test_*/summary.txt
```

The first argument of `run.sbatch` is the step:

| Step | What the job runs |
|---|---|
| `build` | part 1 |
| `train` | smoke test (2 epochs) -> training -> part 3 |
| `resume` | continues an interrupted training from its `last.ckpt` -> part 3 |
| `infer` | part 3 only (e.g. `--scope all`) |
| `baseline` | stock Cellpose-SAM in the `cellpose` env, then part 3 in the `rfdetr` env |
| `all` | build -> train -> part 3 -> baseline (only if the `cellpose` env exists) -> part 3. Skips the look at the audit between part 1 and training, so use it once you trust the data |

The job asks for 1 GPU, 64 GB, 9 CPUs and 1 day. A short step usually starts sooner with a shorter limit:
`sbatch --time=04:00:00 run.sbatch infer`. The log is `Job_<jobid>.txt` in the fold folder.

### 2.3 All folds of a modality

```bash
cd V2/Training_run1/PHC
bash submit_all.sh build     # builds the shared store once (first fold), then every fold's dataset
bash submit_all.sh train     # after looking at the audits: every fold trains (in parallel, if GPUs are free)
bash submit_all.sh all       # or everything at once: store build first, then each fold's "all" job
```

The folds share `shared/store/`. A store is built in a temporary folder and renamed when complete, so two jobs that
build the same source at the same time cannot damage it (the second one just uses the first one's). `submit_all.sh`
avoids the double work by letting the other folds wait for the first build job.

### 2.4 Changing a fold

The selection is in `config.py` (`TRAIN_SOURCES`, `TEST_SOURCES`, `TEST_SCOPE`) or on the command line after the step,
e.g. `sbatch run.sbatch infer --scope all`.

* `--train A B C` equal weights (each source gets the same share of every epoch); `--train A:2 B:1` other weights.
* `--test X Y` the cross-dataset test sources. A source cannot be both.
* `--scope test_only` (spaCR `test` fields of the test sources) or `--scope all` (all their fields).
* `--run NAME` a run name; default `seglarge__<train sources>` (plus a weight tag if the weights differ).
* `train` refuses to overwrite an existing run (`--overwrite` replaces it, `--resume` continues it).
* Per-source handling (RGB files, labels made of several pieces, crumb labels) is in `SOURCE_SETTINGS` in
  `config.py`. Keep it the same in all folds of a modality, because they share the store (a fold with other settings
  rebuilds the shared store).

## 3. What each part does

### 3.1 Part 1, `build`: store and dataset (only what is missing or out of date)

**Store**, once per source (`<modality>/shared/store/<source>/`), rebuilt automatically when its settings change:
* reads every field of the source listed in `splits.csv` (any dtype; RGB files with three equal channels become one
  grey image; for other RGB files the channel set in `SOURCE_SETTINGS`, e.g. G for revvity);
* cleans the labels: a whole label smaller than `max(MIN_PIECE_PX, crumb_frac x median cell area)` is an annotation
  crumb and is deleted (`crumb_frac` only for bbbc009); extra pieces smaller than 20 px are deleted; larger extra
  pieces stay part of their cell (`pieces: "keep"`, your choice; usually a cell cut by an overlapping neighbour);
* measures the Cellpose diameter of every field and the 1st/99th percentiles used for normalization;
* writes `audit/summary.txt` and overlays of `STORE_OVERLAYS` fields spread over the source plus every field the
  audit flags (removed pixels in magenta). Read these before training.

**Dataset**, once per training selection (`work/datasets/<train sources>__<hash>/`):
* `train/`: `SAMPLES_PER_EPOCH` = 800 slots per epoch, split between the training sources by weight. Each time
  RF-DETR asks for a slot, a random training field of that source is drawn (as Cellpose-SAM: random image within a
  dataset) and a new Cellpose-SAM-style 504 x 504 sample is made from it (online augmentation, 3.2). A slot is only a
  tiny placeholder image for RF-DETR's loader.
* `valid/`: fixed 504 x 504 tiles of the validation fields at three cell diameters (`EVAL_DIAMETERS` = 40, 80, 160 px),
  2 per field and diameter, no augmentation. RF-DETR keeps the epoch with the best mask mAP on these
  (`checkpoint_best_total.pth`). Validation fields: the spaCR `valid` fields of the training sources, at most
  `MAX_VALID_FIELDS_PER_SOURCE` = 20 per source (spread evenly; LIVECell has 1019, DeepSea 740). Only if no training
  source has a `valid` field (DIC fold Test_bbbc030_dic: bbbc009 + HeLa), 20% of each source's train fields (at least
  1) are held out as validation instead (your choice). A tile with more than `MAX_CELLS_PER_TILE` cells is left out
  (dense LIVECell fields at 40 px), as such crops are redrawn in training.
* `check_report.txt` (reads everything back, also with RF-DETR's own loader; must end `RESULT: OK`),
  `aug_preview.png` (24 training samples exactly as the model gets them), `aug_stats.txt` (per source: share of samples
  without any cell, cells per sample, redraws), `valid_preview.png`.

### 3.2 Part 2, `train`

RF-DETR-Seg Large at 504 px, fine-tuned from its COCO weights, with RF-DETR's documented defaults (AdamW, lr 1e-4,
encoder lr 1.5e-4, weight decay 1e-4, EMA, 100 epochs, batch 16 x accumulation 1 on an A100, `step` schedule with
`lr_drop` 100, i.e. no drop within 100 epochs; `LR_DROP_EPOCH` in config.py changes it), except:
* RF-DETR's training augmentation is replaced by the Cellpose-SAM augmentation below, and RF-DETR's multi-scale
  training and its GPU augmentation are off. The code checks that RF-DETR really built our transforms and stops if not.

The augmentation, per sample, in Cellpose-SAM's order (`run.py: augment`, checked against cellpose 4.2.1.1 itself,
see 5):
1. rotate (any angle), flip (50%), zoom so the cells get a random diameter between 30 and 240 px (log-uniform), crop
   504 x 504 with Cellpose's random offset; outside the field = 0. Cells cut by the border to < 15 px or < 15% of
   the cell are dropped from the labels. A crop with more than 140 cells is redrawn (RF-DETR outputs at most 200).
2. invert (25%).
3. one degradation with 12.5% each (50% none): Poisson noise, blur, blur + downsampling, anisotropic blur +
   downsampling, with Cellpose3's presets; blur width and downsampling factor scaled per cell so a cell is as
   blurred/pixelated as the cell at the same place of Cellpose-SAM's 7.5-120 px range.
4. contrast x 2^U(-2, 2) and brightness + N(0, 0.2), then back to Cellpose units; never clipped.
5. the grey image is copied to R, G and B and normalized with ImageNet mean/std (RF-DETR's input).

Empty crops are kept, as in Cellpose-SAM (your choice); `aug_stats.txt` shows how many per source (e.g. bbbc030 ~38%,
HSC ~96%, MuSC ~92%, DeepSea ~50%). `EMPTY_REDRAWS` in config.py can redraw them instead.

### 3.3 Part 3, `infer`

* Predicts whole fields at their **native resolution** (no resizing, your choice): 504 x 504 windows overlapping by
  >= 252 px; each cell is kept from the window whose centre region owns it; overlapping predictions are resolved by
  score. RF-DETR-Seg Large outputs at most 200 cells per window, and cells below 30 px are outside the training range:
  LIVECell (22 px, up to ~1,200 cells per window), ctc_phc_psc (14 px) and HSC (21 px) are capped by this.
* Field groups: `valid` (the same validation fields as in training), `in_domain_test` (the spaCR test fields of the
  training sources) and `cross_test` (the test source; `--scope`). Fields are processed one at a time, so large
  sources do not fill the memory.
* The score threshold is chosen on the `valid` fields (best F1 at IoU 0.5); results at the fixed threshold 0.5 are in
  `at_threshold_0.5/`.
* Metrics with Cellpose's matching (one-to-one, IoU >= threshold): precision, recall, F1, Cellpose-SAM's error rate
  (FP+FN)/(TP+FN), Cellpose's AP = TP/(TP+FP+FN) at IoU 0.50, 0.75 and averaged over 0.50:0.95, mean IoU of matched
  cells, PQ; pooled over cells and averaged per field. Every field is in `metrics_per_field.csv` and has its label
  image; overlays are drawn for `OVERLAYS_PER_SOURCE` = 24 fields per group and source.
* If the baseline was run on the same fields, every table also shows stock Cellpose-SAM.
* `--oracle`: self-test without a model (the ground truth goes through the tiling and stitching). Every number must be
  1.000, except for fields with cells made of several pieces: part 3 keeps the largest piece of every predicted cell,
  so such cells (revvity, a few LIVECell fields) score slightly below 1.

### 3.4 `baseline` (cellpose env)

Stock Cellpose-SAM, model `cpsam`, on the same stored fields with the paper's test settings (no diameter given,
flow threshold 0.4, cell-probability threshold 0, tile overlap 0.1, 256-px tiles).

## 4. Where this differs from Cellpose-SAM (all chosen by you, all in config.py)

* 504-px samples with cells of 30-240 px (Cellpose-SAM: 256 px, 7.5-120 px); degradations scaled per cell.
* Grey copied to RGB, so Cellpose's channel steps (grey 10%, drop channel, shuffle) do nothing.
* Degradation type drawn per image (12.5% each) instead of exactly 32 of each per 256-image batch; the Gaussian
  kernel width follows each image's own blur instead of the batch's largest.
* Each epoch has a fixed number of samples per source (by weight); Cellpose-SAM draws the source at random by weight.
  Within a source the field is random, as in Cellpose-SAM.
* Slivers and > 140-cell crops (above).
* Cellpose's crop offset uses the image height overhang for the x shift and vice versa (a quirk in
  `random_rotate_and_resize`); it is kept as it is.

## 5. What was tested (in the session that wrote this code; the A100 runs themselves were not)

* Augmentation vs cellpose 4.2.1.1: rotate/flip/zoom/crop identical to `random_rotate_and_resize` (max difference
  1.5e-8), blur/downsampling/anisotropic/Poisson identical to `denoise.add_noise` (< 3e-6), label warp identical to
  warping each cell alone; matching identical to `cellpose.metrics.average_precision`.
* Part 1 on your real files: all DIC sources; BF and PHC sources on subsets (LIVECell, DeepSea, YeaZ, PSC, revvity,
  HSC, MuSC); the held-out validation of Test_bbbc030_dic.
* Part 2 with rfdetr 1.11.2 (CPU, small model from scratch, real data, DIC, BF and PHC subsets): RF-DETR's own builder
  uses our transforms, 2 epochs train and validate, checkpoints written, `--resume` continues a run.
* Part 3: oracle self-test 1.000 (multi-piece cells aside); the prediction path gives exactly `RFDETR.predict()`'s
  result on [0, 1] input; Seg Large outputs 200 detections per tile at 504 px.
* `baseline`: the code path with cellpose 4.2.1.1 (the real `cpsam` weights could not be downloaded there).
* `tests/test_vs_cellpose.py` repeats the augmentation and metric comparison; it runs in the cellpose env:
  `python tests/test_vs_cellpose.py .` (from a fold folder) must end with `ALL PASSED`.
