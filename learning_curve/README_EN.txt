RF-DETR spaCR Step-1 Study: Per-Subdomain Doubling Learning Curve & Multi-Modality OOD Test (2026-12-08)
========================================================================================================

Goal
Determine the minimum annotated cell count required per homogeneous sub-domain/dataset for training a
generalizable label-free segmentation model. Ten homogeneous training sub-domains across 8 sources and
4 modalities (splitting heterogeneous livecell_phase into 3 distinct cell lines: A172, BV2, SKOV3) are
sampled as strictly nested whole-field subsets at doubling cell budgets: 25, 50, 100, 200, 400, 800
cells per sub-domain (415 images / 7,825 cells at level 800; bbbc030_dic caps at all 36 fields = 489).

Protocol (aligned with draft)
- Model: RF-DETR-Seg Large, official COCO weights, fresh init per run, 504x504 crops, 252 px overlap.
- Training: lr=1e-4, lr_encoder=1.5e-4, D_MIN=30..D_MAX=240, 100 epochs x 800 samples/epoch, eff. batch 16.
- Online modality-equal sampling (25% = 200/800 slots per modality, split equally across sub-domains):
  * BF  (3 sub-domains): yeaz_brightfield (1/12), revvity_brightfield (1/12), yeast_microstructures_brightfield (1/12)
  * DIC (1 sub-domain):  bbbc030_dic (1/4)
  * PhC (5 sub-domains): yeaz_phase (1/20), deepsea_phase (1/20), livecell_phase [A172/BV2/SKOV3] (3/20 total)
  * QPI (1 sub-domain):  qpi_phase_adherent (1/4)
  (Note: because dense LIVECell whole fields in A172/BV2 start at ~53 cells, levels 25 and 50 share
   the smallest dense fields for those two cell lines; all other sub-domains increase cleanly at every step.)

Held-Out Cross-Dataset OOD Test (5 sources, 213 fields across BF, DIC, PhC)
  ctc_bf_hsc_brightfield (57), ctc_bf_musc_brightfield (100), ctc_dic_hela (18),
  ctc_phc_psc (4), ctc_phc_u373 (34)
These 5 sources NEVER enter training, checkpoint selection, or threshold tuning; they are evaluated
automatically after `dev` using the frozen `dev` threshold (`group=cross_test`). `bbbc009_dic` (4.3 px
median diameter) is excluded from both training and cross-test.

Cluster Usage (SLURM A100q; use a fresh --out directory)
  sbatch --time=01:00:00 run.sbatch doctor
  bash submit_first_pass_parallel.sh
  # All 3 seeds (18 runs): SEEDS="0 1 2" bash submit_first_pass_parallel.sh

Outputs in outputs/report/:
  learning_curve_valid.png, learning_curve_cross_test.png, learning_curve_by_modality.png,
  learning_curve_per_source.png, subset_sizes.png, training_*.png, learning_curve_*.csv.
