"""Build verified 21 spacr_lcs baselines + 24 public/lab all-modality candidate datasets."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import pandas as pd

SPACR_ROOT = Path(r"F:\2026_MesoQPI\image\261126\RFDETR_spaCR_LearningCurve_20261126\data\spacr_lcs")
OUT_DIR = Path(r"F:\2026_MesoQPI\image\dataset_curation")

MODALITY_GROUP = {
    "BF": "无标记(Label-Free)",
    "DIC": "无标记(Label-Free)",
    "PhC": "无标记(Label-Free)",
    "QPI": "无标记(Label-Free)",
    "ODT/Holotomography": "无标记(Label-Free)",
    "Darkfield": "无标记(Label-Free)",
    "Other_LabelFree": "无标记(Label-Free)",
    "Fluo_Cyto": "荧光/空间(Fluorescence)",
    "Fluo_Nuclei": "荧光/空间(Fluorescence)",
    "Multiplex_IF": "荧光/空间(Fluorescence)",
    "Spatial_ssDNA": "荧光/空间(Fluorescence)",
    "Histology_HE": "病理/涂片(Stained BF)",
    "Cytology_Smear": "病理/涂片(Stained BF)",
    "Bacteria": "特殊/电镜(Specialized)",
    "Plant_Confocal": "特殊/电镜(Specialized)",
    "EM": "特殊/电镜(Specialized)",
}

DEFAULT_QUOTA = {
    "简单档(N1)": (100, ">= 5–8 视野"),
    "复杂档(N2)": (300, ">= 8–15 视野/ROI"),
}

# 21 verified existing spacr_lcs sub-domains
SPACR_META = {
    "yeaz_brightfield": ("BF", "全细胞(Whole-Cell)", "① 规则圆/悬浮/酵母", "已训(Seen)", "Budding yeast BF; discrete oval cells", "训练子域 (Train)", "简单档(N1)", "已入库 (基准池)", "CC-BY / MIT", "https://github.com/lpbs-epfl/YeaZ-GUI", "Step-1 BF training sub-domain; saturates early"),
    "yeast_microstructures_brightfield": ("BF", "全细胞(Whole-Cell)", "① 规则圆/悬浮/酵母", "已训(Seen)", "Yeast inside microfluidic traps; BF", "训练子域 (Train)", "简单档(N1)", "已入库 (基准池)", "CC-BY / MIT", "spacr_lcs / Yeast Microstructures", "Step-1 BF training sub-domain"),
    "revvity_brightfield": ("BF", "全细胞(Whole-Cell)", "② 铺展上皮贴壁", "未训(True OOD)", "Adherent mammalian cells (Revvity BF, G channel)", "训练子域 (Train)", "复杂档(N2)", "已入库 (基准池)", "Public Research", "spacr_lcs / Revvity BF", "Adherent BF baseline; needs more adherent BF sources"),
    "bbbc030_dic": ("DIC", "全细胞(Whole-Cell)", "① 规则圆/悬浮/酵母", "未训(True OOD)", "CHO cells in DIC; discrete medium-round morphology", "训练子域 (Train)", "简单档(N1)", "已入库 (基准池)", "CC0 / BBBC", "https://bbbc.broadinstitute.org/BBBC030", "Only DIC baseline (36 train fields / 489 cells)"),
    "yeaz_phase": ("PhC", "全细胞(Whole-Cell)", "① 规则圆/悬浮/酵母", "已训(Seen)", "Yeast in phase-contrast microscopy", "训练子域 (Train)", "简单档(N1)", "已入库 (基准池)", "CC-BY / MIT", "https://github.com/lpbs-epfl/YeaZ-GUI", "Step-1 PhC training sub-domain"),
    "deepsea_phase": ("PhC", "全细胞(Whole-Cell)", "② 铺展上皮贴壁", "未训(True OOD)", "Mouse ESC / adherent PhC cells (~226 px)", "训练子域 (Train)", "复杂档(N2)", "已入库 (基准池)", "Public Research", "https://deepsea.aidatalab.org/", "Large adherent PhC cells"),
    "livecell_A172": ("PhC", "全细胞(Whole-Cell)", "③ 细长/多突起", "已训(Seen)", "A172 glioblastoma PhC; elongated adherent", "训练子域 (Train)", "复杂档(N2)", "已入库 (基准池)", "CC-BY-NC", "https://sartorius-research.github.io/LIVECell/", "Dense PhC (~217 cells/img)"),
    "livecell_BV2": ("PhC", "全细胞(Whole-Cell)", "① 规则圆/悬浮/酵母", "已训(Seen)", "BV2 microglia PhC; small dense (~14 px) round", "训练子域 (Train)", "复杂档(N2)", "已入库 (基准池)", "CC-BY-NC", "https://sartorius-research.github.io/LIVECell/", "Requires small-scale coverage & ROI slicing"),
    "livecell_SKOV3": ("PhC", "全细胞(Whole-Cell)", "② 铺展上皮贴壁", "已训(Seen)", "SKOV3 ovarian cancer PhC; flat epithelial sheets", "训练子域 (Train)", "复杂档(N2)", "已入库 (基准池)", "CC-BY-NC", "https://sartorius-research.github.io/LIVECell/", "Touching epithelial boundaries"),
    "qpi_phase_adherent": ("QPI", "全细胞(Whole-Cell)", "② 铺展上皮贴壁", "未训(True OOD)", "PC3 / adherent QPI cells (single public source)", "训练子域 (Train)", "复杂档(N2)", "已入库 (基准池)", "Public Research", "spacr_lcs / QPI Adherent", "CRITICAL GAP: sole public QPI source in baseline"),
    "livecell_BT474": ("PhC", "全细胞(Whole-Cell)", "④ 强聚团/高汇合度", "已训(Seen)", "BT474 breast cancer PhC; compact clusters", "备用/观察", "复杂档(N2)", "已入库 (基准池)", "CC-BY-NC", "https://sartorius-research.github.io/LIVECell/", "Available in livecell_phase train for cluster PhC"),
    "livecell_SkBr3": ("PhC", "全细胞(Whole-Cell)", "④ 强聚团/高汇合度", "已训(Seen)", "SkBr3 breast cancer PhC; crowded clusters", "备用/观察", "复杂档(N2)", "已入库 (基准池)", "CC-BY-NC", "https://sartorius-research.github.io/LIVECell/", "Available in livecell_phase train for cluster PhC"),
    "livecell_Huh7": ("PhC", "全细胞(Whole-Cell)", "② 铺展上皮贴壁", "已训(Seen)", "Huh7 PhC (unseen cell line in valid/test)", "跨数据集测试 (OOD_Test)", "不适用", "已入库 (基准池)", "CC-BY-NC", "https://sartorius-research.github.io/LIVECell/", "Unseen cell line in spacr_lcs valid/test"),
    "livecell_MCF7": ("PhC", "全细胞(Whole-Cell)", "④ 强聚团/高汇合度", "已训(Seen)", "MCF7 PhC (unseen clustered cell line)", "跨数据集测试 (OOD_Test)", "不适用", "已入库 (基准池)", "CC-BY-NC", "https://sartorius-research.github.io/LIVECell/", "Unseen clustered cell line in spacr_lcs valid/test"),
    "livecell_SHSY5Y": ("PhC", "全细胞(Whole-Cell)", "③ 细长/多突起", "已训(Seen)", "SH-SY5Y PhC (unseen neurite cell line)", "跨数据集测试 (OOD_Test)", "不适用", "已入库 (基准池)", "CC-BY-NC", "https://sartorius-research.github.io/LIVECell/", "Unseen neurite cell line in spacr_lcs valid/test"),
    "ctc_bf_hsc_brightfield": ("BF", "全细胞(Whole-Cell)", "① 规则圆/悬浮/酵母", "未训(True OOD)", "BF-C2DL-HSC hematopoietic stem cells (~21 px)", "跨数据集测试 (OOD_Test)", "不适用", "已入库 (基准池)", "CTC / CC-BY", "https://celltrackingchallenge.net/2d-datasets/", "Held-out BF OOD test source (57 fields / 564 cells)"),
    "ctc_bf_musc_brightfield": ("BF", "全细胞(Whole-Cell)", "③ 细长/多突起", "未训(True OOD)", "BF-C2DL-MuSC muscle stem cells (elongated)", "跨数据集测试 (OOD_Test)", "不适用", "已入库 (基准池)", "CTC / CC-BY", "https://celltrackingchallenge.net/2d-datasets/", "Held-out BF OOD test source (100 fields / 515 cells)"),
    "ctc_dic_hela": ("DIC", "全细胞(Whole-Cell)", "② 铺展上皮贴壁", "未训(True OOD)", "DIC-C2DH-HeLa adherent epithelial cells", "跨数据集测试 (OOD_Test)", "不适用", "已入库 (基准池)", "CTC / CC-BY", "https://celltrackingchallenge.net/2d-datasets/", "Held-out DIC OOD test source (18 fields / 195 cells)"),
    "ctc_phc_psc": ("PhC", "全细胞(Whole-Cell)", "① 规则圆/悬浮/酵母", "未训(True OOD)", "PhC-C2DL-PSC pancreatic stem cells (~14 px)", "跨数据集测试 (OOD_Test)", "不适用", "已入库 (基准池)", "CTC / CC-BY", "https://celltrackingchallenge.net/2d-datasets/", "Held-out small-cell PhC OOD test (4 fields / 496 cells)"),
    "ctc_phc_u373": ("PhC", "全细胞(Whole-Cell)", "③ 细长/多突起", "未训(True OOD)", "PhC-C2DH-U373 glioblastoma cells", "跨数据集测试 (OOD_Test)", "不适用", "已入库 (基准池)", "CTC / CC-BY", "https://celltrackingchallenge.net/2d-datasets/", "Held-out spreading PhC OOD test (34 fields / 210 cells)"),
    "bbbc009_dic": ("DIC", "全细胞(Whole-Cell)", "① 规则圆/悬浮/酵母", "未训(True OOD)", "Drosophila Kc167 cells (~4.3 px diameter)", "排除", "不适用", "不启用/已排除", "CC0 / BBBC", "https://bbbc.broadinstitute.org/BBBC009", "Excluded: ~4.3 px median diameter below training floor"),
}

# 25 newly researched public + lab candidate datasets covering all modalities
CANDIDATE_ROWS = [
    # 1. Label-Free Additions
    dict(id="deep_qpi_zenodo", src="Deep-QPI (Zenodo)", status="候选公开库", url="https://github.com/tomasvicar/Deep-QPI-Cell-Segmentation", lic="Public Research",
         mod="QPI", target="全细胞(Whole-Cell)", morph="② 铺展上皮贴壁", dens="中等 (20–100/图)", scale="待测(下载后填)", cp="未训(True OOD)",
         desc="Coherence-controlled holographic QPI; multiple adherent lines (can split train & QPI OOD)", fmt="float32 / 1ch", shape="待下载确认", diam="",
         lbl="有实例Mask(需复核口径)", chk="待体检", role="训练子域 (Train)", tier="复杂档(N2)", avail="labelled 864MB + unlabelled 2.4GB", raw_cells="", prog="待下载",
         note="P0 QPI补缺：先只下labelled.zip(864MB)，按细胞系拆子域并留1-2株作QPI跨源测试"),
    dict(id="biophase_odt_shsy5y", src="Biophase ODT (Zenodo)", status="候选公开库", url="https://zenodo.org/", lic="Public Research",
         mod="ODT/Holotomography", target="全细胞(Whole-Cell)", morph="③ 细长/多突起", dens="稀疏 (<20/图)", scale="待测(下载后填)", cp="未训(True OOD)",
         desc="3D Optical Diffraction Tomography (SH-SY5Y); sample 2D focal slices + whole-cell masks", fmt="float32 / 2D切面", shape="待下载确认", diam="",
         lbl="有实例Mask(需复核口径)", chk="待体检", role="训练子域 (Train)", tier="复杂档(N2)", avail="4个3D体积 (~3.3GB, 抽2D切面)", raw_cells="", prog="待下载",
         note="P0 ODT空白补齐：Biophase Lab ODT volumetric segmentation dataset"),
    dict(id="evican_bf_phc", src="EVICAN (Edmond MPG)", status="候选公开库", url="https://edmond.mpdl.mpg.de/", lic="CC BY 4.0",
         mod="BF", target="全细胞(Whole-Cell)", morph="② 铺展上皮贴壁", dens="中等 (20–100/图)", scale="待测(下载后填)", cp="未训(True OOD)",
         desc="30 adherent mammalian cell lines across BF & PhC variants (cell + nuclei)", fmt="uint8 / 1ch", shape="待下载确认", diam="",
         lbl="有实例Mask(需复核口径)", chk="待体检", role="训练子域 (Train)", tier="复杂档(N2)", avail="~4,600 图 (30细胞系, ~0.1–0.3GB)", raw_cells=26000, prog="待下载",
         note="P0 非酵母BF/PhC核心扩充：建议按形态/细胞系拆子域，并留出2-3株作OOD"),
    dict(id="usiigaci_phc", src="Usiigaci", status="候选公开库", url="https://github.com/GuangShi/Usiigaci", lic="MIT",
         mod="PhC", target="全细胞(Whole-Cell)", morph="③ 细长/多突起", dens="稀疏 (<20/图)", scale="待测(下载后填)", cp="未训(True OOD)",
         desc="Label-free PhC migrating adherent cells (50 finely annotated frames)", fmt="uint8 / 1ch", shape="待下载确认", diam="",
         lbl="有实例Mask(需复核口径)", chk="待体检", role="跨数据集测试 (OOD_Test)", tier="不适用", avail="50 图 (精细标注, <0.1GB)", raw_cells="", prog="待下载",
         note="MIT协议极Clean，适合作为PhC独立OOD跨源测试集"),
    dict(id="darkfield_blood_kaggle", src="Darkfield Blood/Microscopy", status="候选公开库", url="Kaggle / Zenodo Darkfield", lic="待确认",
         mod="Darkfield", target="全细胞(Whole-Cell)", morph="① 规则圆/悬浮/酵母", dens="中等 (20–100/图)", scale="待测(下载后填)", cp="未训(True OOD)",
         desc="Darkfield scatter imaging of blood cells / microorganisms", fmt="uint8 / RGB", shape="待下载确认", diam="",
         lbl="有实例Mask(需复核口径)", chk="待体检", role="训练子域 (Train)", tier="简单档(N1)", avail="数百图 (~0.1–0.3GB)", raw_cells="", prog="待下载",
         note="P1 填补Darkfield空白模态；需注意复核边缘与粘连拆分口径"),
    dict(id="lab_mesoqpi_ood", src="Lab MesoQPI (自采)", status="实验室自采", url=r"F:\2026_MesoQPI\image", lic="Internal / Lab",
         mod="QPI", target="全细胞(Whole-Cell)", morph="② 铺展上皮贴壁", dens="中等 (20–100/图)", scale="中小 (25–60 px)", cp="未训(True OOD)",
         desc="In-house MesoQPI adherent + immune (T/non-T) experimental FOVs", fmt="float32 / 1ch", shape="本地实测", diam="",
         lbl="已按统一规范重标", chk="通过", role="跨数据集测试 (OOD_Test)", tier="不适用", avail="本地已有实测标定集", raw_cells="", prog="已下载/待体检",
         note="P0核心考场：与Cellpose-SAM公平对比的QPI真跨设备OOD基准"),
    # 2. Fluorescence Whole-Cell / Cytoplasm
    dict(id="cellpose_cyto_all", src="Cellpose (cyto 608公开包)", status="候选公开库", url="https://www.cellpose.org/dataset", lic="CC-BY-NC",
         mod="Fluo_Cyto", target="全细胞(Whole-Cell)", morph="③ 细长/多突起", dens="中等 (20–100/图)", scale="待测(下载后填)", cp="已训(Seen)",
         desc="Cellpose public 608-image generalist set (CIL, diverse fluo, membrane, BF/PhC; drop non-bio pebbles/fruits)", fmt="uint8/16 / multi", shape="多样分辨率", diam="",
         lbl="有实例Mask(需复核口径)", chk="待体检", role="训练子域 (Train)", tier="复杂档(N2)", avail="608 图 (540训+68测, ~360MB)", raw_cells="", prog="待下载",
         note="P0 Cellpose公开核心包(cyto2用户投稿图未公开打包)；RF-DETR已COCO预训练，建议剔除石头/水果等非生物图后按形态拆子域"),
    dict(id="neurips22_cellseg", src="NeurIPS 2022 CellSeg", status="候选公开库", url="https://doi.org/10.5281/zenodo.10719375", lic="CC-BY-NC-ND",
         mod="Fluo_Cyto", target="全细胞(Whole-Cell)", morph="② 铺展上皮贴壁", dens="高密 (>100/图)", scale="待测(下载后填)", cp="已训(Seen)",
         desc="Multi-modality 40+ labs (Fluo + DIC + BF + PhC + Pathology); unpack by modality", fmt="uint8/16 / multi", shape="多样分辨率", diam="",
         lbl="有实例Mask(需复核口径)", chk="待体检", role="训练子域 (Train)", tier="复杂档(N2)", avail="1,000+ 标图 + 1,700 无标 (~21GB全包/标图~3–5GB)", raw_cells="", prog="待下载",
         note="下载后按真实模态(DIC/BF/PhC/Fluo/HE)拆行登记，并与spacr_lcs做图像哈希去重"),
    dict(id="ctc_fluo_sequences", src="CTC Fluorescence (MSC/GOWT1/HeLa)", status="候选公开库", url="https://celltrackingchallenge.net/2d-datasets/", lic="CTC / CC-BY",
         mod="Fluo_Cyto", target="全细胞(Whole-Cell)", morph="③ 细长/多突起", dens="稀疏 (<20/图)", scale="待测(下载后填)", cp="未训(True OOD)",
         desc="Fluo-C2DL-MSC (elongated), GOWT1 & HeLa time-lapse fluorescence", fmt="uint8/16 / 1ch", shape="多样分辨率", diam="",
         lbl="有实例Mask(需复核口径)", chk="待体检", role="跨数据集测试 (OOD_Test)", tier="不适用", avail="3序列GT帧 (~0.5–1GB)", raw_cells="", prog="待下载",
         note="Cellpose-SAM未直接纳入CTC荧光序列，适合作为Fluo_Cyto真OOD测试"),
    # 3. Fluorescence Nuclei
    dict(id="dsb2018_bbbc038", src="DSB 2018 (BBBC038v1)", status="候选公开库", url="https://www.kaggle.com/c/data-science-bowl-2018", lic="CC0 / BBBC",
         mod="Fluo_Nuclei", target="细胞核(Nuclei)", morph="① 规则圆/悬浮/酵母", dens="高密 (>100/图)", scale="中小 (25–60 px)", cp="已训(Seen)",
         desc="Multi-lab fluorescence + H&E + BF nuclei; cornerstone CC0 nuclei dataset", fmt="uint8/16 / multi", shape="多样分辨率", diam="",
         lbl="有实例Mask(需复核口径)", chk="待体检", role="训练子域 (Train)", tier="简单档(N1)", avail="670 训练图 (~60MB)", raw_cells=29000, prog="待下载",
         note="P0 Cellpose Nuclei核心基石；CC0完全无商用限制"),
    dict(id="cellpose_nuclei_pool", src="Cellpose nuclei (ISBI 2009 等补充核)", status="候选公开库", url="https://www.cellpose.org/dataset", lic="Public Research",
         mod="Fluo_Nuclei", target="细胞核(Nuclei)", morph="① 规则圆/悬浮/酵母", dens="高密 (>100/图)", scale="中小 (25–60 px)", cp="已训(Seen)",
         desc="Cellpose nuclei compilation (1,025 train + 111 test: DSB2018 + MoNuSeg + ISBI 2009 + extra Kaggle nuclei)", fmt="uint8/16 / multi", shape="多样分辨率", diam="",
         lbl="有实例Mask(需复核口径)", chk="待体检", role="训练子域 (Train)", tier="简单档(N1)", avail="1,025 训 + 111 测 (~0.1–0.2GB)", raw_cells="", prog="待下载",
         note="Cellpose核心核池(原库拼盘)；下载后务必与DSB2018及MoNuSeg做哈希去重，重点保留ISBI 2009等不重叠样本"),
    dict(id="bbbc039_nuclei", src="BBBC039 (U2OS Hoechst)", status="候选公开库", url="https://bbbc.broadinstitute.org/BBBC039", lic="CC0 / BBBC",
         mod="Fluo_Nuclei", target="细胞核(Nuclei)", morph="① 规则圆/悬浮/酵母", dens="高密 (>100/图)", scale="中小 (25–60 px)", cp="未训(True OOD)",
         desc="U2OS nuclei in chemical screen, Hoechst fluorescence", fmt="uint16 / 1ch", shape="(520, 696)", diam="",
         lbl="有实例Mask(需复核口径)", chk="待体检", role="跨数据集测试 (OOD_Test)", tier="不适用", avail="200 图 (78MB)", raw_cells="", prog="待下载",
         note="适合作为标准高内涵荧光核OOD测试集"),
    dict(id="dynamicnuclearnet", src="DynamicNuclearNet (DeepCell)", status="候选公开库", url="https://deepcell.org/", lic="Public Research",
         mod="Fluo_Nuclei", target="细胞核(Nuclei)", morph="④ 强聚团/高汇合度", dens="高密 (>100/图)", scale="待测(下载后填)", cp="未训(True OOD)",
         desc="Live-cell fluorescent nuclei time-lapse across multiple cell lines (mitosis/low SNR)", fmt="float32/uint16 / 1ch", shape="多样分辨率", diam="",
         lbl="有实例Mask(需复核口径)", chk="待体检", role="训练子域 (Train)", tier="复杂档(N2)", avail="核分割与追踪集 (~1–3GB)", raw_cells="", prog="待下载",
         note="补强活细胞荧光核在有丝分裂与密集接触时的切分能力"),
    # 4. Multiplex IF & Spatial Omics
    dict(id="tissuenet_deepcell", src="TissueNet (DeepCell)", status="候选公开库", url="https://deepcell.org/", lic="Public Research",
         mod="Multiplex_IF", target="全细胞(Whole-Cell)", morph="④ 强聚团/高汇合度", dens="高密 (>100/图)", scale="极小 (<25 px)", cp="已训(Seen)",
         desc="9 organs x 6 multiplex IF platforms (CODEX/MIBI/IMC/CyCIF); cell+nuclei masks", fmt="float32/uint16 / 2ch", shape="512x512", diam="",
         lbl="有实例Mask(需复核口径)", chk="待体检", role="训练子域 (Train)", tier="复杂档(N2)", avail="数千视野/6平台 (~2–5GB)", raw_cells=1000000, prog="待下载",
         note="P0 Cellpose3/Micro-SAM核心组织级多通道免疫荧光集；抽样时每平台1子域"),
    dict(id="cellbindb_stomics", src="CellBinDB (STOmics)", status="候选公开库", url="https://doi.org/10.5281/zenodo.14312044", lic="CC0 / BBBC",
         mod="Spatial_ssDNA", target="全细胞(Whole-Cell)", morph="④ 强聚团/高汇合度", dens="高密 (>100/图)", scale="极小 (<25 px)", cp="未训(True OOD)",
         desc="Spatial transcriptomics (ssDNA, DAPI, H&E, mIF) annotated tissue cells", fmt="uint8/16 / multi", shape="多样分辨率", diam="",
         lbl="有实例Mask(需复核口径)", chk="待体检", role="训练子域 (Train)", tier="复杂档(N2)", avail="1,044 标图 (Zenodo 286MB)", raw_cells=109083, prog="待下载",
         note="P0 空间组学王牌(CC0)；Zenodo标注包仅286MB(切勿去STOmics下6.3TB原始全库)，覆盖Cellpose-SAM未训的ssDNA模态"),
    # 5. Stained Histology & Cytology
    dict(id="pannuke_he", src="PanNuke", status="候选公开库", url="https://jgamper.github.io/PanNukeDataset/", lic="CC-BY-NC-SA",
         mod="Histology_HE", target="细胞核(Nuclei)", morph="④ 强聚团/高汇合度", dens="高密 (>100/图)", scale="中小 (25–60 px)", cp="已训(Seen)",
         desc="19 human cancer tissue types H&E histology nuclei", fmt="uint8 / 3ch RGB", shape="(224, 224, 3)", diam="",
         lbl="有实例Mask(需复核口径)", chk="待体检", role="训练子域 (Train)", tier="复杂档(N2)", avail="7,904 图块/19器官 (~2.1GB)", raw_cells=205000, prog="待下载",
         note="P0 病理H&E主力训练集；注意跨19个器官均衡抽块"),
    dict(id="nuinsseg_he", src="NuInsSeg", status="候选公开库", url="https://doi.org/10.5281/zenodo.10518968", lic="CC-BY / MIT",
         mod="Histology_HE", target="细胞核(Nuclei)", morph="④ 强聚团/高汇合度", dens="高密 (>100/图)", scale="中小 (25–60 px)", cp="未训(True OOD)",
         desc="31 human and mouse organs H&E histology nuclei (CC BY 4.0)", fmt="uint8 / 3ch RGB", shape="(512, 512, 3)", diam="",
         lbl="有实例Mask(需复核口径)", chk="待体检", role="跨数据集测试 (OOD_Test)", tier="不适用", avail="665 图块/31器官 (~1.6GB)", raw_cells=30698, prog="待下载",
         note="P0 Cellpose-SAM未训真OOD病理考场，覆盖31器官"),
    dict(id="monuseg_he", src="MoNuSeg", status="候选公开库", url="https://monuseg.grand-challenge.org/Data/", lic="CC-BY-NC-SA",
         mod="Histology_HE", target="细胞核(Nuclei)", morph="④ 强聚团/高汇合度", dens="高密 (>100/图)", scale="极小 (<25 px)", cp="已训(Seen)",
         desc="Multi-organ H&E densely packed touching nuclei (1000x1000)", fmt="uint8 / 3ch RGB", shape="(1000, 1000, 3)", diam="",
         lbl="有实例Mask(需复核口径)", chk="待体检", role="训练子域 (Train)", tier="复杂档(N2)", avail="30训+14测 (~0.15GB)", raw_cells=29000, prog="待下载",
         note="高密病理粘连切分标准集；注意从大图裁独立ROI训练"),
    dict(id="cryonuseg_he", src="CryoNuSeg", status="候选公开库", url="https://www.kaggle.com/datasets/ipateam/segmentation-of-nuclei-in-cryosectioned-he-images", lic="CC-BY / MIT",
         mod="Histology_HE", target="细胞核(Nuclei)", morph="④ 强聚团/高汇合度", dens="高密 (>100/图)", scale="中小 (25–60 px)", cp="未训(True OOD)",
         desc="10 human cryosectioned H&E organs (strong freezing artifacts)", fmt="uint8 / 3ch RGB", shape="(512, 512, 3)", diam="",
         lbl="有实例Mask(需复核口径)", chk="待体检", role="跨数据集测试 (OOD_Test)", tier="不适用", avail="30 图块/10器官 (~30MB)", raw_cells=8000, prog="待下载",
         note="Cellpose-SAM未训且专门评测冰冻切片抗伪影泛化"),
    dict(id="lizard_he", src="Lizard", status="候选公开库", url="HuggingFace / PathoCellBench", lic="CC-BY-NC-SA",
         mod="Histology_HE", target="细胞核(Nuclei)", morph="④ 强聚团/高汇合度", dens="高密 (>100/图)", scale="极小 (<25 px)", cp="部分重叠/待核查",
         desc="Large colon tissue H&E nuclei segmentation (~500k nuclei)", fmt="uint8 / 3ch RGB", shape="(256, 256, 3)", diam="",
         lbl="有实例Mask(需复核口径)", chk="待体检", role="备用/观察", tier="复杂档(N2)", avail="4,981 图块 (~3GB)", raw_cells=500000, prog="待下载",
         note="结肠单器官超大规模库；先用PanNuke+MoNuSeg，后续需要再抽少量加入"),
    dict(id="raabin_bccd_smear", src="Raabin-WBC / BCCD", status="候选公开库", url="https://www.kaggle.com/ / Raabin-WBC", lic="Public Research",
         mod="Cytology_Smear", target="全细胞(Whole-Cell)", morph="① 规则圆/悬浮/酵母", dens="稀疏 (<20/图)", scale="中大 (60–120 px)", cp="未训(True OOD)",
         desc="Stained peripheral blood smear brightfield (WBC + RBC)", fmt="uint8 / 3ch RGB", shape="多样分辨率", diam="",
         lbl="有实例Mask(需复核口径)", chk="待体检", role="训练子域 (Train)", tier="简单档(N1)", avail="涂片视野 (BCCD<50MB / Raabin~1–2GB)", raw_cells="", prog="待下载",
         note="填补染色细胞学涂片空白；Cellpose-SAM评估常测BCCD"),
    # 6. Specialized (Bacteria / Plant / EM)
    dict(id="omnipose_bacteria", src="Omnipose", status="候选公开库", url="https://github.com/MouseLand/omnipose", lic="GPLv3 / 开源",
         mod="Bacteria", target="细菌/微生物", morph="③ 细长/多突起", dens="高密 (>100/图)", scale="极小 (<25 px)", cp="已训(Seen)",
         desc="Elongated, curved & branching bacteria (PhC + Fluo)", fmt="uint8/16 / 1ch", shape="多样分辨率", diam="",
         lbl="有实例Mask(需复核口径)", chk="待体检", role="训练子域 (Train)", tier="复杂档(N2)", avail="~392+ 图 (~0.5–1.5GB)", raw_cells="", prog="待下载",
         note="P0 Cellpose3核心：补齐极端细长长宽比与微小尺度微生物"),
    dict(id="deepbacs_bacteria", src="DeepBacs", status="候选公开库", url="https://github.com/HenriquesLab/DeepBacs", lic="CC-BY / MIT",
         mod="Bacteria", target="细菌/微生物", morph="③ 细长/多突起", dens="高密 (>100/图)", scale="极小 (<25 px)", cp="已训(Seen)",
         desc="E. coli, S. aureus & B. subtilis (BF + Fluo + super-res)", fmt="uint8/16 / 1ch", shape="多样分辨率", diam="",
         lbl="有实例Mask(需复核口径)", chk="待体检", role="跨数据集测试 (OOD_Test)", tier="不适用", avail="分菌种2D子包 (~0.75GB)", raw_cells="", prog="待下载",
         note="可作为微生物独立测试或补充菌种训练集"),
    dict(id="plantseg_root_2d", src="PlantSeg (Root/Ovule)", status="候选公开库", url="https://github.com/SNZLab/PlantSeg", lic="MIT",
         mod="Plant_Confocal", target="植物细胞", morph="④ 强聚团/高汇合度", dens="高密 (>100/图)", scale="中小 (25–60 px)", cp="未训(True OOD)",
         desc="Confocal plant root/ovule cell walls (polygonal packed tissues; 2D slices)", fmt="uint16 / 2D切面", shape="多样分辨率", diam="",
         lbl="有实例Mask(需复核口径)", chk="待体检", role="训练子域 (Train)", tier="复杂档(N2)", avail="3D胚珠/侧根体积 (~1–2GB, 抽2D)", raw_cells="", prog="待下载",
         note="Micro-SAM核心集；Cellpose-SAM未重点训植物细胞壁，补齐紧密多边形形态"),
    dict(id="mitoem_cem_em", src="MitoEM / CEM-MitoLab", status="候选公开库", url="https://mitoem.grand-challenge.org/", lic="Public Research",
         mod="EM", target="电镜细胞器", morph="④ 强聚团/高汇合度", dens="高密 (>100/图)", scale="中小 (25–60 px)", cp="未训(True OOD)",
         desc="Volume EM mitochondria & ultrastructure instance masks (2D slices)", fmt="uint8 / 1ch", shape="多样分辨率", diam="",
         lbl="有实例Mask(需复核口径)", chk="待体检", role="备用/观察", tier="复杂档(N2)", avail="大规模3D电镜 (~258GB全库, 仅作备用)", raw_cells="", prog="待下载",
         note="先放备用：仅当明确决定模型同时支持电镜细胞器(Micro-SAM定位)时启用训练"),
]


def density_bin(objs_mean: float) -> str:
    if objs_mean < 20.0:
        return "稀疏 (<20/图)"
    if objs_mean <= 100.0:
        return "中等 (20–100/图)"
    return "高密 (>100/图)"


def scale_bin(diam_px: float) -> str:
    if diam_px < 25.0:
        return "极小 (<25 px)"
    if diam_px <= 60.0:
        return "中小 (25–60 px)"
    if diam_px <= 120.0:
        return "中大 (60–120 px)"
    return "大型 (>120 px)"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sp = pd.read_csv(SPACR_ROOT / "splits.csv")
    man = pd.read_csv(SPACR_ROOT / "manifest.csv")
    df = sp.merge(
        man[["name", "image_shape", "dtype", "channels", "median_diameter_px"]],
        on="name",
        how="left",
    )
    df["subdomain"] = df.apply(
        lambda r: f"livecell_{r['group'].split('_')[0]}" if r["source"] == "livecell_phase" else r["source"],
        axis=1,
    )
    grouped = {k: g for k, g in df.groupby("subdomain")}
    assert set(grouped) == set(SPACR_META)

    records = []
    # 1. Existing 21 spacr_lcs rows
    for sd, meta in SPACR_META.items():
        (mod, target, morph, cp_seen, desc, role, tier, prog, lic, url, note) = meta
        g = grouped[sd]
        objs_mean = float(g["n_objects"].mean())
        diam_med = float(g["median_diameter_px"].median())
        shape_str = str(g["image_shape"].value_counts().index[0])
        fmt = f"{g['dtype'].iloc[0]} / {int(g['channels'].iloc[0])}ch"
        avail_info = f"{len(g)} 图 / {int(g['group'].nunique())} 组"
        raw_cells = int(g["n_objects"].sum())

        t_cells, t_rois, done_cells = ("", "", "")
        if role == "训练子域 (Train)" and tier in DEFAULT_QUOTA:
            c_val, r_val = DEFAULT_QUOTA[tier]
            t_cells, t_rois, done_cells = int(c_val), r_val, 0

        records.append({
            "子域ID": sd,
            "数据集来源名称": str(g["source"].iloc[0]),
            "来源状态": "现有基准(spacr_lcs)",
            "获取链接 / DOI": url,
            "开源协议": lic,
            "成像大类": MODALITY_GROUP[mod],
            "成像模态": mod,
            "分割目标": target,
            "典型细胞形态": morph,
            "细胞密度档": density_bin(objs_mean),
            "像素尺度档": scale_bin(diam_med),
            "Cellpose-SAM是否已训": cp_seen,
            "细胞类型 / 形态说明": desc,
            "格式与位深": fmt,
            "原生分辨率": shape_str,
            "中位直径(px)": round(diam_med, 1),
            "原始标签情况": "有实例Mask(需复核口径)",
            "3项体检结果": "未通过 (尺度/画质不符)" if role == "排除" else "通过",
            "数据角色": role,
            "难度档": tier,
            "可用视野/采集组": avail_info,
            "原始可用细胞数": raw_cells,
            "目标标注细胞数(自动)": t_cells,
            "占本模态目标比(%)": "",
            "已完成标注细胞数": done_cells,
            "最少视野/ROI数(建议)": t_rois,
            "当前进度": prog,
            "负责人 / 备注": note,
        })

    # 2. Newly added 24 public/lab candidate rows
    for c in CANDIDATE_ROWS:
        role = c["role"]
        tier = c["tier"]
        t_cells, t_rois, done_cells = ("", "", "")
        if role == "训练子域 (Train)" and tier in DEFAULT_QUOTA:
            c_val, r_val = DEFAULT_QUOTA[tier]
            t_cells, t_rois, done_cells = int(c_val), r_val, 0

        records.append({
            "子域ID": c["id"],
            "数据集来源名称": c["src"],
            "来源状态": c["status"],
            "获取链接 / DOI": c["url"],
            "开源协议": c["lic"],
            "成像大类": MODALITY_GROUP[c["mod"]],
            "成像模态": c["mod"],
            "分割目标": c["target"],
            "典型细胞形态": c["morph"],
            "细胞密度档": c["dens"],
            "像素尺度档": c["scale"],
            "Cellpose-SAM是否已训": c["cp"],
            "细胞类型 / 形态说明": c["desc"],
            "格式与位深": c["fmt"],
            "原生分辨率": c["shape"],
            "中位直径(px)": c["diam"],
            "原始标签情况": c["lbl"],
            "3项体检结果": c["chk"],
            "数据角色": role,
            "难度档": tier,
            "可用视野/采集组": c["avail"],
            "原始可用细胞数": c["raw_cells"],
            "目标标注细胞数(自动)": t_cells,
            "占本模态目标比(%)": "",
            "已完成标注细胞数": done_cells,
            "最少视野/ROI数(建议)": t_rois,
            "当前进度": c["prog"],
            "负责人 / 备注": c["note"],
        })

    # Compute exact per-modality target share for CSV mirror
    mod_totals = {}
    for rec in records:
        if isinstance(rec["目标标注细胞数(自动)"], int):
            m = rec["成像模态"]
            mod_totals[m] = mod_totals.get(m, 0) + rec["目标标注细胞数(自动)"]
    for rec in records:
        tc = rec["目标标注细胞数(自动)"]
        m = rec["成像模态"]
        if isinstance(tc, int) and mod_totals.get(m, 0) > 0:
            rec["占本模态目标比(%)"] = f"{100.0 * tc / mod_totals[m]:.1f}%"

    json_path = OUT_DIR / "baseline_rows.json"
    json_path.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf8")

    csv_path = OUT_DIR / "multimodal_dataset_registry.csv"
    headers = list(records[0].keys())
    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=headers)
        w.writeheader()
        w.writerows(records)

    print(f"Wrote {len(records)} rows ({len(headers)} cols) to {csv_path} and {json_path}")


if __name__ == "__main__":
    main()
