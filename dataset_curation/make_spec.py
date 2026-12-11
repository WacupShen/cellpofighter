"""Generate complete UTF-8 JSON spec for 16-modality Excel workbook construction."""

from __future__ import annotations

import json
from pathlib import Path

OUT_DIR = Path(r"F:\2026_MesoQPI\image\dataset_curation")


def main() -> None:
    baseline_rows = json.loads((OUT_DIR / "baseline_rows.json").read_text(encoding="utf8"))

    headers = list(baseline_rows[0].keys())
    assert len(headers) == 28, f"Expected 28 columns, got {len(headers)}"
    col_widths = [
        26,  # A: 子域ID
        28,  # B: 数据集来源名称
        17,  # C: 来源状态
        32,  # D: 获取链接 / DOI
        15,  # E: 开源协议
        22,  # F: 成像大类
        19,  # G: 成像模态
        18,  # H: 分割目标
        18,  # I: 典型细胞形态
        16,  # J: 细胞密度档
        15,  # K: 像素尺度档
        18,  # L: Cellpose-SAM是否已训
        34,  # M: 细胞类型 / 形态说明
        15,  # N: 格式与位深
        16,  # O: 原生分辨率
        12,  # P: 中位直径(px)
        18,  # Q: 原始标签情况
        14,  # R: 3项体检结果
        20,  # S: 数据角色
        13,  # T: 难度档
        18,  # U: 可用视野/采集组
        15,  # V: 原始可用细胞数
        15,  # W: 目标标注细胞数(自动)
        15,  # X: 占本模态目标比(%)
        15,  # Y: 已完成标注细胞数
        17,  # Z: 最少视野/ROI数(建议)
        16,  # AA: 当前进度
        36,  # AB: 负责人 / 备注
    ]

    modalities = [
        "BF",
        "DIC",
        "PhC",
        "QPI",
        "ODT/Holotomography",
        "Darkfield",
        "Other_LabelFree",
        "Fluo_Cyto",
        "Fluo_Nuclei",
        "Multiplex_IF",
        "Spatial_ssDNA",
        "Histology_HE",
        "Cytology_Smear",
        "Bacteria",
        "Plant_Confocal",
        "EM",
    ]
    targets = ["全细胞(Whole-Cell)", "细胞核(Nuclei)", "细菌/微生物", "植物细胞", "电镜细胞器"]
    morphologies = ["① 规则圆/悬浮/酵母", "② 铺展上皮贴壁", "③ 细长/多突起", "④ 强聚团/高汇合度"]
    densities = ["稀疏 (<20/图)", "中等 (20–100/图)", "高密 (>100/图)"]
    scales = ["极小 (<25 px)", "中小 (25–60 px)", "中大 (60–120 px)", "大型 (>120 px)", "待测(下载后填)"]

    dropdowns = [
        {"col_letter": "C", "title": "来源状态", "items": ["现有基准(spacr_lcs)", "候选公开库", "实验室自采", "待下载"]},
        {"col_letter": "E", "title": "开源协议", "items": ["CC0 / BBBC", "CC-BY / MIT", "CC-BY-NC", "CC-BY-NC-SA", "CC-BY-NC-ND", "CTC / CC-BY", "GPLv3 / 开源", "Public Research", "Internal / Lab", "待确认"]},
        {"col_letter": "F", "title": "成像大类", "items": ["无标记(Label-Free)", "荧光/空间(Fluorescence)", "病理/涂片(Stained BF)", "特殊/电镜(Specialized)"]},
        {"col_letter": "G", "title": "成像模态", "items": modalities},
        {"col_letter": "H", "title": "分割目标", "items": targets},
        {"col_letter": "I", "title": "典型细胞形态", "items": morphologies},
        {"col_letter": "J", "title": "细胞密度档", "items": densities},
        {"col_letter": "K", "title": "像素尺度档", "items": scales},
        {"col_letter": "L", "title": "Cellpose-SAM是否已训", "items": ["已训(Seen)", "未训(True OOD)", "部分重叠/待核查"]},
        {"col_letter": "Q", "title": "原始标签情况", "items": ["无标签(仅原图)", "有实例Mask(需复核口径)", "仅语义/点框(需重标)", "已按统一规范重标"]},
        {"col_letter": "R", "title": "3项体检结果", "items": ["通过", "待体检", "未通过 (尺度/画质不符)"]},
        {"col_letter": "S", "title": "数据角色", "items": ["训练子域 (Train)", "跨数据集测试 (OOD_Test)", "备用/观察", "排除"]},
        {"col_letter": "T", "title": "难度档", "items": ["简单档(N1)", "复杂档(N2)", "不适用"]},
        {"col_letter": "AA", "title": "当前进度", "items": ["已入库 (基准池)", "待下载", "已下载/待体检", "待抽样裁ROI", "已出预标注(待精修)", "人工精修完成(待质检)", "已质检入库", "不启用/已排除"]},
    ]

    sop_rows = [
        ["1. 按视觉子域与目标拆解", "多细胞系/多平台/多模态集（如 NeurIPS 2022、TissueNet、EVICAN）入库后必须拆成同质子域；全细胞(Whole-Cell)与细胞核(Nuclei)明确标记「分割目标」列，避免混合混淆。"],
        ["2. 跨视野/跨批次 + 完整ROI", "稀疏图选 5–15 张不同批次；单图 >150 细胞的高密图从 8–15 张视野各裁 1 个 ROI 块，入选块内 100% 细胞必须标完，禁止单图包场或漏标负样本。"],
        ["3. 三项体检与跨库去重", "仅收无损/低损图，拒收水印比例尺与模糊废片；对 Cellpose/NeurIPS/CellBinDB 等聚合库务必核对图像哈希与原始 DOI，杜绝与 spacr_lcs 重复入库。"],
        ["4. 统一人工精修口径", "边缘截断细胞可见 >20% 即标；分裂期见明显分裂沟拆为 2 实例；粘连细胞严格独立 ID；用 Cellpose-SAM/RF 预标 + napari 精修，并抽检 10% 叠图质检。"],
        ["5. 公平对标 Cellpose-SAM", "利用 L 列标注「已训(Seen) / 未训(True OOD)」：评测时分别汇报共同域(看精度+速度)与双方均未训过的真OOD域(MesoQPI/Deep-QPI/NuInsSeg/CryoNuSeg/CellBinDB/CTC等)。"],
        ["6. 在线采样防偏科", "联合训练时先按「成像大类」及「16模态」均衡配权，再参考第 3 页「占本模态目标比(%)」避免单一来源占比 >50% 造成假均衡。"],
    ]

    channel_rows = [
        ["Cellpose / Omnipose 官方数据", "cellpose.org / github.com/MouseLand", "Fluo_Cyto / Bacteria / Fluo_Nuclei", "Cellpose3 & Cellpose-SAM 核心基本盘，含极大形态多样性"],
        ["DeepCell (TissueNet / DynamicNuclear)", "https://deepcell.org/", "Multiplex_IF / Fluo_Nuclei", "建议按 6 大多重免疫荧光平台拆子域；组织细胞超过 100 万个"],
        ["NeurIPS 2022 CellSeg", "https://doi.org/10.5281/zenodo.10719375", "Fluo_Cyto / BF / PhC / DIC / H&E", "40+ 实验室多模态集合，下载后务必按具体模态拆行并去重"],
        ["CellBinDB (STOmics)", "https://doi.org/10.5281/zenodo.14312044", "Spatial_ssDNA / Multiplex_IF / H&E", "CC0 公有领域，直接补齐空间转录组 ssDNA 模态（仅下载标注子集）"],
        ["Deep-QPI & Biophase ODT (Zenodo)", "https://zenodo.org/", "QPI / ODT/Holotomography", "强力补齐无标记定量相位与 3D 折射率层析空白格"],
        ["EVICAN (Edmond MPG)", "https://edmond.mpdl.mpg.de/", "BF / PhC (30种贴壁细胞系)", "CC BY 4.0，补齐非酵母哺乳动物贴壁 BF/PhC 与核双标"],
        ["PanNuke / NuInsSeg / MoNuSeg / CryoNuSeg", "Zenodo / Kaggle / Grand Challenge", "Histology_HE (全器官/冰冻切片)", "PanNuke+MoNuSeg 作训练集，NuInsSeg(31器官)+CryoNuSeg 作真OOD考场"],
        ["BioImage Archive / IDR / Broad BBBC", "ebi.ac.uk / idr.openmicroscopy.org / BBBC", "全模态原始图 / DSB2018 / BBBC039", "不限是否有标签，直接搜原始无标记/荧光原图按 N1/N2 配额精修"],
    ]

    spec = {
        "headers": headers,
        "col_widths": col_widths,
        "baseline_rows": baseline_rows,
        "max_data_row": 200,
        "dropdowns": dropdowns,
        "modalities": modalities,
        "targets": targets,
        "morphologies": morphologies,
        "densities": densities,
        "scales": scales,
        "sop_rows": sop_rows,
        "channel_rows": channel_rows,
    }
    spec_path = OUT_DIR / "template_spec.json"
    spec_path.write_text(json.dumps(spec, ensure_ascii=False, indent=2), encoding="utf8")
    print("Wrote", spec_path)


if __name__ == "__main__":
    main()
