# cellpofighter 项目交接与上下文恢复手册 (HANDOFF)

> 最后整理时间：2026-12-14  
> **本地 Windows 全面接手请优先阅读最新迁移手册 [`LOCAL_MIGRATION_HANDOFF.md`](./LOCAL_MIGRATION_HANDOFF.md)**（包含 2026-12-14 最新下载/体检工具链、Cellpose-SAM 训练集核对纠偏与 Phase 1–5 完整路线图）。本文件保留初始背景、Step-1 协议细节与早期决策记录。

---

## 一、项目总目标与最新定位

- **终极目标**：基于 **RF-DETR-Seg Large** 开发一款**全模态通用生物显微细胞实例分割模型**（覆盖无标记成像 + 荧光 + 空间组学 + 病理 H&E + 涂片 + 细菌 + 植物细胞壁），整体能力直接对标 **Cellpose3 (`cyto3`) / Cellpose-SAM**。
- **核心思路（区别于盲目堆全量数据）**：
  1. 先用代表性无标记数据集跑通 **「单子域最少细胞数学习曲线」**，定量找出**简单形态 (`N1`)** 与 **复杂形态 (`N2`)** 各自需要多少个最小标注细胞数与独立视野/ROI 数；
  2. 再建立 **「16 模态缺口覆盖矩阵」**，优先补充空白模态与稀缺来源，对多平台/多细胞系混装大库拆分为同质子域，每子域按配额抽样 + 复用原库实例 mask + 快速目检统一边界口径；
  3. 训练时采用 **模态与子域均衡在线采样**（防止 `TissueNet`、`LIVECell`、`PanNuke` 等超大库淹没稀缺模态），最终在共同基准和 **Cellpose-SAM 从未见过的真 OOD 域**（如自采 `Lab MesoQPI`、`Deep-QPI`、`Biophase ODT`、`CellBinDB ssDNA`、`NuInsSeg`、`CryoNuSeg`、`CTC` 等）上做公平对比与超越。

---

## 二、当前正在推进的两条并行主线

### 主线 A：Step-1 学习曲线 v4（504 px，已交付 Chaojie 在学校集群训练）

- **状态**：已打包并交付给同事 **Chaojie** 在高校 A100 集群执行，等待回传 `outputs/report/` 结果。
- **协议标识**：`learning_curve/manifests/protocol.json`（`version: 4`, `protocol_hash`: `dc7f7ccff4beb521b9ffeb1bd4dfffc47d8aee93815659d2233ebe2495346515`，对应 `spacr_lcs` 固定版本 `1795a901f965202011a72c107fcd40e192c60a45`）。
- **关键参数与设计**：
  - 模型与输入：**RF-DETR-Seg Large**（COCO 预训练，每组独立从头初始化），`TILE = 504`，`TILE_OVERLAP = 252`，`D_MIN = 30 .. D_MAX = 240`，`lr = 1e-4`，`lr_encoder = 1.5e-4`，`100 epochs`，`800 samples/epoch`，`effective_batch = 16`。
  - **10 个同质训练子域 × 6 个倍增梯度（`25, 50, 100, 200, 400, 800` 细胞/子域，严格嵌套整图采样）**：
    - `BF` (3)：`yeaz_brightfield`、`revvity_brightfield`、`yeast_microstructures_brightfield`
    - `DIC` (1)：`bbbc030_dic`（36 张图 / 489 细胞封顶）
    - `PhC` (5)：`yeaz_phase`、`deepsea_phase`、`livecell_A172`、`livecell_BV2`、`livecell_SKOV3`
    - `QPI` (1)：`qpi_phase_adherent`
    - 训练规模：`25` 水平共 25 图 / 392 细胞 → `800` 水平共 415 图 / 7,825 细胞。
  - **在线采样配权**：4 个模态严格等权（各 200/800），模态内按子域均分。
  - **全留出跨数据集 OOD 测试（5 源 / 213 视野 / 1,980 细胞）**：`ctc_bf_hsc_brightfield`、`ctc_bf_musc_brightfield`、`ctc_dic_hela`、`ctc_phc_psc`、`ctc_phc_u373`，全程不进训练与调阈，在 `dev` 后使用冻结的 `dev` 最优阈值自动评测（`group=cross_test`）。`bbbc009_dic`（中位直径 ~4.3 px）因尺度失配已排除。
- **为什么会有 v4（前序 Round-0 264 px 教训）**：见 [`experiments/20261126_264px_learning_curve/ANALYSIS.md`](./experiments/20261126_264px_learning_curve/ANALYSIS.md)。简而言之，上一轮 264 px 实验中 8 源宏平均 F1@0.5 在 500 细胞见顶（`0.8049`），但 `livecell_phase` 坍塌（`0.079 → 0.210`），原因是 `TILE` 缩到 `264` 却没改 `D_MIN..D_MAX`、以及 `spacr_lcs` 中 `livecell_phase` 的 train/valid 本身是跨细胞系划分。

---

### 主线 B：全模态数据集收集与缺口覆盖矩阵（`dataset_curation/`）

- **总表位置**：[`dataset_curation/全模态细胞分割数据集收集与子域配额登记表.xlsx`](./dataset_curation/全模态细胞分割数据集收集与子域配额登记表.xlsx)（及 CSV 镜像 `multimodal_dataset_registry.csv`）。
- **当前规模**：共登记 **46 行** 数据源/子域（覆盖 **16 个成像模态**）：
  - 原 `spacr_lcs` 基准 **21 行**（10 Train + 8 OOD_Test + 2 备用 `livecell_BT474/SkBr3` + 1 排除 `bbbc009_dic`）
  - 新增候选公开库与实验室基准 **25 行**（16 Train + 7 OOD_Test + 2 备用 `Lizard` / `MitoEM`）
  - 合计：**26 个训练子域**（当前占位配额 `N1=100, N2=300`，计划标注总计 6,200 细胞）+ **15 个 OOD 跨源测试集**（含 **11 个 Cellpose-SAM 未训真 OOD**）。
  - *注*：Excel 第 4 页 `C5`/`C6` 单元格为黄色可编辑配额控制台；一旦主线 A 学习曲线结果出炉，只需修改 `C5`（N1）与 `C6`（N2），全表配额与模态占比会自动重算。

#### 与 Cellpose3 / Cellpose-SAM 的对比及关键实战决策（已调研确认）

1. **下载总预算与避坑指南**：
   - 24 个待下载公开库（含 22 个核心激活集 + 2 个备用）：
     - **核心精简版（推荐，只下标注子集）**：约 **~18–27 GB** 压缩包；
     - **核心完整原包版**：约 **~38–48 GB**；
   - **关键避坑点**：
     - **`CellBinDB`**：Zenodo 标注整理包 `CellBinDB.zip`（1,044 张标图）仅 **286 MB**，切勿去 STOmics 官网下载 6.3 TB 外部全库；
     - **`Deep-QPI`**：只下 `labelled.zip`（**864 MB**），`unlabelled.zip`（2.4 GB）非必需；
     - **`NeurIPS 2022 CellSeg`**：完整压缩包约 **21 GB**（大半是 1,700 张无标注图），解包时只提取 1,000+ 张有标注图并按 BF/DIC/PhC/Fluo/HE 拆行登记；
     - **`MitoEM`**：全库约 **258 GB**（3D 电镜），已标记为「备用/观察」，现阶段暂不下载；
     - **`Raabin-WBC / BCCD`**：以像素级掩膜完善的 `Raabin-WBC` 为主（`BCCD` 原版主要是检测框）；
     - **`CTC Fluorescence`**：抽样只取 `GT` 金标准帧，不用 `ST` 或纯 `TRA` 帧。
2. **与 Cellpose 官方训练集的对齐结论**：
   - 我们的清单已**超集覆盖** Cellpose3 / Cellpose-SAM 的 9 大核心库，并在 **QPI、ODT、空间转录组 ssDNA、植物细胞壁、真 OOD 病理（NuInsSeg / CryoNuSeg）** 上更广；
   - **Cellpose `cyto` 官网公开包（608 张，~360 MB）**：公开可下；但因为我们的底座模型 **RF-DETR 已经过 COCO 预训练**，建议**剔除其中 ~100 张鹅卵石/水果等非生物重复物体图**，只留生物显微图拆子域；
   - **Cellpose `cyto2`（~256 张用户投稿疑难图）**：官方未完整公开打包，由我们新纳入的 `NeurIPS 2022`、`EVICAN`、`Deep-QPI`、`Biophase ODT`、`CellBinDB`、`PlantSeg`、`Raabin-WBC` 弥补多实验室真实样式多样性；
   - **Cellpose `nuclei`（1,025 训 + 111 测，~0.1–0.2 GB）**：本质是 `DSB 2018 + MoNuSeg + ISBI 2009 + extra Kaggle` 拼盘，已正式加入登记表（`cellpose_nuclei_pool`），**入库时必须与 `DSB 2018`、`MoNuSeg` 做图像哈希去重**，重点保留 `ISBI 2009` 等不重叠样本。
3. **复用公开标注 + 抽样目检修边工作流**：
   - Cellpose3 / Cellpose-SAM 对外部大库（`TissueNet`、`LIVECell`、`Omnipose`、`NeurIPS` 等）均**直接复用原库实例 mask**（配以清洗、尺度归一化与重点源加权采样）；
   - 我们对多子域大库不需要从零手标：每子域只抽取 `N1`/`N2` 细胞配额（约 5–15 张视野/ROI），以原库 mask 为底稿做快速目检、过滤碎渣/坏图并统一边缘残缺(>20%标)与粘连拆分口径即可。

---

## 三、远程新会话接手后的立即待办 (Next Steps)

1. **第一步：拉取集群返回的 v4 (504 px) 学习曲线结果**
   - 检查 Chaojie 跑完的 `outputs/report/learning_curve_runs.csv`、`learning_curve_sources.csv` 与 `cross_test`（5 个 CTC 外推测试集）结果；
   - 验证 `livecell_A172 / BV2 / SKOV3` 与小细胞 `ctc_phc_psc` 在恢复 504 px 后是否恢复正常，确定 **`N1`（简单档）与 `N2`（复杂档）的最少目标细胞数**；
   - 在 `dataset_curation/全模态细胞分割数据集收集与子域配额登记表.xlsx` 第 4 页修改 `C5`/`C6` 正式锁定配额（修改后如需同步脚本与 CSV，可编辑 `build_curation_template.py` 并重新运行 `build_curation_template.py` → `make_spec.py` → `build_workbook.ps1`）。
2. **第二步：在远程工作机/服务器上准备底层数据与权重**
   - 重新获取 `spacr_lcs`（revision `1795a901f965202011a72c107fcd40e192c60a45`）；
   - 下载 `rf-detr-seg-large.pt`（见 `learning_curve/pretrained/provenance.json`）；
   - 按 P0 → P1 优先级分批下载 22 个核心待下公开库（先拿标注子集，约 18–27 GB）。
3. **第三步：建库流水线（体检 → 拆子域 → 去重 → 配额抽样 → 统一格式）**
   - 对 `NeurIPS 2022`、`EVICAN`、`TissueNet`、`Deep-QPI`、`Cellpose 608` 按真实模态/平台/细胞系拆分同质子域，更新 `1_子域登记表` 中的「像素尺度档」与「原始可用细胞数」，消除 `2_缺口覆盖矩阵` 的红格；
   - 对 `Cellpose nuclei` / `Cellpose 608` / `NeurIPS 2022` 与已有库执行感知哈希/MD5 去重；
   - 导出统一 COCO/实例分割格式训练池，按模态与子域均衡策略训练全模态 RF-DETR-Seg Large，并在 `Cellpose-SAM` 共同域 + 11 个真 OOD 域（含自采 `Lab MesoQPI`）上开展对比评测。

---

## 四、本地独立保留但未放入本仓库的资产提示

- `F:\2026_MesoQPI\autostainer\` 与 `F:\2026_MesoQPI\weekreport\`（硬件结构设计与周报）仍保留在原主机本地；
- `F:\2026_MesoQPI\image\保留成果索引_20261125.txt` 指向的历史自采图像、人工标注与早期 QPI/YOLO/ResNet 成果仍保留在原主机本地，不参与本次迁移删除。
