# cellpofighter 本地全面接手与迁移手册（LOCAL_MIGRATION_HANDOFF）

> **整理日期**：2026-12-14  
> **适用对象**：本地 Windows 主机上的新 AI 会话（全面接替此前云端主会话，直接在本地统筹代码、数据下载、3 项体检、Excel 配额表更新、建库流水线与集群打包）  
> **历史上下文**：完整早期背景与 264 px 诊断仍保留在 [`HANDOFF.md`](./HANDOFF.md) 与 [`experiments/20261126_264px_learning_curve/ANALYSIS.md`](./experiments/20261126_264px_learning_curve/ANALYSIS.md)。

---

## 一、项目核心定位与差异化目标

- **终极目标**：基于 **RF-DETR-Seg Large**（COCO 预训练）开发全模态通用生物显微细胞实例分割模型，覆盖 **无标记成像（BF / DIC / PhC / QPI / ODT / Darkfield）+ 荧光（Cyto / Nuclei / Multiplex IF）+ 空间转录组（ssDNA）+ 病理与涂片（H&E / Blood Smear / 可选 IHC）+ 细菌 + 植物细胞壁**，全面对标 **Cellpose3 (`cyto3`) / Cellpose-SAM**。
- **核心方法论（区别于 Cellpose-SAM 的 2.28 万图 / 334 万 ROI 全量猛灌）**：
  1. **定量最小配额**：先通过 Step-1 学习曲线（v4, 504 px）测出简单形态（`N1`）与复杂形态（`N2`）的边际饱和细胞数；
  2. **同质子域拆解 + 严格均衡采样**：把混装大库拆为同质子域，每子域按配额抽样 + 复用原库实例 mask + 快速目检统一边界口径，训练时按模态/子域严格均衡在线采样；
  3. **架构与速度优势**：端到端 DETR 实例分割无需 Cellpose 的梯度流场迭代追踪，在共同域追求精度与速度双优，在 Cellpose-SAM 从未见过的真 OOD 模态/设备上实现反超。

---

## 二、截至 2026-12-14 的最新进展与仓库资产

### 1. 主线 A：Step-1 学习曲线 v4（504 px，等待集群回传）
- **当前状态**：协议已冻结（`learning_curve/manifests/protocol.json`，`version: 4`，`protocol_hash: dc7f7ccff4beb521b9ffeb1bd4dfffc47d8aee93815659d2233ebe2495346515`），离线包已交付同事 **Chaojie** 在高校 A100 集群执行，**等待回传 `outputs/report/`**。
- **关键设置**：`crop=504`、`overlap=252`、`D_MIN=30..D_MAX=240`、`lr=1e-4`、`lr_encoder=1.5e-4`、`100 epochs`、`800 samples/epoch`、`effective_batch=16`；10 个同质子域 × 6 档严格嵌套整图采样（`25, 50, 100, 200, 400, 800` 细胞/子域）+ 5 个全留出 CTC 跨源测试集（`group=cross_test`，213 视野 / 1,980 细胞）。
- **前序 264 px 教训**（见 `experiments/20261126_264px_learning_curve/ANALYSIS.md`）：8 源宏平均 F1@0.5 在 500 细胞见顶（`0.8049`），简单酵母在 100 细胞即饱和，但 `livecell_phase` 因裁剪缩至 264 px 未改直径范围且 valid 为跨细胞系划分而坍塌，v4 已全面修复。

### 2. 主线 B：全模态数据下载与体检工具链（已完成并实测）
云端已完成全部公开数据源直链核验并推送至 `main`（提交 `8c6f21e`），新增以下工具：
- **`dataset_curation/dataset_sources.json`**：27 个条目的完整核验清单（`base` 2 项 + `p0` 10 项 + `p1` 12 项 + `backup` 2 项 + `local` 1 项），全部直链均已实测连通并附 MD5/SHA-256：
  - **19 项全自动直下（~27.04 GB）**：
    - 基础底座：`rf-detr-seg-large.pt`（145 MB，SHA-256 校验）、`spacr_lcs`（HuggingFace `einarolafsson/live-cell-segmentation-dataset`，固定 revision `1795a901f965202011a72c107fcd40e192c60a45`，5.34 GB）；
    - P0 自动（8 项）：`Deep-QPI`（仅 `labelled.zip` 864 MB）、`Biophase ODT`（4 个 `.mat` 3.29 GB）、`EVICAN`（Edmond MPG 2.94 GB，跳过 `BGblurred`）、`DSB 2018`（StarDist GitHub 免登录 27 MB）、`CellBinDB`（Zenodo 286 MB，避开 6.3 TB STOmics）、`PanNuke`（Warwick fold 1–3，2.08 GB）、`NuInsSeg`（Zenodo 1.63 GB）、`Omnipose`（OSF API 递归拉取 `bact_phase` + `bact_fluor`）；
    - P1 自动（9 项）：`Usiigaci`（GitHub）、`Darkfield`（GitHub 免 Kaggle 镜像）、`NeurIPS 2022`（**Zenodo 精准仅下有标注 3 包 5.57 GB，已跳过 15.8 GB 无标图**）、`CTC Fluorescence`（MSC/GOWT1/HeLa）、`BBBC039`（Broad 直链）、`MoNuSeg`（HF `RationAI/MoNuSeg` 免登录）、`Raabin-WBC`（`dl.raabindata.com` 目录抓取，超时自动降级手动提示）、`DeepBacs`（Zenodo 4 菌种包）、`PlantSeg`（OSF API 递归拉取 Ovules & LRP `.h5`）。
  - **5 项需浏览器同意条款/账号门户（~5.05 GB）**：`cellpose_cyto_all`、`cellpose_nuclei_pool`（`cellpose.org/dataset` 同意 HHMI 条款）、`tissuenet_deepcell`、`dynamicnuclearnet`（`datasets.deepcell.org/data` 免费登录）、`cryonuseg_he`（若本机有 `kaggle.json` 可自动下，否则手动下 30 MB）。
  - **已自动跳过**：`Lizard`（3 GB 备用）、`MitoEM`（258 GB 备用）、所有无标注大包与非数据模型包。
- **`dataset_curation/download_datasets.py`** & **`download_to_C_RF_data.bat`**：Windows 友好断点续传下载器（零依赖即可跑，Zenodo 自定义 UA 防 403，Windows 长路径安全解压，自动生成 `C:\RF_data\MANUAL_DOWNLOADS.md` 与 `reports/download_status.csv`）。
- **`dataset_curation/inspect_datasets.py`**：自动化 **3 项体检**（格式/位深/分辨率、实例掩膜 vs 二值掩膜检查、中位等效直径及尺度/密度分档）+ **跨库 MD5/dHash 感知哈希去重**，输出 `reports/inspection_summary.csv`、`inspection_summary.json`、`duplicates_report.csv`。
- **`dataset_curation/README_DOWNLOAD.md`**：本机 `C:\RF_data` 目录规范与命令行手册。

### 3. 重要调研纠偏与战略备忘（本地更新登记表时必须同步）
1. **Cellpose-SAM (2025) 训练集精确核对纠偏**：
   - 根据 Cellpose-SAM（bioRxiv 2025.05）论文，其 22,826 张训练集已纳入 **`NuInsSeg`、`CryoNuSeg`、`PanNuke`、`MoNuSeg`、`BCCD`、`YeaZ`、`DeepBacs`**（这些仅对旧版 Cellpose3 `cyto3` 是 OOD）。
   - **待修正项**：更新 `dataset_curation/multimodal_dataset_registry.csv`、`build_curation_template.py` 及 `.xlsx` 时，需将 `nuinsseg_he`、`cryonuseg_he` 的 `Cellpose-SAM是否已训` 由 `未训(True OOD)` 修正为 `已训(Seen)`。
   - **Cellpose-SAM 真正未训过的核心真 OOD 反超考场**：`Lab MesoQPI`（自采）、`Deep-QPI`、`Biophase ODT`、`CellBinDB (ssDNA)`、`PlantSeg`、`EVICAN`、`Usiigaci`、`CTC` 全系列（BF / DIC / PhC / Fluo）、`BBBC039`、`BBBC030`、`DeepSea`、`Revvity BF`、`Raabin-WBC`、`Darkfield`、`DynamicNuclearNet`。
2. **与 Cellpose-SAM 19 个训练集的差集结论**：
   - 对照 Cellpose3（9 库）：除未公开打包的 `cyto2`（~256 张用户投稿图）及非细胞图（鹅卵石/水果/线虫）外，**已 100% 覆盖**。
   - 对照 Cellpose-SAM（19 库）：未纳入的 6 项均为病理切片核——其中 `CoNIC/Lizard`（已备用）、`MoNuSAC`、`CPM 15+17`、`TNBC` 均与现有 H&E 核高度同质，无需盲目堆砌；**唯一真正的新染色模态缺口是 IHC（免疫组化 DAB 棕染 + 苏木精蓝染）**（代表库：`LynSec` / `IHC TMA`）。本地会话可先与用户确认是否将 Zenodo 公开的 `LynSec` 增补进 `dataset_sources.json` 与登记表。

---

## 三、本地数据与资产路径约定

| 路径 | 内容 | Git 规范 |
| :--- | :--- | :--- |
| `C:\RF_data\pretrained\rf-detr-seg-large.pt` | 官方 COCO 预训练权重（145 MB） | 严禁入库（必要时复制或软链一份到 `learning_curve/pretrained/`） |
| `C:\RF_data\spacr_lcs\` | `spacr_lcs` 基准池（14 源 / 11,007 视野） | 严禁入库 |
| `C:\RF_data\archives\<id>\` | 原始压缩包（含手动放入的 4–5 个门户包） | 严禁入库 |
| `C:\RF_data\extracted\<id>\` | 解压后的各公开数据集 | 严禁入库 |
| `C:\RF_data\reports\` | `download_status.csv`、`inspection_summary.csv`、`duplicates_report.csv` | 轻量统计表，可按需归档分析 |
| `F:\2026_MesoQPI\image` | 实验室自采 `Lab MesoQPI` 真 OOD 考场 | 本地私密资产，严禁上传公开仓库 |

---

## 四、本地接手后的分阶段工作路线图（Phase 1 → Phase 5）

### Phase 1：收尾 `C:\RF_data` 下载与 3 项体检（立即执行）
1. 运行 `python dataset_curation/download_datasets.py --root C:\RF_data --status` 核查当前本机已下/缺失情况；
2. 如有未完成或超时项，断点续传跑完 `--tier core`；核对 `C:\RF_data\MANUAL_DOWNLOADS.md`，协助用户补齐 4–5 个门户压缩包放入 `C:\RF_data\archives\<id>\` 并重跑一次下载脚本自动解压；
3. 与用户确认是否增补 **`LynSec`（补 IHC 免疫组化棕染子域）**；
4. 运行 3 项体检与跨库去重扫描：
   ```powershell
   python dataset_curation/inspect_datasets.py --root C:\RF_data --lab-qpi-dir F:\2026_MesoQPI\image
   ```
   *(若要做彻底全量跨库去重，对 `cellpose_nuclei_pool,dsb2018_bbbc038,monuseg_he,neurips22_cellseg,spacr_lcs` 额外跑一次 `--max-samples 0`。)*

### Phase 2：回填登记表 & 接入 Step-1 v4 结果锁定配额
1. 根据 `inspection_summary.csv` 更新 `dataset_curation/build_curation_template.py`（填实所有待测库的原生分辨率、位深、中位直径、像素尺度档、密度档、可用细胞数，并修正 `nuinsseg_he` / `cryonuseg_he` 的 Cellpose-SAM 已训标记）；
2. 一旦 Chaojie 回传 Step-1 v4（504 px）集群 `outputs/report/`：
   - 分析 `learning_curve_runs.csv`、`learning_curve_sources.csv` 与 5 源 `cross_test`，验证 `livecell_A172/BV2/SKOV3` 和 `ctc_phc_psc` 恢复情况；
   - 定量锁定简单档 `N1` 与复杂档 `N2` 目标细胞数，并归档分析报告到 `experiments/202612xx_504px_learning_curve_v4/`；
3. 在本机 Windows 重新生成 5 表联动工作簿与 CSV：
   - 修改配额与元信息后运行 `build_curation_template.py` → `make_spec.py` → `build_workbook.ps1`（注意 `build_curation_template.py` 中原 `SPACR_ROOT` / `OUT_DIR` 路径为旧主机硬编码，需改为适配当前本机路径或命令行参数），消除 `2_缺口覆盖矩阵` 的红格。

### Phase 3：全模态建库流水线（拆子域 → 3D 切片 → 去重 → 配额抽样 → 统一 COCO 导出）
按「同质子域 + 复用原库实例 mask + 快速目检统一边界口径」构建统一训练与评测池（推荐放在 `C:\RF_data\curated_pool\`）：
1. **混装大库拆子域**：
   - `NeurIPS 2022`：按真实模态（BF / DIC / PhC / Fluo / HE）拆行并去重；
   - `EVICAN`：按形态/细胞系拆分同质子域，留出 2–3 株作 BF/PhC 跨源 OOD（并检查 EVICAN 部分标注图完整度，仅选用标注完整视野或做补标过滤）；
   - `TissueNet`：按 6 个多重免疫荧光平台（CODEX/MIBI/IMC/CyCIF 等）拆子域；
   - `Deep-QPI`：按细胞系（PC3 / PNT1A 等）拆分，留 1 株作公开 QPI OOD；
   - `Cellpose cyto 608`：剔除非生物物体图（鹅卵石/水果/贝壳），仅保留生物显微图按模态/形态拆子域；
   - `PanNuke`：跨 19 个器官均衡抽块（注意合并 5 个前景类通道为统一实例 mask）。
2. **特殊格式与 3D 体积转换**：
   - `Biophase ODT`（`.mat` 3D 体积）：抽取清晰焦面 2D 切片 + 对应整细胞实例 mask；
   - `PlantSeg`（`.h5` 3D 体积）：每隔若干 Z 层抽不重叠 2D 切面 + `label` 实例 mask；
   - `BBBC039`：将 RGB 颜色编码 PNG 解码为标准整型实例标签；
   - `CTC Fluorescence`：严格只取 `*_GT/SEG/` 金标准帧（禁用 `ST` 与纯 `TRA` 帧）。
3. **跨库去重**：依据 `duplicates_report.csv` 清洗 `cellpose_nuclei_pool` ↔ `dsb2018_bbbc038` / `monuseg_he` 以及 `neurips22_cellseg` ↔ `spacr_lcs` 的重叠图像，防止训练/测试泄漏。
4. **配额抽样、快速目检与导出**：
   - 按锁定后的 `N1 / N2`（每子域约 5–15 张视野/ROI）抽样，导出轻量目检图（原图+实例轮廓叠加）人工快速复核（剔除碎渣/坏图，统一边缘残缺 >20% 标注与粘连拆分口径）；
   - 导出统一格式（图像 + 16-bit 实例 mask + `splits.csv` + `manifest.csv` / COCO JSON），确保训练集与全部 OOD 测试集零泄漏。

### Phase 4：全模态 RF-DETR-Seg Large 训练（集群交付）
- 沿用 Step-1 v4 的 504 px 输入与验证通过的超参体系，扩展在线均衡采样器支持全部 15–16 个模态（按模态与同质子域严格均衡配权，防止大库淹没稀缺模态）；
- 在本地跑通小样本 smoke test 与数据流检查后，打包轻巧的 `curated_pool` + 训练代码交付高校 A100 集群执行正式多模态训练。

### Phase 5：系统对标评测（vs Cellpose3 / Cellpose-SAM）
- 统一评测框架对比 **我们（RF-DETR-Seg Large）** vs **Cellpose3 (`cyto3`)** vs **Cellpose-SAM**：
  - 指标：F1@0.5、F1@0.75、mAP@[0.5:0.95]、Dice、以及单图推理耗时 / 吞吐速度（FPS）；
  - 分组汇报：**共同已训域** vs **Cellpose-SAM 真 OOD 域（重点突出 `Lab MesoQPI`、`Deep-QPI`、`Biophase ODT`、`CellBinDB ssDNA`、`PlantSeg`、`EVICAN`、`CTC` 全系列）**。

---

## 五、本地执行纪律与红线

1. **绝不提交大文件**：`C:\RF_data`、`F:\2026_MesoQPI` 下的任何原始图像、压缩包、`.pt/.pth` 权重、`.mat/.h5/.npy` 严禁进入 Git 跟踪。
2. **绝不绕过条款/登录**：Cellpose、DeepCell 等门户库严格由用户浏览器同意条款下载。
3. **保留原文档与协议哈希**：`learning_curve/` 下已交付集群的 v4 代码与 `manifests/protocol.json` 不要随意改动，以免破坏与集群回传结果的协议一致性（新全模态训练代码建议新建目录如 `multimodal_train/`）。
