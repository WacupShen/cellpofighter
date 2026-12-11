# 本机 Windows 数据下载与体检指引（落盘 `C:\RF_data`）

本目录提供一套**跨平台 / Windows 优先**的自动化下载与 3 项体检工具链，配合**云端会话 + 本机辅助会话**的混合协作模式使用。

## 1. 目录结构（自动生成于 `C:\RF_data`）

```text
C:\RF_data\
├── pretrained\rf-detr-seg-large.pt    # RF-DETR-Seg Large 官方 COCO 权重 (145 MB, SHA-256 校验)
├── spacr_lcs\                         # spaCR 基准池 (固定 revision 1795a901..., ~5.34 GB)
├── archives\<dataset_id>\             # 原始下载压缩包（支持断点续传；手动下载包也放这里）
├── extracted\<dataset_id>\            # 自动解压/拉取后的工作目录
├── MANUAL_DOWNLOADS.md                # 自动生成的需浏览器登录/签条款数据集清单
└── reports\
    ├── download_status.csv / .json    # 下载完成度汇总
    ├── inspection_summary.csv / .json # 3 项体检汇总（分辨率、位深、中位直径、尺度/密度档）
    └── duplicates_report.csv          # 跨库 MD5 + dHash 近重复图像对清单
```

## 2. 本机快速开始（PowerShell / CMD 或交由本机辅助会话执行）

```powershell
# 1) 拉取最新脚本
git pull

# 2) （可选）先预演下载计划与预计体积（不实际下载）
python dataset_curation/download_datasets.py --root C:\RF_data --tier core --dry-run

# 3) 推荐：先安装轻量加速与体检依赖（下载脚本本身 0 第三方依赖即可运行，装 huggingface_hub 下 spacr_lcs 更快）
pip install huggingface_hub numpy pillow tifffile h5py pyarrow

# 4) 下载全部核心数据集（base + P0 + P1，默认已精准跳过 15.8GB NeurIPS 无标图、2.4GB Deep-QPI 无标图、258GB MitoEM 等）
python dataset_curation/download_datasets.py --root C:\RF_data --tier core
# 或分批先下 P0（含 spacr_lcs + 预训练权重 + 10 个 P0 核心库）：
# python dataset_curation/download_datasets.py --root C:\RF_data --tier p0
# 若需代理或国内 HuggingFace 镜像（可选）：
# $env:HF_ENDPOINT="https://hf-mirror.com"
# $env:HTTPS_PROXY="http://127.0.0.1:7890"
```

> 也可以直接双击 `dataset_curation\download_to_C_RF_data.bat` 启动下载。

## 3. 少数需网页同意条款 / 登录的公开库（仅 4–5 个）

其余 **20 个公开库（含 `spacr_lcs`、`RF-DETR 权重`、`Deep-QPI`、`Biophase ODT`、`EVICAN`、`DSB 2018`、`CellBinDB`、`PanNuke`、`NuInsSeg`、`Omnipose`、`Usiigaci`、`Darkfield`、`NeurIPS 2022 标图`、`CTC 荧光`、`BBBC039`、`MoNuSeg`、`DeepBacs`、`PlantSeg`、`Raabin-WBC`）** 均已核验为**免登录直链自动下载**。

以下少数需人工点同意条款或登录的库，脚本运行后会自动在 `C:\RF_data\MANUAL_DOWNLOADS.md` 列出直达链接和放置路径：
1. **`cellpose_cyto_all` & `cellpose_nuclei_pool`**：打开 <https://www.cellpose.org/dataset> 同意 HHMI 条款填邮箱下载，分别放入 `C:\RF_data\archives\cellpose_cyto_all\` 与 `C:\RF_data\archives\cellpose_nuclei_pool\`。
2. **`tissuenet_deepcell` & `dynamicnuclearnet`**：打开 <https://datasets.deepcell.org/data> 免费登录后下载，分别放入 `C:\RF_data\archives\tissuenet_deepcell\` 与 `C:\RF_data\archives\dynamicnuclearnet\`。
3. **`cryonuseg_he`**（30 MB）：若本机已配置 `%USERPROFILE%\.kaggle\kaggle.json` 且安装了 `kaggle` CLI 将自动下载；否则从 Kaggle 手动下载放入 `C:\RF_data\archives\cryonuseg_he\`。

放入压缩包后，**重新跑一次 `download_datasets.py`** 会自动校验并解压。

## 4. 下载后运行 3 项体检 + 跨库去重，并把轻量报告发回云端会话

```powershell
# 对 C:\RF_data 全部已下载库执行 3 项体检 + MD5/dHash 去重（可选附带扫描自采 Lab MesoQPI）
python dataset_curation/inspect_datasets.py --root C:\RF_data --lab-qpi-dir F:\2026_MesoQPI\image
```

完成后将 `C:\RF_data\reports\` 下的 3 个极小文件（几十 KB）：
- `download_status.csv`
- `inspection_summary.csv`
- `duplicates_report.csv`

上传到云端会话（或提交到仓库），即可由云端会话自动完成：回填 `1_子域登记表` 的真实像素尺度/密度/细胞数、消除 `2_缺口覆盖矩阵` 红格、结合 Step-1 v4 学习曲线锁定最终 `N1/N2` 配额，并生成子域拆分与统一 COCO 抽样脚本。
