# cellpofighter

基于 **RF-DETR-Seg Large** 开发的全模态通用生物显微细胞实例分割模型，目标是对标并超越 **Cellpose / Cellpose-SAM**（在共同模态追求精度与速度平衡，在 **QPI / ODT / 空间转录组 ssDNA / 植物细胞壁 / 真 OOD 病理与显微序列** 等场景实现反超）。

> **本地 Windows 全面接手请先阅读 [`LOCAL_MIGRATION_HANDOFF.md`](./LOCAL_MIGRATION_HANDOFF.md)**（2026-12-14 最新迁移交接手册，含本机 `C:\RF_data` 工具链、Cellpose-SAM 核对纠偏与 Phase 1–5 路线图）；早期背景与协议脉络见 [`HANDOFF.md`](./HANDOFF.md)。

## 仓库结构

```text
cellpofighter/
├── README.md                                  # 项目总览
├── LOCAL_MIGRATION_HANDOFF.md                 # 本地全面接手与迁移手册（2026-12-14 最新主入口）
├── HANDOFF.md                                 # 早期项目交接手册（核心上下文、参数与初始调研记录）
├── .gitignore                                 # 忽略原始图像、大模型权重(.pt/.pth)、压缩包等
├── learning_curve/                            # Step-1 学习曲线 v4 (504 px) 完整代码与配置
│   ├── learning_curve.py / lc_plan.py / ...   # 分层嵌套采样 + 训练 + 跨源 OOD 评测主代码
│   ├── manifests/                             # 25/50/100/200/400/800 子集清单、protocol.json、OOD清单
│   ├── pretrained/provenance.json             # rf-detr-seg-large.pt 官方下载源与 SHA-256 校验信息
│   ├── vendor/rfdetr-1.11.2-py3-none-any.whl  # 离线安装包
│   ├── draft_original/                        # 原始参考草稿与参数基线
│   ├── local_checks/                          # 本地数据流与增强预览检查输出
│   └── run.sbatch / setup.sh / ...            # 集群 SLURM 提交与环境配置脚本
├── experiments/
│   └── 20261126_264px_learning_curve/         # Round-0 (264 px, 100..800/模态) 结果与诊断
│       ├── ANALYSIS.md                        # 定量结论与 LIVECell 尺度/OOD 崩溃根因分析
│       ├── learning_curve_runs.csv            # 各步长汇总指标
│       ├── learning_curve_sources.csv         # 分数据源指标明细
│       └── *.png                              # 学习曲线与训练诊断图
└── dataset_curation/                          # 全模态 16 模态数据集收集与配额管理
    ├── 全模态细胞分割数据集收集与子域配额登记表.xlsx  # 5 表联动交互模板（含 46 个数据源与缺口矩阵）
    ├── multimodal_dataset_registry.csv        # 46 行全模态登记表 CSV 镜像
    ├── preview_workbook.pdf                   # 登记表排版与矩阵预览
    ├── dataset_sources.json                   # 已核验直链/校验和/OSF/HF/手动门户数据源清单
    ├── download_datasets.py                   # 跨平台/Windows 可断点续传下载与解压脚本
    ├── inspect_datasets.py                    # 3 项体检 + 跨库 MD5/dHash 去重扫描脚本
    ├── download_to_C_RF_data.bat              # Windows 一键落盘 C:\RF_data 启动脚本
    ├── README_DOWNLOAD.md                     # 本机下载与体检回传操作指引
    └── build_curation_template.py / make_spec.py / build_workbook.ps1  # 登记表可复现生成脚本
```

## 远程/本机环境恢复大文件指引

推荐直接使用本仓库提供的自动化下载与校验工具（详细步骤见 [`dataset_curation/README_DOWNLOAD.md`](./dataset_curation/README_DOWNLOAD.md)）：

```bash
python dataset_curation/download_datasets.py --root C:\RF_data --tier core
python dataset_curation/inspect_datasets.py --root C:\RF_data
```

1. **基础无标记数据集 `spacr_lcs`**：HuggingFace 仓库 `einarolafsson/live-cell-segmentation-dataset`（固定 revision `1795a901f965202011a72c107fcd40e192c60a45`，共 14 来源 / 11,007 视野），下载到 `C:\RF_data\spacr_lcs`（或 `learning_curve/data/spacr_lcs`）并在运行训练/检查时传入 `--data /path/to/spacr_lcs`。
2. **COCO 预训练权重 `rf-detr-seg-large.pt`**：查看 [`learning_curve/pretrained/provenance.json`](./learning_curve/pretrained/provenance.json)（源 URL：`https://storage.googleapis.com/rfdetr/rf-detr-seg-l-ft.pth`，145,055,866 bytes，SHA-256 `ca7b7c630ba22496067cc4f034c4e70c8e47fd7adcea04c3a49aa8c1755cbe6b`），下载并保存为 `learning_curve/pretrained/rf-detr-seg-large.pt`。
3. **自采内部 QPI 数据（`Lab MesoQPI`）**：保留在实验室本地存储用于真跨设备 OOD 对比评测，不上传公开仓库。
