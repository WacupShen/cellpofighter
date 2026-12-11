RF-DETR spaCR 第一步：按子域倍增细胞数学习曲线 + 多模态跨数据集测试（2026-12-08）
================================================================================

目的
明确回答「开发通用无标记细胞分割模型时，每个同质子域至少需要多少个标注细胞」。
从 BF、DIC、PhC、QPI 四种模态挑选 10 个同质训练子域（其中将异质性极高的 livecell_phase 拆为
3 个独立细胞系子域 A172 / BV2 / SKOV3），按倍增步长 25 -> 50 -> 100 -> 200 -> 400 -> 800
做严格嵌套整图抽样（后一档严格包含前一档全部图像和细胞），同时在训练中保持四模态等权采样。
另留出 5 个完全未见过的跨数据集源（覆盖 BF / DIC / PhC，共 213 张图），在每次 dev 冻结验证阈值后
自动执行跨数据集 OOD 测试（group=cross_test），用于同时观察「本域饱和点」与「跨数据集泛化饱和点」。
（QPI 暂无第二个公开源，可用实验室自采 MesoQPI 测试集接训练好的模型直接评测跨设备泛化。）

本包包含完整原始 spaCR 数据（14 来源、11,007 对图像/mask，约 5.34 GiB）、代码和固定 RF-DETR wheel。
另含官方 COCO 预训练权重。不包含 Python/CUDA 运行环境；不会安装 Cellpose，不会访问你原来的模型目录。

重要前提
1. NVIDIA GPU、兼容驱动、Python >=3.10（建议 3.11）。
2. 推荐 32 GiB 以上内存、80 GiB 以上可用磁盘空间。
3. Windows 请解压到较短路径，例如 D:\RF_LC。
4. 注意：本版已从 8 档(264px) 重构为 6 档按子域倍增(504px) + 5 源跨数据集测试，protocol_hash 已变更，
   在集群运行请使用全新的 --out 目录（不要复用旧 outputs）。

固定配置（与 draft 对齐）
- RF-DETR-Seg Large，官方 COCO 预训练初始化，每次训练独立重新初始化。
- 504×504 裁剪与网络输入（与 draft 一致），原生整图推理重叠 252 像素（与 draft 一致）。
- lr=1e-4，lr_encoder=1.5e-4，100 轮 × 每轮 800 次在线抽样，有效 batch=16（A100q 默认 batch=16, accum=1）。
- 在线抽样权重按模态等权：BF / DIC / PhC / QPI 各占 25%（每轮 200 次），模态内按子域均分：
  * BF  (3 子域, 共 25%): yeaz_brightfield (1/12), revvity_brightfield (1/12), yeast_microstructures_brightfield (1/12)
  * DIC (1 子域, 共 25%): bbbc030_dic (1/4)
  * PhC (5 子域, 共 25%): yeaz_phase (1/20), deepsea_phase (1/20), livecell_phase [A172/BV2/SKOV3] (合计 3/20)
  * QPI (1 子域, 共 25%): qpi_phase_adherent (1/4)
- 保留 draft 的 30–240 像素目标直径、增强、损失、mask 过滤、EMA 与 step 调度（lr_drop=100）。

六档嵌套子域配额与实际统计（详见 outputs/plan/subdomain_summary.csv）
- 25  档：共   392 细胞 /  25 图（注：livecell A172/BV2 单图最小有效满视野约 55/70 细胞，25 与 50 档相同）
- 50  档：共   594 细胞 /  39 图
- 100 档：共 1,109 细胞 /  71 图
- 200 档：共 2,057 细胞 / 124 图
- 400 档：共 4,047 细胞 / 239 图
- 800 档：共 7,825 细胞 / 415 图（其中 bbbc030_dic 全部 36 张训练图共 489 细胞已满）

验证与跨数据集 OOD 测试划分
- 同来源验证 valid（group=valid）：固定 8 个训练来源的原有 valid 划分（各最多 20 张；其中
  livecell_phase 的 valid 自然测试未在训练集出现的 Huh7 / MCF7 / SHSY5Y 三种细胞系）。
- 跨数据集测试（group=cross_test，共 5 个来源 213 张图，严格不参与训练、选权重或调阈值）：
  * BF：ctc_bf_hsc_brightfield（57 图 / 564 细胞）、ctc_bf_musc_brightfield（100 图 / 515 细胞）
  * DIC：ctc_dic_hela（18 图 / 195 细胞）
  * PhC：ctc_phc_psc（4 图 / 496 细胞）、ctc_phc_u373（34 图 / 210 细胞）
- 排除来源：bbbc009_dic（中位直径仅 4.3 像素，远低于细胞尺度阈值）不参与训练和跨数据集汇总。

学校 A100 SLURM 集群（A100q）一键提交
  sbatch --time=01:00:00 run.sbatch doctor
  bash submit_first_pass_parallel.sh
  # 如需补跑 3 种子全部 18 次：SEEDS="0 1 2" bash submit_first_pass_parallel.sh

说明：submit_first_pass_parallel.sh 与 run.sbatch one 已自动包含「train -> dev -> final (5 源 cross_test) -> report」。
完成后 outputs/report/ 将同时输出：
- learning_curve_valid.png（同源验证随每子域细胞数 25..800 的对数学习曲线）
- learning_curve_cross_test.png（5 个未见跨数据集的零样本 OOD 学习曲线）
- learning_curve_by_modality.png（BF/DIC/PhC/QPI 模态内 valid vs cross_test 对比）
- learning_curve_per_source.png（全部 13 个评测来源逐源曲线）
