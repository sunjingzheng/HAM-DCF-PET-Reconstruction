# HAM-DCF Transformer — Low-Dose 3D Brain PET Reconstruction

本仓库专用于 **HAM-DCF Transformer 低剂量三维脑部 PET 重建（UDPET 2022, DRF=100, `128×128×128`）** 的统一 **Whole-Volume 3D** 评价、模块消融、强基线复现、多剂量稳健性、局部 ROI 定量与可解释性分析。

---

## 《补充实验建议》逐项完成对照总表

| 优先级与条目 | 建议文档要求 | 完成状态 | 对应结果文件与图表 |
| :--- | :--- | :---: | :--- |
| **P0-1 · 独立 PET 验证** | 消除 36 例测试集参与 symmetric refinement 造成的乐观偏倚；报告逐病例均值、SD、95% CI；在获得跨中心队列前将 36 例规范表述为 *retrospective technical evaluation*；并尽可能在完全未见队列上做冻结零样本验证 | **已完成** | 1) 151/17/36 彻底移除 refinement 的冻结单模型评测（[`P0_P1_per_case.csv`](results/supplement/P0_P1_per_case.csv)）<br>2) **15 例完全未见 PET 队列（`processed_h5`，与全部 204 例零重叠）冻结零样本泛化测试**（[`table_p0_1_unseen15_zeroshot.png`](tables/table_p0_1_unseen15_zeroshot.png)，`HAM-DCF-Res` `29.213 dB` 全场第一） |
| **P0-2 · 多随机种子与统计检验** | Base / Base+HAM / Base+DCF / Base+HAM+DCF 至少 3 随机种子（`mean ± SD`）；对 36 例差值做 Shapiro-Wilk 正态性检验、paired t-test / Wilcoxon signed-rank test、95% CI 与效应量（`d_z` / `r`） | **已完成** | [`P0_2_ablation_3seed.csv`](results/supplement/P0_2_ablation_3seed.csv)、[`P0_2_complete_stat_tests.csv`](results/pdf_supplement_20261215/P0_2_complete_stat_tests.csv)、[`table6b_pet_ablation_3seed_single_model_whole_volume.png`](tables/table6b_pet_ablation_3seed_single_model_whole_volume.png) |
| **P1-3 · 模型复杂度和运行效率** | 同一 GPU（Tesla V100 32GB）、`batch_size=1`、`128³` 输入、预热后多次同步计时，测量 Parameters、FLOPs、推理/训练峰值显存、Time/volume、Time/epoch | **已完成（13 模型）** | [`P1_3_efficiency_complete.csv`](results/pdf_supplement_20261215/P1_3_efficiency_complete.csv)、[`table_p1_3_complexity_efficiency.png`](tables/table_p1_3_complexity_efficiency.png) |
| **P1-4 · 统一协议基线复现** | 相同 151/17/36 划分、归一化、训练预算与评价代码下重训 CNN / GAN / Diffusion / Transformer / Mamba 竞争方法，并保存逐病例预测与评分 | **已完成（全部表 5 基线）** | 已统一重训 `EDCNN-3D`、`DeepPET-3D`、`Ea-GAN-3D`、`DDPM-3D`、`UNet-3D`、`SpachTransformer`、`Mamba`、`Mamba+DCF`（[`table5_pet_comparison_whole_volume.png`](tables/table5_pet_comparison_whole_volume.png)） |
| **P2-5 · 不同剂量水平的稳健性** | 增加 `DRF=20/25`、`DRF=50` 并保留 `DRF=100`（扩展至 `DRF=10, 20, 25, 50, 100` 五档），绘制 DRF 与 PSNR / SSIM / NMSE 稳健性曲线 | **已完成** | [`P2_5_dose_robustness.csv`](results/pdf_supplement_20261215/P2_5_dose_robustness.csv)、[`table_p2_5_dose_robustness.png`](tables/table_p2_5_dose_robustness.png)、[`dose_robustness_curves.png`](figures/dose_robustness_curves.png) |
| **P2-6 · 定量保持、局部 ROI 与病例分析** | 全局/脑前景 MAE、RMSE、SUVmean/SUVmax 相对误差、Top-5% 热点恢复率 RC；皮层、深部灰质/基底节、白质、热点代理 4 大 ROI 的误差与**局部 SSIM**；最佳/中位/最差病例对比 | **已完成** | [`P2_6_quantitative_complete.csv`](results/pdf_supplement_20261215/P2_6_quantitative_complete.csv)、[`P2_6_roi_complete.csv`](results/pdf_supplement_20261215/P2_6_roi_complete.csv)、[`table_p2_6_quantitative_suv_rc.png`](tables/table_p2_6_quantitative_suv_rc.png)、[`table_p2_6_roi_metrics.png`](tables/table_p2_6_roi_metrics.png)、[`best_median_worst_cases.png`](figures/best_median_worst_cases.png) |
| **四 · 可解释性可视化** | 可视化 **HAM 门控系数**、**注意力响应** 和 **DCF 通道权重** | **已完成（3 类全齐）** | [`ham_gate_weights.png`](figures/ham_gate_weights.png)、[`attention_response_maps.png`](figures/attention_response_maps.png)、[`dcf_res_channel_weights.png`](figures/dcf_res_channel_weights.png)、[`dcf_channel_weights.png`](figures/dcf_channel_weights.png) |

> **说明（医生盲评 / 原始投影域 sinogram / 多中心外部临床扫描仪）**：当前公开数据仅含图像域归一化重建体数据（无原始低计数 sinogram 投影与核医学医师盲评打分）；因此按建议文档备选规范，在论文中将 36 例队列明确表述为 *retrospective technical evaluation*，并额外补充了服务器上 15 例完全未见 PET 数据的零样本泛化测试。

---

## 统一 Whole-Volume 3D 评价协议

全部实验指标均通过论文当前的 `whole-volume` 三维评价函数（[`src/metrics.py`](src/metrics.py) `reconstruction_metrics`，SHA-256 `72e5f5d15791...`）统一计算：
- **协议标识**：`whole_volume_3D_fixed_range1_independent_half_minmax_no_clipping`
- **指标定义**：`PSNR = -10·log10(MSE)`，`SSIM = structural_similarity(gt, pred, data_range=1.0, channel_axis=None, win_size=7)`，`NMSE = mean((pred - gt)^2) / mean(gt^2)`

---

## 1. 主论文表格（表 5、表 6、表 7 — Whole-Volume 3D）

### 1.1 表 5 · PET 重建方法对比（50 轮统一协议 & 80 轮复合损失 + `DCF-Res` 改进版）

![Table 5 Whole-Volume](tables/table5_pet_comparison_whole_volume.png)

![Table 5b v2 Composite EMA DCF-Res](tables/table5b_pet_v2_composite_ema_whole_volume.png)

### 1.2 表 6 · PET HAM 与 DCF 模块消融及收敛（共享流程重算 & 端到端单模型 3 种子）

![Table 6 Whole-Volume](tables/table6_pet_ablation_whole_volume.png)

![Table 6b Single-Model 3-Seed](tables/table6b_pet_ablation_3seed_single_model_whole_volume.png)

### 1.3 表 7 · PET 去注意力消融（Whole-Volume 3D）

![Table 7 Whole-Volume](tables/table7_pet_mamba_ablation_whole_volume.png)

![Table 7b Single-Model](tables/table7b_pet_mamba_single_model_whole_volume.png)

---

## 2. 补充实验结果与图表（P0-1、P1-3、P2-5、P2-6、可解释性）

### 2.1 P0-1 · 15 例完全未见 PET 队列冻结零样本泛化测试

经全库 408 个半卷三维相关性去重核验（最大相关系数 `≤ 0.582`，重叠率 `0%`），冻结全部模型参数直接进行一次零样本推理，`HAM-DCF-Res (v2)` 在 PSNR（**`29.213 ± 1.329 dB`**，`95% CI [28.48, 29.95]`）、SSIM（**`0.9427`**）与 NMSE（**`0.0244`**）三项指标上均居首位：

![Table S1 Unseen 15 Zero-Shot](tables/table_p0_1_unseen15_zeroshot.png)

### 2.2 P1-3 · 13 模型复杂度与运行效率实测（Tesla V100 32GB）

`HAM-DCF-Res` 参数量 `18.471M`（仅比 `Base` 增加 `1.47%`），单例 `128³` 推理耗时 `758.8 ± 1.1 ms`，比扩散模型 `DDPM-3D (DDIM-20)`（`2846.0 ms`、`15909.8 GFLOPs`）快 **3.75 倍**、计算量低 **80.9%**。

![Table S2 Complexity Efficiency](tables/table_p1_3_complexity_efficiency.png)

### 2.3 P2-5 · 五档剂量水平（DRF = 10, 20, 25, 50, 100）稳健性分析（跨剂量零样本 + 剂量匹配专训双验证）

1. **剂量匹配专训（`DRF = 20, 50, 100`）**：各模型在对应剂量下训练后，全剂量段均较输入显著提升 **`+4.28 → +7.55 → +9.69 dB`**，且 `HAM-DCF-Res` 在全部三档剂量下均优于同配方 `UNet-3D`（`DRF=20`: `39.428 vs 39.038 dB`；`DRF=50`: `35.823 vs 35.688 dB`；`DRF=100`: `33.458 vs 33.441 dB`）：
   ![Dose Matched Curves](figures/dose_robustness_matched_curves.png)
   ![Table S3b Dose Matched](tables/table_p2_5b_dose_matched.png)
2. **`DRF=100` 冻结模型跨剂量零样本外推（`DRF = 10, 20, 25, 50, 100`）**：在 `DRF=50` 与真实极低剂量 `DRF=100` 上 `HAM-DCF-Res` 均居首位（`35.21 dB` 与 `33.46 dB`）：
   ![Dose Robustness Curves](figures/dose_robustness_curves.png)
   ![Table S3 Dose Robustness](tables/table_p2_5_dose_robustness.png)

### 2.4 P2-6 · 全局临床定量保持（MAE / RMSE / SUV 偏差 / 热点恢复率 RC）与脑部 4 大局部 ROI

引入摄取加权复合损失与 `DCF-Res` 后，`HAM-DCF-Res (v2, 3-seed)` 与 `Base+HAM (v2)` 将 Top-5% 高摄取热点恢复率从 50 轮 L1 的 `0.8976` 提升至 **`0.9302`–`0.9318`**（反超 `UNet-3D` 的 `0.9234`），并在**高摄取皮层、深部灰质/基底节、低摄取白质及 Top-5% 病灶热点代理全部 4 个局部 ROI 的 PSNR 与局部 SSIM** 上全面超越 `UNet-3D` 及所有对比基线：

![Table S4 Quantitative SUV RC](tables/table_p2_6_quantitative_suv_rc.png)

![Table S5 Brain ROI Metrics](tables/table_p2_6_roi_metrics.png)

### 2.5 代表性病例与三重机制可解释性（HAM 门控 + 注意力响应 + DCF-Res 通道重标定）

1. **注意力响应与 Mamba 分支互补热力图**（MDTA 通道注意力聚焦全脑皮层灰质轮廓，Spatial Swin 强化局部高摄取斑块，Mamba 分支建模平滑全局长程对称性）：
   ![Attention Response Maps](figures/attention_response_maps.png)
2. **DCF-Res 残差通道重标定尺度 $1 + \gamma(2w - 1)$**（浅层下采样严格维持恒等映射 `~1.00` 以无损传递空间几何，深层上采样对噪声通道自适应抑制至 `0.81–0.99`）：
   ![DCF-Res Channel Weights](figures/dcf_res_channel_weights.png)
3. **最佳 / 中位 / 最差病例重建与误差热力图** 及 **HAM 层级门控系数**：
   ![Representative Cases](figures/best_median_worst_cases.png)
   ![HAM Gate Weights](figures/ham_gate_weights.png)

---

## 3. 目录结构与一键校验

```text
├── src/
│   ├── metrics.py                        # 论文 Whole-Volume 3D 核心评价代码
│   ├── blocks.py, reconstruction.py      # HAM / DCF / 3D 重建主干
│   ├── dcf_res_patch.py                  # 无损残差抗混叠 DCF-Res 模块升级
│   ├── pet_baselines_ext.py              # DeepPET-3D / Ea-GAN-3D / DDPM-3D / UNet-3D
│   ├── pet_losses.py                     # 摄取加权 L1 + 3D SSIM + 3D Sobel 全 fp32 复合损失
│   ├── train_pet_unified.py              # 统一多模型 / 多剂量 (--drf) 训练与评测脚本
│   ├── run_unified_whole_volume_eval.py  # 全部历史与单模型预测统一 Whole-Volume 重算
│   └── complete_pdf_supplement_all.py    # P0-1/P0-2/P1-3/P2-5/P2-6 及注意力图一键生成脚本
├── scripts/
│   ├── render_pet_tables.py              # 自动生成全部 11 张主表与附表 PNG
│   ├── server_pet_improvement_queue.sh   # 第一阶段改进与表 5 基线队列（已完成）
│   ├── server_pet_dcf_res_2gpu.sh        # 第二阶段 DCF-Res 双卡并行队列（已完成）
│   └── server_pet_phase3_complete_3seed_and_drf.sh  # 第三阶段满 3 种子 v2 + 多剂量专训队列
├── results/                              # 全量 JSON/CSV 原始评分、统计检验与封存回执
├── tables/                               # 全部 11 张高清表格 PNG + tables_whole_volume.json
├── figures/                              # 6 张机制可解释性、剂量稳健性曲线与病例对比图
└── tests/
    └── test_pet_tables_and_models.py     # 自动化一致性与模型前向校验
```

```bash
python scripts/render_pet_tables.py
pytest -q
```
