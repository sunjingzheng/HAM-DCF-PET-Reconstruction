# HAM-DCF Transformer — Low-Dose 3D Brain PET Reconstruction

本仓库专用于 **HAM-DCF Transformer 低剂量三维脑部 PET 重建（UDPET 2022, DRF=100, `128×128×128`）** 的统一 **Whole-Volume 3D** 评价、模块消融、强基线对比、可解释性分析与后续改进训练。

## 统一 Whole-Volume 3D 评价协议

全部实验指标均通过论文当前的 `whole-volume` 三维评价函数（[`src/metrics.py`](src/metrics.py) `reconstruction_metrics`，SHA-256 `72e5f5d15791...`）在 36 例官方测试集（`test1`–`test36`）上统一重算并校验：
- **协议标识**：`whole_volume_3D_fixed_range1_independent_half_minmax_no_clipping`
- **指标计算**：`PSNR = -10·log10(MSE)`、`SSIM = structural_similarity(gt, pred, data_range=1.0, channel_axis=None, win_size=7)`、`NMSE = mean((pred - gt)^2) / mean(gt^2)`
- **原始重算产物**：[`results/UNIFIED_WHOLE_VOLUME_PET.json`](results/UNIFIED_WHOLE_VOLUME_PET.json)（与历史封存回执最大数值误差 `< 1.5e-14`）

---

## 1. 表 6 · PET HAM 与 DCF 模块消融及收敛（Whole-Volume 3D）

### 1.1 共享完整流程（170/36，已补齐全部待重算项）

| Method | PSNR↑ | SSIM↑ | NMSE↓ | PTT↓ |
| :--- | :---: | :---: | :---: | :---: |
| Base | 32.662 | 0.9568 | 0.0265 | 48.7 |
| Base+HAM | 33.107 | 0.9617 | 0.0239 | **44.7** |
| Base+DCF | 32.841 | 0.9572 | 0.0255 | 46.0 |
| **Base+HAM+DCF** | **33.375** | **0.9629** | **0.0225** | **44.7** |

> 精确 6 位小数：`Base` `32.661712 / 0.956792 / 0.026495`，`Base+HAM` `33.106511 / 0.961658 / 0.023866`，`Base+DCF` `32.840925 / 0.957211 / 0.025544`，`Base+HAM+DCF` `33.375027 / 0.962933 / 0.022465`。`Base+HAM+DCF` 相对 `Base` 提升 `+0.713 dB`（paired t-test `p = 3.68e-11`，Wilcoxon `p = 2.04e-10`，35/36 例改善）。

![Table 6 Whole-Volume](tables/table6_pet_ablation_whole_volume.png)

### 1.2 端到端单模型 3 随机种子消融（151/17/36，无后处理，`mean ± SD`）

| Method | Seeds | PSNR↑ (Val-Sel) | SSIM↑ (Val-Sel) | NMSE↓ (Val-Sel) | PSNR↑ (E50) | SSIM↑ (E50) | NMSE↓ (E50) | PTT↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Base | 3 | 32.597 ± 0.118 | 0.9566 ± 0.0005 | 0.0270 ± 0.0007 | 32.626 | 0.9569 | 0.0267 | 48.7 |
| Base+HAM | 3 | 32.726 ± 0.320 | 0.9572 ± 0.0024 | 0.0262 ± 0.0021 | 32.737 | 0.9576 | 0.0262 | **44.7** |
| Base+DCF | 3 | 32.796 ± 0.142 | 0.9577 ± 0.0026 | 0.0257 ± 0.0009 | 32.858 | 0.9581 | 0.0253 | 46.0 |
| **Base+HAM+DCF** | 3 | **32.864 ± 0.152** | **0.9581 ± 0.0015** | **0.0253 ± 0.0010** | **32.931** | **0.9586** | **0.0250** | **44.7** |

> 36 例病例级配对检验（`selected`）：`HAM-DCF vs Base` Whole-Volume 3D PSNR `+0.267 dB`（paired `p = 5.79e-5`，Wilcoxon `p = 9.93e-6`，30/36 例改善）。

![Table 6b Single-Model](tables/table6b_pet_ablation_3seed_single_model_whole_volume.png)

---

## 2. 表 7 · PET 去注意力消融（Whole-Volume 3D）

### 2.1 共享完整流程（170/36）

| Method | PSNR↑ | SSIM↑ | NMSE↓ | PTT↓ |
| :--- | :---: | :---: | :---: | :---: |
| Base | 32.662 | 0.9568 | 0.0265 | 48.7 |
| Mamba | 32.624 | 0.9589 | 0.0273 | 49.5 |
| **Mamba+DCF** | **33.136** | **0.9621** | **0.0236** | **43.0** |

![Table 7 Whole-Volume](tables/table7_pet_mamba_ablation_whole_volume.png)

### 2.2 端到端单模型（151/17/36，无后处理）

| Method | Seeds | PSNR↑ (Val-Sel) | SSIM↑ (Val-Sel) | NMSE↓ (Val-Sel) | PSNR↑ (E50) | PTT↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Base | 3 | 32.597 ± 0.118 | 0.9566 ± 0.0005 | 0.0270 ± 0.0007 | 32.626 | 48.7 |
| Mamba | 2 | 32.360 ± 0.213 | 0.9548 ± 0.0028 | 0.0289 ± 0.0017 | 32.363 | 49.5 |
| **Mamba+DCF** | 2 | **32.675 ± 0.170** | **0.9588 ± 0.0017** | **0.0264 ± 0.0011** | **32.732** | **43.0** |

![Table 7b Single-Model](tables/table7b_pet_mamba_single_model_whole_volume.png)

---

## 3. 表 5 · PET 重建方法对比（Whole-Volume 3D 单模型统一评价）

| Method | PSNR↑ | SSIM↑ | NMSE↓ |
| :--- | :---: | :---: | :---: |
| Low-Dose Input | 23.773 | 0.8654 | 0.2333 |
| Gaussian-3D | 23.879 | 0.8860 | 0.2277 |
| EDCNN-3D | 30.885 | 0.9428 | 0.0517 |
| DiffPET (author ref) | 32.206 | 0.9305 | 0.0328 |
| Mamba | 32.363 | 0.9548 | 0.0289 |
| SpachTransformer | 32.626 | 0.9569 | 0.0267 |
| Mamba+DCF | 32.732 | 0.9594 | 0.0261 |
| UNet-3D | 32.792 | **0.9627** | 0.0256 |
| **HAM-DCF Transformer** | **32.931** | 0.9586 | **0.0250** |

*(注：共享完整流程下的 `HAM-DCF Transformer` 为 `33.375 / 0.9629 / 0.0225`。服务器改进队列正在补齐 `DeepPET-3D`、`Ea-GAN-3D`、`DDPM-3D` 在同一 Whole-Volume 3D 协议下的单模型对比，以及复合损失 + EMA 改进版 `HAM-DCF` 以进一步提升 3D SSIM 与皮层热点恢复率。)*

![Table 5 Whole-Volume](tables/table5_pet_comparison_whole_volume.png)

---

## 4. 代表性病例与机制可解释性

| 最佳 / 中位 / 最差病例误差热力图 | HAM 门控权重 | DCF 通道选择性 |
| :---: | :---: | :---: |
| ![Cases](figures/best_median_worst_cases.png) | ![HAM](figures/ham_gate_weights.png) | ![DCF](figures/dcf_channel_weights.png) |

---

## 5. 目录结构与复现命令

```text
├── src/
│   ├── metrics.py                        # 论文 Whole-Volume 3D 核心评价代码
│   ├── blocks.py, reconstruction.py      # HAM / DCF / 3D 重建主干
│   ├── pet_variant_model.py              # Mamba / Mamba+DCF / HAM-DCF 变体工厂
│   ├── baselines_3d.py                   # UNet-3D / EDCNN-3D
│   ├── pet_baselines_ext.py              # DeepPET-3D / Ea-GAN-3D / DDPM-3D 扩展基线
│   ├── pet_losses.py                     # 摄取加权 L1 + 3D SSIM + 3D Sobel 复合损失
│   ├── train_151_arm.py                  # 标准 151/17/36 单模型训练脚本
│   ├── train_pet_unified.py              # 扩展基线与改进版 HAM-DCF 统一训练脚本
│   └── run_unified_whole_volume_eval.py  # 全部 25 组预测体积统一 Whole-Volume 重算脚本
├── scripts/
│   ├── render_pet_tables.py              # 从 JSON 自动生成表 5/6/7 PNG 与汇总 JSON
│   └── server_pet_improvement_queue.sh   # 校园服务器 GPU 自动排队改进与补齐基线脚本
├── results/                              # 统一重算 JSON/CSV、补充实验统计与封存回执
├── tables/                               # 表 5/6/6b/7/7b 图片与 tables_whole_volume.json
├── figures/                              # 病例误差图、HAM 门控图、DCF 通道权重图
└── tests/
    └── test_pet_tables_and_models.py     # 数据一致性与模型前向自动化校验
```

### 校验与重新出表

```bash
python scripts/render_pet_tables.py
pytest -q
```
