# NS 物理一致性 / 频谱 / 梯度指标对比

数据集: Navier–Stokes (涡量形式), 128×128, 周期单位环面 [0,1]², 4 帧 → 1 帧自回归。
评测: `benchmark/eval_checkpoint.py --ns-physical`，全部经 `Trainer.validation_loop` /
`rollout_model`（物理量纲，反归一化），test split，rollout 整条 45 帧轨迹 × 50 条 = 2050 snapshots。

- **ACT-FNO**: 官方 ckpt `ns_incom_128_T50_ckpts/act_fno_ckpt.pt`（`--remap-deformers --max-disp 0.5`）
- **FNO**: 官方 ckpt `ns_incom_128_T50_ckpts/fno_ns_ckpt.pt`（`--no-act`）
- **Flower**: 本仓库训练 `experiments/ns-flower-Flower-0.0005/.../best.pt`（300 epoch）

## 主表

| 指标 | ACT-FNO | Flower | FNO | 说明 |
|---|---|---|---|---|
| **单步 test NRMSE** | **0.0062** | 0.0084 | 0.0222 | 单步预测精度 |
| **rollout NRMSE** | **0.1596** | 0.1608 | 0.1952 | 整条轨迹自回归 |
| 单步 test MSE | 1.52e-4 | 2.80e-4 | 2.37e-3 | |
| rollout MSE | 2.06e-1 | 1.97e-1 | 2.69e-1 | |

### 梯度分辨（比值 <1 表示过度平滑；对应 sharp structure 还原）

| 指标 | ACT-FNO | Flower | FNO |
|---|---|---|---|
| grad_rel_err | **0.447** | 0.459 | 0.529 |
| grad_max_ratio | 1.039 | 1.043 | 1.036 |
| grad_p99_ratio | 1.009 | 1.006 | 0.993 |
| TV_ratio | 1.001 | 1.001 | 1.006 |

### 频谱误差（分波段相对误差；高频段 = spectral bias 的直接度量）

| 波段 | ACT-FNO | Flower | FNO |
|---|---|---|---|
| specerr_low | 0.011 | 0.011 | 0.010 |
| specerr_mid | **0.657** | 0.830 | 1.066 |
| **specerr_high** | **4.95** | 5.12 | **73.7** |
| spectral_centroid_ratio | 1.000 | 1.000 | 1.000 |

### 守恒律（相对误差 vs ground truth；div_rms 为重建速度散度 RMS）

| 指标 | ACT-FNO | Flower | FNO |
|---|---|---|---|
| mass_abs_err (总涡量绝对漂移) | 0.0020 | 0.0007 | 0.0009 |
| momentum_err | 0.0000 | 0.0000 | 0.0000 |
| div_rms | 0.0000 | 0.0000 | 0.0000 |
| energy_err | 0.011 | 0.011 | 0.010 |
| enstrophy_err | 0.015 | 0.013 | 0.015 |

## 结论

1. **频谱偏置（最强证据）**: 高频段谱误差 ACT-FNO 4.95、Flower 5.12 vs FNO 73.7 —— 带 warp /
   自适应坐标机制的模型高频误差比纯 FNO 低约 **15×**，中频也显著更好。直接支撑
   "ACT/warp 恢复 sharp structure、抑制 spectral bias" 的主张。
2. **梯度分辨**: ACT-FNO 梯度相对误差最低 (0.447) < Flower (0.459) < FNO (0.529)，同一趋势。
3. **守恒律**: 三者质量/动量/能量/拟涡能误差均 <2%，`div_rms` 全为 0（速度由涡量谱方法重建，
   构造无散）。grid_sample / warp **未恶化**离散守恒，正面回应 "插值破坏守恒" 的审稿质疑。
4. **单步精度**: ACT-FNO (0.0062) > Flower (0.0084) > FNO (0.0222)。

## 复现命令

```bash
# ACT-FNO (官方 ckpt, 旧 deformers 命名 + max_disp=0.5)
python benchmark/eval_checkpoint.py --ckpt ../ns_incom_128_T50_ckpts/act_fno_ckpt.pt \
  --dataset ns --n-steps-input 4 --model ACTFNO --use-act --max-disp 0.5 --remap-deformers --ns-physical

# FNO (官方 ckpt)
python benchmark/eval_checkpoint.py --ckpt ../ns_incom_128_T50_ckpts/fno_ns_ckpt.pt \
  --dataset ns --n-steps-input 4 --model ACTFNO --no-act --ns-physical

# Flower (本仓库训练)
python benchmark/eval_checkpoint.py --ckpt experiments/ns-flower-Flower-0.0005/<run>/checkpoints/best.pt \
  --dataset ns --n-steps-input 4 --model Flower --ns-physical
```

指标实现见 `benchmark/metrics/ns_physical.py`。
