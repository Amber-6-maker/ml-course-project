# 视网膜血管分割：clDice 的复现、统一口径再评估与拓扑诊断

本仓库是《机器学习》课程项目报告「拓扑保持的视网膜血管分割」的配套代码。
它做三件事，全部可以端到端重跑：

1. **数据层审计**：对课程提供的 20 张 565×584 标注图像统计 FOV 占比、血管像素占比、
   半径分布、连通域/孔洞与骨架长度（`scripts/audit_data.py`）。
2. **方法层实现**：按 Shit et al., *clDice* (CVPR 2021) 原文与附录 G 的参考代码重新实现
   可微软骨架化 `soft_skel` 与 `soft_cldice`，并给出 CPU 单测（`tests/test_cldice.py`）。
3. **分析层 / 验证层**：用同一评价口径（pred 与 GT 都经 `bilinear 512 → >0` 编码后在 512 网格上算 Dice，
   FOV 外置零）复算 5 折 OOF，并同时报告原生分辨率上的 clDice 指标、Betti 误差、细血管召回
   与配对 bootstrap 置信区间（`scripts/evaluate.py`）。

## 目录

```
src/losses.py        BCE / soft-Dice / 加权 BCE / clDice（含旧实现的对照）
src/metrics.py       官方口径 Dice、clDice 指标、Betti 误差、细血管召回
src/common.py        路径、fold 划分、TTA、官方编码等工具
src/data.py          数据集与读取
scripts/train.py     5 折训练（U-Net / ResNet34 编码器，512 输入）
scripts/evaluate.py  统一口径复算 OOF + 拓扑指标 + 配对 bootstrap
scripts/audit_data.py       数据层审计
scripts/protocol_sensitivity.py  同一预测在不同评价口径下的 Dice
tests/test_cldice.py CPU 单测（11 项）
results/             以上脚本产出的 JSON
```

## 实验设置

- 数据：课程提供的 `segmentation/train/{image,label}` 20 张；输入 565×584 RGB，3 通道；
  FOV 由亮度 > 0 的通道得到。
- 训练：segmentation\_models\_pytorch 的 `Unet(encoder_name='resnet34', encoder_weights='imagenet')`，
  epochs=100，batch=2，AdamW lr=1e-3，OneCycleLR，cosine，flip/rot90 增强，AMP，
  5 折（seed=42，每折两个重复样本）。
- 损失：`BCE + softDice + λ·(1 − soft_cldice)`，λ=0.3；骨干/轮数/增强与基线完全相同，
  唯一变量是拓扑项。
- 评价：`scripts/evaluate.py` 的 G0 口径（见上）；TTA = 水平翻转平均。

## 复现

```bash
pip install -r requirements.txt
export VESSEL_DATA=/path/to/segmentation        # 含 train/image, train/label
python tests/test_cldice.py
python scripts/audit_data.py
python scripts/train.py --tag cldice512 --size 512 --epochs 100 --bs 2 \
    --loss bcedicecldice --cld_w 0.3 --reps 2 --folds 5 --seed 42
python scripts/evaluate.py --tags ab512 w512 cldice512
```

`runs/<tag>/` 下保存每折的验证概率 `probs_fold{i}.npz`（键 `p_01`…`p_20` 为原图，
`t_01`… 为 TTA），`summary.json` 汇总每一折的分数。

## 结果（`results/oof_eval.json`，TTA 概率）

| tag | 内容 | Dice@best thr | 原生 Dice | clDice 指标 | β0 误差 | β1 误差 | 细血管召回 |
|---|---|---|---|---|---|---|---|
| ab512 | BCE+Dice 基线 | 0.8242 | 0.8016 | 0.8150 | 55.45 | 31.25 | 0.7863 |
| w512 | 血管宽度加权 BCE（负结果，见报告） | 0.8253 | 0.7991 | 0.8179 | 48.90 | 30.60 | 0.7932 |
| ens512 | 两者等权融合 | 0.8255 | 0.8011 | 0.8173 | 49.85 | 31.00 | 0.7899 |
| cldice512 | 正确 clDice 项（λ=0.3） | 见 `results/oof_eval.json` | | | | | |

> 绝对数值只能在 G0 口径内互相比较；同一预测在不同口径下可差 ~8 个 Dice 点，
> 见 `results/protocol_sensitivity.json` 与报告第 3 节。

## 许可与数据

数据来自课程平台（DRIVE 派生），**不随仓库分发**；仓库只含代码、结果 JSON 与派生图。
