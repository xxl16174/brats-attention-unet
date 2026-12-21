# BraTS 脑肿瘤 MRI 分割：注意力门 U-Net 与消融分析

《人工智能》课程项目 — 基于 BraTS2021 数据集的 2D 脑肿瘤分割实验，使用 PyTorch + MONAI 实现。

## 实验结果

| 实验 | 方法 | 最佳验证 Dice |
|------|------|---------------|
| Exp1 | 基线 2D U-Net | 0.7193 |
| Exp2 | 注意力门 U-Net | **0.7854** (+6.6pp) |
| Exp3 | U-Net + 数据增强 + 早停 | 0.7593 (+4.0pp) |

数据：26 例病例（21 训练 / 5 验证，按病例 8:2 划分）。注意力门方案最优；数据增强有效缓解过拟合（第 21 轮早停）。

## 环境

```
torch 2.13.0+cu132 | monai 1.6.2 | nibabel 5.5.0
```

## 文件说明

- `brats_smoke_test.py` — 环境与模型冒烟测试（CUDA/UNet/loss/反向传播），无需真实数据
- `brats_train_unet.py` — 基线 2D U-Net 训练脚本
- `brats_train_attention.py` — 注意力门 U-Net（Exp2），手写 AttentionGate
- `brats_train_aug.py` — 基线 + 数据增强 + 早停（Exp3）
- `brats_ablation_smoke.py` — 注意力门模型前/反向传播冒烟测试
- `download_data.sh` — BraTS 数据直链下载脚本（绕开 HF API 限流，可断点续传）

## 使用方法

```bash
# 0. 环境冒烟测试
python brats_smoke_test.py
python brats_ablation_smoke.py

# 1. 下载数据（路径写死为 /workspace/data/train，按需修改）
bash download_data.sh

# 2. 训练三个实验
python brats_train_unet.py --data_root /workspace/data/train --epochs 30 --out ./runs/baseline
python brats_train_attention.py --data_root /workspace/data/train --epochs 30 --batch_size 4 --out ./runs/attention
python brats_train_aug.py --data_root /workspace/data/train --epochs 30 --batch_size 4 --patience 8 --out ./runs/aug
```

每个实验输出 `log.csv`（每轮 loss/dice）与 `best.pt`（按验证 Dice 保存的最优权重）。

## 数据

BraTS2021 公开数据集，通过 HuggingFace 镜像 `rocky93/BraTS_segmentation` 下载。数据文件（NIfTI）不纳入本仓库，请自行下载。
