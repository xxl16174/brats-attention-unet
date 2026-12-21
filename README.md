# BraTS 脑肿瘤 MRI 分割：注意力门 U-Net 与消融分析

《人工智能》课程项目 — 基于 BraTS2021 数据集的 2D 脑肿瘤分割实验，使用 PyTorch + MONAI 实现，包含基线 U-Net、注意力门 U-Net 与数据增强+早停三组对照实验。

## 实验结果

| 实验   | 方法                |  最佳验证 Dice |   相对基线  |
| ---- | ----------------- | :--------: | :-----: |
| Exp1 | 基线 2D U-Net       |   0.7193   |    —    |
| Exp2 | 注意力门 U-Net        | **0.7854** | +6.6 pp |
| Exp3 | U-Net + 数据增强 + 早停 |   0.7593   | +4.0 pp |

数据规模：26 例病例（21 训练 / 5 验证，按病例 8:2 划分）。注意力门方案最优；数据增强有效缓解基线暴露的过拟合（Exp3 在第 21 轮早停）。

---

## 1. 项目结构

```
brats-attention-unet/
├── README.md                    # 本文件：项目说明与运行指南
├── .gitignore                  # 忽略 __pycache__ / *.pyc / *.pt / runs/ / *.csv
├── download_data.sh             # BraTS 数据直链下载脚本（可断点续传）
├── brats_smoke_test.py          # 环境冒烟测试：CUDA/UNet/loss/反向传播
├── brats_ablation_smoke.py      # 注意力门模型前向/反向传播冒烟测试
├── brats_train_unet.py          # Exp1：基线 2D U-Net
├── brats_train_attention.py     # Exp2：注意力门 U-Net（含 AttentionGate 定义）
├── brats_train_aug.py           # Exp3：基线 + 数据增强 + 早停
└── brats_infer.py               # 推理脚本：加载 best.pt 输出分割 NIfTI
```

三个训练脚本共用同一套数据读取、预处理、损失函数与随机种子（42），**唯一差异是模型结构或训练策略**，以保证消融对比公平。

---

## 2. 依赖库安装

本次实验验证通过的版本（CUDA 12.1 环境）：

```
torch        2.13.0+cu132
monai        1.6.2
nibabel      5.5.0
numpy        <2.0
```

推荐安装步骤（在云平台 / 本地 GPU 环境中）：

```bash
# 1) PyTorch（与实验环境一致：torch 2.13.0 + CUDA 13.2，使用官方 cu132 whl 源；CPU 版去掉 --index-url 参数）
pip install torch==2.13.0 torchvision --index-url https://download.pytorch.org/whl/cu132

# 2) 其余依赖
pip install monai nibabel "numpy<2.0"

# 3) 验证安装
python -c "import torch, monai, nibabel, numpy; print('torch', torch.__version__, '| cuda', torch.cuda.is_available())"
```

> 说明：脚本只依赖上面四个库，无需额外安装 matplotlib / tqdm。日志以 CSV 形式落盘。

---

## 3. 数据准备

数据集：BraTS2021（[官方网站](https://www.mrbrains.com/)，需注册）或镜像数据集 `rocky93/BraTS_segmentation`。本项目使用 HuggingFace 镜像直链下载，`download_data.sh` 绕开 API 限流、已下载文件自动跳过、支持断点续传。

```bash
# 按需先修改脚本内的 DEST（默认 /workspace/data/train）与 CASES 列表
bash download_data.sh
```

下载后目录结构应为（每个病例一个文件夹，含 4 个模态 + 1 个标签）：

```
/workspace/data/train/
├── BraTS2021_00000/
│   ├── BraTS2021_00000_flair.nii.gz
│   ├── BraTS2021_00000_t1.nii.gz
│   ├── BraTS2021_00000_t1ce.nii.gz
│   ├── BraTS2021_00000_t2.nii.gz
│   └── BraTS2021_00000_seg.nii.gz
├── BraTS2021_00002/
└── ...
```

> 注意：数据文件（NIfTI）体积较大，**不包含在本仓库中**，请自行下载。若某个 `.nii.gz` 损坏（如 `is not a gzip file`），删除该病例目录后重跑即可。

---

## 4. 快速自检

无需真实数据，几秒到几十秒验证环境是否就绪：

```bash
python brats_smoke_test.py       # 验证 CUDA / MONAI U-Net / DiceCELoss / 反向传播，输出 OK
python brats_ablation_smoke.py   # 验证注意力门模型前向/反向传播，输出 OK
```

两个脚本都输出 `OK` 后再进入训练阶段。

---

## 5. 训练

三个实验命令如下（`--data_root` 指向第 3 步的数据目录）：

```bash
# Exp1：基线 2D U-Net
python brats_train_unet.py --data_root /workspace/data/train --epochs 30 \
    --batch_size 8 --out ./runs/baseline

# Exp2：注意力门 U-Net
python brats_train_attention.py --data_root /workspace/data/train --epochs 30 \
    --batch_size 4 --out ./runs/attention

# Exp3：基线 + 数据增强 + 早停
python brats_train_aug.py --data_root /workspace/data/train --epochs 30 \
    --batch_size 4 --patience 8 --out ./runs/aug
```

### 训练参数说明

| 参数             | 适用脚本                   |  默认值  | 含义                   |
| -------------- | ---------------------- | :---: | -------------------- |
| `--data_root`  | 全部训练脚本                 |  （必填） | 病例目录的父目录             |
| `--epochs`     | 全部训练脚本                 |   30  | 最大训练轮数               |
| `--batch_size` | 全部训练脚本                 | 8 / 4 | 批大小（注意力门与增强实验用 4）    |
| `--out`        | 全部训练脚本                 |   见上  | 输出目录                 |
| `--patience`   | 仅 `brats_train_aug.py` |   8   | 验证 Dice 连续 N 轮不提升则早停 |

### 训练输出

每个实验在 `--out` 目录生成两个文件：

- `log.csv` — 每轮 `epoch, train_loss, val_loss, val_dice`（`f.flush()` 边跑边落盘，防止中断丢失）
- `best.pt` — 按验证集 Dice 保存的最优权重（`{"epoch", "model", "dice"}`），而非最后一轮

训练时会按病例做 8:2 划分（随机种子 42），**绝不按切片划分**，避免同一病人数据泄漏导致指标虚高。控制台每轮打印 `epoch / loss / dice`，收敛后打印 `done. best dice=...`。

---

## 6. 推理

`brats_infer.py` 加载训练好的 `best.pt`，对病例的**全部轴位切片**推理，拼回 3D 体数据并保存为 NIfTI。若病例目录含 `seg.nii.gz`，会同时计算并打印 Dice。

```bash
# 对注意力门模型在整个数据目录上推理（模型类型自动识别）
python brats_infer.py --ckpt ./runs/attention/best.pt \
    --data_root /workspace/data/train --out ./preds

# 只推理单个病例，并显式指定模型类型
python brats_infer.py --ckpt ./runs/baseline/best.pt --model_type baseline \
    --data_root /workspace/data/train --case_id BraTS2021_00000 --out ./preds

# 无 GPU 时切到 CPU
python brats_infer.py --ckpt ./runs/attention/best.pt \
    --data_root /workspace/data/train --device cpu --out ./preds
```

### 推理参数说明

| 参数             |    默认值    | 含义                                           |
| -------------- | :-------: | -------------------------------------------- |
| `--ckpt`       |    （必填）   | 训练得到的 `best.pt` 路径                           |
| `--data_root`  |    （必填）   | 病例目录的父目录                                     |
| `--out`        | `./preds` | 预测 NIfTI 输出目录                                |
| `--model_type` |   `auto`  | `auto`/`baseline`/`attention`；auto 按权重键名自动判别 |
| `--case_id`    |     无     | 只推理指定病例目录名，默认推理全部                            |
| `--batch_size` |     8     | 推理批大小                                        |
| `--device`     |   `cuda`  | `cuda` 或 `cpu`（无 GPU 时自动回退 CPU）              |

输出文件命名为 `<病例ID>_pred.nii.gz`，保存在 `--out` 目录，与原始影像使用相同 affine/header，可直接用 ITK-SNAP 等工具叠加查看。所有病例推理完会打印平均 Dice。

---

## 7. 复现要点与已知问题

- **随机种子**：所有脚本固定 `seed=42`；改动种子会改变病例划分顺序，需三组实验同步修改才有可比性。
- **任务定义**：先按二分类跑通（肿瘤整体 = 前景，标签 `seg>0`），未区分水肿/增强/坏死子区域。
- **切片筛选**：只保留含肿瘤的切片（上册最多 80 张/病例），避免全背景切片淹没信号。
- **Dice 计算**：手写 `binary_dice`，不依赖 MONAI 的 `AsDiscrete/DiceMetric`（规避其与 one-hot 标签的兼容问题）。
- **MODEL 类型自动识别**：`brats_infer.py` 通过权重键名前缀判别（`model.*` → 基线，`enc1.*` → 注意力门）；若自定义模型请显式传 `--model_type`。

---

## 8. 引用

- Ronneberger O, et al. U-Net: Convolutional Networks for Biomedical Image Segmentation. MICCAI 2015.
- Oktay O, et al. Attention U-Net: Learning Where to Look for the Pancreas. MIDL 2018.
- Baid U, et al. The RSNA-ASNR-MICCAI BraTS 2021 Benchmark. arXiv:2107.02314, 2021.
- Cardoso M J, et al. MONAI: An Open-Source Framework for Deep Learning in Healthcare. arXiv:2211.02701, 2022.
