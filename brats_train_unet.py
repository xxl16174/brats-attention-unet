"""BraTS 2D U-Net 基线训练（先做二分类：肿瘤 vs 背景）。

用法：
    python brats_train_unet.py --data_root /path/to/BraTS2020/train --epochs 30 --out ./runs/baseline

目录结构假设（BraTS 2020/2021 常见格式）：
    data_root/BraTS20_Training_001/BraTS20_Training_001_flair.nii.gz
    data_root/BraTS20_Training_001/BraTS20_Training_001_t1.nii.gz
    data_root/BraTS20_Training_001/BraTS20_Training_001_t1ce.nii.gz
    data_root/BraTS20_Training_001/BraTS20_Training_001_t2.nii.gz
    data_root/BraTS20_Training_001/BraTS20_Training_001_seg.nii.gz

若你的 BraTS 届次目录结构不同，只需改 load_case() 里的文件名匹配规则。

产物（全部写到 --out 目录，停机前确认已落盘）：
    log.csv     每 epoch 的 train_loss / val_loss / val_dice
    best.pt     按验证集 Dice 保存的最优权重（含 epoch / model / dice）
"""
import argparse
import csv
import glob
import os
import random

import nibabel as nib
import numpy as np
import torch
from monai.losses import DiceCELoss
from monai.networks.nets import UNet
from torch.utils.data import DataLoader, Dataset


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def zscore(x):
    """非零体素做 z-score 归一化（MRI 背景为 0，不应参与统计）。"""
    mask = x > 0
    if mask.sum() > 0:
        x = (x - x[mask].mean()) / (x[mask].std() + 1e-8)
    return x


def binary_dice(pred, target, eps=1e-6):
    """手算二分类 Dice（前景=肿瘤），避免依赖 MONAI 的 AsDiscrete/DiceMetric API。
    pred/target 形状均为 [N,1,H,W]，值为 0/1。"""
    pred = pred.float()
    target = target.float()
    dims = tuple(range(1, pred.ndim))          # 对 batch 之外的所有维求和
    inter = (pred * target).sum(dim=dims)
    denom = pred.sum(dim=dims) + target.sum(dim=dims)
    return ((2 * inter + eps) / (denom + eps)).mean().item()


def load_case(case_dir):
    """读取一个病例的 4 个模态 + 标签，返回轴位 2D 切片数组。"""
    paths = {}
    for key in ("flair", "t1", "t1ce", "t2", "seg"):
        found = glob.glob(os.path.join(case_dir, f"*{key}.nii.gz"))
        if not found:
            raise FileNotFoundError(f"{case_dir} 下找不到 {key} 模态")
        paths[key] = found[0]

    vols = [np.asanyarray(nib.load(paths[k]).dataobj, dtype=np.float32)
            for k in ("flair", "t1", "t1ce", "t2")]
    seg = np.asanyarray(nib.load(paths["seg"]).dataobj, dtype=np.float32)

    imgs = np.stack([zscore(v) for v in vols], axis=-1)   # (H, W, D, 4)
    # BraTS 原始轴面为 240x240，pad 到 256x256
    imgs = np.pad(imgs, ((8, 8), (8, 8), (0, 0), (0, 0)))
    seg = np.pad(seg, ((8, 8), (8, 8), (0, 0)))

    imgs = np.transpose(imgs, (2, 3, 0, 1)).copy()          # (D, 4, H, W)
    labels = np.transpose((seg > 0).astype(np.float32), (2, 0, 1)).copy()  # (D, H, W)，肿瘤整体为 1
    return imgs, labels


class SliceDataset(Dataset):
    def __init__(self, cases, max_slices_per_case=80):
        self.x, self.y = [], []
        for c in cases:
            imgs, labels = load_case(c)
            idx = np.where(labels.sum((1, 2)) > 0)[0]   # 只保留有肿瘤的切片，避免全背景淹没信号
            if len(idx) == 0:
                continue
            if len(idx) > max_slices_per_case:
                sel = np.linspace(0, len(idx) - 1, max_slices_per_case).astype(int)
                idx = idx[sel]
            self.x.append(imgs[idx])
            self.y.append(labels[idx])
        if not self.x:
            raise RuntimeError("没有加载到任何有肿瘤的切片，请检查数据路径/目录结构")
        self.x = np.concatenate(self.x)
        self.y = np.concatenate(self.y)
        print(f"dataset: {len(self.y)} slices from {len(cases)} cases")

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        # 标签补出通道维：DiceCELoss 要求 [N,1,H,W]，而切片本身是 [H,W]
        x = torch.from_numpy(self.x[i])
        y = torch.from_numpy(self.y[i][None].astype(np.int64))  # [H,W] -> [1,H,W]
        return x, y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True, help="BraTS 病例目录的父目录")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--out", default="./runs/baseline")
    args = ap.parse_args()

    set_seed(42)
    os.makedirs(args.out, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={dev}")

    # 按病例划分（绝不按切片划分，避免同一病人数据泄漏导致指标虚高）
    cases = sorted(c for c in glob.glob(os.path.join(args.data_root, "*")) if os.path.isdir(c))
    if len(cases) < 5:
        raise RuntimeError(f"病例数太少（{len(cases)}），至少准备 5 个以上病例目录")
    random.shuffle(cases)
    n_val = max(1, int(0.2 * len(cases)))
    train_cases, val_cases = cases[n_val:], cases[:n_val]
    print(f"train/val cases: {len(train_cases)}/{len(val_cases)}")

    train_ds = SliceDataset(train_cases)
    val_ds = SliceDataset(val_cases)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, num_workers=2, pin_memory=True)

    model = UNet(spatial_dims=2, in_channels=4, out_channels=2,
                 channels=(16, 32, 64, 128, 256), strides=(2, 2, 2, 2)).to(dev)
    loss_fn = DiceCELoss(to_onehot_y=True, softmax=True)   # Dice + BCE，缓解肿瘤占比小导致的全背景预测
    optim = torch.optim.AdamW(model.parameters(), lr=1e-4)

    best = -1.0
    with open(os.path.join(args.out, "log.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_loss", "val_loss", "val_dice"])

        for ep in range(1, args.epochs + 1):
            model.train()
            tl = 0.0
            for x, y in train_loader:
                x, y = x.to(dev), y.to(dev)
                optim.zero_grad()
                loss = loss_fn(model(x), y)
                loss.backward()
                optim.step()
                tl += loss.item() * len(x)
            tl /= len(train_ds)

            model.eval()
            vl = 0.0
            dice_sum = 0.0
            with torch.no_grad():
                for x, y in val_loader:
                    x, y = x.to(dev), y.to(dev)
                    out = model(x)                       # [N,2,H,W] 未激活的 logits
                    vl += loss_fn(out, y).item() * len(x)
                    pred = torch.argmax(out, dim=1, keepdim=True)  # [N,1,H,W]，前景=1
                    dice_sum += binary_dice(pred, y) * len(x)
            vl /= len(val_ds)
            dice = dice_sum / len(val_ds)

            writer.writerow([ep, f"{tl:.4f}", f"{vl:.4f}", f"{dice:.4f}"])
            f.flush()   # 边跑边落盘，防止实例中断丢失日志
            print(f"epoch {ep:02d}/{args.epochs}  loss {tl:.4f}/{vl:.4f}  dice {dice:.4f}")

            if dice > best:   # 按验证集 Dice 存最优权重，而不是最后一个 epoch
                best = dice
                torch.save({"epoch": ep, "model": model.state_dict(), "dice": dice},
                           os.path.join(args.out, "best.pt"))

    print(f"done. best dice={best:.4f}  ->  {args.out}/best.pt")


if __name__ == "__main__":
    main()
