"""BraTS 2D U-Net + 数据增强 + 早停（消融实验 Exp3：针对基线暴露的过拟合）。

模型与基线完全相同（MONAI UNet），仅在训练集引入随机几何增强 + 早停，
数据划分、损失、优化器、超参、种子与基线一致，保证消融对比公平。

用法：
    python brats_train_aug.py --data_root /workspace/data/train --epochs 30 --batch_size 4 \
        --patience 8 --out ./runs/aug

产物（写到 --out 目录）：
    log.csv   每 epoch 的 train_loss / val_loss / val_dice
    best.pt   按验证集 Dice 保存的最优权重

目录结构同基线：data_root/BraTS2021_xxxxx/{flair,t1,t1ce,t2,seg}.nii.gz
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
    mask = x > 0
    if mask.sum() > 0:
        x = (x - x[mask].mean()) / (x[mask].std() + 1e-8)
    return x


def binary_dice(pred, target, eps=1e-6):
    """手算二分类 Dice（前景=肿瘤），pred/target 形状 [N,1,H,W]，值 0/1。"""
    pred = pred.float()
    target = target.float()
    dims = tuple(range(1, pred.ndim))
    inter = (pred * target).sum(dim=dims)
    denom = pred.sum(dim=dims) + target.sum(dim=dims)
    return ((2 * inter + eps) / (denom + eps)).mean().item()


def augment(x, y):
    """对单张 2D 切片做同样的随机几何变换（图像与标签同步，保证对齐）。
    x: (4,H,W), y: (H,W)。"""
    # 随机水平/垂直翻转
    if np.random.rand() < 0.5:
        x = np.flip(x, axis=-1).copy()
        y = np.flip(y, axis=-1).copy()
    if np.random.rand() < 0.5:
        x = np.flip(x, axis=-2).copy()
        y = np.flip(y, axis=-2).copy()
    # 随机 90° 旋转 k 次
    k = np.random.randint(0, 4)
    if k:
        x = np.rot90(x, k, axes=(-2, -1)).copy()
        y = np.rot90(y, k, axes=(-2, -1)).copy()
    return x, y


def load_case(case_dir):
    paths = {}
    for key in ("flair", "t1", "t1ce", "t2", "seg"):
        found = glob.glob(os.path.join(case_dir, f"*{key}.nii.gz"))
        if not found:
            raise FileNotFoundError(f"{case_dir} 下找不到 {key} 模态")
        paths[key] = found[0]
    vols = [np.asanyarray(nib.load(paths[k]).dataobj, dtype=np.float32)
            for k in ("flair", "t1", "t1ce", "t2")]
    seg = np.asanyarray(nib.load(paths["seg"]).dataobj, dtype=np.float32)
    imgs = np.stack([zscore(v) for v in vols], axis=-1)
    imgs = np.pad(imgs, ((8, 8), (8, 8), (0, 0), (0, 0)))
    seg = np.pad(seg, ((8, 8), (8, 8), (0, 0)))
    imgs = np.transpose(imgs, (2, 3, 0, 1)).copy()
    labels = np.transpose((seg > 0).astype(np.float32), (2, 0, 1)).copy()
    return imgs, labels


class SliceDataset(Dataset):
    def __init__(self, cases, train=True, max_slices_per_case=80):
        self.train = train
        self.x, self.y = [], []
        for c in cases:
            imgs, labels = load_case(c)
            idx = np.where(labels.sum((1, 2)) > 0)[0]
            if len(idx) == 0:
                continue
            if len(idx) > max_slices_per_case:
                sel = np.linspace(0, len(idx) - 1, max_slices_per_case).astype(int)
                idx = idx[sel]
            self.x.append(imgs[idx])
            self.y.append(labels[idx])
        if not self.x:
            raise RuntimeError("没有加载到任何有肿瘤的切片")
        self.x = np.concatenate(self.x)
        self.y = np.concatenate(self.y)
        print(f"dataset: {len(self.y)} slices from {len(cases)} cases (aug={train})")

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        x, y = self.x[i], self.y[i]
        if self.train:                      # 仅训练集增强；验证/测试集保持原样
            x, y = augment(x, y)
        return torch.from_numpy(x), torch.from_numpy(y[None].astype(np.int64))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--patience", type=int, default=8, help="验证 Dice 连续 N epoch 不提升则早停")
    ap.add_argument("--out", default="./runs/aug")
    args = ap.parse_args()

    set_seed(42)
    os.makedirs(args.out, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={dev}")

    cases = sorted(c for c in glob.glob(os.path.join(args.data_root, "*")) if os.path.isdir(c))
    if len(cases) < 5:
        raise RuntimeError(f"病例数太少（{len(cases)}）")
    random.shuffle(cases)
    n_val = max(1, int(0.2 * len(cases)))
    train_cases, val_cases = cases[n_val:], cases[:n_val]
    print(f"train/val cases: {len(train_cases)}/{len(val_cases)}")

    train_ds = SliceDataset(train_cases, train=True)
    val_ds = SliceDataset(val_cases, train=False)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, num_workers=2, pin_memory=True)

    model = UNet(spatial_dims=2, in_channels=4, out_channels=2,
                 channels=(16, 32, 64, 128, 256), strides=(2, 2, 2, 2)).to(dev)
    loss_fn = DiceCELoss(to_onehot_y=True, softmax=True)
    optim = torch.optim.AdamW(model.parameters(), lr=1e-4)

    best = -1.0
    no_improve = 0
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
                    out = model(x)
                    vl += loss_fn(out, y).item() * len(x)
                    pred = torch.argmax(out, dim=1, keepdim=True)
                    dice_sum += binary_dice(pred, y) * len(x)
            vl /= len(val_ds)
            dice = dice_sum / len(val_ds)

            writer.writerow([ep, f"{tl:.4f}", f"{vl:.4f}", f"{dice:.4f}"])
            f.flush()
            print(f"epoch {ep:02d}/{args.epochs}  loss {tl:.4f}/{vl:.4f}  dice {dice:.4f}")

            if dice > best:
                best = dice
                no_improve = 0
                torch.save({"epoch": ep, "model": model.state_dict(), "dice": dice},
                           os.path.join(args.out, "best.pt"))
            else:
                no_improve += 1

            if no_improve >= args.patience:
                print(f"early stop at epoch {ep} (no improvement for {args.patience} epochs)")
                break
    print(f"done. best dice={best:.4f}  ->  {args.out}/best.pt")


if __name__ == "__main__":
    main()
