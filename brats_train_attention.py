"""BraTS 2D Attention U-Net 训练（消融实验 Exp2：跳跃连接引入注意力门）。

与基线 brats_train_unet.py 的差异仅在模型结构（加注意力门），
数据划分、损失函数、优化器、超参、随机种子完全一致，保证消融对比公平。

用法：
    python brats_train_attention.py --data_root /workspace/data/train --epochs 30 --batch_size 4 --out ./runs/attention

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
import torch.nn as nn
from monai.losses import DiceCELoss
from torch.utils.data import DataLoader, Dataset


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def zscore(x):
    """非零体素做 z-score 归一化（MRI 背景为 0，不参与统计）。"""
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


# ---------------- 注意力门 U-Net ----------------
class AttentionGate(nn.Module):
    """注意力门：用深层语义 g 给浅层跳跃特征 x 打权重，抑制无关区域。"""
    def __init__(self, F_g, F_l, F_int):
        super().__init__()
        self.W_g = nn.Sequential(nn.Conv2d(F_g, F_int, 1, bias=False), nn.BatchNorm2d(F_int))
        self.W_x = nn.Sequential(nn.Conv2d(F_l, F_int, 1, bias=False), nn.BatchNorm2d(F_int))
        self.psi = nn.Sequential(nn.Conv2d(F_int, 1, 1, bias=False), nn.BatchNorm2d(1), nn.Sigmoid())
        self.relu = nn.ReLU(inplace=True)

    def forward(self, g, x):
        # 深层 g 的空间尺寸小于跳跃特征 x，先上采样对齐（否则相加形状不匹配）
        if g.shape[-2:] != x.shape[-2:]:
            g = nn.functional.interpolate(g, size=x.shape[-2:], mode="bilinear", align_corners=True)
        g1 = self.W_g(g)
        x1 = self.W_x(x)
        psi = self.relu(g1 + x1)
        psi = self.psi(psi)
        return x * psi


class DoubleConv(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_c, out_c, 3, padding=1, bias=False), nn.BatchNorm2d(out_c), nn.ReLU(inplace=True),
            nn.Conv2d(out_c, out_c, 3, padding=1, bias=False), nn.BatchNorm2d(out_c), nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.conv(x)


class AttentionUNet2D(nn.Module):
    """4 层编码器-解码器 + 瓶颈，跳跃连接处各加一个注意力门；通道数与基线一致。"""
    def __init__(self, in_channels=4, out_channels=2, channels=(16, 32, 64, 128, 256)):
        super().__init__()
        c1, c2, c3, c4, c5 = channels
        self.pool = nn.MaxPool2d(2)
        self.enc1 = DoubleConv(in_channels, c1)
        self.enc2 = DoubleConv(c1, c2)
        self.enc3 = DoubleConv(c2, c3)
        self.enc4 = DoubleConv(c3, c4)
        self.bottleneck = DoubleConv(c4, c5)
        self.att4 = AttentionGate(c5, c4, c4)
        self.att3 = AttentionGate(c4, c3, c3)
        self.att2 = AttentionGate(c3, c2, c2)
        self.att1 = AttentionGate(c2, c1, c1)
        self.up4 = nn.ConvTranspose2d(c5, c4, 2, stride=2)
        self.dec4 = DoubleConv(c4 * 2, c4)
        self.up3 = nn.ConvTranspose2d(c4, c3, 2, stride=2)
        self.dec3 = DoubleConv(c3 * 2, c3)
        self.up2 = nn.ConvTranspose2d(c3, c2, 2, stride=2)
        self.dec2 = DoubleConv(c2 * 2, c2)
        self.up1 = nn.ConvTranspose2d(c2, c1, 2, stride=2)
        self.dec1 = DoubleConv(c1 * 2, c1)
        self.outc = nn.Conv2d(c1, out_channels, 1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        b = self.bottleneck(self.pool(e4))

        g = b
        u = self.up4(g); a = self.att4(g, e4); d4 = self.dec4(torch.cat([a, u], dim=1))
        g = d4
        u = self.up3(g); a = self.att3(g, e3); d3 = self.dec3(torch.cat([a, u], dim=1))
        g = d3
        u = self.up2(g); a = self.att2(g, e2); d2 = self.dec2(torch.cat([a, u], dim=1))
        g = d2
        u = self.up1(g); a = self.att1(g, e1); d1 = self.dec1(torch.cat([a, u], dim=1))
        return self.outc(d1)


def load_case(case_dir):
    """读取一个病例 4 模态 + 标签，返回轴位 2D 切片数组。"""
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
    imgs = np.pad(imgs, ((8, 8), (8, 8), (0, 0), (0, 0)))  # 240 -> 256
    seg = np.pad(seg, ((8, 8), (8, 8), (0, 0)))
    imgs = np.transpose(imgs, (2, 3, 0, 1)).copy()         # (D, 4, H, W)
    labels = np.transpose((seg > 0).astype(np.float32), (2, 0, 1)).copy()
    return imgs, labels


class SliceDataset(Dataset):
    def __init__(self, cases, max_slices_per_case=80):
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
        print(f"dataset: {len(self.y)} slices from {len(cases)} cases")

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        x = torch.from_numpy(self.x[i])
        y = torch.from_numpy(self.y[i][None].astype(np.int64))
        return x, y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--out", default="./runs/attention")
    args = ap.parse_args()

    set_seed(42)
    os.makedirs(args.out, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={dev}")

    # 按病例 8:2 划分，与基线完全相同的划分方式（随机种子 42）
    cases = sorted(c for c in glob.glob(os.path.join(args.data_root, "*")) if os.path.isdir(c))
    if len(cases) < 5:
        raise RuntimeError(f"病例数太少（{len(cases)}）")
    random.shuffle(cases)
    n_val = max(1, int(0.2 * len(cases)))
    train_cases, val_cases = cases[n_val:], cases[:n_val]
    print(f"train/val cases: {len(train_cases)}/{len(val_cases)}")

    train_ds = SliceDataset(train_cases)
    val_ds = SliceDataset(val_cases)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, num_workers=2, pin_memory=True)

    model = AttentionUNet2D().to(dev)
    loss_fn = DiceCELoss(to_onehot_y=True, softmax=True)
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
                torch.save({"epoch": ep, "model": model.state_dict(), "dice": dice},
                           os.path.join(args.out, "best.pt"))
    print(f"done. best dice={best:.4f}  ->  {args.out}/best.pt")


if __name__ == "__main__":
    main()
