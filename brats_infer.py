"""BraTS 2D 肿瘤分割推理脚本。

加载训练好的 best.pt，对一个病例目录（或整个数据目录）的全部轴位切片推理，
输出 3D NIfTI 分割结果；若目录含 seg.nii.gz，则同时计算并打印 Dice。

用法示例（详见 README.md）：
    # 注意力门模型，对整个数据目录推理
    python brats_infer.py --ckpt ./runs/attention/best.pt \
        --data_root /workspace/data/train --out ./preds

    # 指定单个病例 + 明确模型类型
    python brats_infer.py --ckpt ./runs/baseline/best.pt --model_type baseline \
        --data_root /workspace/data/train --case_id BraTS2021_00000 --out ./preds

说明：
  - 模型类型默认 auto，按 checkpoint 权重键名自动识别（model.* = 基线 U-Net，
    enc1.* = 注意力门 U-Net），也可手动用 --model_type 指定。
  - 预处理与训练完全一致：4 模态 z-score → 240×240 补到 256×256 → 取轴位切片。
  - 输出预测先去掉 8 像素 padding 还原到 240×240，再按原始 affine 存成 NIfTI。
"""
import argparse
import glob
import os

import nibabel as nib
import numpy as np
import torch
from monai.networks.nets import UNet

from brats_train_attention import AttentionUNet2D

MODS = ("flair", "t1", "t1ce", "t2")
PAD = 8  # 训练时 240 -> 256 的单侧 padding


def zscore(x):
    """非零体素做 z-score（与训练一致，背景 0 不参与统计）。"""
    mask = x > 0
    if mask.sum() > 0:
        x = (x - x[mask].mean()) / (x[mask].std() + 1e-8)
    return x


def load_case(case_dir):
    """读取一个病例，返回 (imgs, ref_nii, seg_bin)。

    imgs:   (D, 4, 256, 256) float32，供模型推理
    ref_nii: 原始 flair 的 NIfTI 对象（提供 affine/header）
    seg_bin: (D, 240, 240) uint8 或 None（无 seg 时）
    """
    paths = {}
    for key in MODS + ("seg",):
        found = glob.glob(os.path.join(case_dir, f"*{key}.nii.gz"))
        paths[key] = found[0] if found else None
    for key in MODS:
        if paths[key] is None:
            raise FileNotFoundError(f"{case_dir} 下找不到 {key} 模态")

    ref = nib.load(paths["flair"])
    vols = [np.asanyarray(nib.load(paths[k]).dataobj, dtype=np.float32) for k in MODS]
    imgs = np.stack([zscore(v) for v in vols], axis=-1)          # (H, W, D, 4)
    imgs = np.pad(imgs, ((PAD, PAD), (PAD, PAD), (0, 0), (0, 0)))
    imgs = np.transpose(imgs, (2, 3, 0, 1)).copy()               # (D, 4, 256, 256)

    seg_bin = None
    if paths["seg"] is not None:
        seg = np.asanyarray(nib.load(paths["seg"]).dataobj, dtype=np.float32)
        seg_bin = (seg > 0).astype(np.uint8)                     # (H, W, D)，肿瘤整体
    return imgs, ref, seg_bin


def build_model(ckpt_path, model_type, dev):
    """按 checkpoint 载入模型；auto 模式根据权重键名自动判别结构。"""
    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(f"找不到权重文件: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu")
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt

    if model_type == "auto":
        keys = list(state.keys())
        if any(k.startswith("model.") for k in keys):            # MONAI UNet 的权重前缀
            model_type = "baseline"
        elif any(k.startswith("enc1") for k in keys):            # 手写注意力门 U-Net
            model_type = "attention"
        else:
            raise RuntimeError("无法自动识别模型类型，请用 --model_type baseline/attention 指定")

    if model_type == "baseline":
        model = UNet(spatial_dims=2, in_channels=4, out_channels=2,
                     channels=(16, 32, 64, 128, 256), strides=(2, 2, 2, 2))
    else:
        model = AttentionUNet2D()

    model.load_state_dict(state)
    model.to(dev).eval()
    return model, model_type


def infer_volume(model, imgs, dev, batch_size=8):
    """逐 batch 推理，返回 (D, 240, 240) uint8 预测（已去 padding）。"""
    preds = []
    for i in range(0, len(imgs), batch_size):
        x = torch.from_numpy(imgs[i:i + batch_size]).to(dev)
        with torch.no_grad():
            out = model(x)                                       # (N, 2, 256, 256)
        p = torch.argmax(out, dim=1).cpu().numpy().astype(np.uint8)
        preds.append(p)
    pred = np.concatenate(preds, axis=0)                         # (D, 256, 256)
    return pred[:, PAD:-PAD, PAD:-PAD]                           # 还原到 240×240


def dice_score(pred, target, eps=1e-6):
    """numpy 版二分类 Dice，pred/target 为 0/1。"""
    pred = pred.astype(np.float32)
    target = target.astype(np.float32)
    inter = (pred * target).sum()
    denom = pred.sum() + target.sum()
    return float((2 * inter + eps) / (denom + eps))


def main():
    ap = argparse.ArgumentParser(description="BraTS 2D 肿瘤分割推理")
    ap.add_argument("--ckpt", required=True, help="训练得到的 best.pt 路径")
    ap.add_argument("--data_root", required=True, help="病例目录的父目录")
    ap.add_argument("--out", default="./preds", help="预测 NIfTI 输出目录")
    ap.add_argument("--model_type", default="auto", choices=["auto", "baseline", "attention"],
                    help="模型结构，默认 auto 自动识别")
    ap.add_argument("--case_id", default=None, help="只推理指定病例目录名，默认推理全部")
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--device", default="cuda", help="cuda 或 cpu")
    args = ap.parse_args()

    dev = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"device={dev}")
    model, mtype = build_model(args.ckpt, args.model_type, dev)
    print(f"model_type={mtype}  ckpt={args.ckpt}")

    if args.case_id:
        case_dirs = [os.path.join(args.data_root, args.case_id)]
        if not os.path.isdir(case_dirs[0]):
            raise FileNotFoundError(f"找不到病例目录: {case_dirs[0]}")
    else:
        case_dirs = sorted(c for c in glob.glob(os.path.join(args.data_root, "*"))
                           if os.path.isdir(c))
    if not case_dirs:
        raise RuntimeError(f"{args.data_root} 下没有病例目录")

    os.makedirs(args.out, exist_ok=True)
    dices = []
    for case_dir in case_dirs:
        case_id = os.path.basename(os.path.normpath(case_dir))
        imgs, ref, seg_bin = load_case(case_dir)
        pred = infer_volume(model, imgs, dev, args.batch_size)   # (D, 240, 240)
        pred_vol = np.transpose(pred, (1, 2, 0))                 # (H, W, D) 对齐原始空间

        out_path = os.path.join(args.out, f"{case_id}_pred.nii.gz")
        nib.save(nib.Nifti1Image(pred_vol, ref.affine, ref.header), out_path)

        msg = f"[{case_id}] 已保存 {out_path}"
        if seg_bin is not None:
            seg_vol = np.transpose(seg_bin, (1, 2, 0))           # (H, W, D)
            d = dice_score(pred_vol, seg_vol)
            dices.append(d)
            msg += f"  Dice={d:.4f}"
        print(msg)

    if dices:
        print(f"平均 Dice ({len(dices)} 例): {np.mean(dices):.4f}")
    print("推理完成。")


if __name__ == "__main__":
    main()
