"""消融实验冒烟测试：验证手写注意力门 U-Net 的前向/反向传播形状正确。
不依赖真实数据，几秒钟出结果。跑通后再跑完整训练。

用法（需与 brats_train_attention.py 放在同一目录）：
    python brats_ablation_smoke.py
"""
import torch

from brats_train_attention import AttentionUNet2D


def main():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", dev)

    m = AttentionUNet2D().to(dev)
    x = torch.randn(2, 4, 256, 256, device=dev)
    out = m(x)
    print("output shape:", tuple(out.shape))
    assert out.shape == (2, 2, 256, 256), f"输出形状错误: {out.shape}"

    # 验证反向传播（模拟一次 loss）
    target = torch.randint(0, 2, (2, 1, 256, 256), device=dev)
    from monai.losses import DiceCELoss
    loss = DiceCELoss(to_onehot_y=True, softmax=True)(out, target)
    loss.backward()
    print(f"loss={loss.item():.4f}")
    print("OK: 注意力门 U-Net 前向/反向传播均正常，可以跑完整训练。")


if __name__ == "__main__":
    main()
