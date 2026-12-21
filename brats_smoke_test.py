"""环境与模型冒烟测试：不需要真实数据，30 秒内验证 CUDA / MONAI / U-Net / loss / 反向传播。

用法：python brats_smoke_test.py
"""
import random
import numpy as np
import torch
from monai.networks.nets import UNet
from monai.losses import DiceCELoss


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


set_seed()
print(f"torch={torch.__version__}  cuda={torch.version.cuda}  available={torch.cuda.is_available()}")
assert torch.cuda.is_available(), "CUDA 不可用：检查驱动 / 镜像 / 宿主机是否分配了 GPU"
dev = torch.device("cuda")
print(f"GPU: {torch.cuda.get_device_name(0)}")

# 2D U-Net：4 输入通道（BraTS 的 flair/t1/t1ce/t2），2 输出通道（背景 + 肿瘤，先按二分类跑通）
model = UNet(
    spatial_dims=2,
    in_channels=4,
    out_channels=2,
    channels=(16, 32, 64, 128, 256),
    strides=(2, 2, 2, 2),
).to(dev)

x = torch.randn(2, 4, 256, 256, device=dev)
y = torch.randint(0, 2, (2, 1, 256, 256), device=dev)  # 整数标签，DiceCELoss 内部 one-hot
loss_fn = DiceCELoss(to_onehot_y=True, softmax=True)

out = model(x)
loss = loss_fn(out, y)
loss.backward()

print(f"output={tuple(out.shape)}  loss={loss.item():.4f}")
print("OK: 环境、模型、loss、反向传播均正常，可以进入数据阶段。")
