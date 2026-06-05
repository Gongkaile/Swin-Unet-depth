import os
import numpy as np
import torch
import rasterio
from rasterio.windows import Window
from tqdm import tqdm
from types import SimpleNamespace

from networks.vision_transformer import SwinUnet as ViT_seg
from config import get_config

# ============================
# 输入影像路径
# ============================
vv_tif = r"E:\SAR涌浪识别\image-08\SAR归一化数据\VV-191118_norm.tif"
lambda_256_tif = r"E:\SAR涌浪识别\image-08\数据集构建\191118\191118-256-wavelength-ln-10m.tif"
lambda_192_tif = r"E:\SAR涌浪识别\image-08\数据集构建\191118\191118-192-wavelength-ln-10m.tif"
lambda_128_tif = r"E:\SAR涌浪识别\image-08\数据集构建\191118\191118-128-wavelength-ln-10m.tif"

# Swin‑UNet 权重
weight_path = r"D:\deeplearning\Swin-Unet-main\model_out\custom\exp11\best_model.pth"

# 输出路径
out_tif = r"E:\SAR涌浪识别\image-08\水深输出结果\191118-swin-ln-11.tif"

patch_size = 256
stride = 64

feature_paths = [vv_tif, lambda_256_tif, lambda_192_tif, lambda_128_tif]
feature_srcs = [rasterio.open(p) for p in feature_paths]

# ============================
# 计算公共范围
# ============================
def intersect_bounds(b1, b2):
    return rasterio.coords.BoundingBox(
        left=max(b1.left, b2.left),
        bottom=max(b1.bottom, b2.bottom),
        right=min(b1.right, b2.right),
        top=min(b1.top, b2.top)
    )

common_bounds = feature_srcs[0].bounds
for src in feature_srcs[1:]:
    common_bounds = intersect_bounds(common_bounds, src.bounds)

ref = feature_srcs[0]
common_window = rasterio.windows.from_bounds(
    *common_bounds,
    transform=ref.transform
)

H = int(common_window.height)
W = int(common_window.width)

# ============================
# ⭐ 构建“输入数据重叠区域 mask”
# ============================
overlap_mask = np.ones((H, W), dtype=bool)

for src in feature_srcs:
    arr = src.read(1, window=common_window).astype("float32")
    overlap_mask &= np.isfinite(arr)  # 所有通道必须有效

# ============================
# 滑窗范围（完整覆盖）
# ============================
rows = list(range(0, H - patch_size + 1, stride))
cols = list(range(0, W - patch_size + 1, stride))

# ============================
# Swin‑UNet config
# ============================
args = SimpleNamespace(
    cfg=r"configs/swin_tiny_patch4_window8_256_custom.yaml",
    opts=None,

    batch_size=1,
    num_classes=1,
    img_size=patch_size,

    zip=None,
    cache_mode="part",
    accumulation_steps=0,
    use_checkpoint=False,
    amp_opt_level="O1",
    tag=None,
    eval=False,
    throughput=False,

    resume=None,
    deterministic=1,
    seed=1234,
    n_gpu=1,
)

config = get_config(args)

# ============================
# 初始化模型
# ============================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = ViT_seg(config, img_size=patch_size, num_classes=1).to(device)

state = torch.load(weight_path, map_location=device)
if isinstance(state, dict) and "model" in state:
    state = state["model"]
model.load_state_dict(state)
model.eval()

# ============================
# 输出矩阵
# ============================
pred_map = np.zeros((H, W), dtype=np.float32)
count_map = np.zeros((H, W), dtype=np.float32)

# ============================
# 预测函数（patch 必须全有效）
# ============================
def predict_patch(row, col):
    # patch 内必须全部有效，否则跳过
    patch_mask = overlap_mask[row:row+patch_size, col:col+patch_size]
    if not patch_mask.all():   # ⭐ 关键修改：必须全为 True
        return

    win = Window(
        col + int(common_window.col_off),
        row + int(common_window.row_off),
        patch_size,
        patch_size
    )

    channels = []
    for src in feature_srcs:
        patch = src.read(1, window=win).astype("float32")
        channels.append(patch)

    X = np.stack(channels, axis=0)
    X = torch.from_numpy(X).unsqueeze(0).to(device)

    with torch.no_grad():
        pred = model(X).squeeze().cpu().numpy()

    pred_map[row:row+patch_size, col:col+patch_size] += pred
    count_map[row:row+patch_size, col:col+patch_size] += 1

# ============================
# 滑窗预测
# ============================
print("开始 Swin‑UNet 全有效 patch 预测...")

for r in tqdm(rows, desc="Rows"):
    for c in cols:
        predict_patch(r, c)

print("预测完成，开始融合...")

# ============================
# 融合
# ============================
count_map[count_map == 0] = 1
final_pred = pred_map / count_map

# 非重叠区域设为 NaN
final_pred[~overlap_mask] = np.nan

# ============================
# 保存结果
# ============================
profile = ref.profile
profile.update({
    "height": H,
    "width": W,
    "count": 1,
    "dtype": "float32",
    "transform": ref.window_transform(common_window)
})

os.makedirs(os.path.dirname(out_tif), exist_ok=True)
with rasterio.open(out_tif, "w", **profile) as dst:
    dst.write(final_pred.astype("float32"), 1)

print("✅ Swin‑UNet 全有效 patch 预测完成：", out_tif)
