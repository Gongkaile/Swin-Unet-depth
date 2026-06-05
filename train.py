import argparse
import os
import random
import numpy as np
import torch
import torch.backends.cudnn as cudnn
import matplotlib.pyplot as plt
import pandas as pd

from networks.vision_transformer import SwinUnet as ViT_seg
from trainer import trainer_custom
from config import get_config

# ============================
# YOLO 风格彩色日志
# ============================
class Color:
    BLUE = '\033[94m'
    CYAN = '\033[96m'
    GREEN = '\033[92m'
    YELLOW = '\033[93m'
    RED = '\033[91m'
    END = '\033[0m'


def yolo_log(msg, color="green", file=None):
    c = {
        "green": Color.GREEN,
        "blue": Color.BLUE,
        "yellow": Color.YELLOW,
        "red": Color.RED,
        "cyan": Color.CYAN
    }.get(color, Color.GREEN)

    text = f"{c}{msg}{Color.END}"
    print(text)

    if file:
        with open(file, "a", encoding="utf-8") as f:
            f.write(msg + "\n")

# ============================
# 参数解析
# ============================
def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument('--root_path', type=str, default='./dataset')
    parser.add_argument('--output_dir', type=str, default='./model_out/custom')

    parser.add_argument('--dataset', type=str, default='custom')
    parser.add_argument('--num_classes', type=int, default=1)
    parser.add_argument('--img_size', type=int, default=256)

    parser.add_argument('--max_epochs', type=int, default=500)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--base_lr', type=float, default=0.001)
    parser.add_argument('--n_gpu', type=int, default=1)
    parser.add_argument('--num_workers', type=int, default=8)

    parser.add_argument('--deterministic', type=int, default=1)
    parser.add_argument('--seed', type=int, default=1234)

    parser.add_argument('--cfg', type=str,
                        default='configs/swin_tiny_patch4_window8_256_custom.yaml')
    parser.add_argument("--opts", default=None, nargs='+')

    parser.add_argument('--resume', type=str, default=None)
    parser.add_argument('--use-checkpoint', action='store_true')
    parser.add_argument('--eval', action='store_true')

    return parser.parse_args()

# ============================
# 绘图函数
# ============================
def plot_loss_curve(csv_path, save_path):
    df = pd.read_csv(csv_path)

    plt.figure(figsize=(8, 6))
    plt.plot(df["epoch"], df["train_loss"], label="Train Loss")
    plt.plot(df["epoch"], df["val_loss"], label="Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Loss Curve")
    plt.legend()
    plt.grid(True)
    plt.savefig(save_path, dpi=300)
    plt.close()


def plot_rmse_curve(csv_path, save_path):
    df = pd.read_csv(csv_path)

    plt.figure(figsize=(8, 6))
    plt.plot(df["epoch"], df["rmse_all"], label="RMSE All")
    plt.plot(df["epoch"], df["rmse_0_40"], label="RMSE 0–40m")
    plt.plot(df["epoch"], df["rmse_40_70"], label="RMSE 40–70m")
    plt.plot(df["epoch"], df["rmse_70_100"], label="RMSE 70–100m")

    plt.xlabel("Epoch")
    plt.ylabel("RMSE")
    plt.title("RMSE by Depth Interval")
    plt.legend()
    plt.grid(True)
    plt.savefig(save_path, dpi=300)
    plt.close()


# ============================
# 主函数
# ============================
def main():
    args = parse_args()

    # ⭐ 补齐 Swin-Unet config 字段
    default_fields = {
        "zip": None,
        "cache_mode": "part",
        "accumulation_steps": 0,
        "use_checkpoint": False,
        "amp_opt_level": "O1",
        "tag": None,
        "eval_interval": 1,
        "throughput": False,
    }
    for k, v in default_fields.items():
        if not hasattr(args, k):
            setattr(args, k, v)

    config = get_config(args)

    # 随机性控制
    if args.deterministic:
        cudnn.benchmark = False
        cudnn.deterministic = True
    else:
        cudnn.benchmark = True
        cudnn.deterministic = False

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)

    # 自动创建 exp 目录
    base = args.output_dir
    os.makedirs(base, exist_ok=True)

    exp_id = 1
    while os.path.exists(os.path.join(base, f"exp{exp_id}")):
        exp_id += 1

    exp_dir = os.path.join(base, f"exp{exp_id}")
    os.makedirs(exp_dir)

    log_file = os.path.join(exp_dir, "log.txt")
    yolo_log(f"🚀 创建实验目录: {exp_dir}", "cyan", log_file)

    # 初始化 Swin‑UNet
    net = ViT_seg(config, img_size=args.img_size, num_classes=args.num_classes).cuda()
    yolo_log("📦 模型初始化完成 (Swin‑UNet)", "green", log_file)

    # Resume
    if args.resume is not None and os.path.isfile(args.resume):
        net.load_state_dict(torch.load(args.resume))
        yolo_log(f"🔄 加载模型权重: {args.resume}", "yellow", log_file)

    # ============================
    # 创建 CSV 日志文件
    # ============================
    csv_path = os.path.join(exp_dir, "train_log.csv")
    df = pd.DataFrame(columns=[
        "epoch", "train_loss", "val_loss",
        "rmse_all", "rmse_0_40", "rmse_40_70", "rmse_70_100"
    ])
    df.to_csv(csv_path, index=False)

    # ============================
    # 开始训练
    # trainer_custom 必须 return 一个 dict 列表
    # 每个元素格式：
    # {
    #   "epoch": int,
    #   "train_loss": float,
    #   "val_loss": float,
    #   "rmse_all": float,
    #   "rmse_0_40": float,
    #   "rmse_40_70": float,
    #   "rmse_70_100": float
    # }
    # ============================
    yolo_log("🏁 开始训练...", "cyan", log_file)
    history = trainer_custom(args, net, exp_dir, log_file, yolo_log)

    # 写入 CSV
    df = pd.DataFrame(history)
    df.to_csv(csv_path, index=False)

    # ============================
    # 绘制曲线图
    # ============================
    plot_loss_curve(csv_path, os.path.join(exp_dir, "loss_curve.png"))
    plot_rmse_curve(csv_path, os.path.join(exp_dir, "rmse_curve.png"))

    yolo_log("📊 训练曲线已保存！", "green", log_file)


if __name__ == "__main__":
    main()
