import os
import time
import torch
import numpy as np
from torch.utils.data import DataLoader
from tqdm import tqdm
import random

from datasets.dataset_custom import CustomDataset


def worker_init_fn(worker_id):
    seed = 1234 + worker_id
    np.random.seed(seed)
    random.seed(seed)


def compute_rmse_segments(preds, gts):
    """
    preds, gts: numpy 1D 向量（flatten 后）
    返回：RMSE_all, RMSE_0_40, RMSE_40_70, RMSE_70_100
    """
    rmse_all = np.sqrt(np.mean((preds - gts) ** 2))

    def seg_rmse(lo, hi):
        mask = (gts >= lo) & (gts < hi)
        if mask.sum() == 0:
            return np.nan
        return np.sqrt(np.mean((preds[mask] - gts[mask]) ** 2))

    rmse_0_40 = seg_rmse(0, 40)
    rmse_40_70 = seg_rmse(40, 70)
    rmse_70_100 = seg_rmse(70, 100)

    return rmse_all, rmse_0_40, rmse_40_70, rmse_70_100


def trainer_custom(args, net, output_dir, log_file, yolo_log):
    import torch.nn.functional as F
    from torch.utils.data import WeightedRandomSampler

    # ============================
    # Dataset
    # ============================
    train_dataset = CustomDataset(
        args.root_path, "train",
        output_size=(args.img_size, args.img_size)
    )
    val_dataset = CustomDataset(
        args.root_path, "val",
        output_size=(args.img_size, args.img_size)
    )

    # ============================================================
    # 区间标签（用于均衡采样）
    # ============================================================
    def get_interval_label(depth_map):
        d = depth_map.mean().item()
        if d < 40:
            return 0
        elif d < 70:
            return 1
        else:
            return 2

    interval_labels = []
    for i in range(len(train_dataset)):
        depth = train_dataset[i]["label"]
        interval_labels.append(get_interval_label(depth))

    interval_labels = torch.tensor(interval_labels)
    class_count = torch.bincount(interval_labels)
    class_weight = 1.0 / class_count.float()
    sample_weights = class_weight[interval_labels]

    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=True,
        worker_init_fn=worker_init_fn
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        worker_init_fn=worker_init_fn
    )

    yolo_log(
        f"📘 Train samples: {len(train_dataset)} | Val samples: {len(val_dataset)}",
        "cyan", log_file
    )

    # ============================
    # Optimizer + AMP + Loss
    # ============================
    optimizer = torch.optim.Adam(net.parameters(), lr=args.base_lr)
    scaler = torch.cuda.amp.GradScaler()
    criterion = torch.nn.SmoothL1Loss()

    best_rmse = 1e9

    # ============================
    # ⭐ 新增：用于 main.py 写 CSV 的 history 列表
    # ============================
    history = []

    # ============================
    # Training Loop
    # ============================
    for epoch in range(args.max_epochs):
        net.train()
        epoch_loss = 0.0
        t0 = time.time()

        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.max_epochs}", ncols=120)

        for batch in pbar:
            img = batch["image"].cuda(non_blocking=True)
            label = batch["label"].cuda(non_blocking=True)

            with torch.cuda.amp.autocast():
                pred = net(img)

                # 对齐尺寸
                if pred.shape[-2:] != label.shape[-2:]:
                    pred = F.interpolate(
                        pred, size=label.shape[-2:],
                        mode="bilinear", align_corners=False
                    )

                loss = criterion(pred, label)

            # NaN / Inf 检查
            if torch.isnan(loss) or torch.isinf(loss):
                yolo_log("⚠️ 检测到 NaN/Inf loss，跳过该 batch", "red", log_file)
                continue

            optimizer.zero_grad()
            scaler.scale(loss).backward()

            # 梯度裁剪
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=1.0)

            scaler.step(optimizer)
            scaler.update()

            epoch_loss += loss.item()
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})

        epoch_loss /= max(len(train_loader), 1)
        epoch_time = time.time() - t0

        # ============================
        # Validation
        # ============================
        net.eval()
        preds_all, gts_all = [], []

        with torch.no_grad():
            for batch in val_loader:
                img = batch["image"].cuda(non_blocking=True)
                label = batch["label"].cuda(non_blocking=True)

                with torch.cuda.amp.autocast():
                    pred = net(img)

                if pred.shape[-2:] != label.shape[-2:]:
                    pred = F.interpolate(
                        pred, size=label.shape[-2:],
                        mode="bilinear", align_corners=False
                    )

                preds_all.append(pred.squeeze().cpu().numpy().reshape(-1))
                gts_all.append(label.squeeze().cpu().numpy().reshape(-1))

        preds_all = np.concatenate(preds_all)
        gts_all = np.concatenate(gts_all)

        rmse_all, rmse_0_40, rmse_40_70, rmse_70_100 = compute_rmse_segments(
            preds_all, gts_all
        )

        mem = torch.cuda.memory_reserved() / 1024**2
        lr = optimizer.param_groups[0]["lr"]

        msg_main = (
            f"Epoch {epoch+1:03d}/{args.max_epochs} | "
            f"lr {lr:.5f} | "
            f"train_loss {epoch_loss:.4f} | "
            f"RMSE_all {rmse_all:.3f} | "
            f"time {epoch_time:.1f}s | "
            f"mem {mem:.0f}MB"
        )
        yolo_log(msg_main, "yellow", log_file)

        msg_seg = (
            f"Val RMSE by depth | "
            f"0–40m {rmse_0_40:.3f} | "
            f"40–70m {rmse_40_70:.3f} | "
            f"70–100m {rmse_70_100:.3f}"
        )
        yolo_log(msg_seg, "blue", log_file)

        # ============================
        # ⭐ 新增：记录到 history
        # ============================
        history.append({
            "epoch": epoch + 1,
            "train_loss": epoch_loss,
            "val_loss": rmse_all,  # 你没有 val_loss，我用 rmse_all 代替
            "rmse_all": rmse_all,
            "rmse_0_40": rmse_0_40,
            "rmse_40_70": rmse_40_70,
            "rmse_70_100": rmse_70_100
        })

        # ============================
        # Save best model
        # ============================
        if rmse_all < best_rmse:
            best_rmse = rmse_all
            torch.save(net.state_dict(), os.path.join(output_dir, "best_model.pth"))
            yolo_log(
                f"💾 保存最优模型 best_model.pth (RMSE_all={best_rmse:.3f})",
                "green", log_file
            )

        if np.isnan(rmse_all) or np.isnan(epoch_loss):
            yolo_log("❌ 检测到 NaN，提前终止训练，请检查数据或超参数。", "red", log_file)
            break

    yolo_log("🎉 Training finished!", "cyan", log_file)

    # ============================
    # ⭐ 返回 history 给 main.py 写 CSV + 画图
    # ============================
    return history
