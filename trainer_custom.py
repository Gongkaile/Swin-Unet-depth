def trainer_custom(args, net, output_dir, log_file, yolo_log):
    import torch.nn.functional as F

    # ============================
    # Dataset & Loader
    # ============================
    train_dataset = CustomDataset(args.root_path, "train",
                                  output_size=(args.img_size, args.img_size))
    val_dataset = CustomDataset(args.root_path, "val",
                                output_size=(args.img_size, args.img_size))

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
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

    yolo_log(f"📘 Train samples: {len(train_dataset)} | Val samples: {len(val_dataset)}",
             "cyan", log_file)

    # ============================
    # Optimizer + AMP
    # ============================
    optimizer = torch.optim.Adam(net.parameters(), lr=args.base_lr)
    scaler = torch.cuda.amp.GradScaler()

    # 训练损失：MSE
    criterion = torch.nn.MSELoss()

    best_rmse = 1e9

    # ============================
    # Training Loop
    # ============================
    for epoch in range(args.max_epochs):
        net.train()
        epoch_loss = 0.0
        t0 = time.time()

        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.max_epochs}", ncols=120)

        for batch in pbar:
            img = batch["image"].cuda()          # (B, C, H, W)
            label = batch["label"].cuda()        # (B, 1, H, W)

            with torch.cuda.amp.autocast():
                pred = net(img)

                # ============================
                # 强制对齐 pred 与 label 尺寸
                # ============================
                if pred.shape[-2:] != label.shape[-2:]:
                    pred = F.interpolate(pred, size=label.shape[-2:],
                                         mode="bilinear", align_corners=False)

                loss = criterion(pred, label)

            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            epoch_loss += loss.item()
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})

        epoch_loss /= len(train_loader)
        epoch_time = time.time() - t0

        # ============================
        # Validation (RMSE + 分段 RMSE)
        # ============================
        net.eval()
        preds_all = []
        gts_all = []

        with torch.no_grad():
            for batch in val_loader:
                img = batch["image"].cuda()
                label = batch["label"].cuda()

                with torch.cuda.amp.autocast():
                    pred = net(img)

                # 对齐尺寸
                if pred.shape[-2:] != label.shape[-2:]:
                    pred = F.interpolate(pred, size=label.shape[-2:],
                                         mode="bilinear", align_corners=False)

                pred_np = pred.squeeze().cpu().numpy().reshape(-1)
                label_np = label.squeeze().cpu().numpy().reshape(-1)

                preds_all.append(pred_np)
                gts_all.append(label_np)

        preds_all = np.concatenate(preds_all)
        gts_all = np.concatenate(gts_all)

        rmse_all, rmse_0_40, rmse_40_70, rmse_70_100 = compute_rmse_segments(preds_all, gts_all)

        # ============================
        # YOLO 风格日志
        # ============================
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
        # Save best model
        # ============================
        if rmse_all < best_rmse:
            best_rmse = rmse_all
            torch.save(net.state_dict(), os.path.join(output_dir, "best_model.pth"))
            yolo_log(f"💾 保存最优模型 best_model.pth (RMSE_all={best_rmse:.3f})",
                     "green", log_file)

    yolo_log("🎉 Training finished!", "cyan", log_file)
