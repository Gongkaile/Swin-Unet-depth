import os
import random

import numpy as np
import torch
from scipy.ndimage import zoom
from torch.utils.data import Dataset


class CustomDataset(Dataset):
    def __init__(self, base_dir, split="train", output_size=(256, 256), transform=None):
        """
        output_size 默认强制为 (256,256)，避免 Swin-Unet window_size=8 报错
        """
        self.split = split
        self.output_size = output_size
        self.transform = transform

        self.x_dir = os.path.join(base_dir, split, "X")
        self.y_dir = os.path.join(base_dir, split, "Y")

        x_files = sorted([f for f in os.listdir(self.x_dir) if f.endswith('.npy')])
        self.sample_names = []
        for f in x_files:
            idx = f.replace('X_', '').replace('.npy', '')
            y_file = f'Y_{idx}.npy'
            if os.path.exists(os.path.join(self.y_dir, y_file)):
                self.sample_names.append(idx)

    def __len__(self):
        return len(self.sample_names)

    def __getitem__(self, idx):
        name = self.sample_names[idx]
        x_path = os.path.join(self.x_dir, f'X_{name}.npy')
        y_path = os.path.join(self.y_dir, f'Y_{name}.npy')

        image = np.load(x_path).astype(np.float32)  # (C, H, W)
        label = np.load(y_path).astype(np.float32)  # (H, W)

        # replace NaN with 0
        image = np.nan_to_num(image, nan=0.0)

        # 强制 resize 到 output_size
        if self.output_size is not None:
            h, w = image.shape[1], image.shape[2]
            target_h, target_w = self.output_size

            if h != target_h or w != target_w:
                image = zoom(image, (1, target_h / h, target_w / w), order=3)  # 三次插值
                label = zoom(label, (target_h / h, target_w / w), order=0)     # 最近邻

        # transform
        if self.transform:
            image, label = self.transform(image, label)

        image = torch.from_numpy(image)
        label = torch.from_numpy(label).unsqueeze(0)  # (1, H, W)

        return {'image': image, 'label': label, 'case_name': f'X_{name}'}
