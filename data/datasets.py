"""
data/datasets.py
Dataset classes and utilities for FedOptiVision.

Supports:
  - EyePACS (fundus, DR grading)
  - APTOS 2019 (fundus, DR grading)
  - OCT2017 (OCT B-scans, AMD/DME/CNV/Normal)
  - RFMiD (fundus, multi-disease)
  - RIM-ONE (fundus, glaucoma)
  - Custom Indian clinical site datasets (fundus / slit-lamp)

All datasets return a dict of available modality tensors and a binary
multi-label target vector aligned to the global disease class list.
"""

import os
import torch
import numpy as np
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset, DataLoader
import albumentations as A
from albumentations.pytorch import ToTensorV2
from typing import Dict, List, Optional, Tuple


# Global disease class ordering (index → class name)
DISEASE_CLASSES = [
    'diabetic_retinopathy',      # 0
    'amd',                        # 1
    'glaucoma',                   # 2
    'cataract',                   # 3
    'retinal_vein_occlusion',     # 4
    'myelinated_nerve_fiber',     # 5
    'normal',                     # 6
    'choroidal_neovascularization', # 7
    'diabetic_macular_edema',     # 8  (added via CL Round 1)
    'conjunctivitis_keratitis',   # 9  (added via CL Round 4)
]


def get_train_transforms(image_size: int = 512) -> A.Compose:
    """Augmentation pipeline for training (fundus / slit-lamp frames)."""
    return A.Compose([
        A.Resize(image_size, image_size),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.2),
        A.RandomRotate90(p=0.3),
        A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1, hue=0.05, p=0.5),
        A.GaussianBlur(blur_limit=(3, 5), p=0.2),
        A.CLAHE(clip_limit=2.0, tile_grid_size=(8, 8), p=0.3),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2()
    ])


def get_val_transforms(image_size: int = 512) -> A.Compose:
    """Preprocessing pipeline for validation/inference (no augmentation)."""
    return A.Compose([
        A.Resize(image_size, image_size),
        A.CLAHE(clip_limit=2.0, tile_grid_size=(8, 8), p=1.0),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2()
    ])


def get_oct_transforms(image_size: int = 224) -> A.Compose:
    """Preprocessing for OCT B-scans (grayscale, z-score normalisation)."""
    return A.Compose([
        A.Resize(image_size, image_size),
        A.Normalize(mean=[0.5], std=[0.5]),
        ToTensorV2()
    ])


class FundusDataset(Dataset):
    """
    Generic fundus image dataset.

    Expects a CSV with columns:
        image_path (str): path to image file relative to data_root.
        [disease_col] (int or float): label for each disease class.

    Args:
        data_root (str): Root directory containing images.
        csv_path (str): Path to CSV annotation file.
        disease_cols (list): Column names for disease labels.
        transform: Albumentations transform pipeline.
        image_size (int): Target image size. Default: 512.

    Returns per item:
        dict:
            'fundus': Tensor (3, H, W)
            'labels': Tensor (n_classes,) — binary multi-label
            'image_path': str
    """

    def __init__(
        self,
        data_root: str,
        csv_path: str,
        disease_cols: List[str],
        transform=None,
        image_size: int = 512
    ):
        self.data_root = data_root
        self.df = pd.read_csv(csv_path)
        self.disease_cols = disease_cols
        self.transform = transform or get_val_transforms(image_size)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx: int) -> dict:
        row = self.df.iloc[idx]
        img_path = os.path.join(self.data_root, row['image_path'])
        image = np.array(Image.open(img_path).convert('RGB'))

        if self.transform:
            augmented = self.transform(image=image)
            image = augmented['image']

        labels = torch.tensor(
            row[self.disease_cols].values.astype(np.float32),
            dtype=torch.float32
        )

        return {
            'fundus': image,
            'labels': labels,
            'image_path': row['image_path']
        }


class OCTDataset(Dataset):
    """
    OCT B-scan dataset (grayscale images).

    Args:
        data_root (str): Root directory containing OCT images.
        csv_path (str): Path to CSV annotation file.
        disease_cols (list): Label column names.
        image_size (int): Target size. Default: 224.

    Returns per item:
        dict:
            'oct': Tensor (1, H, W)
            'labels': Tensor (n_classes,)
    """

    def __init__(
        self,
        data_root: str,
        csv_path: str,
        disease_cols: List[str],
        image_size: int = 224
    ):
        self.data_root = data_root
        self.df = pd.read_csv(csv_path)
        self.disease_cols = disease_cols
        self.transform = get_oct_transforms(image_size)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx: int) -> dict:
        row = self.df.iloc[idx]
        img_path = os.path.join(self.data_root, row['image_path'])
        image = np.array(Image.open(img_path).convert('L'))   # grayscale
        image = np.expand_dims(image, axis=-1)                  # H, W, 1

        augmented = self.transform(image=image)
        image = augmented['image']   # (1, H, W)

        labels = torch.tensor(
            row[self.disease_cols].values.astype(np.float32),
            dtype=torch.float32
        )

        return {'oct': image, 'labels': labels}


class MultimodalDataset(Dataset):
    """
    Multimodal dataset combining fundus, OCT, and slit-lamp data.

    Loads available modalities per sample. Missing modalities return None.

    Args:
        data_root (str): Root directory.
        csv_path (str): CSV with columns: fundus_path, oct_path,
                        slitlamp_dir (folder of frames), and label columns.
        disease_cols (list): Label column names.
        modalities (list): Which modalities to load. Default: all three.
        train (bool): Training mode (apply augmentation). Default: True.
        image_size (int): Fundus/slit-lamp image size. Default: 512.
        seq_len (int): Number of slit-lamp frames per clip. Default: 16.
    """

    def __init__(
        self,
        data_root: str,
        csv_path: str,
        disease_cols: List[str],
        modalities: Optional[List[str]] = None,
        train: bool = True,
        image_size: int = 512,
        seq_len: int = 16
    ):
        self.data_root = data_root
        self.df = pd.read_csv(csv_path)
        self.disease_cols = disease_cols
        self.modalities = modalities or ['fundus', 'oct', 'slitlamp']
        self.seq_len = seq_len

        self.fundus_transform = (get_train_transforms(image_size) if train
                                  else get_val_transforms(image_size))
        self.oct_transform = get_oct_transforms(224)

    def __len__(self):
        return len(self.df)

    def _load_fundus(self, path: str) -> Optional[torch.Tensor]:
        if pd.isna(path) or not os.path.exists(path):
            return None
        img = np.array(Image.open(path).convert('RGB'))
        return self.fundus_transform(image=img)['image']

    def _load_oct(self, path: str) -> Optional[torch.Tensor]:
        if pd.isna(path) or not os.path.exists(path):
            return None
        img = np.array(Image.open(path).convert('L'))
        img = np.expand_dims(img, axis=-1)
        return self.oct_transform(image=img)['image']

    def _load_slitlamp(self, frame_dir: str) -> Optional[torch.Tensor]:
        if pd.isna(frame_dir) or not os.path.isdir(frame_dir):
            return None
        frame_files = sorted([
            f for f in os.listdir(frame_dir)
            if f.lower().endswith(('.jpg', '.jpeg', '.png'))
        ])
        # Sample or pad to fixed seq_len
        if len(frame_files) >= self.seq_len:
            indices = np.linspace(0, len(frame_files)-1,
                                   self.seq_len, dtype=int)
            frame_files = [frame_files[i] for i in indices]
        else:
            frame_files = frame_files + [frame_files[-1]] * \
                          (self.seq_len - len(frame_files))

        frames = []
        for fname in frame_files:
            img = np.array(Image.open(
                os.path.join(frame_dir, fname)).convert('RGB'))
            t = self.fundus_transform(image=img)['image']
            frames.append(t)

        return torch.stack(frames, dim=0)   # (T, C, H, W)

    def __getitem__(self, idx: int) -> dict:
        row = self.df.iloc[idx]
        item = {}

        if 'fundus' in self.modalities:
            path = os.path.join(self.data_root, str(row.get('fundus_path', '')))
            item['fundus'] = self._load_fundus(path)

        if 'oct' in self.modalities:
            path = os.path.join(self.data_root, str(row.get('oct_path', '')))
            item['oct'] = self._load_oct(path)

        if 'slitlamp' in self.modalities:
            path = os.path.join(self.data_root, str(row.get('slitlamp_dir', '')))
            item['slitlamp'] = self._load_slitlamp(path)

        labels = torch.tensor(
            row[self.disease_cols].values.astype(np.float32),
            dtype=torch.float32
        )
        item['labels'] = labels
        return item


def multimodal_collate_fn(batch):
    """
    Custom collate function for multimodal batches with optional modalities.
    Stacks tensors per modality; keeps None if all samples missing a modality.
    """
    keys = batch[0].keys()
    collated = {}
    for key in keys:
        vals = [item[key] for item in batch]
        if key == 'labels':
            collated[key] = torch.stack(vals)
        else:
            not_none = [v for v in vals if v is not None]
            if len(not_none) == 0:
                collated[key] = None
            elif len(not_none) == len(vals):
                collated[key] = torch.stack(vals)
            else:
                # Partial: only stack available; return None for missing
                collated[key] = None
    return collated


def get_dataloader(dataset: Dataset, batch_size: int, train: bool = True,
                   num_workers: int = 4) -> DataLoader:
    """Convenience function to create a DataLoader."""
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=train,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=multimodal_collate_fn,
        drop_last=train
    )
