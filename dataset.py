"""Yulin512_GE25, extracted or ZIP. Each worker opens its own archive."""
import csv
import io
import os
import random
import zipfile
from pathlib import Path

import numpy as np
import rasterio
import torch
from torch.utils.data import Dataset
from torchvision.transforms.functional import gaussian_blur


def _masked_blur(x, valid_mask, kernel_size, sigma):
    v = valid_mask.float()
    num = gaussian_blur(x * v, kernel_size, sigma)
    den = gaussian_blur(v, kernel_size, sigma).clamp_min(1e-6)
    return (num / den) * v


def degrade(x, optical, valid_mask=None):
    prob = 0.3 if optical else 0.2
    if random.random() >= prob:
        return x
    if valid_mask is None:
        valid_mask = torch.ones_like(x[:1], dtype=torch.bool)
    vf = valid_mask.float()
    op = random.randrange(3 if optical else 2)
    if op == 0:
        if optical:
            return _masked_blur(x, valid_mask, 9, [random.uniform(1.0, 2.5)] * 2)
        return _masked_blur(x, valid_mask, 5, [random.uniform(0.5, 1.2)] * 2)
    if not optical:
        # 1.5-degree quantization (90 / 60 = 1.5) can shift near-threshold values.
        return ((x * 60.0).round() / 60.0) * vf
    if op == 1:
        return x.lerp(torch.ones_like(x), random.uniform(.15, .40)) * vf
    x = x.clone()
    h, w = x.shape[-2:]
    i, j = random.randrange(h // 2), random.randrange(w // 2)
    x[:, i:i + h // 2, j:j + w // 2].pow_(random.uniform(1.5, 2.5))
    return x * vf


class Yulin(Dataset):
    def __init__(self, root, split, augment=False, limit=None):
        self.root = Path(root)
        self.zip_path = self.root if self.root.is_file() else self.root / 'Yulin512.zip'
        split_file = self.root / f'{split}.txt'
        if split_file.is_file():
            listing = split_file.read_text(encoding='utf-8-sig')
        else:
            with zipfile.ZipFile(self.zip_path) as archive:
                listing = archive.read(f'{split}.txt').decode('utf-8-sig')
        self.ids = listing.split()[:limit]
        self.augment = augment
        self.keep_slope = False
        self.color_jitter = False
        self.packed = not (self.root / 'rgb').is_dir()
        self.archive = None
        self.pid = None
        self.tile_mean_deg = self.load_manifest()

    def load_manifest(self):
        """tile_mean_deg from manifest.csv, used for slope-stratified evaluation."""
        manifest = self.root / 'manifest.csv'
        if manifest.is_file():
            text = manifest.read_text(encoding='utf-8-sig')
        elif self.packed and zipfile.is_zipfile(self.zip_path):
            with zipfile.ZipFile(self.zip_path) as archive:
                if 'manifest.csv' not in archive.namelist():
                    return {}
                text = archive.read('manifest.csv').decode('utf-8-sig')
        else:
            return {}
        values = {}
        for row in csv.DictReader(io.StringIO(text)):
            try:
                values[row['id'].strip()] = float(row['tile_mean_deg'])
            except (KeyError, TypeError, ValueError):
                continue
        return values

    def __getstate__(self):
        return dict(vars(self), archive=None, pid=None)

    def read(self, key, name):
        path = f'{key}/{name}.tif'
        if self.packed:
            if self.pid != os.getpid():
                self.archive = zipfile.ZipFile(self.zip_path)
                self.pid = os.getpid()
            with rasterio.MemoryFile(self.archive.read(path)) as mem, mem.open() as src:
                return src.read(), src.profile
        with rasterio.open(self.root / path) as src:
            return src.read(), src.profile

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        name = self.ids[index]
        (rgb, a), (s, b), (y, c) = [self.read(k, name) for k in ('rgb', 'slope', 'mask')]
        if any(a[k] != b[k] or a[k] != c[k] for k in ('crs', 'transform', 'width', 'height')):
            raise ValueError(f'Grid mismatch: {name}')
        if rgb.shape != (3, 512, 512) or s.shape != y.shape or y.shape != (1, 512, 512):
            raise ValueError(name)
        if not np.isin(y, [0, 1, 255]).all():
            raise ValueError(f'Unexpected labels: {name}')
        valid = (y != 255) & np.isfinite(s) & (s >= 0) & (s <= 90)
        if name in self.tile_mean_deg:
            mean_deg = self.tile_mean_deg[name]
        elif valid.any():
            mean_deg = float(s[valid].mean())
        else:
            mean_deg = -1.0
        y[~valid] = 255
        s[~valid] = 0
        x = torch.from_numpy(rgb).float() / 255.0
        z = torch.from_numpy(s).float() / 90.0
        valid_t = torch.from_numpy(valid)
        target = torch.from_numpy(y[0]).long()
        if self.augment:
            if self.color_jitter and random.random() < 0.5:
                # Small independent channel shifts for cross-region acquisition differences.
                gain = torch.empty(3, 1, 1).uniform_(0.93, 1.07)
                x = (x * gain + random.uniform(-0.025, 0.025)).clamp(0, 1) * valid_t
            x = degrade(x, True, valid_t)
            if not self.keep_slope:
                z = degrade(z, False, valid_t)
            turns = random.randrange(4)
            flip = random.random() < .5

            def transform(t):
                t = t.rot90(turns, (-2, -1))
                return t.flip(-1) if flip else t

            x, z, target = map(transform, (x, z, target))
        ignore = target == 255
        x[:, ignore] = z[:, ignore] = 0
        return x, z, target, name, mean_deg
