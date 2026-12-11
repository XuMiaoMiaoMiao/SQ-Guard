"""Fixed aligned points/features, with original ShapeNet occupancy targets."""
from functools import lru_cache
from pathlib import Path
import numpy as np
import torch
from superflex.data.dataloader import ShapeNet


class PartFieldCacheDataset(ShapeNet):
    def __init__(self, split, cfg, cache):
        if cfg.trainer.augmentations or cfg.trainer.occlusions or cfg.shapenet.normalize:
            raise ValueError('Fixed PartField pilot requires no augmentation/occlusion/normalization')
        super().__init__(split, cfg)
        self.cache = Path(cache)

    @lru_cache(maxsize=16)
    def cached(self, key):
        with np.load(self.cache / f'{key}.npz', allow_pickle=False) as f:
            result = {name: f[name] for name in f.files}
        fields = {'points': (4096, 3), 'normals': (4096, 3), 'unoccluded_points': (4096, 3),
                  'unoccluded_normals': (4096, 3), 'features': (4096, 448),
                  'indices': (4096,), 'target_indices': (4096,)}
        if any(k not in result or result[k].shape != shape for k, shape in fields.items()):
            raise ValueError(f'Wrong cache shape: {key}')
        if any(not np.isfinite(result[k]).all() for k in fields):
            raise ValueError(f'Non-finite cache: {key}')
        return result

    def _load_pointcloud(self, model_path):
        key = Path(model_path).relative_to(self.data_root).as_posix()
        f = self.cached(key)
        return tuple(f[k].copy() for k in ('points', 'normals', 'unoccluded_points', 'unoccluded_normals')) + (None,)

    def __getitem__(self, idx):
        batch = super().__getitem__(idx)
        obj = self.models[idx]
        key = f"{obj['category']}/{obj['model_id']}"
        batch['partfield_features'] = torch.from_numpy(self.cached(key)['features'].copy())
        batch['category_id'] = str(obj['category'])
        if 'points_iou' not in batch or 'occupancies' not in batch:
            raise ValueError(f'Missing occupancy data: {key}')
        return batch
