"""SuperDec's training augmentation (both arms).

Source: github.com/elisabettafedele/superdec, commit f21922493c0479adf9c6a8b3674b98c7b03be961,
superdec/data/dataloader.py get_transforms and superdec/data/transform.py (MIT License, Copyright (c) 2025 Elisabetta
Fedele; see LICENSE_SuperDec). The chain is SuperDec's:
  Scale3d(), small rotations about z and x (up to pi/24), a full rotation about y (up to pi), RandomMove3d(...).
This tree's Compose, RotateAroundAxis3d and RandomMove3d draw and apply exactly as SuperDec's (they only add a
transform_info target that the dataset of this tree passes along). Scale3d is the one that differs: SuperFlex's scales
uniformly by 0.5 to 1.5 every time, SuperDec's scales each axis on its own by 0.9 to 1.1, with probability 0.5.
SuperDecScale3d below is SuperDec's Scale3d with this tree's transform_info target added; like SuperDec's, it leaves the
normals unchanged.
"""
import random

import numpy as np

from superflex.data.transform import Compose, RandomMove3d, RotateAroundAxis3d, Scale3d, to_tuple


class SuperDecScale3d(Scale3d):
    """SuperDec's Scale3d: scale_limit=(0.1, 0.1, 0.1), bias=(1, 1, 1), p=0.5, one factor per axis."""

    def __init__(self, scale_limit=(0.1, 0.1, 0.1), bias=(1, 1, 1), always_apply=False, p=0.5):
        super(Scale3d, self).__init__(always_apply, p)
        self.scale_limit = []
        for limit, bias_for_axis in zip(scale_limit, bias):
            self.scale_limit.append(to_tuple(limit, bias=bias_for_axis))

    def get_params(self):
        scale = []
        for limit in self.scale_limit:
            scale.append(random.uniform(limit[0], limit[1]))
        return {"scale": scale}


def superdec_transforms():
    return Compose([
        SuperDecScale3d(),
        RotateAroundAxis3d(rotation_limit=np.pi / 24, axis=(0, 0, 1)),
        RotateAroundAxis3d(rotation_limit=np.pi / 24, axis=(1, 0, 0)),
        RotateAroundAxis3d(rotation_limit=np.pi, axis=(0, 1, 0)),
        RandomMove3d(
            x_min=-0.1, x_max=0.1,
            y_min=-0.05, y_max=0.05,
            z_min=-0.1, z_max=0.1
        ),
    ])
