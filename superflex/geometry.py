"""Primitive-family identifiers and the SP export entry point."""

from __future__ import annotations

from typing import Tuple

import numpy as np


PRIMITIVE_SUPERELLIPSOID = 0
PRIMITIVE_SUPERPARABOLOID = 1


def superparaboloid_mesh(
    scale: np.ndarray,
    shape: np.ndarray,
    tapering: np.ndarray,
    rotation: np.ndarray,
    translation: np.ndarray,
    *,
    height_segments: int = 32,
    radial_segments: int = 64,
) -> Tuple[np.ndarray, np.ndarray]:
    """Create the same open SP surface used by the training loss."""

    from superflex.primitive_mesh import primitive_mesh_numpy

    if height_segments < 3 or radial_segments < 3:
        raise ValueError("Invalid superparaboloid mesh resolution")
    return primitive_mesh_numpy(
        scale,
        shape,
        tapering,
        None,
        rotation,
        translation,
        family=PRIMITIVE_SUPERPARABOLOID,
        n_meridian=height_segments - 1,
        n_angular=radial_segments,
    )


__all__ = [
    "PRIMITIVE_SUPERELLIPSOID",
    "PRIMITIVE_SUPERPARABOLOID",
    "superparaboloid_mesh",
]
