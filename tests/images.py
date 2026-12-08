"""Tiny valid images for the tool tests (the tools refuse an unreadable input)."""

from pathlib import Path

import nibabel as nib
import numpy as np


def write_nifti(path: Path, zooms: tuple[float, float, float] = (1.0, 1.0, 1.0)) -> Path:
    """Write a tiny valid NIfTI with the given voxel zooms (mm)."""
    affine = np.diag([zooms[0], zooms[1], zooms[2], 1.0])
    img = nib.Nifti1Image(np.zeros((4, 4, 4), dtype=np.int16), affine)
    img.header.set_zooms(zooms)
    nib.save(img, str(path))  # pyright: ignore[reportUnknownMemberType]
    return path


def write_label_map(path: Path, shape: tuple[int, int, int] = (8, 8, 8)) -> Path:
    """Write a tiny integer label map (``.mgz`` or NIfTI, by the suffix): labels 0, 17, 53."""
    data = np.zeros(shape, dtype=np.int32)
    data[1:3, 1:3, 1:3] = 17
    data[4:6, 4:6, 4:6] = 53
    affine = np.diag([1.0, 1.0, 1.0, 1.0])
    if path.name.endswith(".mgz"):
        img: object = nib.MGHImage(data, affine)  # pyright: ignore[reportArgumentType]
    else:
        img = nib.Nifti1Image(data.astype(np.int16), affine)
    nib.save(img, str(path))  # pyright: ignore[reportUnknownMemberType, reportArgumentType]
    return path
