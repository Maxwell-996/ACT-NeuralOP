"""Tests for ``H1RelLoss``: identical prediction and target should give zero loss."""

import torch

from the_well.benchmark.metrics.h1 import H1RelLoss
from the_well.data.datasets import WellMetadata


def _meta_2d(h: int = 16, w: int = 16, n_fields: int = 3) -> WellMetadata:
    names = [f"f{i}" for i in range(n_fields)]
    return WellMetadata(
        dataset_name="test_h1",
        n_spatial_dims=2,
        spatial_resolution=(h, w),
        scalar_names=[],
        constant_scalar_names=[],
        field_names={0: names},
        constant_field_names={},
        boundary_condition_types=["periodic"],
        n_files=1,
        n_trajectories_per_file=[1],
        n_steps_per_trajectory=[4],
    )


def _meta_3d(d: int = 8, h: int = 8, w: int = 8, n_fields: int = 2) -> WellMetadata:
    names = [f"f{i}" for i in range(n_fields)]
    return WellMetadata(
        dataset_name="test_h1_3d",
        n_spatial_dims=3,
        spatial_resolution=(d, h, w),
        scalar_names=[],
        constant_scalar_names=[],
        field_names={0: names},
        constant_field_names={},
        boundary_condition_types=["periodic"],
        n_files=1,
        n_trajectories_per_file=[1],
        n_steps_per_trajectory=[2],
    )


def test_h1_rel_loss_identical_2d_default():
    meta = _meta_2d()
    loss_fn = H1RelLoss()
    b, t, h, w, c = 2, 3, meta.spatial_resolution[0], meta.spatial_resolution[1], len(
        meta.field_names[0]
    )
    x = torch.randn(b, t, h, w, c, dtype=torch.float64)
    y = x.clone()
    out = loss_fn(x, y, meta)
    assert out.shape == (b, t, c)
    assert torch.allclose(out, torch.zeros_like(out), atol=0.0, rtol=0.0)


def test_h1_rel_loss_identical_2d_with_boundary_flags():
    meta = _meta_2d()
    loss_fn = H1RelLoss(fix_x_bnd=True, fix_y_bnd=True, L=1.0)
    b, t, h, w, c = 1, 1, meta.spatial_resolution[0], meta.spatial_resolution[1], len(
        meta.field_names[0]
    )
    x = torch.linspace(0, 1, h * w * c, dtype=torch.float32).reshape(1, 1, h, w, c)
    y = x.clone()
    out = loss_fn(x, y, meta)
    assert torch.allclose(out, torch.zeros_like(out), atol=1e-6, rtol=0.0)


def test_h1_rel_loss_identical_3d():
    meta = _meta_3d()
    loss_fn = H1RelLoss()
    d, h, w = meta.spatial_resolution
    c = len(meta.field_names[0])
    b, t = 2, 2
    x = torch.randn(b, t, d, h, w, c, dtype=torch.float64)
    y = x.clone()
    out = loss_fn(x, y, meta)
    assert out.shape == (b, t, c)
    assert torch.allclose(out, torch.zeros_like(out), atol=0.0, rtol=0.0)


def test_h1_rel_loss_identical_mean_training_scalar():
    """Same contract as training: ``loss_fn(...).mean()`` should be 0 when ``x == y``."""
    meta = _meta_2d()
    loss_fn = H1RelLoss()
    b, t, h, w, c = 2, 2, meta.spatial_resolution[0], meta.spatial_resolution[1], len(
        meta.field_names[0]
    )
    x = torch.randn(b, t, h, w, c)
    y = x.clone()
    scalar = loss_fn(x, y, meta).mean()
    assert scalar.item() == 0.0


if __name__ == "__main__":
    test_h1_rel_loss_identical_2d_default()
    test_h1_rel_loss_identical_2d_with_boundary_flags()
    test_h1_rel_loss_identical_3d()
    test_h1_rel_loss_identical_mean_training_scalar()
    print("All H1RelLoss identity tests passed.")
