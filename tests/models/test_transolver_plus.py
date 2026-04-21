import pytest
import torch

from the_well.benchmark.models import TransolverPlus


@pytest.mark.parametrize("n_spatial_dims", [1, 2, 3])
@pytest.mark.parametrize("spatial_size", [8, 12])
def test_transolver_plus_forward(n_spatial_dims, spatial_size):
    dim_in, dim_out = 2, 3
    spatial_resolution = (spatial_size,) * n_spatial_dims
    batch = 2
    model = TransolverPlus(
        dim_in,
        dim_out,
        n_spatial_dims,
        spatial_resolution,
        n_layers=3,
        n_hidden=64,
        n_head=4,
        mlp_ratio=2.0,
        slice_num=16,
        ref=4,
        unified_pos=False,
    )
    x = torch.randn(batch, dim_in, *spatial_resolution)
    y = model(x)
    assert y.shape == (batch, dim_out, *spatial_resolution)


@pytest.mark.parametrize("n_spatial_dims", [2, 3])
def test_transolver_plus_use_warp(n_spatial_dims):
    dim_in, dim_out = 2, 2
    spatial_resolution = (8,) * n_spatial_dims
    model = TransolverPlus(
        dim_in,
        dim_out,
        n_spatial_dims,
        spatial_resolution,
        n_layers=2,
        n_hidden=64,
        n_head=4,
        mlp_ratio=2.0,
        slice_num=8,
        use_warp=True,
        num_warp_heads=2,
        warp_hidden_dim=32,
    )
    x = torch.randn(1, dim_in, *spatial_resolution)
    out, disps = model(x)
    assert out.shape == (1, dim_out, *spatial_resolution)
    assert len(disps) == 2
    for d in disps:
        assert d.ndim == n_spatial_dims + 3


def test_transolver_plus_use_warp_1d_no_disps():
    """1D has no conv warp; ``use_warp`` still runs with ``disps`` empty."""
    model = TransolverPlus(
        1,
        1,
        1,
        (12,),
        n_layers=2,
        n_hidden=32,
        n_head=4,
        mlp_ratio=2.0,
        slice_num=8,
        use_warp=True,
    )
    x = torch.randn(1, 1, 12)
    out, disps = model(x)
    assert out.shape == (1, 1, 12)
    assert disps == []


def test_transolver_plus_unified_pos_2d():
    dim_in, dim_out = 1, 1
    spatial_resolution = (6, 8)
    model = TransolverPlus(
        dim_in,
        dim_out,
        2,
        spatial_resolution,
        n_layers=2,
        n_hidden=32,
        n_head=4,
        slice_num=8,
        ref=3,
        unified_pos=True,
    )
    x = torch.randn(1, dim_in, *spatial_resolution)
    y = model(x)
    assert y.shape == (1, dim_out, *spatial_resolution)
