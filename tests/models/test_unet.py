import pytest
import torch

from the_well.benchmark.models import (
    UNetClassic,
    UNetClassicWarp,
    UNetConvNext,
    UNetConvNextWarp,
)


@pytest.mark.parametrize("dim_in", [1, 3, 5])
@pytest.mark.parametrize("dim_out", [1, 3, 5])
@pytest.mark.parametrize("n_spatial_dims", [2, 3])
@pytest.mark.parametrize("spatial_resolution", [16, 32])
def test_unet(dim_in, dim_out, n_spatial_dims, spatial_resolution):
    batch_size = 4
    spatial_resolution = [spatial_resolution] * n_spatial_dims
    model = UNetClassic(dim_in, dim_out, n_spatial_dims, spatial_resolution)
    input = torch.rand((batch_size, dim_in, *spatial_resolution))
    output = model(input)
    assert output.shape == (
        batch_size,
        dim_out,
        *spatial_resolution,
    )


@pytest.mark.parametrize("dim_in", [1, 3, 5])
@pytest.mark.parametrize("dim_out", [1, 3, 5])
@pytest.mark.parametrize("n_spatial_dims", [2, 3])
@pytest.mark.parametrize("spatial_resolution", [16, 32])
def test_unet_classic_warp(dim_in, dim_out, n_spatial_dims, spatial_resolution):
    batch_size = 2
    spatial_resolution = [spatial_resolution] * n_spatial_dims
    model = UNetClassicWarp(
        dim_in,
        dim_out,
        n_spatial_dims,
        tuple(spatial_resolution),
        init_features=16,
    )
    x = torch.rand((batch_size, dim_in, *spatial_resolution))
    out, disps = model(x)
    assert out.shape == (batch_size, dim_out, *spatial_resolution)
    assert len(disps) == 9
    for d in disps:
        assert d.ndim == n_spatial_dims + 3


@pytest.mark.parametrize("dim_in", [1, 3, 5])
@pytest.mark.parametrize("dim_out", [1, 3, 5])
@pytest.mark.parametrize("n_spatial_dims", [2, 3])
@pytest.mark.parametrize("spatial_resolution", [16, 32])
def test_unet_convnext(dim_in, dim_out, n_spatial_dims, spatial_resolution):
    spatial_resolution = [spatial_resolution] * n_spatial_dims
    batch_size = 4
    model = UNetConvNext(
        dim_in, dim_out, n_spatial_dims, spatial_resolution, stages=2, init_features=16
    )
    input = torch.rand((batch_size, dim_in, *spatial_resolution))
    output = model(input)
    assert output.shape == (
        batch_size,
        dim_out,
        *spatial_resolution,
    )


@pytest.mark.parametrize("dim_in", [1, 3, 5])
@pytest.mark.parametrize("dim_out", [1, 3, 5])
@pytest.mark.parametrize("n_spatial_dims", [2, 3])
@pytest.mark.parametrize("spatial_resolution", [16, 32])
def test_unet_convnext_warp(dim_in, dim_out, n_spatial_dims, spatial_resolution):
    batch_size = 2
    spatial_resolution = [spatial_resolution] * n_spatial_dims
    stages = 2
    blocks_per_stage = 2
    blocks_at_neck = 1
    model = UNetConvNextWarp(
        dim_in,
        dim_out,
        n_spatial_dims,
        tuple(spatial_resolution),
        stages=stages,
        blocks_per_stage=blocks_per_stage,
        blocks_at_neck=blocks_at_neck,
        init_features=16,
    )
    x = torch.rand((batch_size, dim_in, *spatial_resolution))
    out, disps = model(x)
    assert out.shape == (batch_size, dim_out, *spatial_resolution)
    n_disp = 2 * stages * blocks_per_stage + blocks_at_neck
    assert len(disps) == n_disp
    for d in disps:
        assert d.ndim == n_spatial_dims + 3
