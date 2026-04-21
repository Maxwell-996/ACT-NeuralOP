"""
U-Net (classic PDEBench-style) with a multi-head deformable warp after each conv block.

Warp blocks match :class:`the_well.benchmark.models.deformer.MultiHeadWarpBlock` (2D) and
:class:`the_well.benchmark.models.deformer3d.MultiHeadWarpBlock3d` (3D). The forward pass
returns ``(prediction, disps)`` like :class:`the_well.benchmark.models.deformer.DeformerFNO`
so the trainer can apply displacement TV regularization when configured.
"""

from collections import OrderedDict

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from the_well.benchmark.models.common import BaseModel
from the_well.benchmark.models.deformer import MultiHeadWarpBlock
from the_well.benchmark.models.deformer3d import MultiHeadWarpBlock3d
from the_well.benchmark.models.warp_bounds import max_displacement_normalized_one_cell

conv_modules = {1: nn.Conv1d, 2: nn.Conv2d, 3: nn.Conv3d}
conv_transpose_modules = {
    1: nn.ConvTranspose1d,
    2: nn.ConvTranspose2d,
    3: nn.ConvTranspose3d,
}
pool_modules = {1: nn.MaxPool1d, 2: nn.MaxPool2d, 3: nn.MaxPool3d}
norm_modules = {1: nn.BatchNorm1d, 2: nn.BatchNorm2d, 3: nn.BatchNorm3d}


def _make_warp_block(
    n_spatial_dims: int,
    channels: int,
    spatial_resolution: tuple[int, ...],
    num_heads: int,
    disp_net_branched: bool,
    max_disp: float | None,
    warp_hidden_dim: int,
) -> nn.Module:
    if max_disp is not None:
        warp_max = float(max_disp)
    else:
        warp_max = max_displacement_normalized_one_cell(spatial_resolution)
    if n_spatial_dims == 2:
        return MultiHeadWarpBlock(
            channels,
            channels,
            num_heads=num_heads,
            hidden_dim=warp_hidden_dim,
            max_disp=warp_max,
            use_norm=True,
            disp_net_branched=disp_net_branched,
        )
    if n_spatial_dims == 3:
        return MultiHeadWarpBlock3d(
            channels,
            channels,
            num_heads=num_heads,
            hidden_dim=warp_hidden_dim,
            max_disp=warp_max,
            use_norm=True,
            disp_net_branched=disp_net_branched,
        )
    raise ValueError(
        f"UNetClassicWarp only supports n_spatial_dims in (2, 3); warp uses grid_sample. Got {n_spatial_dims}."
    )


class _ConvWarpStage(nn.Module):
    """One U-Net double-conv block followed by a warp block."""

    def __init__(self, conv_block: nn.Module, warp_block: nn.Module):
        super().__init__()
        self.conv_block = conv_block
        self.warp_block = warp_block

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.conv_block(x)
        x, disp = self.warp_block(x)
        return x, disp


class UNetClassicWarp(BaseModel):
    def __init__(
        self,
        dim_in: int,
        dim_out: int,
        n_spatial_dims: int,
        spatial_resolution: tuple[int, ...],
        init_features: int = 32,
        gradient_checkpointing: bool = False,
        num_heads: int = 4,
        disp_net_branched: bool = True,
        max_disp: float | None = None,
        warp_hidden_dim: int = 64,
    ):
        super().__init__(n_spatial_dims, spatial_resolution)
        if n_spatial_dims not in (2, 3):
            raise ValueError(
                f"UNetClassicWarp expects n_spatial_dims in (2, 3), got {n_spatial_dims}"
            )
        self.gradient_checkpointing = gradient_checkpointing
        features = init_features

        def stage(in_ch: int, out_ch: int, name: str) -> _ConvWarpStage:
            conv = self._conv_block(in_ch, out_ch, name=name)
            warp = _make_warp_block(
                n_spatial_dims,
                out_ch,
                spatial_resolution,
                num_heads,
                disp_net_branched,
                max_disp,
                warp_hidden_dim,
            )
            return _ConvWarpStage(conv, warp)

        self.encoder1 = stage(dim_in, features, "enc1")
        self.pool1 = pool_modules[n_spatial_dims](kernel_size=2, stride=2)
        self.encoder2 = stage(features, features * 2, "enc2")
        self.pool2 = pool_modules[n_spatial_dims](kernel_size=2, stride=2)
        self.encoder3 = stage(features * 2, features * 4, "enc3")
        self.pool3 = pool_modules[n_spatial_dims](kernel_size=2, stride=2)
        self.encoder4 = stage(features * 4, features * 8, "enc4")
        self.pool4 = pool_modules[n_spatial_dims](kernel_size=2, stride=2)

        self.bottleneck = stage(features * 8, features * 16, "bottleneck")

        self.upconv4 = conv_transpose_modules[n_spatial_dims](
            features * 16, features * 8, kernel_size=2, stride=2
        )
        self.decoder4 = stage((features * 8) * 2, features * 8, "dec4")
        self.upconv3 = conv_transpose_modules[n_spatial_dims](
            features * 8, features * 4, kernel_size=2, stride=2
        )
        self.decoder3 = stage((features * 4) * 2, features * 4, "dec3")
        self.upconv2 = conv_transpose_modules[n_spatial_dims](
            features * 4, features * 2, kernel_size=2, stride=2
        )
        self.decoder2 = stage((features * 2) * 2, features * 2, "dec2")
        self.upconv1 = conv_transpose_modules[n_spatial_dims](
            features * 2, features, kernel_size=2, stride=2
        )
        self.decoder1 = stage(features * 2, features, "dec1")

        self.conv = conv_transpose_modules[n_spatial_dims](
            in_channels=features, out_channels=dim_out, kernel_size=1
        )

    def optional_checkpointing(self, layer, *inputs, **kwargs):
        if self.gradient_checkpointing:
            return checkpoint(layer, *inputs, use_reentrant=False, **kwargs)
        return layer(*inputs, **kwargs)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        disps: list[torch.Tensor] = []

        enc1, d = self.optional_checkpointing(self.encoder1, x)
        disps.append(d)
        enc2, d = self.optional_checkpointing(self.encoder2, self.pool1(enc1))
        disps.append(d)
        enc3, d = self.optional_checkpointing(self.encoder3, self.pool2(enc2))
        disps.append(d)
        enc4, d = self.optional_checkpointing(self.encoder4, self.pool3(enc3))
        disps.append(d)

        bottleneck, d = self.optional_checkpointing(self.bottleneck, self.pool4(enc4))
        disps.append(d)

        dec4 = self.optional_checkpointing(self.upconv4, bottleneck)
        dec4 = torch.cat((dec4, enc4), dim=1)
        dec4, d = self.optional_checkpointing(self.decoder4, dec4)
        disps.append(d)
        dec3 = self.optional_checkpointing(self.upconv3, dec4)
        dec3 = torch.cat((dec3, enc3), dim=1)
        dec3, d = self.optional_checkpointing(self.decoder3, dec3)
        disps.append(d)
        dec2 = self.optional_checkpointing(self.upconv2, dec3)
        dec2 = torch.cat((dec2, enc2), dim=1)
        dec2, d = self.optional_checkpointing(self.decoder2, dec2)
        disps.append(d)
        dec1 = self.optional_checkpointing(self.upconv1, dec2)
        dec1 = torch.cat((dec1, enc1), dim=1)
        dec1, d = self.optional_checkpointing(self.decoder1, dec1)
        disps.append(d)

        return self.conv(dec1), disps

    def _conv_block(self, in_channels: int, features: int, name: str) -> nn.Sequential:
        return nn.Sequential(
            OrderedDict(
                [
                    (
                        name + "conv1",
                        conv_modules[self.n_spatial_dims](
                            in_channels=in_channels,
                            out_channels=features,
                            kernel_size=3,
                            padding=1,
                            bias=False,
                        ),
                    ),
                    (
                        name + "norm1",
                        norm_modules[self.n_spatial_dims](num_features=features),
                    ),
                    (name + "tanh1", nn.Tanh()),
                    (
                        name + "conv2",
                        conv_modules[self.n_spatial_dims](
                            in_channels=features,
                            out_channels=features,
                            kernel_size=3,
                            padding=1,
                            bias=False,
                        ),
                    ),
                    (
                        name + "norm2",
                        norm_modules[self.n_spatial_dims](num_features=features),
                    ),
                    (name + "tanh2", nn.Tanh()),
                ]
            )
        )
