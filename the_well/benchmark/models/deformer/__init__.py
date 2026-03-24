import torch
import torch.nn as nn
import torch.nn.functional as F
from the_well.benchmark.models.common import BaseModel

class MultiHeadWarpBlock(nn.Module):
    def __init__(self, in_channels, out_channels, num_heads=4, hidden_dim=64, max_disp=0.5, use_norm=True):
        super().__init__()
        self.num_heads = num_heads
        self.max_disp = max_disp
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.use_norm = use_norm

        h = max(hidden_dim // 3, 8)
        self.disp_net = nn.ModuleDict({
            "branch_1x1": nn.Conv2d(in_channels, h, 1),
            "branch_3x3": nn.Conv2d(in_channels, h, 3, padding=1),
            "branch_3x3_d2": nn.Conv2d(in_channels, h, 3, padding=2, dilation=2),
        })
        self.disp_fuse = nn.Sequential(
            nn.GELU(),
            nn.Conv2d(h * 3, 2 * num_heads, 1),
        )
        nn.init.zeros_(self.disp_fuse[-1].weight)
        nn.init.zeros_(self.disp_fuse[-1].bias)
        # self.disp_net = DispNet(in_channels, num_heads, hidden_dim)

        self.value_proj = nn.Conv2d(in_channels, in_channels * num_heads, 1)
        self.out_proj = nn.Conv2d(in_channels * num_heads, out_channels, 1)
        self.norm = nn.GroupNorm(1, out_channels)
        self.residual_proj = nn.Conv2d(in_channels, out_channels, 1) if in_channels != out_channels else None

    def create_grid(self, x):
        B, C, H, W = x.shape
        grid_y, grid_x = torch.meshgrid(
            torch.linspace(-1, 1, H, device=x.device),
            torch.linspace(-1, 1, W, device=x.device),
            indexing="ij",
        )
        grid = torch.stack([grid_x, grid_y], dim=-1).unsqueeze(0)
        return grid.expand(B, -1, -1, -1)

    def forward(self, x):
        B, C, H, W = x.shape

        ms = torch.cat(
            [self.disp_net["branch_1x1"](x), self.disp_net["branch_3x3"](x), self.disp_net["branch_3x3_d2"](x)], dim=1)
        disp = self.disp_fuse(ms)
        # disp = self.disp_net(x)
        disp = disp.view(B, self.num_heads, 2, H, W)
        disp = torch.tanh(disp) * self.max_disp

        v = self.value_proj(x)
        v = v.view(B, self.num_heads, C, H, W)

        base_grid = self.create_grid(x)  # [B, H, W, 2]
        disp_permuted = disp.permute(0, 1, 3, 4, 2)  # [B, num_heads, H, W, 2]
        sample_grid = base_grid.unsqueeze(1) + disp_permuted  # [B, num_heads, H, W, 2]
        sample_grid_flat = sample_grid.reshape(B * self.num_heads, H, W, 2).contiguous()
        v_flat = v.reshape(B * self.num_heads, C, H, W).contiguous()
        warped_v_flat = F.grid_sample(
            v_flat, sample_grid_flat,
            mode="bilinear", padding_mode="border", align_corners=True
        )
        out = warped_v_flat.view(B, self.num_heads * C, H, W)
        # out = F.gelu(out)
        out = self.out_proj(out)
        residual = self.residual_proj(x) if self.residual_proj is not None else x
        # out = self.norm(residual + F.gelu(out)) if self.use_norm else residual + F.gelu(out)
        out = self.norm(residual + out) if self.use_norm else residual + out
        return out, disp

class SpectralConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, modes_height, modes_width):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.half_n_modes_height = modes_height // 2
        self.half_n_modes_width = modes_width // 2
        init_std = (2 / (in_channels + out_channels)) ** 0.5
        self.weight0 = nn.Parameter(
            init_std * torch.randn(in_channels, out_channels,
                self.half_n_modes_height, self.half_n_modes_width, 2)
        )
        self.weight1 = nn.Parameter(
            init_std * torch.randn(in_channels, out_channels,
                self.half_n_modes_height, self.half_n_modes_width, 2)
        )

    def compl_mul2d(self, input, weights):
        w_real, w_imag = weights[..., 0], weights[..., 1]
        input_real, input_imag = input.real, input.imag
        out_real = torch.einsum("bihw,iohw->bohw", input_real, w_real) - torch.einsum("bihw,iohw->bohw", input_imag, w_imag)
        out_imag = torch.einsum("bihw,iohw->bohw", input_real, w_imag) + torch.einsum("bihw,iohw->bohw", input_imag, w_real)
        return torch.complex(out_real, out_imag)

    def forward(self, x):
        batchsize, _, height, width = x.shape
        x_ft = torch.fft.rfft2(x, norm="forward")
        out_ft = torch.zeros(batchsize, self.out_channels, height, width // 2 + 1, device=x.device, dtype=torch.cfloat)
        h_modes = min(self.half_n_modes_height, height)
        w_modes = min(self.half_n_modes_width, width // 2 + 1)
        out_ft[..., :h_modes, :w_modes] = self.compl_mul2d(x_ft[..., :h_modes, :w_modes], self.weight0[..., :h_modes, :w_modes, :])
        if h_modes > 0:
            out_ft[..., -h_modes:, :w_modes] = self.compl_mul2d(x_ft[..., -h_modes:, :w_modes], self.weight1[..., :h_modes, :w_modes, :])
        return torch.fft.irfft2(out_ft, s=(height, width), norm="forward")


class SoftGating(nn.Module):
    def __init__(self, channels: int, bias: bool = False):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1, channels, 1, 1))
        self.bias = nn.Parameter(torch.ones(1, channels, 1, 1)) if bias else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.weight * x + self.bias if self.bias is not None else self.weight * x


def make_skip_connection(in_channels: int, out_channels: int, skip_type: str = "soft-gating") -> nn.Module:
    skip_type = skip_type.lower()
    if skip_type == "soft-gating":
        if in_channels != out_channels:
            raise ValueError(f"Soft-gating requires in_channels==out_channels, got {in_channels} vs {out_channels}")
        return SoftGating(in_channels)
    if skip_type == "linear":
        return nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
    if skip_type == "identity":
        if in_channels != out_channels:
            raise ValueError(f"Identity skip requires in_channels==out_channels, got {in_channels} vs {out_channels}")
        return nn.Identity()
    raise ValueError(f"Unsupported skip_type={skip_type}")


class FNOBlock2d(nn.Module):
    def __init__(self, channels, modes_height, modes_width, use_mlp=False, mlp_expansion=0.5, mlp_dropout=0.0,
                 norm=None, non_linearity=F.gelu, fno_skip="linear", mlp_skip="soft-gating"):
        super().__init__()
        self.non_linearity = non_linearity
        self.use_mlp = use_mlp
        self.spectral_conv = SpectralConv2d(channels, channels, modes_height, modes_width)
        self.fno_skip = make_skip_connection(channels, channels, skip_type=fno_skip)
        self.norm_fno = nn.GroupNorm(1, channels) if norm == "group_norm" else (nn.BatchNorm2d(channels) if norm == "batch_norm" else None)
        self.norm_mlp = nn.GroupNorm(1, channels) if use_mlp and norm == "group_norm" else (nn.BatchNorm2d(channels) if use_mlp and norm == "batch_norm" else None)
        if use_mlp:
            hidden_mlp = round(channels * mlp_expansion)
            self.mlp = nn.Sequential(
                nn.Conv2d(channels, hidden_mlp, 1), nn.GELU(), nn.Dropout(mlp_dropout), nn.Conv2d(hidden_mlp, channels, 1)
            )
            self.mlp_skip = make_skip_connection(channels, channels, skip_type=mlp_skip)
        else:
            self.mlp = self.mlp_skip = None

    def forward(self, x, is_last_layer: bool = False):
        x_in = x
        x = self.spectral_conv(x) + self.fno_skip(x_in)
        if self.norm_fno is not None:
            x = self.norm_fno(x)
        if (self.mlp is not None) or (not is_last_layer):
            x = self.non_linearity(x)
        if self.mlp is not None:
            x = self.mlp(x) + self.mlp_skip(x_in)
            if self.norm_mlp is not None:
                x = self.norm_mlp(x)
            if not is_last_layer:
                x = self.non_linearity(x)
        return x



class Deformer_Fno_Backbone(nn.Module):
    def __init__(
        self,
        n_modes_height,
        n_modes_width,
        in_channels=3,
        lifting_channels=256,
        hidden_channels=64,
        out_channels=1,
        projection_channels=256,
        n_blocks=4,
        num_heads=4,
        norm="group_norm",
        skip="linear",
        mlp_skip="soft-gating",
        use_mlp=True,
        mlp_dropout=0.0,
        mlp_expansion=0.5,
    ):
        super().__init__()
        self.lifting = nn.Sequential(
            nn.Conv2d(in_channels, lifting_channels, 1),
            nn.GELU(),
            nn.Conv2d(lifting_channels, hidden_channels, 1),
        )
        self.blocks = nn.ModuleList()
        self.deformers = nn.ModuleList()
        for _ in range(n_blocks):
            self.blocks.append(
                FNOBlock2d(
                    hidden_channels, n_modes_height, n_modes_width,
                    use_mlp, mlp_expansion, mlp_dropout,
                    norm, F.gelu, skip, mlp_skip
                )
            )
            self.deformers.append(
                MultiHeadWarpBlock(hidden_channels, hidden_channels, num_heads, use_norm=True)
            )
        self.projection = nn.Sequential(
            nn.Conv2d(hidden_channels, projection_channels, 1),
            nn.GELU(),
            nn.Conv2d(projection_channels, out_channels, 1),
        )

    def forward(self, x):
        x = self.lifting(x)
        disps = []
        for block, deformer in zip(self.blocks, self.deformers):
            is_last = (deformer is self.deformers[-1])
            x = block(x, is_last_layer=is_last)
            x, disp = deformer(x)
            disps.append(disp)
        x = self.projection(x)
        return x, disps
    


class Deformer_FNO(BaseModel):
    def __init__(
        self,
        dim_in: int,
        dim_out: int,
        n_spatial_dims: int,
        spatial_resolution: tuple[int, ...],
        modes1: int,
        modes2: int,
        modes3: int = 16,
        hidden_channels: int = 64,
        gradient_checkpointing: bool = False,
    ):
        super().__init__(n_spatial_dims, spatial_resolution)
        self.model = Deformer_Fno_Backbone(
            self,
            n_modes_height = modes1,
            n_modes_width = modes2,
            in_channels = dim_in,
            out_channels = dim_out,
            hidden_channels = hidden_channels
        )
    
    def forward(self, input) -> torch.Tensor:
        return self.model(input)


# class FNO2d(nn.Module):
#     def __init__(self, n_modes_height, n_modes_width, in_channels=3, lifting_channels=256, hidden_channels=64,
#                  out_channels=1, projection_channels=256, n_blocks=4, norm="group_norm", skip="linear",
#                  mlp_skip="soft-gating", use_mlp=True, mlp_dropout=0.0, mlp_expansion=0.5, non_linearity=F.gelu):
#         super().__init__()
#         self.lifting = nn.Sequential(
#             nn.Conv2d(in_channels, lifting_channels, 1), nn.GELU(),
#             nn.Conv2d(lifting_channels, hidden_channels, 1),
#         )
#         self.blocks = nn.ModuleList([
#             FNOBlock2d(hidden_channels, n_modes_height, n_modes_width, use_mlp, mlp_expansion, mlp_dropout,
#                        norm, non_linearity, skip, mlp_skip) for _ in range(n_blocks)
#         ])
#         self.projection = nn.Sequential(
#             nn.Conv2d(hidden_channels, projection_channels, 1), nn.GELU(),
#             nn.Conv2d(projection_channels, out_channels, 1),
#         )

#     def forward(self, x):
#         x = self.lifting(x)
#         for i, block in enumerate(self.blocks):
#             x = block(x, is_last_layer=(i == len(self.blocks) - 1))
#         return self.projection(x)

