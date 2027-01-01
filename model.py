"""Audio denoising neural network architectures.

Includes:
- DemucsUNet1D: Multi-scale 1D U-Net inspired by Demucs with gated linear units
  (GLU), skip connections, optional recurrent bottleneck (BiGRU / BiLSTM), and
  exact input/output length preservation for arbitrary audio durations.
- DeeperDenoiser: Fixed legacy flat 1D CNN baseline with exact length preservation.
"""

import math
from typing import Any, Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class DemucsEncoderBlock(nn.Module):
    """Downsampling encoder stage with GELU and 1x1 GLU gating."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 8,
        stride: int = 4,
        norm_groups: int = 8,
    ) -> None:
        super().__init__()
        padding = (kernel_size - stride) // 2
        groups = min(norm_groups, out_channels)
        while out_channels % groups != 0 and groups > 1:
            groups -= 1

        self.conv = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
        )
        self.norm = nn.GroupNorm(groups, out_channels)
        self.act = nn.GELU()
        self.glu_proj = nn.Conv1d(out_channels, out_channels * 2, kernel_size=1)
        self.glu = nn.GLU(dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        x = self.norm(x)
        x = self.act(x)
        x = self.glu(self.glu_proj(x))
        return x


class DemucsDecoderBlock(nn.Module):
    """Upsampling decoder stage fusing encoder skip features with GLU gating."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 8,
        stride: int = 4,
        norm_groups: int = 8,
        is_last: bool = False,
    ) -> None:
        super().__init__()
        padding = (kernel_size - stride) // 2
        self.is_last = is_last

        self.skip_glu_proj = nn.Conv1d(in_channels * 2, in_channels * 2, kernel_size=1)
        self.glu = nn.GLU(dim=1)
        self.deconv = nn.ConvTranspose1d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
        )
        if not is_last:
            groups = min(norm_groups, out_channels)
            while out_channels % groups != 0 and groups > 1:
                groups -= 1
            self.norm = nn.GroupNorm(groups, out_channels)
            self.act = nn.GELU()
        else:
            self.norm = nn.Identity()
            self.act = nn.Identity()

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] != skip.shape[-1]:
            x = F.interpolate(x, size=skip.shape[-1], mode="linear", align_corners=False)
        x = torch.cat([x, skip], dim=1)
        x = self.glu(self.skip_glu_proj(x))
        x = self.deconv(x)
        if not self.is_last:
            x = self.norm(x)
            x = self.act(x)
        return x


class RecurrentBottleneck(nn.Module):
    """Residual bidirectional GRU/LSTM bottleneck for long-range context."""

    def __init__(
        self,
        channels: int,
        rnn_type: str = "gru",
        layers: int = 2,
        bidirectional: bool = True,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.rnn_type = rnn_type.lower()
        rnn_cls = {"gru": nn.GRU, "lstm": nn.LSTM}.get(self.rnn_type)
        if rnn_cls is None:
            raise ValueError(f"Unsupported rnn_type '{rnn_type}'. Choose 'gru', 'lstm', or 'none'.")
        self.rnn = rnn_cls(
            input_size=channels,
            hidden_size=channels,
            num_layers=layers,
            batch_first=True,
            bidirectional=bidirectional,
            dropout=dropout if layers > 1 else 0.0,
        )
        proj_in = channels * 2 if bidirectional else channels
        self.proj = nn.Linear(proj_in, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, T) -> (B, T, C)
        seq = x.transpose(1, 2)
        out, _ = self.rnn(seq)
        out = self.proj(out).transpose(1, 2)
        return x + out


class DemucsUNet1D(nn.Module):
    """Multi-scale 1D U-Net audio denoiser inspired by Demucs.

    Guarantees exact temporal length preservation for any input length L by
    right-padding to a multiple of `stride ** depth` and cropping back.
    """

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        hidden: int = 32,
        depth: int = 4,
        kernel_size: int = 8,
        stride: int = 4,
        growth: float = 2.0,
        bottleneck: str = "gru",
        bottleneck_layers: int = 2,
        normalize: bool = True,
        residual: bool = True,
        norm_groups: int = 8,
    ) -> None:
        super().__init__()
        if (kernel_size - stride) % 2 != 0:
            raise ValueError("kernel_size - stride must be even for symmetric down/upsampling.")

        self.depth = depth
        self.stride = stride
        self.kernel_size = kernel_size
        self.normalize = normalize
        self.residual = residual
        self.pad_multiple = int(stride ** depth)

        self.encoder = nn.ModuleList()
        self.decoder = nn.ModuleList()

        ch_in = in_channels
        ch_hidden = hidden
        enc_channels: List[int] = []

        for _ in range(depth):
            self.encoder.append(
                DemucsEncoderBlock(
                    ch_in,
                    ch_hidden,
                    kernel_size=kernel_size,
                    stride=stride,
                    norm_groups=norm_groups,
                )
            )
            enc_channels.append(ch_hidden)
            ch_in = ch_hidden
            ch_hidden = int(ch_hidden * growth)

        bottleneck_type = (bottleneck or "none").lower()
        if bottleneck_type in ("gru", "lstm"):
            self.bottleneck: nn.Module = RecurrentBottleneck(
                channels=ch_in,
                rnn_type=bottleneck_type,
                layers=bottleneck_layers,
                bidirectional=True,
            )
        elif bottleneck_type == "none":
            self.bottleneck = nn.Identity()
        else:
            raise ValueError(f"Unsupported bottleneck '{bottleneck}'. Choose 'gru', 'lstm', or 'none'.")

        for i in range(depth):
            is_last = i == depth - 1
            ch_out = out_channels if is_last else enc_channels[depth - 2 - i]
            self.decoder.append(
                DemucsDecoderBlock(
                    ch_in,
                    ch_out,
                    kernel_size=kernel_size,
                    stride=stride,
                    norm_groups=norm_groups,
                    is_last=is_last,
                )
            )
            ch_in = ch_out

        if self.residual and self.decoder:
            last_deconv = self.decoder[-1].deconv
            with torch.no_grad():
                last_deconv.weight.mul_(0.01)
                if last_deconv.bias is not None:
                    last_deconv.bias.zero_()

    def _pad_to_multiple(self, x: torch.Tensor) -> Tuple[torch.Tensor, int]:
        orig_len = x.shape[-1]
        min_len = self.pad_multiple
        if orig_len < min_len:
            target_len = min_len
        else:
            target_len = int(math.ceil(orig_len / self.pad_multiple) * self.pad_multiple)
        pad_right = target_len - orig_len
        if pad_right > 0:
            x = F.pad(x, (0, pad_right))
        return x, orig_len

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.normalize:
            mean = x.mean(dim=-1, keepdim=True)
            std = x.std(dim=-1, keepdim=True).clamp_min(1e-5)
            x_in = (x - mean) / std
        else:
            mean = None
            std = None
            x_in = x

        x_padded, orig_len = self._pad_to_multiple(x_in)

        skips: List[torch.Tensor] = []
        h = x_padded
        for enc in self.encoder:
            h = enc(h)
            skips.append(h)

        h = self.bottleneck(h)

        for dec in self.decoder:
            skip = skips.pop()
            h = dec(h, skip)

        out = h[..., :orig_len]
        if self.normalize and std is not None and mean is not None:
            out = out * std + mean
        if self.residual:
            out = x + out
        return out


class DeeperDenoiser(nn.Module):
    """Fixed legacy 6-layer 1D CNN denoiser baseline with exact length preservation."""

    def __init__(self, hidden: int = 64, kernel_size: int = 31) -> None:
        super().__init__()
        if kernel_size % 2 == 0:
            raise ValueError("Use an odd kernel_size for symmetric length-preserving Conv1d.")
        pad = kernel_size // 2
        self.encoder = nn.Sequential(
            nn.Conv1d(1, hidden, kernel_size=kernel_size, stride=1, padding=pad),
            nn.ReLU(),
            nn.Conv1d(hidden, hidden * 2, kernel_size=kernel_size, stride=1, padding=pad),
            nn.ReLU(),
            nn.Conv1d(hidden * 2, hidden * 4, kernel_size=kernel_size, stride=1, padding=pad),
            nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Conv1d(hidden * 4, hidden * 2, kernel_size=kernel_size, stride=1, padding=pad),
            nn.ReLU(),
            nn.Conv1d(hidden * 2, hidden, kernel_size=kernel_size, stride=1, padding=pad),
            nn.ReLU(),
            nn.Conv1d(hidden, 1, kernel_size=kernel_size, stride=1, padding=pad),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.encoder(x)
        return self.decoder(h)


def count_parameters(model: nn.Module) -> int:
    """Return the number of trainable parameters in a model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def build_model(name: str = "demucs_unet", **kwargs: Any) -> nn.Module:
    """Instantiate a denoiser model by name."""
    key = name.lower()
    if key in ("demucs_unet", "demucs", "unet"):
        return DemucsUNet1D(**kwargs)
    if key in ("deeper_cnn", "deeper", "cnn"):
        return DeeperDenoiser(**kwargs)
    raise ValueError(f"Unknown model '{name}'. Available: 'demucs_unet', 'deeper_cnn'.")


def get_default_model_config(name: str = "demucs_unet") -> Dict[str, Any]:
    """Return sensible default hyperparameters for a model architecture."""
    key = name.lower()
    if key in ("demucs_unet", "demucs", "unet"):
        return {
            "hidden": 32,
            "depth": 4,
            "kernel_size": 8,
            "stride": 4,
            "growth": 2.0,
            "bottleneck": "gru",
            "bottleneck_layers": 2,
            "normalize": True,
            "residual": True,
        }
    if key in ("deeper_cnn", "deeper", "cnn"):
        return {"hidden": 64, "kernel_size": 31}
    raise ValueError(f"Unknown model '{name}'.")
