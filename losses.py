"""Loss functions for waveform and time-frequency audio denoising."""

from typing import Iterable, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class STFTLoss(nn.Module):
    """Single-resolution STFT loss: spectral convergence + log-magnitude L1."""

    def __init__(
        self,
        fft_size: int = 1024,
        hop_size: int = 256,
        win_length: int = 1024,
        eps: float = 1e-5,
    ) -> None:
        super().__init__()
        self.fft_size = fft_size
        self.hop_size = hop_size
        self.win_length = win_length
        self.eps = eps
        self.register_buffer("window", torch.hann_window(win_length), persistent=False)

    def _stft_mag(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 3:
            x = x.squeeze(1)
        window = self.window.to(device=x.device, dtype=x.dtype)
        spec = torch.stft(
            x,
            n_fft=self.fft_size,
            hop_length=self.hop_size,
            win_length=self.win_length,
            window=window,
            center=True,
            pad_mode="reflect",
            return_complex=True,
        )
        return torch.sqrt(torch.clamp(spec.real.pow(2) + spec.imag.pow(2), min=self.eps))

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        pred_mag = self._stft_mag(pred)
        target_mag = self._stft_mag(target)

        sc_loss = torch.norm(target_mag - pred_mag, p="fro", dim=(-2, -1)) / (
            torch.norm(target_mag, p="fro", dim=(-2, -1)) + self.eps
        )
        mag_loss = F.l1_loss(
            torch.log(torch.clamp(pred_mag, min=self.eps)),
            torch.log(torch.clamp(target_mag, min=self.eps)),
        )
        return sc_loss.mean(), mag_loss


class MultiResolutionSTFTLoss(nn.Module):
    """Multi-resolution STFT loss combining spectral convergence and log-magnitude L1."""

    def __init__(
        self,
        resolutions: Optional[Iterable[Tuple[int, int, int]]] = None,
        sc_weight: float = 1.0,
        mag_weight: float = 1.0,
        eps: float = 1e-5,
    ) -> None:
        super().__init__()
        if resolutions is None:
            resolutions = (
                (512, 128, 512),
                (1024, 256, 1024),
                (2048, 512, 2048),
            )
        self.sc_weight = sc_weight
        self.mag_weight = mag_weight
        self.stft_losses = nn.ModuleList(
            [STFTLoss(fft, hop, win, eps=eps) for fft, hop, win in resolutions]
        )

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        length = pred.shape[-1]
        total_sc = pred.new_tensor(0.0)
        total_mag = pred.new_tensor(0.0)
        count = 0

        for loss_fn in self.stft_losses:
            if length < loss_fn.fft_size:
                continue
            sc, mag = loss_fn(pred, target)
            total_sc = total_sc + sc
            total_mag = total_mag + mag
            count += 1

        if count == 0:
            # Fallback for very short test signals shorter than the smallest FFT window
            return F.l1_loss(pred, target)

        return (self.sc_weight * total_sc + self.mag_weight * total_mag) / count


class SISDRLoss(nn.Module):
    """Negative Scale-Invariant Signal-to-Distortion Ratio (SI-SDR) loss."""

    def __init__(self, eps: float = 1e-8) -> None:
        super().__init__()
        self.eps = eps

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if pred.dim() == 3:
            pred = pred.squeeze(1)
        if target.dim() == 3:
            target = target.squeeze(1)

        pred = pred - pred.mean(dim=-1, keepdim=True)
        target = target - target.mean(dim=-1, keepdim=True)

        dot = torch.sum(pred * target, dim=-1, keepdim=True)
        target_energy = torch.sum(target.pow(2), dim=-1, keepdim=True) + self.eps
        s_target = (dot / target_energy) * target
        e_noise = pred - s_target

        ratio = (torch.sum(s_target.pow(2), dim=-1) + self.eps) / (
            torch.sum(e_noise.pow(2), dim=-1) + self.eps
        )
        si_sdr = 10.0 * torch.log10(ratio + self.eps)
        return -si_sdr.mean()


class CombinedDenoiseLoss(nn.Module):
    """Weighted combination of time-domain L1, Multi-Resolution STFT, and SI-SDR loss."""

    def __init__(
        self,
        l1_weight: float = 10.0,
        mrstft_weight: float = 0.5,
        sisdr_weight: float = 0.0,
        resolutions: Optional[List[Tuple[int, int, int]]] = None,
    ) -> None:
        super().__init__()
        self.l1_weight = l1_weight
        self.mrstft_weight = mrstft_weight
        self.sisdr_weight = sisdr_weight
        self.mrstft = MultiResolutionSTFTLoss(resolutions=resolutions)
        self.sisdr = SISDRLoss()

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        loss = pred.new_tensor(0.0)
        if self.l1_weight > 0:
            loss = loss + self.l1_weight * F.l1_loss(pred, target)
        if self.mrstft_weight > 0:
            loss = loss + self.mrstft_weight * self.mrstft(pred, target)
        if self.sisdr_weight > 0:
            loss = loss + self.sisdr_weight * self.sisdr(pred, target)
        return loss

    def breakdown(self, pred: torch.Tensor, target: torch.Tensor) -> dict:
        """Return individual loss terms as detached Python floats for logging."""
        with torch.no_grad():
            l1_val = F.l1_loss(pred, target)
            mrstft_val = self.mrstft(pred, target)
            sisdr_val = self.sisdr(pred, target)
            total = (
                self.l1_weight * l1_val
                + self.mrstft_weight * mrstft_val
                + self.sisdr_weight * sisdr_val
            )
        return {
            "total": float(total.item()),
            "l1": float(l1_val.item()),
            "mrstft": float(mrstft_val.item()),
            "sisdr_loss": float(sisdr_val.item()),
        }
