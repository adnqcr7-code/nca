"""Original ScratchNCA1M. Inputs are RGB uint8 tensors [batch,80,128,3]."""
from pathlib import Path
import torch
import torch.nn.functional as F
from torch import nn
H, W = 20, 32

class ScratchEncoder1M(nn.Module):
    """High-capacity CNN encoder trained 100% from scratch."""

    def __init__(self, out_channels=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1),
            nn.GroupNorm(8, 32),
            nn.SiLU(),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.GroupNorm(8, 64),
            nn.SiLU(),
            nn.Conv2d(64, 96, 3, stride=2, padding=1),
            nn.GroupNorm(8, 96),
            nn.SiLU(),
            nn.Conv2d(96, 128, 3, padding=1),
            nn.GroupNorm(16, 128),
            nn.SiLU(),
            nn.Conv2d(128, out_channels, 3, padding=1),
            nn.GroupNorm(8, out_channels),
            nn.SiLU(),
        )
        k = torch.tensor([[-1.0, 0, 1], [-2, 0, 2], [-1, 0, 1]]) / 4
        self.register_buffer("filters", torch.stack([k, k.T])[:, None])

    def forward(self, frames):
        # frames: [B, H_in, W_in, 3] uint8 RGB
        img = frames.permute(0, 3, 1, 2).float() / 255.0
        rgb = F.adaptive_avg_pool2d(img, (H, W))
        edges = F.conv2d(rgb.mean(1, keepdim=True), self.filters, padding=1)
        small = F.interpolate(img, (H * 4, W * 4), mode="bilinear", align_corners=False)
        feat = self.net(small)
        return torch.cat([rgb, edges, feat], 1)


class ScratchNCA1M(nn.Module):
    """~1M-parameter end-to-end trainable NCA with zero pretrained weights."""

    def __init__(
        self,
        communicate=True,
        enc_channels=64,
        stem_channels=128,
        core_channels=64,
        mem_channels=64,
    ):
        super().__init__()
        self.communicate = communicate
        self.mem_channels = mem_channels
        self.encoder = ScratchEncoder1M(out_channels=enc_channels)
        in_ch = 3 + 2 + enc_channels  # rgb(3) + sobel(2) + encoder
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch * 2 + mem_channels + 1, stem_channels, 3, padding=1),
            nn.GroupNorm(16, stem_channels),
            nn.SiLU(),
        )
        self.cores = nn.ModuleList(
            nn.Sequential(nn.Conv2d(stem_channels, core_channels, 3, padding=1), nn.SiLU())
            for _ in range(3)
        )
        self.exchange = nn.ModuleList(
            nn.Sequential(
                nn.Conv2d(core_channels * 2, core_channels, 3, padding=1),
                nn.SiLU(),
            )
            for _ in range(3)
        )
        self.heads = nn.ModuleList(nn.Conv2d(core_channels, n, 1) for n in (4, 3, 3))
        self.update = nn.Conv2d(mem_channels + core_channels * 3, mem_channels * 2, 3, padding=1)

    def encode(self, frames):
        return self.encoder(frames)

    def forward_features(self, x, state=None, dt=0.0):
        prev, memory = (
            state
            if state is not None
            else (x, x.new_zeros(len(x), self.mem_channels, H, W))
        )
        elapsed = torch.ones_like(x[:, :1]) * dt
        memory = memory * torch.exp(-elapsed.clamp_min(0) * 0.4)
        shared = self.stem(torch.cat([x, x - prev, memory, elapsed], 1))
        parts = [core(shared) for core in self.cores]
        if self.communicate:
            parts = [
                p + self.exchange[i](torch.cat(parts[:i] + parts[i + 1 :], 1))
                for i, p in enumerate(parts)
            ]
        gate, value = self.update(torch.cat([memory] + parts, 1)).chunk(2, 1)
        memory = torch.lerp(memory, value.tanh(), gate.sigmoid())
        return tuple(head(p) for head, p in zip(self.heads, parts)), (x, memory)

    def forward(self, frames, state=None, dt=0.0):
        return self.forward_features(self.encode(frames), state, dt)


def load_best(path=Path(__file__).with_name("best.pt"), device="cpu"):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    model = ScratchNCA1M(communicate=ck["communicate"])
    model.load_state_dict(ck["weights"], strict=True)
    return model.to(device).eval()
