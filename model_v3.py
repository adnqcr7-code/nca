"""ScratchNCA v3: plain 3-core trunk + instance-separation heads.

MITNC-1.0 (MIT + NO CLAUDE). Copyright (c) 2026 Adnan Nkhilat.
SPDX-License-Identifier: LicenseRef-MITNC-1.0

Why v3 exists: v1/v2 output one binary entity mask, so touching objects
merge into one connected component and identity is unrecoverable. v3
keeps the exact v1 trunk (encoder, stem, recurrent memory, 3 cores,
v1-style exchange = concat of the other two cores) so any gain isolates
heads + instance labels, and adds centre/offset/size/embedding heads
(CenterNet-style) so instances can be separated even when touching.

Head map (which core feeds what, and why):
  core 0 (entity/geometry): entity mask + colour signature (4ch, as v1),
      centre heatmap (1ch), offset to centre (2ch), bbox size (2ch).
      All spatial "where is it / how big" outputs share one core.
  core 1 (appearance/identity): class (3ch, as v1) + identity
      embedding (8ch, L2-normalized per pixel). Appearance-based
      identity belongs with the class/appearance core.
  core 2 (motion): velocity (2ch) + change (1ch), unchanged from v1.

Conventions: input RGB uint8 [B,80,128,3]; all heads on the 20x32 grid.
Grid coordinates are in cells; cell (row, col) has centre
(col + 0.5, row + 0.5). Offset = instance centre - cell centre, in
cells. Size head emits raw values; decode with softplus -> bbox
width/height in cells. Centre/entity/class/change are logits.
Embedding is L2-normalized along channels in the forward pass.

forward(frames, state=None, dt=0.0) -> (outputs dict, state)
  outputs: entity [B,4,20,32] (ch0 mask logit, ch1: colour logits),
           centre [B,1,20,32], offset [B,2,20,32], size [B,2,20,32],
           embedding [B,8,20,32], class [B,3,20,32],
           motion [B,3,20,32] (ch0:2 velocity, ch2 change logit)
"""
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from model import H, W, ScratchEncoder1M

EMB_DIM = 8


class ScratchNCAv3(nn.Module):
    """3-core NCA (~1.23M params) with instance-separation heads."""

    def __init__(self, communicate=True, enc_channels=64, stem_channels=128,
                 core_channels=64, mem_channels=64, emb_dim=EMB_DIM):
        super().__init__()
        self.communicate = communicate
        self.enc_channels = enc_channels
        self.stem_channels = stem_channels
        self.core_channels = core_channels
        self.mem_channels = mem_channels
        self.emb_dim = emb_dim
        self.encoder = ScratchEncoder1M(out_channels=enc_channels)
        in_ch = 3 + 2 + enc_channels  # rgb(3) + sobel(2) + encoder
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch * 2 + mem_channels + 1, stem_channels, 3, padding=1),
            nn.GroupNorm(16, stem_channels),
            nn.SiLU(),
        )
        self.cores = nn.ModuleList(
            nn.Sequential(nn.Conv2d(stem_channels, core_channels, 3, padding=1),
                          nn.SiLU())
            for _ in range(3)
        )
        self.exchange = nn.ModuleList(
            nn.Sequential(
                nn.Conv2d(core_channels * 2, core_channels, 3, padding=1),
                nn.SiLU(),
            )
            for _ in range(3)
        )
        # core 0: entity+colour, centre, offset, size
        self.head_entity = nn.Conv2d(core_channels, 4, 1)
        self.head_centre = nn.Conv2d(core_channels, 1, 1)
        self.head_offset = nn.Conv2d(core_channels, 2, 1)
        self.head_size = nn.Conv2d(core_channels, 2, 1)
        # core 1: class + identity embedding
        self.head_class = nn.Conv2d(core_channels, 3, 1)
        self.head_embedding = nn.Conv2d(core_channels, emb_dim, 1)
        # core 2: motion (velocity + change), as v1
        self.head_motion = nn.Conv2d(core_channels, 3, 1)
        self.update = nn.Conv2d(mem_channels + core_channels * 3,
                                mem_channels * 2, 3, padding=1)
        # Centre positives are rare (a few cells per frame): start the
        # heatmap biased negative so focal loss is not swamped at init.
        nn.init.constant_(self.head_centre.bias, -3.0)
        # Size: softplus(2.0) ~= 2.1 cells, near typical object extent,
        # so size loss does not dominate at init.
        nn.init.constant_(self.head_size.bias, 2.0)

    def config(self):
        return dict(communicate=self.communicate,
                    enc_channels=self.enc_channels,
                    stem_channels=self.stem_channels,
                    core_channels=self.core_channels,
                    mem_channels=self.mem_channels,
                    emb_dim=self.emb_dim)

    def encode(self, frames):
        return self.encoder(frames)

    def forward_features(self, x, state=None, dt=0.0):
        prev, memory = (
            state if state is not None
            else (x, x.new_zeros(len(x), self.mem_channels, H, W))
        )
        elapsed = torch.ones_like(x[:, :1]) * dt
        memory = memory * torch.exp(-elapsed.clamp_min(0) * 0.4)
        shared = self.stem(torch.cat([x, x - prev, memory, elapsed], 1))
        parts = [core(shared) for core in self.cores]
        if self.communicate:
            parts = [
                p + self.exchange[i](torch.cat(parts[:i] + parts[i + 1:], 1))
                for i, p in enumerate(parts)
            ]
        gate, value = self.update(torch.cat([memory] + parts, 1)).chunk(2, 1)
        # AMP: memory state stays fp32 while update conv output is fp16;
        # lerp requires matching dtypes, so cast gate/value to memory
        # dtype (same fix model_v2.py needed on Kaggle). State stays fp32.
        memory = torch.lerp(
            memory,
            value.tanh().to(memory.dtype),
            gate.sigmoid().to(memory.dtype),
        )
        outputs = {
            "entity": self.head_entity(parts[0]),
            "centre": self.head_centre(parts[0]),
            "offset": self.head_offset(parts[0]),
            "size": self.head_size(parts[0]),
            "class": self.head_class(parts[1]),
            "embedding": F.normalize(self.head_embedding(parts[1]), dim=1),
            "motion": self.head_motion(parts[2]),
        }
        return outputs, (x, memory)

    def forward(self, frames, state=None, dt=0.0):
        return self.forward_features(self.encode(frames), state, dt)


def param_count(model=None, **config):
    if model is None:
        model = ScratchNCAv3(**config)
    return sum(p.numel() for p in model.parameters())


def save_v3(model, path, **meta):
    torch.save({"weights": model.state_dict(), "config": model.config(),
                "arch": "v3", **meta}, path)


def load_v3(path, device="cpu"):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    model = ScratchNCAv3(**ck["config"])
    model.load_state_dict(ck["weights"], strict=True)
    return model.to(device).eval(), ck


# ---------------------------------------------------------------- decoder
def _as_numpy(x):
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def decode_instances(outputs, centre_thresh=0.3, entity_thresh=0.5,
                     nms_radius=2.0, max_instances=32,
                     max_assign_dist=14.0, keep_empty=False):
    """Decode one frame's v3 outputs into separated instances.

    outputs: dict of single-sample arrays/tensors (no batch dim):
      entity [4,20,32], centre [1,20,32], offset [2,20,32],
      size [2,20,32], embedding [8,20,32] (class/motion ignored here).
    Centre peaks: 3x3 local maxima above threshold, greedy NMS by
    confidence within nms_radius cells. Each entity pixel votes for
    pixel_centre + offset and is assigned to the nearest peak, which
    is what separates touching blobs.

    Returns list of dicts sorted by confidence:
      mask [20,32] bool, centre (x, y) cells, bbox [x0,y0,x1,y1] cells
      (mask extent; size-head bbox if mask empty), size_wh (w, h) cells
      from the size head, embedding [8] L2-normalized mean,
      colour [3] mean signature, confidence, area (cells).
    """
    entity = _as_numpy(outputs["entity"]).astype(np.float64)
    centre_p = _sigmoid(_as_numpy(outputs["centre"])[0].astype(np.float64))
    offset = _as_numpy(outputs["offset"]).astype(np.float64)
    size = np.log1p(np.exp(-np.abs(_as_numpy(outputs["size"])
                                   .astype(np.float64)))) \
        + np.maximum(_as_numpy(outputs["size"]).astype(np.float64), 0)
    emb = _as_numpy(outputs["embedding"]).astype(np.float64)
    gh, gw = centre_p.shape

    # local maxima (3x3) above threshold
    padded = np.pad(centre_p, 1, constant_values=-1)
    local_max = np.ones_like(centre_p, bool)
    for dy in range(3):
        for dx in range(3):
            if dy == 1 and dx == 1:
                continue
            local_max &= centre_p >= padded[dy:dy + gh, dx:dx + gw]
    ys, xs = np.where(local_max & (centre_p > centre_thresh))
    cand = sorted(zip(centre_p[ys, xs], xs, ys), reverse=True)
    peaks = []  # (conf, cx, cy) in cell coordinates
    for conf, x, y in cand:
        cx, cy = x + 0.5, y + 0.5
        if all((cx - px) ** 2 + (cy - py) ** 2 >= nms_radius ** 2
               for _, px, py in peaks):
            peaks.append((float(conf), cx, cy))
        if len(peaks) >= max_instances:
            break
    if not peaks:
        return []

    ent_mask = _sigmoid(entity[0]) > entity_thresh
    ey, ex = np.where(ent_mask)
    assign = np.full(len(ey), -1, int)
    if len(ey):
        vote_x = ex + 0.5 + offset[0, ey, ex]
        vote_y = ey + 0.5 + offset[1, ey, ex]
        peak_xy = np.array([[px, py] for _, px, py in peaks])
        d2 = ((vote_x[:, None] - peak_xy[None, :, 0]) ** 2
              + (vote_y[:, None] - peak_xy[None, :, 1]) ** 2)
        nearest = d2.argmin(1)
        ok = d2[np.arange(len(ey)), nearest] <= max_assign_dist ** 2
        assign[ok] = nearest[ok]

    instances = []
    for i, (conf, px, py) in enumerate(peaks):
        sel = assign == i
        mask = np.zeros((gh, gw), bool)
        if sel.any():
            mask[ey[sel], ex[sel]] = True
            votes = np.stack([ex[sel] + 0.5 + offset[0, ey[sel], ex[sel]],
                              ey[sel] + 0.5 + offset[1, ey[sel], ex[sel]]], 1)
            centre = tuple(float(v) for v in np.median(votes, axis=0))
            size_wh = tuple(float(v) for v in
                            np.median(size[:, ey[sel], ex[sel]], axis=1))
            mean_emb = emb[:, ey[sel], ex[sel]].mean(1)
            colour = _sigmoid(entity[1:, ey[sel], ex[sel]]).mean(1)
            ys_m, xs_m = np.where(mask)
            bbox = [float(xs_m.min()), float(ys_m.min()),
                    float(xs_m.max() + 1), float(ys_m.max() + 1)]
        else:
            if not keep_empty:
                continue
            centre = (px, py)
            cy_i, cx_i = min(int(py), gh - 1), min(int(px), gw - 1)
            size_wh = tuple(float(v) for v in size[:, cy_i, cx_i])
            mean_emb = emb[:, cy_i, cx_i]
            colour = _sigmoid(entity[1:, cy_i, cx_i])
            bbox = [centre[0] - size_wh[0] / 2, centre[1] - size_wh[1] / 2,
                    centre[0] + size_wh[0] / 2, centre[1] + size_wh[1] / 2]
        norm = np.linalg.norm(mean_emb)
        instances.append({
            "mask": mask, "centre": centre, "bbox": bbox,
            "size_wh": size_wh,
            "embedding": (mean_emb / norm if norm > 0 else mean_emb),
            "colour": colour, "confidence": conf,
            "area": int(mask.sum()),
        })
    return instances
