"""ScratchNCA v4 (NCA-10M): wider 3-core trunk, prompt mode, thinking,
class + text heads on a 40x64 grid.

MITNC-1.0 (MIT + NO CLAUDE). Copyright (c) 2026 Adnan Nkhilat.
SPDX-License-Identifier: LicenseRef-MITNC-1.0

Spec: NCA-10M-SPEC.md (locked 2026-12-24). ~10.0M params, encoder
trained 100% from scratch (no pretrained weights anywhere). This
replaces the 1.23M v4 draft: same ID/class-label idea, new trunk.

What changed vs v3 / the 1.23M draft:
  - Grid 40x64 (was 20x32); nominal input 160x256 uint8, any size
    accepted (resized internally), batch [B,H,W,3].
  - Wider encoder/stem/cores/memory (~10M params total).
  - Prompt mode: optional prompt tensor [B,3,40,64] with channels
    [click gaussian, box mask, present-flag plane]. None (or all
    zeros) = autonomous mode. make_prompt() builds it from
    normalized points/boxes. A prompt_mask head predicts the
    prompted target's mask.
  - Thinking: the 3-core exchange repeats thinking_steps times
    (1-8; train 1-4, 8 is extrapolation). Heads are computed after
    every exchange step so training can supervise intermediates;
    return_all_steps exposes them, adaptive_stop breaks early when
    entity+centre sigmoid outputs stop changing (<1e-3 mean abs
    change, checked from step 2).
  - Class head: 8 classes (background/human/animal/vehicle/object/
    ui/text/nature), voted per instance at decode.
  - Text head: per-cell character logits over CHARSET (37 symbols:
    blank/space + A-Z + 0-9); decode_instances reads a word off a
    text instance's mask cells left-to-right, CTC-style collapsing
    repeats and blanks.
  - Embedding widened to 16 dims.

Head map (which core feeds what, as v3):
  core 0 (entity/geometry): entity+colour (4ch), centre (1ch),
      offset (2ch), size (2ch), prompt_mask (1ch).
  core 1 (appearance/identity): class (8ch), embedding (16ch,
      L2-normalized per pixel), text_char (37ch).
  core 2 (motion): velocity (2ch) + change (1ch).

Conventions: grid coordinates in cells; cell (row, col) centre is
(col + 0.5, row + 0.5). Offset = instance centre - cell centre, in
cells. Size head emits raw values; decode softplus -> bbox w/h in
cells. Entity/centre/class/motion-change/prompt_mask/text_char are
logits. Memory state is fp32 even under AMP (lerp operands cast).
"""
import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

GH, GW = 40, 64
CLASSES = ["background", "human", "animal", "vehicle", "object",
           "ui", "text", "nature"]
CLASS_TO_ID = {c: i for i, c in enumerate(CLASSES)}
NUM_CLASSES = len(CLASSES)
CHARSET = " ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
CHAR_TO_ID = {c: i for i, c in enumerate(CHARSET)}
NUM_CHARS = len(CHARSET)
EMB_DIM = 16
MAX_THINKING_STEPS = 8


def _gn(channels):
    for groups in (16, 8, 4, 2, 1):
        if channels % groups == 0:
            return nn.GroupNorm(groups, channels)
    return nn.GroupNorm(1, channels)


class ScratchEncoder10M(nn.Module):
    """Wide CNN encoder, 100% from scratch. Any input size -> grid.

    Downsamples fast (stride 2 twice) then widens on the 40x64 grid,
    so the expensive wide convs run at grid resolution only. Output
    is cat([rgb pooled to grid (3), sobel edges (2), features (E)]),
    the v1/v3 convention.
    """

    def __init__(self, out_channels=256):
        super().__init__()
        self.out_channels = out_channels
        widths = [(3, 48, 2), (48, 96, 2), (96, 160, 1),
                  (160, 224, 1), (224, 256, 1), (256, out_channels, 1)]
        layers = []
        for cin, cout, stride in widths:
            layers += [nn.Conv2d(cin, cout, 3, stride=stride, padding=1),
                       _gn(cout), nn.SiLU()]
        self.net = nn.Sequential(*layers)
        k = torch.tensor([[-1.0, 0, 1], [-2, 0, 2], [-1, 0, 1]]) / 4
        self.register_buffer("filters", torch.stack([k, k.T])[:, None])

    def forward(self, frames):
        # frames: [B, H_in, W_in, 3] uint8 RGB (float 0..1 also ok)
        if frames.ndim != 4 or frames.shape[-1] != 3:
            raise ValueError(
                f"frames must be [B,H,W,3], got {tuple(frames.shape)}")
        img = frames.permute(0, 3, 1, 2).float()
        if not frames.is_floating_point():
            img = img / 255.0
        rgb = F.adaptive_avg_pool2d(img, (GH, GW))
        edges = F.conv2d(rgb.mean(1, keepdim=True), self.filters, padding=1)
        small = F.interpolate(img, (GH * 4, GW * 4), mode="bilinear",
                              align_corners=False)
        feat = self.net(small)
        # AMP: feat may be fp16/bf16 while rgb/edges stay fp32
        return torch.cat([rgb.to(feat.dtype), edges.to(feat.dtype), feat], 1)


def _per_sample(items, batch, width, name):
    """Normalize points/boxes to a per-sample list of lists.

    Accepts a single item (x, y) / (x0, y0, x1, y1), a flat list of
    items (broadcast to every sample), or a per-sample nested list
    [[item, ...], ...] of length batch.
    """
    if items is None:
        return [[] for _ in range(batch)]
    items = list(items)
    if not items:
        return [[] for _ in range(batch)]
    if isinstance(items[0], (int, float)):  # single item
        if len(items) != width:
            raise ValueError(f"{name} item must have {width} numbers")
        return [[tuple(items)] for _ in range(batch)]
    if items[0] and isinstance(items[0][0], (int, float)):  # flat list
        return [[tuple(it) for it in items] for _ in range(batch)]
    if len(items) != batch:  # per-sample nested
        raise ValueError(
            f"{name}: per-sample list has {len(items)} entries, "
            f"batch is {batch}")
    return [[tuple(it) for it in per] for per in items]


def make_prompt(B, points=None, boxes=None, device=None, sigma=2.0):
    """Build a prompt tensor [B,3,40,64] float32.

    points: normalized (x, y) clicks; boxes: normalized (x0,y0,x1,y1).
    Each may be a single item, a flat list broadcast to all samples,
    or a per-sample nested list. Channels: 0 = click gaussian
    (sigma in cells, max over clicks), 1 = box mask (cell centre
    inside any box), 2 = present-flag plane (1.0 everywhere iff the
    sample has any point or box, so autonomous zeros are distinct
    from a prompt at the origin).
    """
    pts = _per_sample(points, B, 2, "points")
    bxs = _per_sample(boxes, B, 4, "boxes")
    prompt = torch.zeros(B, 3, GH, GW)
    ys = torch.arange(GH).float() + 0.5
    xs = torch.arange(GW).float() + 0.5
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    for b in range(B):
        for x, y in pts[b]:
            cx = min(max(float(x), 0.0), 1.0) * GW
            cy = min(max(float(y), 0.0), 1.0) * GH
            gauss = torch.exp(-((xx - cx) ** 2 + (yy - cy) ** 2)
                              / (2.0 * sigma ** 2))
            prompt[b, 0] = torch.maximum(prompt[b, 0], gauss)
        for x0, y0, x1, y1 in bxs[b]:
            xa, xb = sorted((float(x0) * GW, float(x1) * GW))
            ya, yb = sorted((float(y0) * GH, float(y1) * GH))
            prompt[b, 1] = torch.maximum(
                prompt[b, 1],
                ((xx >= xa) & (xx < xb) & (yy >= ya) & (yy < yb)).float())
        if pts[b] or bxs[b]:
            prompt[b, 2] = 1.0
    return prompt.to(device) if device is not None else prompt


class ScratchNCAv4(nn.Module):
    """3-core NCA (~10.0M params) with prompt + thinking + text."""

    def __init__(self, communicate=True, enc_channels=256,
                 stem_channels=288, core_channels=192, mem_channels=160,
                 emb_dim=EMB_DIM, num_classes=NUM_CLASSES):
        super().__init__()
        self.communicate = communicate
        self.enc_channels = enc_channels
        self.stem_channels = stem_channels
        self.core_channels = core_channels
        self.mem_channels = mem_channels
        self.emb_dim = emb_dim
        self.num_classes = num_classes
        self.encoder = ScratchEncoder10M(out_channels=enc_channels)
        in_ch = 3 + 2 + enc_channels  # rgb(3) + sobel(2) + encoder
        # stem sees [x, x-prev, memory, elapsed(1), prompt(3)]
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch * 2 + mem_channels + 1 + 3, stem_channels,
                      3, padding=1),
            _gn(stem_channels),
            nn.SiLU(),
        )
        self.cores = nn.ModuleList(
            nn.Sequential(
                nn.Conv2d(stem_channels, core_channels, 3, padding=1),
                nn.SiLU(),
                nn.Conv2d(core_channels, core_channels, 3, padding=1),
                nn.SiLU(),
            )
            for _ in range(3)
        )
        self.exchange = nn.ModuleList(
            nn.Sequential(
                nn.Conv2d(core_channels * 2, core_channels, 3, padding=1),
                nn.SiLU(),
            )
            for _ in range(3)
        )
        # explicit prompt pathway into the entity core, so the target
        # lock survives thinking steps; zero bias = autonomous no-op
        self.prompt_proj = nn.Conv2d(3, core_channels, 1)
        nn.init.zeros_(self.prompt_proj.bias)
        # core 0: entity+colour, centre, offset, size, prompt mask
        self.head_entity = nn.Conv2d(core_channels, 4, 1)
        self.head_centre = nn.Conv2d(core_channels, 1, 1)
        self.head_offset = nn.Conv2d(core_channels, 2, 1)
        self.head_size = nn.Conv2d(core_channels, 2, 1)
        self.head_prompt = nn.Conv2d(core_channels, 1, 1)
        # core 1: class, identity embedding, per-cell characters
        self.head_class = nn.Conv2d(core_channels, num_classes, 1)
        self.head_embedding = nn.Conv2d(core_channels, emb_dim, 1)
        self.head_text = nn.Conv2d(core_channels, NUM_CHARS, 1)
        # core 2: motion (velocity + change)
        self.head_motion = nn.Conv2d(core_channels, 3, 1)
        self.update = nn.Conv2d(mem_channels + core_channels * 3,
                                mem_channels * 2, 3, padding=1)
        # Centre positives are rare: start biased negative (v3).
        nn.init.constant_(self.head_centre.bias, -3.0)
        # Size: softplus(2.0) ~= 2.1 cells, near typical extent (v3).
        nn.init.constant_(self.head_size.bias, 2.0)
        # Background is most cells; prompt target is a small region;
        # most cells are blank text. Bias all three accordingly.
        with torch.no_grad():
            self.head_class.bias.fill_(-1.0)
            self.head_class.bias[0] = 1.0
            self.head_prompt.bias.fill_(-2.0)
            self.head_text.bias.fill_(-2.0)
            self.head_text.bias[CHAR_TO_ID[" "]] = 1.0

    def config(self):
        return dict(communicate=self.communicate,
                    enc_channels=self.enc_channels,
                    stem_channels=self.stem_channels,
                    core_channels=self.core_channels,
                    mem_channels=self.mem_channels,
                    emb_dim=self.emb_dim,
                    num_classes=self.num_classes)

    def encode(self, frames):
        return self.encoder(frames)

    def _heads(self, parts):
        return {
            "entity": self.head_entity(parts[0]),
            "centre": self.head_centre(parts[0]),
            "offset": self.head_offset(parts[0]),
            "size": self.head_size(parts[0]),
            "prompt_mask": self.head_prompt(parts[0]),
            "class": self.head_class(parts[1]),
            # normalize in fp32 so the unit norm survives AMP rounding
            "embedding": F.normalize(
                self.head_embedding(parts[1]).float(), dim=1),
            "text_char": self.head_text(parts[1]),
            "motion": self.head_motion(parts[2]),
        }

    def forward_features(self, x, state=None, dt=0.0, prompt=None,
                         thinking_steps=1, adaptive_stop=False,
                         return_all_steps=False):
        if not isinstance(thinking_steps, int) \
                or isinstance(thinking_steps, bool) \
                or not 1 <= thinking_steps <= MAX_THINKING_STEPS:
            raise ValueError(
                f"thinking_steps must be an int in "
                f"[1, {MAX_THINKING_STEPS}], got {thinking_steps!r}")
        batch = len(x)
        if prompt is None:
            prompt = x.new_zeros(batch, 3, GH, GW)
        elif tuple(prompt.shape) != (batch, 3, GH, GW):
            raise ValueError(
                f"prompt must be [{batch},3,{GH},{GW}], "
                f"got {tuple(prompt.shape)}")
        prompt = prompt.to(device=x.device, dtype=x.dtype)
        if state is not None:
            prev, memory = state
            prev = prev.to(x.dtype)
            memory = memory.float()  # state stays fp32 under AMP
        else:
            prev = x
            memory = x.new_zeros(batch, self.mem_channels, GH, GW,
                                 dtype=torch.float32)
        dt_val = float(dt.item()) if isinstance(dt, torch.Tensor) \
            else float(dt)
        elapsed = x.new_ones(batch, 1, GH, GW) * dt_val
        memory = memory * math.exp(-max(dt_val, 0.0) * 0.4)
        shared = self.stem(torch.cat(
            [x, x - prev, memory.to(x.dtype), elapsed, prompt], 1))
        parts = [core(shared) for core in self.cores]
        parts[0] = parts[0] + self.prompt_proj(prompt)

        steps, prev_heads, used = [], None, 0
        for step in range(1, thinking_steps + 1):
            if self.communicate:
                parts = [
                    p + self.exchange[i](
                        torch.cat(parts[:i] + parts[i + 1:], 1))
                    for i, p in enumerate(parts)
                ]
            heads = self._heads(parts)
            used = step
            if return_all_steps:
                steps.append(heads)
            if adaptive_stop and prev_heads is not None and step >= 2:
                change = 0.5 * (
                    (heads["entity"][:, :1].float().sigmoid()
                     - prev_heads["entity"][:, :1].float().sigmoid()
                     ).abs().mean()
                    + (heads["centre"].float().sigmoid()
                       - prev_heads["centre"].float().sigmoid()
                       ).abs().mean())
                if float(change) < 1e-3:
                    break
            prev_heads = heads

        gate, value = self.update(torch.cat(
            [memory.to(parts[0].dtype)] + parts, 1)).chunk(2, 1)
        # AMP: update output may be fp16/bf16; lerp needs matching
        # dtypes, so cast gate/value to memory's fp32 (v3 fix).
        memory = torch.lerp(
            memory,
            value.tanh().float(),
            gate.sigmoid().float(),
        )
        outputs = dict(heads)
        outputs["thinking_steps_used"] = used
        if return_all_steps:
            outputs["steps"] = steps
        return outputs, (x.float(), memory)

    def forward(self, frames, state=None, dt=0.0, prompt=None,
                thinking_steps=1, adaptive_stop=False,
                return_all_steps=False):
        """frames uint8 [B,H,W,3] any size -> (outputs, state).

        outputs (all on the 40x64 grid): entity [B,4], centre [B,1],
        offset [B,2], size [B,2], prompt_mask [B,1], class [B,8],
        embedding [B,16] L2-normalized, text_char [B,37],
        motion [B,3], thinking_steps_used int, and steps (list of
        per-step head dicts) iff return_all_steps.
        """
        return self.forward_features(
            self.encode(frames), state, dt, prompt=prompt,
            thinking_steps=thinking_steps, adaptive_stop=adaptive_stop,
            return_all_steps=return_all_steps)


def param_count(model=None, **config):
    if model is None:
        model = ScratchNCAv4(**config)
    return sum(p.numel() for p in model.parameters())


def save_v4(model, path, **meta):
    torch.save({"weights": model.state_dict(), "config": model.config(),
                "arch": "v4", "classes": CLASSES, "charset": CHARSET,
                **meta}, path)


def load_v4(path, device="cpu"):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    model = ScratchNCAv4(**ck["config"])
    model.load_state_dict(ck["weights"], strict=True)
    return model.to(device).eval(), ck


# ---------------------------------------------------------------- decoder
def _as_numpy(x):
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _softmax(x, axis=0):
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


def _decode_text(text_char, mask, class_name, conf_thresh=0.5):
    """Read a word off mask cells, left-to-right, CTC-style.

    Per mask column, average char logits over the column's mask
    cells and take argmax; collapse consecutive repeats and blanks
    (a blank between two identical letters keeps both). Returns ""
    unless the instance is class text or the mean confidence of the
    non-blank characters is >= conf_thresh.
    """
    if text_char is None or not mask.any():
        return ""
    cols = np.where(mask.any(axis=0))[0]
    chars, confs, prev = [], [], None
    for col in cols:
        rows = mask[:, col]
        probs = _softmax(text_char[:, rows, col].mean(axis=1))
        cid = int(np.argmax(probs))
        if cid != 0 and cid != prev:
            chars.append(CHARSET[cid])
            confs.append(float(probs[cid]))
        prev = cid
    if len(chars) < 2:
        return ""
    # strict gate (hallucination fix): text class AND high mean conf
    if class_name != "text" or float(np.mean(confs)) < max(conf_thresh, 0.7):
        return ""
    return "".join(chars)


def group_instances(instances, centre_dist=6.0, emb_cos=0.35):
    """Merge fragments of ONE entity (e.g. vertical slices of a person).

    Large entities can decode as several tight fragments whose
    vote-centres sit several cells apart, so the merge radius is
    generous: same class AND vote-centre <=6 AND (embedding
    cos>=0.35 OR bboxes touch when expanded 2 cells). Guard: two
    LARGE instances (>150 cells) far apart (>3) with weak embedding
    similarity (<0.6) never merge — distinct people stay separate.
    """
    n = len(instances)
    if n < 2:
        return instances
    parent = list(range(n))
    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]; a = parent[a]
        return a
    for i in range(n):
        for j in range(i + 1, n):
            a, b = instances[i], instances[j]
            if a["class_id"] != b["class_id"]:
                continue
            dc = math.hypot(a["centre"][0] - b["centre"][0],
                            a["centre"][1] - b["centre"][1])
            if dc > centre_dist:
                continue
            cos = float(np.dot(a["embedding"], b["embedding"]))
            if (a["area"] > 150 and b["area"] > 150 and dc > 3.0
                    and cos < 0.6):
                continue  # two big distinct entities, do not merge
            ba, bb = a["bbox"], b["bbox"]
            overlap = (min(ba[2], bb[2]) + 2 > max(ba[0], bb[0])
                       and min(ba[3], bb[3]) + 2 > max(ba[1], bb[1]))
            if cos >= emb_cos or overlap:
                parent[find(j)] = find(i)
    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    if len(groups) == n:
        return instances
    merged = []
    for idxs in groups.values():
        if len(idxs) == 1:
            merged.append(instances[idxs[0]]); continue
        parts = [instances[i] for i in idxs]
        mask = np.zeros_like(parts[0]["mask"])
        for q in parts:
            mask |= q["mask"]
        area = int(mask.sum())
        w = np.array([q["area"] for q in parts], float)
        w = w / max(w.sum(), 1)
        emb = sum(wi * q["embedding"] for wi, q in zip(w, parts))
        norm = np.linalg.norm(emb)
        ys, xs = np.where(mask)
        base = dict(max(parts, key=lambda q: q["confidence"]))
        base.update(
            mask=mask, area=area,
            centre=tuple(float(sum(wi * q["centre"][k]
                                   for wi, q in zip(w, parts)))
                         for k in (0, 1)),
            bbox=[float(xs.min()), float(ys.min()),
                  float(xs.max() + 1), float(ys.max() + 1)],
            size_wh=(float(xs.max() - xs.min() + 1),
                     float(ys.max() - ys.min() + 1)),
            embedding=emb / norm if norm > 0 else emb,
            colour=sum(wi * q["colour"] for wi, q in zip(w, parts)),
            class_probs=sum(wi * q["class_probs"]
                            for wi, q in zip(w, parts)),
            fragments=len(parts))
        merged.append(base)
    return sorted(merged, key=lambda q: -q["confidence"])


def decode_instances(outputs, centre_thresh=0.3, entity_thresh=0.5,
                     nms_radius=2.0, max_instances=32,
                     max_assign_dist=28.0, keep_empty=False,
                     text_conf_thresh=0.7, group=True,
                     min_area=2):
    """Decode one frame's v4 outputs into separated instances.

    outputs: dict of single-sample arrays/tensors (no batch dim;
    a leading batch of 1 is squeezed): entity [4,40,64],
    centre [1,40,64], offset [2,40,64], size [2,40,64],
    embedding [16,40,64], class [8,40,64], text_char [37,40,64],
    prompt_mask [1,40,64] (class/text_char/prompt_mask optional).
    Centre peaks: 3x3 local maxima above threshold, greedy NMS.
    Each entity pixel votes pixel_centre + offset and is assigned
    to the nearest peak, separating touching blobs (as v3).

    Returns list of dicts sorted by confidence: mask [40,64] bool,
    centre (x, y) cells, bbox [x0,y0,x1,y1] cells, size_wh cells,
    embedding [16] normalized, colour [3], confidence, area,
    class_id/name/prob, class_probs [8], bg_prob, label (class
    name, or 'text: HELLO' when text was read), text ("" if none),
    prompt_score (mean sigmoid prompt_mask over the mask).
    """
    def single(key):
        arr = _as_numpy(outputs[key]).astype(np.float64)
        return arr[0] if arr.ndim == 4 and arr.shape[0] == 1 else arr

    entity = single("entity")
    centre_p = _sigmoid(single("centre")[0])
    offset = single("offset")
    raw_size = single("size")
    size = np.log1p(np.exp(-np.abs(raw_size))) + np.maximum(raw_size, 0)
    emb = single("embedding")
    cls_probs = _softmax(single("class"), axis=0) \
        if "class" in outputs else None
    text_char = single("text_char") if "text_char" in outputs else None
    prompt_p = _sigmoid(single("prompt_mask")[0]) \
        if "prompt_mask" in outputs else None
    gh, gw = centre_p.shape

    padded = np.pad(centre_p, 1, constant_values=-1)
    local_max = np.ones_like(centre_p, bool)
    for dy in range(3):
        for dx in range(3):
            if dy == 1 and dx == 1:
                continue
            local_max &= centre_p >= padded[dy:dy + gh, dx:dx + gw]
    ys, xs = np.where(local_max & (centre_p > centre_thresh))
    cand = sorted(zip(centre_p[ys, xs], xs, ys), reverse=True)
    peaks = []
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
            if cls_probs is not None:
                mean_p = cls_probs[:, mask].mean(1)
            prompt_score = float(prompt_p[mask].mean()) \
                if prompt_p is not None else 0.0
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
            if cls_probs is not None:
                mean_p = cls_probs[:, cy_i, cx_i]
            prompt_score = float(prompt_p[cy_i, cx_i]) \
                if prompt_p is not None else 0.0
        if cls_probs is not None:
            # entity vote excludes background; bg reported separately
            winner = int(np.argmax(mean_p[1:]) + 1)
            class_prob, bg_prob = float(mean_p[winner]), float(mean_p[0])
        else:
            mean_p = np.zeros(NUM_CLASSES)
            winner, class_prob, bg_prob = CLASS_TO_ID["object"], 0.0, 0.0
        class_name = CLASSES[winner]
        text = _decode_text(text_char, mask, class_name, text_conf_thresh)
        norm = np.linalg.norm(mean_emb)
        if int(mask.sum()) < min_area and not keep_empty:
            continue
        instances.append({
            "mask": mask, "centre": centre, "bbox": bbox,
            "size_wh": size_wh,
            "embedding": (mean_emb / norm if norm > 0 else mean_emb),
            "colour": colour, "confidence": conf,
            "area": int(mask.sum()),
            "class_id": winner, "class_name": class_name,
            "class_prob": class_prob, "class_probs": mean_p,
            "bg_prob": bg_prob,
            "label": f"{class_name}: {text}" if text else class_name,
            "text": text, "prompt_score": prompt_score,
            "fragments": 1,
        })
    if group and not keep_empty:
        instances = group_instances(instances)
    return instances


# ---------------------------------------------------------------- tracker
class LabelTracker:
    """Velocity+colour+embedding association with per-track smoothed
    class voting (old v4 pattern, 40x64 grid). Detections are
    decode_instances() dicts; step() stamps each with id, smoothed
    class_name, and display label 'ID{n}: {class}' plus ': {text}'
    when the track has read text. IDs are per-video: construct a
    new tracker per video and numbering restarts at 1."""

    def __init__(self, max_dist=0.24, lost_frames=90, class_decay=0.85,
                 min_new_area=3, confirm_hits=2):
        self.tracks, self.next_id, self.t = {}, 1, 0
        self.max_dist, self.lost_frames = max_dist, lost_frames
        self.class_decay = class_decay
        self.min_new_area, self.confirm_hits = min_new_area, confirm_hits

    @staticmethod
    def _center(d):
        cx, cy = d["centre"]
        return cx / GW, cy / GH

    def step(self, dets):
        self.t += 1
        self.tracks = {i: tr for i, tr in self.tracks.items()
                       if self.t - tr["last"] <= self.lost_frames}
        pairs = []
        for di, d in enumerate(dets):
            c = self._center(d)
            for tid, tr in self.tracks.items():
                gap = self.t - tr["last"]
                px = tr["center"][0] + tr["vel"][0] * min(gap, 10)
                py = tr["center"][1] + tr["vel"][1] * min(gap, 10)
                dist = math.hypot(c[0] - px, c[1] - py)
                gate = self.max_dist if gap == 1 else 0.34
                if dist >= gate:
                    continue
                cd = math.dist(tuple(d.get("colour", (0, 0, 0))),
                               tr["color"]) / 1.74
                cost = dist + 0.30 * cd
                if "embedding" in d and "embedding" in tr:
                    cos = float(np.dot(d["embedding"], tr["embedding"]))
                    cost += 0.25 * (1.0 - max(-1.0, min(1.0, cos))) / 2
                # class agreement is a soft tiebreak, never a hard gate
                if d.get("class_name") and tr.get("class_name") \
                        and d["class_name"] != tr["class_name"]:
                    cost += 0.03
                pairs.append((cost, di, tid))
        used_d, used_t = set(), set()
        for cost, di, tid in sorted(pairs):
            if di in used_d or tid in used_t:
                continue
            dets[di]["id"] = tid
            used_d.add(di)
            used_t.add(tid)
        for d in dets:
            c = self._center(d)
            vote = np.asarray(
                d.get("class_probs",
                      np.eye(NUM_CLASSES)[d.get("class_id", 4)]),
                dtype=np.float64)
            if "id" not in d:
                if d.get("area", 99) < self.min_new_area:
                    d["id"] = -1  # ghost fragment: no ID, no track
                    d["label"] = d.get("class_name", "object")
                    continue
                d["id"] = self.next_id
                self.next_id += 1
                self.tracks[d["id"]] = {
                    "center": c, "vel": (0.0, 0.0),
                    "color": tuple(d.get("colour", (0, 0, 0))),
                    "last": self.t, "class_vote": vote.copy(),
                    "hits": 1, "text": d.get("text", "")}
                if "embedding" in d:
                    self.tracks[d["id"]]["embedding"] = d["embedding"]
            else:
                tr = self.tracks[d["id"]]
                gap = max(1, self.t - tr["last"])
                tr["vel"] = ((c[0] - tr["center"][0]) / gap,
                             (c[1] - tr["center"][1]) / gap)
                tr["center"] = c
                tr["color"] = tuple(d.get("colour", tr["color"]))
                tr["last"] = self.t
                if "embedding" in d:
                    tr["embedding"] = d["embedding"]
                if d.get("text"):
                    tr["text"] = d["text"]
                tr["hits"] = tr.get("hits", 1) + 1
                wgt = min(1.0, d.get("area", 10) / 40.0) * \
                    max(0.2, d.get("confidence", 0.5))
                decay = 1 - (1 - self.class_decay) * wgt
                tr["class_vote"] = (decay * tr["class_vote"]
                                    + (1 - decay) * vote)
            tr = self.tracks[d["id"]]
            winner = int(np.argmax(tr["class_vote"][1:]) + 1)
            tr["class_name"] = CLASSES[winner]
            d["class_id"] = winner
            d["class_name"] = CLASSES[winner]
            d["class_prob"] = float(tr["class_vote"][winner])
            d["text"] = tr["text"]
            d["confirmed"] = tr.get("hits", 1) >= self.confirm_hits
            d["label"] = f"ID{d['id']}: {CLASSES[winner]}" + \
                (f": {tr['text']}" if tr["text"] else "")
        return dets
