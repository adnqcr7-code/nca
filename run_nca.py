#!/usr/bin/env python3
"""NCA-10M overlay runner.

Loads nca-10m.pt, runs autonomous entity tracking (no prompts) on a
video, and writes a side-by-side overlay: original | model view with
coloured instance masks and `ID{n}: {class}` labels.

MITNC-1.0 (MIT + NO CLAUDE). Copyright (c) 2026 Adnan Nkhilat.
SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""
import argparse
import colorsys
import os
import sys
import time

import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model_v4 import GH, GW, LabelTracker, decode_instances, load_v4

MODEL_W, MODEL_H = 256, 160  # training geometry; grid is GW x GH


def id_color(track_id):
    """Stable, well-separated BGR colour per track id."""
    h = (track_id * 0.61803398875) % 1.0
    r, g, b = colorsys.hsv_to_rgb(h, 0.75, 1.0)
    return int(b * 255), int(g * 255), int(r * 255)


def draw_overlay(frame_bgr, dets):
    """Paint instance masks + ID:class labels on a copy of the frame."""
    out = frame_bgr.copy()
    h, w = out.shape[:2]
    for d in dets:
        if d.get("id", -1) < 0:
            continue
        mask = cv2.resize(d["mask"].astype(np.uint8), (w, h),
                          interpolation=cv2.INTER_NEAREST).astype(bool)
        if not mask.any():
            continue
        color = np.array(id_color(d["id"]), dtype=np.float32)
        out[mask] = (0.45 * out[mask] + 0.55 * color).astype(np.uint8)
        ys, xs = np.where(mask)
        x0, y0 = int(xs.min()), int(ys.min())
        label = d.get("label", f"ID{d['id']}")
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX,
                                      0.55, 2)
        ly = max(y0 - 6, th + 4)
        cv2.rectangle(out, (x0, ly - th - 6), (x0 + tw + 8, ly + 2),
                      (0, 0, 0), -1)
        cv2.putText(out, label, (x0 + 4, ly - 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2,
                    cv2.LINE_AA)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--video", required=True, help="input video path")
    ap.add_argument("--out", default="overlay.mp4", help="output video")
    ap.add_argument("--checkpoint", default=os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "nca-10m.pt"))
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--thinking-steps", type=int, default=1,
                    help="core-exchange steps per frame (trained 1-4; "
                         "1 measured best on the hard bench)")
    ap.add_argument("--no-grouping", action="store_true",
                    help="disable fragment grouping at decode "
                         "(grouping is ON by default and matters)")
    ap.add_argument("--max-frames", type=int, default=0,
                    help="stop after N frames (0 = whole video)")
    args = ap.parse_args()

    model, meta = load_v4(args.checkpoint, device=args.device)
    params = sum(p.numel() for p in model.parameters())
    print(f"loaded {args.checkpoint}: {params:,} params, "
          f"checkpoint step {meta.get('step', '?')}")

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise SystemExit(f"cannot open video: {args.video}")
    fps_in = cap.get(cv2.CAP_PROP_FPS) or 24.0
    writer = None
    tracker = LabelTracker()
    state = None
    n = 0
    t0 = time.time()
    with torch.no_grad():
        while True:
            ok, frame = cap.read()
            if not ok or (args.max_frames and n >= args.max_frames):
                break
            small = cv2.resize(frame, (MODEL_W, MODEL_H))
            rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
            tensor = torch.from_numpy(rgb[None].copy()).to(args.device)
            outputs, state = model(
                tensor, state=state,
                thinking_steps=args.thinking_steps)
            dets = decode_instances(
                {k: v[0] for k, v in outputs.items()
                 if isinstance(v, torch.Tensor)},
                group=not args.no_grouping)
            dets = tracker.step(dets)
            overlay = draw_overlay(frame, dets)
            side = np.hstack([frame, overlay])
            if writer is None:
                h, w = side.shape[:2]
                writer = cv2.VideoWriter(
                    args.out, cv2.VideoWriter_fourcc(*"mp4v"),
                    fps_in, (w, h))
                if not writer.isOpened():
                    raise SystemExit(f"cannot write: {args.out}")
            writer.write(side)
            n += 1
            if n % 50 == 0:
                print(f"  {n} frames, {n / (time.time() - t0):.2f} fps")
    cap.release()
    if writer is not None:
        writer.release()
    dt = time.time() - t0
    print(f"done: {n} frames -> {args.out} "
          f"({n / dt:.2f} fps incl. decode+draw on {args.device})")


if __name__ == "__main__":
    main()
