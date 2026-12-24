#!/usr/bin/env python3
"""Run NCA v0.1 on a video, save side-by-side overlay mp4.

MITNC-1.0 (MIT + NO CLAUDE). Copyright (c) 2026 Adnan Nkhilat.
SPDX-License-Identifier: LicenseRef-MITNC-1.0

Usage:
    python run_nca.py --video input.mp4 --out overlay.mp4
    python run_nca.py --video input.mp4 --out overlay.mp4 --checkpoint best.pt

Left panel: original frame. Right panel: model view — instance masks
coloured by tracked ID, centre dots, ID labels, entity count.
Checkpoint is loaded with weights_only=True.
"""
import argparse
import colorsys
import math
import os
import sys

import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model_v3 import load_v3, decode_instances  # noqa: E402

GH, GW = 20, 32          # model grid
IN_H, IN_W = 80, 128     # model input


class Tracker:
    """Velocity-predicted centre + colour + embedding association,
    one-to-one by cost, lost tracks kept 90 frames for re-entry.
    (Minimal port of the eval tracker v2.)"""

    def __init__(self, max_dist=0.24, lost_frames=90):
        self.tracks, self.next_id = {}, 1
        self.max_dist, self.lost_frames, self.t = max_dist, lost_frames, 0

    def step(self, dets):
        self.t += 1
        self.tracks = {i: tr for i, tr in self.tracks.items()
                       if self.t - tr["last"] <= self.lost_frames}
        pairs = []
        for di, d in enumerate(dets):
            for tid, tr in self.tracks.items():
                gap = self.t - tr["last"]
                px = tr["center"][0] + tr["vel"][0] * min(gap, 10)
                py = tr["center"][1] + tr["vel"][1] * min(gap, 10)
                dist = math.hypot(d["center"][0] - px, d["center"][1] - py)
                gate = self.max_dist if gap == 1 else 0.34
                if dist < gate:
                    cd = math.dist(d.get("color", (0, 0, 0)),
                                   tr["color"]) / 1.74
                    cost = dist + 0.30 * cd
                    if "embedding" in d and "embedding" in tr:
                        cos = float(np.dot(d["embedding"], tr["embedding"]))
                        cost += 0.25 * (1.0 - max(-1.0, min(1.0, cos))) / 2
                    pairs.append((cost, di, tid))
        used_d, used_t = set(), set()
        for cost, di, tid in sorted(pairs):
            if di in used_d or tid in used_t:
                continue
            dets[di]["id"] = tid
            used_d.add(di)
            used_t.add(tid)
        for d in dets:
            if "id" not in d:
                d["id"] = self.next_id
                self.next_id += 1
                self.tracks[d["id"]] = {
                    "center": d["center"], "vel": (0, 0),
                    "color": d.get("color", (0, 0, 0)), "last": self.t}
                if "embedding" in d:
                    self.tracks[d["id"]]["embedding"] = d["embedding"]
            else:
                tr = self.tracks[d["id"]]
                gap = max(1, self.t - tr["last"])
                vx = (d["center"][0] - tr["center"][0]) / gap
                vy = (d["center"][1] - tr["center"][1]) / gap
                tr["vel"] = (0.6 * tr["vel"][0] + 0.4 * vx,
                             0.6 * tr["vel"][1] + 0.4 * vy)
                tr["center"] = d["center"]
                tr["last"] = self.t
                if "color" in d:
                    tr["color"] = tuple(0.7 * a + 0.3 * b for a, b
                                        in zip(tr["color"], d["color"]))
                if "embedding" in d:
                    old = tr.get("embedding", d["embedding"])
                    mix = 0.7 * np.asarray(old) + 0.3 * np.asarray(
                        d["embedding"])
                    tr["embedding"] = mix / max(np.linalg.norm(mix), 1e-9)
        return dets


def id_color(tid):
    """Deterministic bright BGR colour per track ID."""
    h = (tid * 0.61803398875) % 1.0
    r, g, b = colorsys.hsv_to_rgb(h, 0.75, 1.0)
    return (int(b * 255), int(g * 255), int(r * 255))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--video", required=True, help="input video file")
    ap.add_argument("--out", default="overlay.mp4", help="output mp4")
    ap.add_argument("--checkpoint",
                    default=os.path.join(os.path.dirname(
                        os.path.abspath(__file__)), "best.pt"))
    ap.add_argument("--centre-thresh", type=float, default=0.3)
    ap.add_argument("--entity-thresh", type=float, default=0.5)
    ap.add_argument("--max-frames", type=int, default=0,
                    help="stop after N frames (0 = all)")
    args = ap.parse_args()

    model, meta = load_v3(args.checkpoint)  # weights_only=True inside
    print(f"loaded {args.checkpoint} step={meta.get('step')} "
          f"val_iou={meta.get('validation_iou')}")

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise SystemExit(f"cannot open video: {args.video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    dt = 1.0 / fps

    panel_w, panel_h = 512, 320
    writer = cv2.VideoWriter(
        args.out, cv2.VideoWriter_fourcc(*"mp4v"), fps,
        (panel_w * 2, panel_h + 28))
    if not writer.isOpened():
        raise SystemExit(f"cannot open writer: {args.out}")

    tracker, state, n = Tracker(), None, 0
    with torch.no_grad():
        while True:
            ok, frame = cap.read()
            if not ok or (args.max_frames and n >= args.max_frames):
                break
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            small = cv2.resize(rgb, (IN_W, IN_H),
                               interpolation=cv2.INTER_AREA)
            x = torch.from_numpy(small[None].copy())
            outputs, state = model(x, state, dt=dt)
            single = {k: v[0] for k, v in outputs.items()}
            dets = []
            for d in decode_instances(single,
                                      centre_thresh=args.centre_thresh,
                                      entity_thresh=args.entity_thresh):
                if d["area"] < 2:
                    continue
                big = np.kron(d["mask"], np.ones((4, 4), bool))
                color = tuple(float(v) for v in
                              (small[big].mean(0) / 255.0)) if big.any() \
                    else (0.0, 0.0, 0.0)
                dets.append({
                    "mask": d["mask"],
                    "center": (d["centre"][0] / GW, d["centre"][1] / GH),
                    "conf": d["confidence"], "area": d["area"],
                    "embedding": np.asarray(d["embedding"], float),
                    "color": color})
            dets = tracker.step(dets)

            left = cv2.resize(frame, (panel_w, panel_h))
            right = np.zeros((panel_h, panel_w, 3), np.uint8)
            sx, sy = panel_w / GW, panel_h / GH
            for d in dets:
                col = id_color(d["id"])
                mask_big = cv2.resize(
                    d["mask"].astype(np.uint8), (panel_w, panel_h),
                    interpolation=cv2.INTER_NEAREST).astype(bool)
                right[mask_big] = (0.45 * np.array(col)
                                   + 0.55 * right[mask_big]).astype(np.uint8)
                cx = int(d["center"][0] * panel_w)
                cy = int(d["center"][1] * panel_h)
                cv2.circle(right, (cx, cy), 4, col, -1)
                cv2.putText(right, str(d["id"]), (cx + 5, cy - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2,
                            cv2.LINE_AA)
            canvas = np.zeros((panel_h + 28, panel_w * 2, 3), np.uint8)
            canvas[:panel_h, :panel_w] = left
            canvas[:panel_h, panel_w:] = right
            cv2.putText(canvas,
                        f"original | NCA v0.1  entities={len(dets)}  "
                        f"frame={n}",
                        (8, panel_h + 20), cv2.FONT_HERSHEY_SIMPLEX,
                        0.55, (255, 255, 255), 1, cv2.LINE_AA)
            writer.write(canvas)
            n += 1
            if n % 50 == 0:
                print(f"frame {n} entities={len(dets)}")
    cap.release()
    writer.release()
    print(f"wrote {args.out} ({n} frames @ {fps:.1f} fps)")


if __name__ == "__main__":
    main()
