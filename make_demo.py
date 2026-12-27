#!/usr/bin/env python3
"""Generate the fully synthetic NCA-10M demo scene (no third-party or
personal footage) and render the model overlay on it.

Outputs: demo-input.mp4, demo-10m.mp4 (side by side),
demo-10m-contact.png, demo-10m.gif, hero.png

MITNC-1.0 (MIT + NO CLAUDE). Copyright (c) 2026 Adnan Nkhilat.
SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""
import math
import os

import cv2
import numpy as np

W, H, FPS, N = 640, 400, 24, 96
HERE = os.path.dirname(os.path.abspath(__file__))


def lerp(a, b, t):
    return a + (b - a) * t


def scene(t):
    """One synthetic frame at time t in [0, 1). BGR uint8."""
    # sky gradient + ground band
    img = np.zeros((H, W, 3), np.uint8)
    for y in range(H):
        f = y / H
        img[y, :] = (int(lerp(90, 30, f)), int(lerp(60, 25, f)),
                     int(lerp(40, 20, f))) if y < 320 else (45, 70, 40)
    # sun + clouds
    cv2.circle(img, (560, 62), 34, (60, 210, 250), -1)
    for cx, cy, s in [(120, 60, 1.0), (330, 42, 0.7)]:
        x = int((cx + 40 * t) % (W + 160)) - 80
        for dx, r in [(-38, 22), (0, 30), (38, 22)]:
            cv2.circle(img, (x + int(dx * s), cy), int(r * s),
                       (235, 235, 235), -1)
    # buildings
    for bx, bw, bh, col in [(480, 110, 190, (60, 55, 95))]:
        cv2.rectangle(img, (bx, 320 - bh), (bx + bw, 320), col, -1)
        for wy in range(320 - bh + 16, 306, 30):
            for wx in range(bx + 12, bx + bw - 12, 26):
                cv2.rectangle(img, (wx, wy), (wx + 13, wy + 16),
                              (90, 200, 240), -1)
    # road
    cv2.rectangle(img, (0, 336), (W, H), (55, 55, 55), -1)
    for x in range(-40, W, 80):
        dx = int(x + (t * 320) % 80)
        cv2.rectangle(img, (dx, 364), (dx + 42, 370), (240, 240, 240), -1)

    # car driving right-to-left on the road
    car_x = int(lerp(660, -190, t))
    cv2.rectangle(img, (car_x, 300), (car_x + 150, 340), (40, 40, 220), -1)
    cv2.rectangle(img, (car_x + 28, 272), (car_x + 112, 302),
                  (40, 40, 220), -1)
    cv2.rectangle(img, (car_x + 38, 278), (car_x + 68, 298),
                  (230, 220, 160), -1)
    cv2.rectangle(img, (car_x + 74, 278), (car_x + 104, 298),
                  (230, 220, 160), -1)
    for wx in (car_x + 32, car_x + 118):
        cv2.circle(img, (wx, 342), 17, (15, 15, 15), -1)
        cv2.circle(img, (wx, 342), 7, (200, 200, 200), -1)

    # humanoid walking left-to-right on the pavement
    hx = int(lerp(60, 520, t))
    bob = int(3 * math.sin(t * math.pi * 16))
    hy = 268 + bob
    swing = int(16 * math.sin(t * math.pi * 16))
    cv2.circle(img, (hx, hy - 58), 15, (170, 195, 240), -1)      # head
    cv2.rectangle(img, (hx - 13, hy - 44), (hx + 13, hy + 6),
                  (220, 140, 30), -1)                            # torso
    cv2.line(img, (hx - 10, hy - 38), (hx - 10 - swing, hy - 2),
             (220, 140, 30), 9)                                  # arms
    cv2.line(img, (hx + 10, hy - 38), (hx + 10 + swing, hy - 2),
             (220, 140, 30), 9)
    cv2.line(img, (hx - 6, hy + 6), (hx - 6 + swing, hy + 48),
             (60, 60, 160), 11)                                  # legs
    cv2.line(img, (hx + 6, hy + 6), (hx + 6 - swing, hy + 48),
             (60, 60, 160), 11)

    # bouncing ball
    bx = int(lerp(90, 560, (t * 1.4) % 1.0))
    by = int(300 - abs(math.sin(t * math.pi * 6)) * 120)
    cv2.circle(img, (bx, by), 21, (40, 200, 90), -1)
    cv2.circle(img, (bx - 7, by - 7), 6, (220, 255, 220), -1)

    # UI card sliding in from the left, with bars
    card_x = int(lerp(-190, 36, min(t * 3, 1.0)))
    cv2.rectangle(img, (card_x, 96), (card_x + 176, 196),
                  (245, 245, 245), -1)
    cv2.rectangle(img, (card_x, 96), (card_x + 176, 122),
                  (200, 90, 40), -1)
    for i, frac in enumerate([0.8, 0.55, 0.68]):
        y = 138 + i * 20
        cv2.rectangle(img, (card_x + 14, y), (card_x + 162, y + 10),
                      (215, 215, 215), -1)
        cv2.rectangle(img, (card_x + 14, y),
                      (card_x + 14 + int(148 * frac), y + 10),
                      (200, 90, 40), -1)

    # big kinetic text
    cv2.putText(img, "NCA", (238, 96), cv2.FONT_HERSHEY_SIMPLEX,
                1.9, (255, 255, 255), 6, cv2.LINE_AA)

    # rotating star
    cx, cy, r = 420, 170, 34
    pts = []
    for i in range(10):
        ang = t * math.pi * 2 + i * math.pi / 5 - math.pi / 2
        rr = r if i % 2 == 0 else r * 0.45
        pts.append([cx + rr * math.cos(ang), cy + rr * math.sin(ang)])
    cv2.fillPoly(img, [np.array(pts, np.int32)], (30, 220, 240))
    return img


def main():
    frames = [scene(i / N) for i in range(N)]
    vw = cv2.VideoWriter(os.path.join(HERE, "demo-input.mp4"),
                         cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    for f in frames:
        vw.write(f)
    vw.release()
    print("wrote demo-input.mp4", len(frames), "frames")


if __name__ == "__main__":
    main()
