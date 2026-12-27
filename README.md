---
license: other
license_name: mitnc-1.0
license_link: LICENSE
tags:
  - video-understanding
  - object-tracking
  - instance-segmentation
  - entity-tracking
  - small-model
  - from-scratch
---

# NCA-10M — it finds, labels, and tracks everything in the video. No prompts.

![NCA-10M tracking a synthetic scene: car, person, ball, UI card, text](hero.png)

![demo](demo-10m.gif)

Most segmentation models need to be told what to look at — a box, a
point, a class list from a photo dataset. **NCA-10M doesn't.** Point
it at a video and it separates the scene into entities on its own —
the car, the person, the bouncing ball, the UI card, the big text —
gives each one an ID and a class label (`ID3: vehicle`), and follows
them frame to frame.

- **10,007,338 parameters, trained 100% from scratch** — no
  pretrained weights, no foundation model underneath
- **Autonomous**: no prompts, no class list, no detector in front
- **Digital-native**: motion graphics, UI, kinetic text and shapes
  are first-class citizens, not out-of-distribution — on a hard
  generated motion-graphics scene it finds **87.5%** of objects
  where YOLO11n-seg finds **2.4%**
- **Stateful**: recurrent memory + 3 communicating cores carry
  identity across frames; it watches video, it doesn't just label
  stills
- Built by one person. Honest limits below — this is a research
  release, not a product.

GitHub: https://github.com/adnqcr7-code/nca ·
Hugging Face: https://huggingface.co/prebix/nca

## Quickstart

```bash
pip install -r requirements.txt
python run_nca.py --video your_video.mp4 --out overlay.mp4
```

That writes a side-by-side video: original | model view with
coloured instance masks and `ID{n}: {class}` labels. Try it on the
bundled synthetic demo first:

```bash
python run_nca.py --video demo-input.mp4 --out demo-10m.mp4
```

Programmatic use:

```python
import torch
from model_v4 import load_v4, decode_instances, LabelTracker

model, meta = load_v4("nca-10m.pt")        # weights_only load
tracker = LabelTracker()
state = None
for frame_rgb_uint8 in frames:             # [H, W, 3] uint8, any size
    outputs, state = model(torch.from_numpy(frame_rgb_uint8[None]),
                           state=state, thinking_steps=1)
    dets = decode_instances(
        {k: v[0] for k, v in outputs.items()
         if isinstance(v, torch.Tensor)}, group=True)
    for d in tracker.step(dets):
        print(d["label"], d["centre"], d["area"])   # ID3: vehicle ...
```

Checkpoint: `nca-10m.pt`, step 4,500 (best on combined real-first
validation), SHA-256
`0b3ec053e8b831979124eab6c105e141aa486f0cc03145239edf50b676323e34`.

## Benchmarks (honest version)

Hard generated motion-graphics scene, 150 frames, 10 GT entities,
same clip for everyone, CPU. Full protocol and metric definitions in
[BENCHMARKS.md](BENCHMARKS.md).

| Model | Mode | Params | IoU (matched) | Recall | IDF1 |
|---|---|---:|---:|---:|---:|
| **NCA-10M** | autonomous | 10.0M | **0.499** | **0.875** | 0.318 |
| NCA v0.1 | autonomous | 1.23M | 0.380 | 0.754 | 0.305 |
| YOLO11n-seg + tracker | autonomous | 2.9M | 0.894¹ | 0.024 | 0.026 |
| SAM 2.1 hiera_small | **prompted (GT box every frame)** | ~46M | 0.959 | 1.000² | — |

¹ Averaged only over the 2.4% of objects it detected.
² Correct by construction — it was handed every answer's box.
**NCA does not beat SAM at prompted mask accuracy.** The claim here
is narrower and real: autonomous find + label + track, including
digital/UI content photo-trained detectors miss, from a 10M
from-scratch model.

Held-out validation, per domain: real IoU **0.583** (human instances
0.398), synthetic IoU **0.958**. The gap between those two numbers is
the truest summary of this model.

## Architecture

- Input RGB frames (any size, squashed to 256×160 internally);
  all heads on a **40×64 grid**
- CNN encoder → **3 communicating cores** (geometry / appearance /
  motion) that exchange features every frame, + recurrent memory
  state across frames
- Heads: entity mask + colour, centre heatmap, per-cell offset vote
  (separates touching objects), size, **8-class label**
  (human/animal/vehicle/object/ui/text/nature/background),
  16-dim identity embedding, motion/change, prompt mask, text
  characters
- **Fragment grouping** at decode merges pieces of one object back
  together before tracking — load-bearing, not cosmetic
- Optional prompt mode (click/box → target mask) and variable
  thinking steps (1–4 trained; ×1 measured best for this checkpoint,
  extra steps didn't help — stated so you don't have to rediscover it)
- ID = which one (per-video instance), label = what it is (class
  head). `ID1: human` is the whole point.

## Training data

Two halves, per-instance labels throughout (never union masks —
collapsing instances teaches "only one thing counts"):

- **Generated synthetic scenes** (ours, exact GT by construction):
  motion graphics, UI, kinetic text, glow/shadow/transparency/blur
  as *background* hard negatives, particles, edit effects, street /
  park / talk / bird scenes
- **Real clips derived from public datasets**: COCO, DanceTrack,
  DAVIS — converted to per-instance tracks. COCO images are
  CC BY 4.0 (annotations CC BY 4.0); DanceTrack and DAVIS are
  research-use datasets. **No dataset content is redistributed in
  this release** — only the trained weights and our own generated
  demo. If you retrain, get the datasets from their sources and
  respect their terms.

Trained from scratch on free-tier GPUs in chunked runs (the final
run: 6,000 steps; released checkpoint step 4,500). No personal
footage is in the training data, the demo, or any metric in this
release — the demo scene is generated by `make_demo.py`.

## Honest limitations

- **Identity churns.** 165 ID switches / IDF1 0.318 on the hard
  scene. It finds objects much better than it remembers them. If
  you need stable long-term IDs, this isn't there yet.
- **Slow on CPU** — ~0.5–1 fps on a small shared 4-vCPU machine
  (decode + tracking included). v0.1 (1.23M) did 9.66 fps and
  remains the fast option. Use a GPU for anything realtime.
- **Class head is imperfect** (real-split accuracy 0.561). Labels
  like human-vs-object will sometimes be wrong; treat them as
  hints, not truth.
- **Text head is not OCR.** It fires on text-like regions; the
  characters are not reliable reading.
- **Raw decode fragments** large objects; grouping fixes most of
  it, but crowded/identical objects still merge or split.
- Masks live on a 40×64 grid — blobby edges, tiny objects are hard.
- Research release by one builder. Not production-grade, not
  safety-critical-grade, no support SLA. Star it, fork it, break
  it, tell me what it did.

## Roadmap (not promises)

Identity memory so IDs stop churning · detailed per-entity
description (`ID3: human, red hoodie, walking left`) instead of just
a class · 100M scale targeting RTX 20-series realtime · NCA as
"eyes" feeding structured entity JSON to an LLM brain.

## Citation

```bibtex
@misc{nkhilat2026nca10m,
  author = {Adnan Nkhilat},
  title  = {NCA-10M: a from-scratch autonomous video entity-tracking model},
  year   = {2026},
  url    = {https://github.com/adnqcr7-code/nca}
}
```

## License

**MITNC-1.0** (MIT + NO CLAUDE License) — see [LICENSE](LICENSE).
SPDX: `LicenseRef-MITNC-1.0`. Source-available, not OSI open source.
Copyright (c) 2026 Adnan Nkhilat.
