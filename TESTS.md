# NCA v0.1 Tests
All side-by-side: original | model ID masks.
- demo-digital.mp4 - synthetic digital scene. Mean matched IoU 0.794, IDF1 0.440.
- nca-easy-demo.mp4 - easy synthetic, 6 objects. Detection 99.2%, 0 ID switches, IoU 0.763.
- nca-animation-demo.mp4 - Sintel (Blender Foundation, CC BY 3.0), humanoid+dragons. Weak: fragmentation, background false entities, 96 IDs/24s. Cinematic animation is a known v0.1 limit.
- Real-life tests (sheep flock, person talking in room) run privately, not redistributed due to source licenses: detection strong, dense-crowd identity and whole-person grouping weak. No class labels in v0.1 - entity separation only.
