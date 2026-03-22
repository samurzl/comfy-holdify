# Comfy Holdify

`MaskedRAFTKeyframeHold` is a ComfyUI custom node that picks motion-heavy keyframes from an image sequence using masked RAFT optical flow, then rebuilds a held image and mask sequence from those picks.

## What It Does

- Takes an `IMAGE` batch and a `MASK` batch with matching batch length and spatial size.
- Keeps frame `0`, then splits the rest into fixed windows of size `N`.
- Uses RAFT optical flow on masked RGB frames to score each candidate in a window against the last selected keyframe.
- Chooses the candidate with the strongest masked motion according to `mean`, `sum`, or `max`.
- Repeats each chosen keyframe until the next chosen keyframe so the output batch length matches the input batch length.

## Inputs

- `images`: input image sequence as a ComfyUI `IMAGE` batch.
- `masks`: input mask sequence as a ComfyUI `MASK` batch.
- `window_size`: number of frames per fixed candidate window.
- `score_mode`: masked flow reduction mode, one of `mean`, `sum`, or `max`.
- `raft_model`: `small` or `large`.
- `device`: `auto`, `cuda`, `mps`, or `cpu`.

## Notes

- The node uses the official `torchvision.models.optical_flow` RAFT implementation.
- RAFT weights may auto-download on first use.
- The node only depends on `torchvision`; it expects ComfyUI to already provide a compatible PyTorch install.
- Mask values are used directly as weights. They are not thresholded to binary before scoring.
