# ComfyUI-RelayVSR-Plus

*[Tiếng Việt](README_vi.md)*

Two nodes for [RelayVSR](https://github.com/kopperx/RelayVSR) video upscaling in ComfyUI. They replace the two original nodes and add:

- a quicker decode
- a `steady` mode that reduces "pulsing" texture
- a built-in downscale that saves RAM

No extra models and no extra Python packages. Your original nodes stay as they are.

## Install

1. Put the `ComfyUI-RelayVSR-Plus` folder in `ComfyUI/custom_nodes`.
2. Restart ComfyUI. It must be recent enough to have RelayVSR built in (tested with 0.49.0).
3. Get the models from [Comfy-Org/RelayVSR](https://huggingface.co/Comfy-Org/RelayVSR). The model and the VAE must both be x2 or both be x4.

## Use

**In a workflow you already have**, swap these two nodes, connect them the same way, and run:

| Original node | New node |
|---|---|
| RelayVSRConditioning | **RelayVSR Plus Conditioning** |
| VSR Decode | **RelayVSR Plus Decode** |

Swap both, not just one. Everything else stays the same (KSampler: 1 step, cfg 1).

**Starting from scratch?** Drag [`example_workflows/relayvsr_plus_x2.json`](example_workflows/relayvsr_plus_x2.json) into ComfyUI and pick your video. It uses the x2 model.

## Which mode?

**Start with `fast`. If you don't see any pulsing, or it doesn't bother you, stay with `fast`.** Try `steady` only when the pulsing bothers you.

### How the original works, and why it pulses

The original does not run every frame through the big AI model. That would be very slow. The big model only draws **1 frame out of every 15**, called a *keyframe*. A small, light decoder then fills in the frames between, copying detail from the keyframes on both sides.

The weak spot: the big model has to *invent* the fine detail (fur, fabric, skin, hair), and it invents it again at every keyframe. So two keyframes never get exactly the same fur or the same threads. Between them the detail has to change from one version to the next, and it gets weaker the further a frame is from a keyframe. You see texture that sharpens, softens and shifts again and again. That is the pulse. It shows most on fine texture that moves.

### `fast` (default)

Same idea as the original: 1 keyframe every 15 frames, very similar picture, **same pulse**. Only the decode is quicker.

### `steady`

- Uses 1 keyframe every **7** frames, so detail has less time to drift.
- Follows the motion in the video and moves the keyframe's detail along with it, so texture stays attached to the object.

**It reduces the pulse, it does not remove it.** In our test clips the pulse was about a third to a half weaker where it was easiest to see. It does not make the video sharper either.

> ⚠️ **`steady` is clearly slower:** about 1.5x the time of `fast` with the x4 model, and about 3x with the x2 model.

With fast camera moves, or a person moving a lot in front of a plain wall, `fast` is usually the better choice.

### Speed

KSampler + Decode on an RTX 3090 Ti, measured during development. Your numbers will differ.

| Video | Model | Original | `fast` | `steady` |
|---|---|---|---|---|
| 124 frames | x4 | 51 to 55 s | 44 s | 64 s |
| 243 frames | x4 | 98 s | 78 s | 112 s |
| 240 frames, 720p source | x2 | 22 s | 16 s | 42 to 52 s |

The x2 row comes from two similar clips, not one clip run three times.

## What is different in the decode node?

- **Quicker:** in `fast` mode it looks for detail only near each spot instead of further away, which takes less work.
- **Follows the mode by itself:** you choose the mode once, in the Conditioning node.
- **Saves RAM when you downscale:** each frame is made smaller on the GPU *before* it goes to RAM. The full-size video is never stored. With a separate resize node, RAM has to hold the full-size video first.
- **VRAM does not grow with video length**, because it works one frame at a time. The original does this too.

The finished video still has to fit in RAM. 10 seconds at 1440x2560 (240 frames) takes about 10.6 GB at `scale` 1, and about 2.7 GB at `scale` 0.5. For very long videos, work in parts.

## `scale`

The model always enlarges by 2x or 4x. `scale` then makes the result smaller, to save RAM and disk space.

| `scale` | x2 model gives | x4 model gives |
|---|---|---|
| **1** (default) | 2x | 4x |
| **0.5** | same size as the source | 2x |
| **0.25** | half the source size | same size as the source |

**At 1 the downscale is skipped completely.** Downscaling does not make the KSampler faster.

## Other settings

| Setting | What it does |
|---|---|
| `detail` | How much of the added detail to keep. 1 is all of it. |
| `method` | How the video is made smaller. Leave it on `spline36`. |
| `resize_device` | Where it is made smaller. `cuda` is faster. |
| `debug_log` | Prints timing and VRAM use in the console. |

## Good to know

- This is a beta, tested on one NVIDIA card (RTX 3090 Ti).
- The x2 model can paint a thin light or dark streak along a line on a plain wall. That comes from the model and also happens with the original nodes. Try the x4 model with `scale` 0.5.

## Credits and licence

- [RelayVSR](https://github.com/kopperx/RelayVSR) by its authors, x2 model by [LightX2V](https://huggingface.co/lightx2v/RelayVSR_X2), ComfyUI support and model files by [Comfy-Org](https://huggingface.co/Comfy-Org/RelayVSR).
- Parts of the code follow ComfyUI's own RelayVSR code, so this package uses the same licence: [GPL-3.0](LICENSE).
