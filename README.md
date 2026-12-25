# ComfyUI-RelayVSR-Plus

> **ComfyUI already supports [RelayVSR](https://github.com/kopperx/RelayVSR) natively.** This is only a slightly different version of its two nodes, with a quicker decode, a `steady` mode that reduces pulsing texture, and a built-in downscale.

## Install

1. Open a terminal in `ComfyUI/custom_nodes` and run:
   ```
   git clone https://github.com/Rkkss/ComfyUI-RelayVSR-Plus
   ```
   Or download the ZIP from this page and unpack it there.
2. Download a model **and** the VAE with the same number (x2 with x2, x4 with x4):

   | | Model (5.2 GB) | VAE (0.13 GB) |
   |---|---|---|
   | **x2** | [relayvsr_x2_lightx2v_int8_convrot.safetensors](https://huggingface.co/Comfy-Org/RelayVSR/resolve/main/diffusion_models/relayvsr_x2_lightx2v_int8_convrot.safetensors) | [relayvsr_flash_vae_x2_fp32.safetensors](https://huggingface.co/Comfy-Org/RelayVSR/resolve/main/vae/relayvsr_flash_vae_x2_fp32.safetensors) |
   | **x4** | [relayvsr_x4_int8_convrot.safetensors](https://huggingface.co/Comfy-Org/RelayVSR/resolve/main/diffusion_models/relayvsr_x4_int8_convrot.safetensors) | [relayvsr_flash_vae_x4_fp32.safetensors](https://huggingface.co/Comfy-Org/RelayVSR/resolve/main/vae/relayvsr_flash_vae_x4_fp32.safetensors) |

3. Put them here:
   ```
   ComfyUI/models/diffusion_models/   <- model
   ComfyUI/models/vae/                <- VAE
   ```
4. Restart ComfyUI. If RelayVSR is missing, update ComfyUI first (tested with 0.49.0).

## Use

**In a workflow you already have**, swap both nodes, connect them the same way, and run:

| Native node | New node |
|---|---|
| RelayVSRConditioning | **RelayVSR Plus Conditioning** |
| VSR Decode | **RelayVSR Plus Decode** |

**Starting from scratch?** Drag [`relayvsr_plus_x2.json`](example_workflows/relayvsr_plus_x2.json) into ComfyUI and pick your video.

## Which mode?

**Use `fast`. Switch to `steady` only if you see pulsing and it bothers you.**

**Why does it pulse?** The big AI model draws only 1 frame out of every 15, called a *keyframe*. A small decoder fills in the frames between. Fine detail such as fur, fabric or hair is invented again at every keyframe, so it never matches exactly. Between keyframes the texture shifts, softens and sharpens again. That is the pulse.

[![fast on the left, steady on the right, at half speed](assets/fast_vs_steady.webp)](assets/fast_vs_steady.mp4)

*Left: `fast`. Right: `steady`. x2 model, half speed. Watch the fur on the hat. Click for the full-size video.*

- **`fast`** works like the native nodes: 1 keyframe every 15 frames, same pulse, quicker decode.
- **`steady`** uses 1 keyframe every 7 frames and makes the detail follow the motion. This **reduces** the pulse but does not remove it, and it does not make the video sharper.

> ⚠️ **`steady` is clearly slower**, most of all with the x2 model.

### Speed

Total time of KSampler + Decode compared with the native nodes. Lower is faster.

| Model | Native | `fast` | `steady` |
|---|---|---|---|
| **x4** | 100% | about 80% | about 115% |
| **x2** | 100% | about 70% | about 230% |

Measured on an RTX 3090 Ti with clips of about 240 frames. The x2 numbers come from two similar clips.

## What is different in the decode node?

- **Quicker:** in `fast` mode it looks for detail only near each spot instead of further away, which takes less work.
- **Saves RAM when you downscale:** each frame is made smaller on the GPU *before* it goes to RAM, so the full-size video is never stored.
- **VRAM does not grow with video length**, because it works one frame at a time, like the native node.

The finished video still has to fit in RAM. 10 seconds at 1440x2560 (240 frames) takes about 10.6 GB at `scale` 1, and about 2.7 GB at `scale` 0.5. For very long videos, work in parts.

## Settings

- **`scale`**: downscales the finished video to save RAM and disk space. 0.5 halves the width and height. **1 bypasses the downscale.**
- **`method`**: the scaling algorithm used for the downscale. `spline36` is a good default.

## Credits and licence

- [RelayVSR](https://github.com/kopperx/RelayVSR) by its authors, x2 model by [LightX2V](https://huggingface.co/lightx2v/RelayVSR_X2), ComfyUI support and model files by [Comfy-Org](https://huggingface.co/Comfy-Org/RelayVSR).
- Parts of the code follow ComfyUI's own RelayVSR code, so this package uses the same licence: [GPL-3.0](LICENSE).
