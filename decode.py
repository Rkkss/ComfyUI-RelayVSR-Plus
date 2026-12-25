"""RelayVSR Flash decode + downscale in one node: frame by frame on the GPU, only the finished small frame goes to RAM.
The mode comes with the latent of RelayVSR Plus Conditioning; a latent without one is decoded in fast mode."""
import time

import torch
import torch.nn.functional as F

from .conditioning import FAST, STEADY, META_KEYFRAMES, META_MODE, MODES
from .video_resampling import METHODS, HighQualityDownscale


class Reducer:
    """Brings Flash's detail layer from its own size to the output size, and builds the matching small base picture straight
    from the source frame. down(bicubic(x) + detail) = down(bicubic(x)) + down(detail): only the order of the final clamp
    changes. Needs a filter that works on rows and columns separately (all but ewa_lanczos)."""

    def __init__(self, flash, padded, full, size, resize, device):
        self.full, self.size, self.resize = full, size, resize
        k = flash.upscale_factor
        self.source = (full[0] // k, full[1] // k)

        def table(n, whole, small, rows):               # what each source row/column adds to each output row/column
            eye = torch.eye(n, device=device)[None, None]
            up = (n * k, n) if rows else (n, n * k)
            x = F.interpolate(eye, size=up, mode="bicubic", align_corners=False)
            return resize(x[..., :whole, :] if rows else x[..., :, :whole], (small, n) if rows else (n, small), rows)[0, 0]
        self.rows = table(padded[0], full[0], size[0], True)
        self.cols = table(padded[1], full[1], size[1], False)

    def base(self, x):
        return self.rows @ x.float() @ self.cols

    def __call__(self, detail):
        return self.resize(detail[..., :self.full[0], :self.full[1]], self.size, None)


def schedule_of(samples, frames, native):
    """checked keyframe list and mode of a latent"""
    meta = samples.get(META_KEYFRAMES)
    refs = list(map(int, native if meta is None else meta))
    if samples["samples"].shape[2] != len(refs):
        raise ValueError(f"The latent holds {samples['samples'].shape[2]} keyframes, its schedule {len(refs)}. Connect the "
                         "same images that went into RelayVSR Plus Conditioning.")
    if refs[0] != 0 or refs[-1] != frames - 1 or any(b <= a for a, b in zip(refs, refs[1:])):
        raise ValueError(f"The latent's keyframes {refs} do not fit this video of {frames} frames. Connect the same images "
                         "that went into RelayVSR Plus Conditioning.")
    mode = samples.get(META_MODE, FAST)
    if mode not in MODES:
        raise ValueError(f"The latent asks for an unknown mode {mode!r}, run RelayVSR Plus Conditioning again.")
    return refs, mode


class RelayVSRPlusDecode:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "vae": ("VAE",),
                "samples": ("LATENT",),
                "images": ("IMAGE", {"tooltip": "The same source video that goes into RelayVSR Plus Conditioning."}),
                "detail": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": "How much of the added detail is kept. 1 is the full RelayVSR result."}),
                "scale": ("FLOAT", {"default": 1.0, "min": 0.125, "max": 1.0, "step": 0.001, "tooltip": "Downscales the finished video to save RAM and disk space. 0.5 halves width and height, 1 bypasses the downscale."}),
                "method": (["bicubic_antialias", "area", "bilinear_antialias", *METHODS], {"default": "spline36", "tooltip": "Scaling algorithm for the downscale. Not used at scale 1."}),
                "resize_device": (["cuda", "cpu"], {"default": "cuda", "tooltip": "Where the video is made smaller. Not used at scale 1."}),
            },
            "optional": {"debug_log": ("BOOLEAN", {"default": False, "tooltip": "Also prints the GPU time of every part, the peak VRAM and a GPU speed check."})},
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("images",)
    FUNCTION = "decode_resize"
    CATEGORY = "RelayVSR Plus"
    DESCRIPTION = "Replaces ComfyUI's VSR Decode, with an optional downscale. Follows the mode chosen in RelayVSR Plus Conditioning. Scale 1 skips the downscale."

    @torch.inference_mode()
    def decode_resize(self, vae, samples, images, detail, scale, method, resize_device, debug_log=False):
        import comfy.model_management as mm
        import comfy.utils
        from comfy.ldm.wan.model_vsr import relay_keyframes, relay_latent_size
        from . import flash_core, motion
        from .stable_decode import WIDE, StabilizedDecoder

        flash = getattr(vae, "first_stage_model", None)
        if flash is None or type(flash).__name__ != "RelayFlash":
            raise TypeError("Connect a RelayVSR Flash VAE (RelayFlash), not an ordinary VAE.")
        if not isinstance(samples, dict) or not isinstance(samples.get("samples"), torch.Tensor):
            raise TypeError("Expected a RelayVSR LATENT.")
        latents = samples["samples"]
        if latents.ndim != 5 or latents.shape[0] != 1:
            raise ValueError("Expected one RelayVSR video latent [1,C,keyframes,H,W].")
        if not isinstance(images, torch.Tensor) or images.ndim != 4 or images.shape[-1] != 3 or not len(images):
            raise ValueError("Expected the source video as an IMAGE batch [frames,H,W,3].")
        if tuple(latents.shape[-2:]) != tuple(relay_latent_size(images.shape[1], images.shape[2], flash.latent_stride)):
            raise ValueError("The latent and the images have different sizes, or the Flash decoder is of another factor.")
        if not 0 < scale <= 1:
            raise ValueError("scale must be in (0,1].")
        if method not in ("bicubic_antialias", "area", "bilinear_antialias", *METHODS):
            raise ValueError(f"Unknown method {method!r}.")

        started = time.perf_counter()
        n = int(images.shape[0])
        refs, mode = schedule_of(samples, n, relay_keyframes(n))
        device, dtype = torch.device(vae.device), vae.vae_dtype
        h, w = images.shape[1] * flash.upscale_factor, images.shape[2] * flash.upscale_factor
        th, tw = max(1, round(h * scale)), max(1, round(w * scale))
        resize = (th, tw) != (h, w)
        rdev = torch.device(resize_device) if resize else device
        plan = HighQualityDownscale(h, w, th, tw, method, rdev) if method in METHODS and resize else None
        base = method.split("_")[0]
        options = {} if base == "area" else {"align_corners": False, "antialias": method.endswith("_antialias")}
        # Flash activations as native estimates them, plus the full-size buffers of one frame
        mm.load_models_gpu([vae.patcher], memory_required=vae.memory_used_decode(latents.shape, dtype) + 14 * h * w * 4)
        loaded = time.perf_counter() - started
        gpu = device.type == "cuda"
        if gpu and debug_log:
            torch.cuda.reset_peak_memory_stats(device)      # this node's own peak, not the sampler's
        reducer = None
        if resize and rdev == device and method != "ewa_lanczos":
            def shrink(x, size, only):                  # only: True rows, False columns, None both
                if plan is None:
                    return F.interpolate(x, size=size, mode=base, **options)
                if only is not None:
                    return (plan.yplan if only else plan.xplan).apply(x)
                return plan(x)
            pad = latents.shape[-2] * flash.latent_stride, latents.shape[-1] * flash.latent_stride
            reducer = Reducer(flash, pad, (h, w), (th, tw), shrink, device)
        steady = mode == STEADY and len(refs) > 1
        # in fast mode frames are not moved onto their keyframe, so the search has to reach as far as the motion does
        windows = flash_core.FAST if steady else WIDE
        dec = StabilizedDecoder(flash, latents, images, refs, detail, device, dtype, profile=debug_log, reducer=reducer, windows=windows)
        frames = (dec.frames if steady else dec.plain)(mm.throw_exception_if_processing_interrupted)
        output = torch.empty((n, th, tw, 3), dtype=torch.float32, device="cpu")
        bar = comfy.utils.ProgressBar(n)
        trange = getattr(comfy.utils, "model_trange", None)
        if trange is None:
            from tqdm.auto import trange
        # native's writer copies finished frames to the CPU without the GPU waiting on each copy
        writer_type = getattr(mm, "HostWriter", _PlainWriter)
        try:
            with writer_type(rdev, output, (th, tw, 3)) as writer, trange(n, desc="RelayVSR decode", unit="frame") as console:
                for i, frame in frames:
                    with dec.time("downscale" if reducer is None else "finish"):
                        if reducer is None:
                            frame = self._shrink(frame[..., :h, :w].to(device=rdev, dtype=torch.float32), plan, (th, tw) if resize else None, base, options)
                        frame = frame[0].movedim(0, -1).contiguous()
                    writer.write(output[i], frame)
                    bar.update(1)
                    console.update(1)
        finally:
            motion.clear()
        self._report(dec, n, refs, mode, time.perf_counter() - started, loaded, device)
        return (output,)

    @staticmethod
    def _shrink(x, plan, size, base, options):
        if plan is not None:
            return plan(x).clamp(0, 1)
        return x if size is None else F.interpolate(x, size=size, mode=base, **options).clamp(0, 1)

    @staticmethod
    def _report(dec, n, refs, mode, total, loaded, device):
        tag, st = "[RelayVSR Plus Decode]", dec.stats
        print(f"{tag} {n} frames, {len(refs)} keyframes, {mode}: "
              f"native={st['native']} (fast motion {st['wide']}, searches skipped {st['skipped']}) stabilised={st['stabilised']} hand_over={st['handover']} other_keyframe={st['far_keyframe']} "
              f"tiles={st['tiles']} (for source detail {st['rescued']}) (extra area {st['extra_area'] / max(1, n):.1%}); {total:.2f}s, model load {loaded:.2f}s, "
              f"{n / max(1e-6, total - loaded):.2f} fps", flush=True)
        parts = sorted(dec.time.collect().items(), key=lambda q: -q[1][0])
        if not parts:
            return
        print(f"{tag} GPU time: " + "; ".join(f"{name} {sec:.2f}s ({1000 * sec / n:.0f} ms/frame, {calls}x)" for name, (sec, calls) in parts), flush=True)
        busy = sum(q[1][0] for q in parts)
        print(f"{tag} GPU parts {busy:.2f}s of {total - loaded:.2f}s; the rest is uploads, copies to RAM and Python. "
              f"Peak VRAM of this node {torch.cuda.max_memory_allocated(device) / 1024 ** 3:.2f} GiB", flush=True)
        slow = sorted(dec.time.series.get("motion", []), reverse=True)
        if len(slow) >= 20:                                 # one-off preparations of a first run sit in the slowest calls
            print(f"{tag} motion search: 10 slowest calls {sum(slow[:10]) / 1000:.2f}s, median call {slow[len(slow) // 2]:.0f} ms", flush=True)
        flash = [v for k, v in dec.time.series.items() if k.startswith("flash")]
        flash = max(flash, key=len) if flash else []
        if len(flash) >= 12:                                # same work every call: a rising number means the GPU slows down
            q = len(flash) // 4
            part = [sorted(flash[a:a + q])[q // 2] for a in (0, q, 2 * q, 3 * q)]
            print(f"{tag} GPU speed check, median ms per Flash call in each quarter of the run: "
                  + " / ".join(f"{p:.0f}" for p in part) + f"; slowest {max(flash):.0f}", flush=True)


class _PlainWriter:
    """for ComfyUI builds without comfy.model_management.HostWriter"""

    def __init__(self, *_):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return None

    @staticmethod
    def write(dest, src):
        dest.copy_(src)
