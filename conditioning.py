"""RelayVSR Conditioning with two modes. The mode travels inside the latent, RelayVSR Plus Decode follows it.

fast       ComfyUI's own keyframes, exactly what its RelayVSRConditioning node returns
steady     a keyframe every 7 frames; the decoder then steadies the detail between them"""
import torch

META_KEYFRAMES = "relayvsr_keyframes"
META_INTERVAL = "relayvsr_reference_interval"
META_MODE = "relayvsr_mode"
FAST, STEADY = MODES = ("fast", "steady")
DENSE_INTERVAL = 7


def fixed(frames, interval):
    if frames < 1:
        raise ValueError("RelayVSR needs at least one frame.")
    return list(range(0, frames - 1, interval)) + [frames - 1]


class RelayVSRPlusConditioning:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",),
            "images": ("IMAGE", {"tooltip": "The source video at its own size. Connect the same images to RelayVSR Plus Decode."}),
            "mode": (list(MODES), {"default": FAST, "tooltip":
                     "fast: works like the original RelayVSR (a keyframe every 15 frames) but decodes quicker. Start with this one. "
                     "steady: a keyframe every 7 frames, and the decoder keeps fine texture from pulsing. Clearly slower, not sharper."}),
        }}

    RETURN_TYPES = ("CONDITIONING", "LATENT")
    RETURN_NAMES = ("positive", "latent")
    FUNCTION = "execute"
    CATEGORY = "RelayVSR Plus"
    DESCRIPTION = "Replaces ComfyUI's RelayVSRConditioning. Sample with 1 step at cfg 1, decode with RelayVSR Plus Decode."

    def execute(self, model, images, mode=FAST):
        import comfy.model_management as mm
        from comfy.ldm.wan import model_vsr
        if mode not in MODES:
            raise ValueError(f"Unknown mode {mode!r}.")
        if not isinstance(images, torch.Tensor) or images.ndim != 4:
            raise ValueError("Expected an IMAGE batch [frames,H,W,C].")
        dm = getattr(getattr(model, "model", None), "diffusion_model", None)
        if not hasattr(dm, "positive_conditioning") or not hasattr(dm, "latent_stride"):
            raise TypeError("Connect the RelayVSR diffusion model, not an ordinary Wan or image model.")
        n = int(images.shape[0])
        native = list(map(int, model_vsr.relay_keyframes(n)))
        refs = native if mode == FAST else fixed(n, DENSE_INTERVAL)
        # ---- body of ComfyUI's RelayVSRConditioning.execute (comfy_extras/nodes_wan.py), with our keyframe list ----
        positive = [[dm.positive_conditioning.unsqueeze(0).clone(), {"lq_images": images[refs]}]]
        size = model_vsr.relay_latent_size(images.shape[1], images.shape[2], dm.latent_stride)
        latent = torch.zeros([1, model.model.latent_format.latent_channels, len(refs), *size], device=mm.intermediate_device())
        # ---- end ----
        out = {"samples": latent, META_MODE: mode}
        if refs != native:
            out[META_KEYFRAMES], out[META_INTERVAL] = refs, DENSE_INTERVAL
        print(f"[RelayVSR Plus Conditioning] {n} frames, {mode}: {len(refs)} keyframes {refs}", flush=True)
        return (positive, out)
