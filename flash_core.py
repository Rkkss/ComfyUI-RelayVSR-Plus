"""RelayFlash with a smaller attention window. Same weights, same equations as comfy/ldm/wan/model_vsr.py; nothing is patched.
ComfyUI's own decoder uses windows of 48 for keyframes and 24 for frames.

Why a smaller window: every query looks at 2 x 48 x 48 + 2 x 24 x 24 = 5760 keys, and that search is most of Flash's work.
The keyframe detail it can use lies within about one source pixel of the same place, far keys get almost no weight.
The keyframe planes must keep four times as many keys as the frame planes, as trained: with equal windows the frame's own
blurrier content gets too much of the attention and 2 to 4% of the fine detail is lost, keyframes included."""
import torch
import torch.nn.functional as F

import comfy.ops
import comfy_kitchen
from comfy.ldm.flux.math import apply_rope1

FAST = (24, 12, 16)         # keyframe planes, frame planes, keyframe self-attention


def _windows(size, n):
    return [(size, size)] * n


def prepare_condition(flash, latent, freqs, window):
    """keys and values of one keyframe for all blocks"""
    height, width = latent.shape[-2:]
    x = flash.condition_encoder(latent) + comfy.ops.cast_to_input(flash.condition_type_embedding, latent)
    out = []
    for block in flash.backbone.blocks:
        att, h = block.attention, block.attention_norm(x)
        b, s, c = h.shape
        q, k, v = att.project(h, att.condition_key, att.condition_value, freqs)
        k = apply_rope1(k, freqs).view(b, 1, height, width, att.kv_groups, att.head_dim)
        v = v.view(k.shape)
        y = comfy_kitchen.window_attention(q.view(b, 1, height, width, att.num_heads, att.head_dim), k, v, _windows(window, 1), clamp=False)
        x = x + att.output(y.reshape(b, s, c))
        x = x + block.feed_forward(block.feed_forward_norm(x))
        out.append((k, v))
    return out


def _rope(x, freqs):
    """tiles carry their own positions: laid out as one long sequence the fused kernel takes them as they are"""
    if freqs.shape[1] == x.shape[1]:
        return apply_rope1(x, freqs)
    return apply_rope1(x.reshape(1, -1, *x.shape[2:]), freqs).view(x.shape)


def tokens(flash, lr, height, width, dtype, freqs, freqs_past, conds, history, windows=FAST):
    """One pass over a frame (or a batch of tiles). conds: per keyframe a list of (k, v) per block.
    Returns the 768 output numbers of every token, [B, tokens, 768], and the history for the next frame."""
    x = flash.lr_encoder(lr.to(dtype))
    x = x + comfy.ops.cast_to_input(flash.video_type_embedding, x)
    nxt = []
    for i, block in enumerate(flash.backbone.blocks):
        att = block.attention
        b, s, c = x.shape
        plane = (b, 1, height, width, att.kv_groups, att.head_dim)
        h = block.attention_norm(x)
        q = _rope(att.query(h).view(b, s, att.num_heads, att.head_dim), freqs)
        k = att.key_norm(att.key(h).view(b, s, att.kv_groups, att.head_dim))
        v = att.value_norm(att.value(h).view(b, s, att.kv_groups, att.head_dim))
        keys, values = [r[i][0] for r in conds], [r[i][1] for r in conds]
        if history[i] is not None:
            keys.append(_rope(history[i][0], freqs_past).view(plane))
            values.append(history[i][1].view(plane))
        keys.append(_rope(k, freqs).view(plane))
        values.append(v.view(plane))
        w = _windows(windows[0], len(conds)) + _windows(windows[1], len(keys) - len(conds))
        y = comfy_kitchen.window_attention(q.view(b, 1, height, width, att.num_heads, att.head_dim),
                                           torch.cat(keys, dim=1), torch.cat(values, dim=1), w, clamp=False)
        x = x + att.output(y.reshape(b, s, c))
        x = x + block.feed_forward(block.feed_forward_norm(x))
        nxt.append((k, v))
    return flash.residual_projection(flash.spatial_head(x)), nxt


def picture(res, height, width):
    """[1, tokens, 768] -> [1, 3, H*16, W*16]"""
    return F.pixel_shuffle(res.transpose(1, 2).reshape(res.shape[0], 768, height, width), 16)
