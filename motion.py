"""Motion search for the stabilised decode, plain torch, no learned model.

Coarse-to-fine Lucas-Kanade, arranged for the GPU:
  * three correction rounds per level instead of five (same median error on scenes with exact motion);
  * wide steps stop at half resolution, only the last corrections run at full resolution;
  * candidate motions are scored as one batch instead of one call each;
  * blur kernels, coordinate grids and small tables are built once.
Convention: f with a(p) ~ b(p + f), in pixels of the level it lives on."""
import math

import torch
import torch.nn.functional as F

_KERNELS, _GRIDS, _CONSTS, _BANDS = {}, {}, {}, {}
BAND = 768               # pictures up to this side are blurred by a matrix product, larger ones by a convolution


def clear():
    _KERNELS.clear()
    _GRIDS.clear()
    _CONSTS.clear()
    _BANDS.clear()


def _const(name, values, device, dtype):
    """small tables live on the GPU: creating one there from Python waits for the whole GPU queue"""
    key = (name, device, dtype)
    if key not in _CONSTS:
        _CONSTS[key] = torch.tensor(values, dtype=dtype).to(device)
    return _CONSTS[key]


def _kernel(sigma, like):
    key = (sigma, like.device, like.dtype)
    if key not in _KERNELS:
        r = max(1, int(math.ceil(2.5 * sigma)))
        k = torch.arange(-r, r + 1, dtype=torch.float32)
        k = torch.exp(-k * k / (2 * sigma * sigma))
        _KERNELS[key] = (k / k.sum()).to(like).view(1, 1, 1, -1)
    return _KERNELS[key]


def _band(n, sigma, like):
    """[n,n] matrix of the same blur with the same repeated borders, built on the device so nothing waits for it"""
    key = (n, sigma, like.device, like.dtype)
    if key not in _BANDS:
        r = max(1, int(math.ceil(2.5 * sigma)))
        d = torch.arange(-r, r + 1, device=like.device)
        k = torch.exp(-d.to(like.dtype) ** 2 / (2 * sigma * sigma))
        at = (torch.arange(n, device=like.device)[:, None] + d).clamp(0, n - 1)
        _BANDS[key] = torch.zeros(n, n, device=like.device, dtype=like.dtype).scatter_add_(1, at, (k / k.sum()).expand(n, -1))
    return _BANDS[key]


def blur(x, sigma):
    """Small pictures: a matrix product. The motion search uses some 70 different small sizes and widths, and cuDNN prepares
    every new kind of convolution on its first use, which made the first run of a session slower."""
    h, w = x.shape[-2:]
    if max(h, w) <= BAND:
        return _band(h, sigma, x) @ (x @ _band(w, sigma, x).mT)
    k = _kernel(sigma, x)
    r, shape = k.shape[-1] // 2, x.shape
    x = x.reshape(-1, 1, *shape[-2:])                  # one plain channel: grouped convolutions are slow on CUDA
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="replicate"), k)
    x = F.conv2d(F.pad(x, (0, 0, r, r), mode="replicate"), k.transpose(2, 3))
    return x.reshape(shape)


def _grid(h, w, like):
    key = (h, w, like.device, like.dtype)
    if key not in _GRIDS:
        y, x = torch.meshgrid(torch.arange(h, dtype=torch.float32), torch.arange(w, dtype=torch.float32), indexing="ij")
        g = torch.stack((x, y))[None].to(like)
        _GRIDS[key] = (g, g.new_tensor([2.0 / (w - 1), 2.0 / (h - 1)]), g.new_tensor([w - 1.0, h - 1.0]).view(1, 2, 1, 1))
    return _GRIDS[key]


def warp(img, flow, mode="bilinear", inside=False):
    """out(p) = img(p + flow(p)); with inside=True also 1/0 for "p + flow lies in the picture"."""
    base, scale, last = _grid(*flow.shape[-2:], flow)
    p = base + flow
    out = F.grid_sample(img, p.movedim(1, -1) * scale - 1.0, mode=mode, padding_mode="border", align_corners=True)
    if not inside:
        return out
    return out, ((p >= 0) & (p <= last)).all(1, keepdim=True).to(flow.dtype)


def luma(rgb01):
    return (rgb01 * _const("luma", [0.299, 0.587, 0.114], rgb01.device, rgb01.dtype).view(1, 3, 1, 1)).sum(1, keepdim=True)


def pyramid(y, pre=1.0, levels=6):
    p = [blur(y, pre)]
    while len(p) < levels and min(p[-1].shape[-2:]) >= 32:
        p.append(F.avg_pool2d(blur(p[-1], 0.8), 2))
    return p


def up2(f, size):
    return F.interpolate(f, size=size, mode="bilinear", align_corners=False) * 2


def down2(f):
    return F.avg_pool2d(f, 2, ceil_mode=True) / 2


def _step(a, b, f, win, eps=1e-5, smooth=2.0):
    w, ok = warp(b, f, inside=True)
    m = 0.5 * (a + w)
    m = F.pad(m, (1, 1, 1, 1), mode="replicate")
    gx, gy = (m[..., 1:-1, 2:] - m[..., 1:-1, :-2]) * 0.5, (m[..., 2:, 1:-1] - m[..., :-2, 1:-1]) * 0.5
    d = a - w
    n = blur(torch.cat((d * ok, ok), 1), 2 * win)
    d = d - n[:, :1] / (n[:, 1:] + 1e-3)                              # ignore slow lighting changes
    ok = ok / (1 + (d / 0.04) ** 2)                                   # robust weight
    xx, xy, yy, dx, dy = blur(torch.cat((gx * gx, gx * gy, gy * gy, gx * d, gy * d), 1) * ok, win).split(1, 1)
    xx, yy = xx + eps, yy + eps
    s = torch.cat((yy * dx - xy * dy, xx * dy - xy * dx), 1) / (xx * yy - xy * xy)
    f = f + s / s.norm(dim=1, keepdim=True).clamp_min(1)
    c = xx + yy
    c = c / (c + 20 * eps) + 0.02                                     # textured places lead, flat ones follow
    n = blur(torch.cat((f * c, c), 1), smooth)
    return n[:, :2] / n[:, 2:]


def _search(a, b, f, win, rad):
    """integer search around f, for motion too large for the gradient step"""
    r = range(-rad, rad + 1)
    off = _const(("offsets", rad), [(float(dx), float(dy)) for dy in r for dx in r], f.device, f.dtype)
    da, db = a - blur(a, 4.0), b - blur(b, 4.0)
    g = f + off.view(-1, 2, 1, 1)
    w, ok = warp(db.expand(len(off), -1, -1, -1), g, inside=True)
    c = blur((da - w).abs().clamp_max(0.08) * ok + 0.08 * (1 - ok), win) + 1e-3 * off.norm(dim=1).view(-1, 1, 1, 1)
    pick = c.argmin(0, keepdim=True)
    return blur(g.gather(0, pick.expand(-1, 2, -1, -1)), 1.0)


def search(pa, pb, iters=3, win=4.0):
    """motion between two frames at half resolution"""
    f = None
    for lev in range(len(pa) - 1, 0, -1):
        a, b = pa[lev], pb[lev]
        size = a.shape[-2:]
        f = a.new_zeros(1, 2, *size) if f is None else up2(f, size)
        w = min(win, max(1.5, min(size) / 12))
        if lev > 1:
            f = _search(a, b, f, w, 2 if min(size) < 40 else 1)
        for _ in range(iters):
            f = _step(a, b, f, w)
    return f


def chain(pa, pref, h_adj, h_prev, iters=4, win=4.0):
    """frame -> neighbour -> keyframe at half resolution, corrected against the keyframe itself"""
    if h_prev is None:
        return _step(pa[1], pref[1], h_adj, win)
    h = h_adj + warp(h_prev, h_adj)
    for _ in range(iters):
        h = _step(pa[1], pref[1], h, win)
    return h


def flip(h, rounds=6):
    """half-resolution motion b->a from the known a->b"""
    g = -h
    for _ in range(rounds):
        g = 0.5 * g - 0.5 * warp(h, g)
    return g


def finish(pa, pref, h, iters=2, win=4.0):
    f = up2(h, pa[0].shape[-2:])
    for _ in range(iters):
        f = _step(pa[0], pref[0], f, win)
    return f


_SHIFTS = [(dy, dx) for d in (2, 4) for dy, dx in ((0, d), (0, -d), (d, 0), (-d, 0), (d, d), (d, -d), (-d, d), (-d, -d))]


def sharpen(cur, ref, f, lam=4e-3):
    """Adopt a neighbour's motion where it explains the frame clearly better, so silhouettes stay sharp.
    cur, ref: half-resolution colour; candidates are scored there, the chosen motion is read at full resolution."""
    h = down2(f)
    cand = torch.cat([h] + [torch.roll(h, s, (2, 3)) for s in _SHIFTS])
    n = len(cand)
    w, ok = warp(ref.expand(n, -1, -1, -1), cand, inside=True)
    c = blur((cur - w).abs().mean(1, keepdim=True).clamp_max(0.1) * ok + 0.1 * (1 - ok), 1.0)
    c[1:] += lam
    pick = F.interpolate(c.argmin(0, keepdim=True).to(f.dtype), size=f.shape[-2:], mode="nearest").long()
    H, W = f.shape[-2:]
    sh = _const("shifts", [(0, 0)] + [(2 * dy, 2 * dx) for dy, dx in _SHIFTS], f.device, torch.long)[pick]
    base = _grid(H, W, f)[0].long()
    at = ((base[:, 1:] - sh[..., 0]) % H) * W + (base[:, :1] - sh[..., 1]) % W
    return blur(f.flatten(2).gather(2, at.flatten(2).expand(-1, 2, -1)).view_as(f), 0.8)


def settle(pa, pref, f, lo=0.1, hi=0.4):
    """Zero the flow where it is too small to matter, or where moving explains the frame no better than standing
    still (a still area that only lost sharpness must not wobble)."""
    k = min(1, len(pa) - 1)
    a, b, fk = pa[k], pref[k], f if k == 0 else down2(f)
    e = blur(torch.cat(((a - b) ** 2, (a - warp(b, fk)) ** 2), 1), 5.0)
    why = ((0.7 - e[:, 1:] / (e[:, :1] + 1e-9)) / 0.3).clamp(0, 1)
    if k:
        why = F.interpolate(why, size=f.shape[-2:], mode="bilinear", align_corners=False)
    n = f.norm(dim=1, keepdim=True)
    s = ((n - lo) / (hi - lo)).clamp(0, 1)
    return f * s * s * (3 - 2 * s) * why


def invert(f, coarse=8, fine=3):
    """g with g(p) = -f(p + g(p)): finished detail returns to exactly the same place, so a wrong flow can only
    weaken the reference match, never move the picture."""
    fh = down2(f)
    h = -fh
    for _ in range(coarse):
        h = 0.5 * h - 0.5 * warp(fh, h)
    g = up2(h, f.shape[-2:])
    for _ in range(fine):
        g = 0.5 * g - 0.5 * warp(f, g)
    return g


def unexplained(a, b, h, photo=12.0 / 255.0):
    """share of a frame (half-size colour a) that motion h towards b does not explain. Fast, and a lower bound of
    the invalid share that validity() finds after the full search"""
    base, _, last = _grid(*h.shape[-2:], h)
    p = base + h
    out = ((p < -0.5) | (p > last + 0.5)).any(1, keepdim=True)
    return float((((a - warp(b, h)).abs().mean(1, keepdim=True) > photo) | out).float().mean())


def lost(x, out, clear=1.0 / 255.0, keep=0.5):
    """0..1 on the source grid: 1 where a clear fold, seam or weave of the source frame is gone from the finished frame.
    x, out: colour in -1..1, out at any size. Read from the result itself, so it needs no guess about the keyframe."""
    a, b = (luma(v) * 0.5 for v in (x, F.interpolate(out, size=x.shape[-2:], mode="area")))
    a, b = (blur(v, 1.1) - blur(v, 4.0) for v in (a, b))
    own, both = blur(a * a, 4.0), blur(a * b, 4.0)
    gain = both / (own + 1e-9)                              # 1: kept as it was, above 1: enlarged, 0: gone
    return ((keep - gain) / 0.2).clamp(0, 1) * ((own.sqrt() - clear) / (0.5 * clear)).clamp(0, 1)


def _open(m, k):
    m = -F.max_pool2d(-m, k, 1, k // 2)
    return F.max_pool2d(m, k, 1, k // 2)


def guides(rgb01):
    """per-frame inputs of validity(), computed once per frame"""
    y = luma(rgb01)
    d = blur(y, 0.8) - blur(y, 3.0)
    return blur(rgb01, 2.0), d


def validity(cur, ref, f, g, tau=0.35, photo=12.0 / 255.0, fine=7.0 / 255.0):
    """[1,1,H,W] in 0..1 on the frame's own grid: 0 where the warp folds, leaves the picture or shows something the
    keyframe does not contain (occlusion, cut). cur, ref: guides() of the two frames."""
    base, _, last = _grid(*f.shape[-2:], f)
    p = base + f
    out = ((p < -0.5) | (p > last + 0.5)).any(1, keepdim=True)
    fold = (f + warp(g, f)).norm(dim=1, keepdim=True) > tau
    w = warp(torch.cat(ref, 1), f)
    diff = (cur[0] - w[:, :3]).abs().mean(1, keepdim=True) > photo
    # motion boundary: next to a silhouette the flow is a guess whatever the photometric match says
    jx = F.pad((f[..., 1:] - f[..., :-1]).abs().sum(1, keepdim=True), (0, 1, 0, 0))
    jy = F.pad((f[..., 1:, :] - f[..., :-1, :]).abs().sum(1, keepdim=True), (0, 0, 0, 1))
    edge = _open((torch.maximum(jx, jy) > 0.35).to(f.dtype), 5)
    bad = torch.maximum(_open((fold | diff | out).to(f.dtype), 3), edge)      # specks are not occlusions
    # an isolated small mark (mole, freckle) that the frame has and the warped keyframe lacks at that spot
    a, b = cur[1], w[:, 3:]
    m = a.abs()
    mark = (m > fine) & ((a - b) * a.sign() > 0.7 * m) & (m > 4 * blur(m, 8.0))
    bad = torch.maximum(bad, F.max_pool2d(mark.to(f.dtype), 13, 1, 6))
    moving = F.max_pool2d((f.norm(dim=1, keepdim=True) > 0.4).to(f.dtype), 9, 1, 4)
    still_diff = -F.max_pool2d(-diff.to(f.dtype), 9, 1, 4)        # a cut has no flow but is still invalid
    bad = F.max_pool2d(torch.maximum(bad * moving, still_diff), 3, 1, 1)
    return 1 - blur(bad, 1.0).clamp(0, 1)
