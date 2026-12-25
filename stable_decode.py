"""RelayFlash decode, plain (fast mode) and steadied (steady mode). No ComfyUI module, class or global is patched.

RelayFlash copies fine detail from a keyframe only where the frame's content lies within about one LQ pixel of where it
lies in that keyframe. A moving frame is therefore warped onto its nearest keyframe's grid, decoded there, and only the
residual the network adds is warped back onto the bicubic upscale of the ORIGINAL frame.

The steadied pass keeps both keyframes, as the native decoder does, and keeps the previous frame's keys/values when the grid
changes half way. All decisions of one frame are read back from the GPU together."""
import torch
import torch.nn.functional as F

from . import flash_core as fc
from . import motion as mo

STILL_PX = 0.5          # p99 displacement below this: native path
MAX_INVALID = 0.5       # more of the frame than this without trustworthy motion: native path
MIN_GAIN = 0.02         # less of the frame than this both moving and trustworthy: native path
BAD_TILE = 0.10         # invalid share that sends a tile to the native path
TILE = 64               # LQ px
LOST_TILE = 0.004       # share of a tile where source detail is gone that sends it to the native path
MARGIN = 8              # LQ px of context around a tile
TILE_BATCH = 64
HANDOVER = (0.6, 0.3)   # share of the previous frame's detail kept on the first frames after the keyframe changes
FULL_PASS = 0.8         # tiles covering more than this: one full native pass is cheaper
WIDE = (24, 24, 16)     # search range of frames in fast motion: they move further through the frame before than 12 reaches


class Timer:
    """per-part GPU time from CUDA events; costs nothing and never synchronises when off"""

    def __init__(self, device, on):
        self.on = bool(on) and torch.device(device).type == "cuda"
        self.marks, self.sums, self.series = [], {}, {}

    def __call__(self, name):
        return _Span(self, name)

    def collect(self):
        if self.on:
            torch.cuda.synchronize()
            for name, a, b in self.marks:
                s, ms = self.sums.setdefault(name, [0.0, 0]), a.elapsed_time(b)
                s[0] += ms / 1000
                s[1] += 1
                self.series.setdefault(name, []).append(ms)
            self.marks = []
        return self.sums


class _Span:
    def __init__(self, timer, name):
        self.t, self.name = timer, name

    def __enter__(self):
        if self.t.on:
            self.a = torch.cuda.Event(enable_timing=True)
            self.a.record()

    def __exit__(self, *_):
        if self.t.on:
            b = torch.cuda.Event(enable_timing=True)
            b.record()
            self.t.marks.append((self.name, self.a, b))


class _Frame:
    """what the motion search needs of one LQ frame, built once"""
    __slots__ = ("x", "pyr", "half", "guides")

    def __init__(self, rgb01):
        self.x = rgb01 * 2.0 - 1.0
        self.pyr = mo.pyramid(mo.luma(rgb01))
        self.half = F.avg_pool2d(mo.blur(rgb01, 1.0), 2, ceil_mode=True)
        self.guides = mo.guides(rgb01)


class StabilizedDecoder:
    def __init__(self, flash, latents, images, references, detail=1.0, device=None, dtype=None, profile=False,
                 windows=fc.FAST, reducer=None):
        self.flash, self.latents, self.images = flash, latents, images
        self.refs, self.detail, self.windows = [int(r) for r in references], float(detail), tuple(windows)
        # with a reducer all finished detail is brought to the output size at once, and warped and blended there
        self.reducer, k = reducer, flash.upscale_factor
        self.lq = reducer.source if reducer else (latents.shape[-2] * flash.latent_stride, latents.shape[-1] * flash.latent_stride)
        self.size = reducer.size if reducer else (self.lq[0] * k, self.lq[1] * k)
        self.ratio = torch.tensor([self.size[1] / self.lq[1], self.size[0] / self.lq[0]], device=device).view(1, 2, 1, 1)
        # last frame of every interval that leans on the keyframe before it
        self.over = [(a + b) // 2 for a, b in zip(self.refs, self.refs[1:])]
        self.device, self.dtype = device, dtype
        self.depth = len(flash.backbone.blocks)
        self.th, self.tw = latents.shape[-2:]
        self.freqs = flash.grid_rope(0, self.th, self.tw, device)
        self.freqs_past = flash.grid_rope(-1, self.th, self.tw, device)
        self._cond, self._lr, self._up, self._span, self._half, self._next = {}, {}, {}, None, {}, {}
        self.time = Timer(device, profile)
        self.stats = {"native": 0, "stabilised": 0, "tiles": 0, "extra_area": 0.0, "far_keyframe": 0, "handover": 0, "wide": 0, "skipped": 0, "rescued": 0}

    # ---- inputs -------------------------------------------------------------------------------------------------
    def _upload(self, first, last):
        """one transfer per keyframe interval: an upload from pageable memory waits for the whole GPU queue"""
        st = self.flash.latent_stride
        x = self.images[first:last + 1].to(device=self.device, dtype=torch.float32)[..., :3].movedim(-1, 1)
        x = F.pad(x, (0, self.tw * st - x.shape[-1], 0, self.th * st - x.shape[-2]), mode="replicate")
        for i in range(first, last + 1):
            self._up.setdefault(i, x[i - first:i - first + 1])

    def lr(self, i):
        if i not in self._lr:
            if i not in self._up:
                hi = next(k for k in self.refs if k >= i)
                self._upload(i, hi)
            with self.time("frame pyramids"):
                self._lr[i] = _Frame(self._up[i])
        return self._lr[i]

    def cond(self, r):
        if r not in self._cond:
            with self.time("keyframe conditions"):
                z = self.latents[:, :, r].to(device=self.device, dtype=self.dtype)
                self._cond[r] = fc.prepare_condition(self.flash, z, self.freqs, self.windows[2])
        return self._cond[r]

    # ---- motion -------------------------------------------------------------------------------------------------
    def _chain(self, lo, hi):
        """half-resolution motion of every in-between frame to its nearer keyframe, chained from that keyframe"""
        if self._span != (lo, hi):
            a, b = self.refs[lo], self.refs[hi]
            mid, out, self._next = self.over[lo], {}, {}
            for ref, order in ((a, range(a + 1, mid + 1)), (b, range(b - 1, mid, -1))):
                prev = None
                for i in order:
                    j = i - 1 if ref == a else i + 1
                    adj = mo.search(self.lr(i).pyr, self.lr(j).pyr)
                    if j == i + 1:
                        self._next[i] = adj                 # motion to the following frame, reused at a hand-over
                    out[i] = prev = mo.chain(self.lr(i).pyr, self.lr(ref).pyr, adj, prev)
            self._span, self._half = (lo, hi), out
        return self._half

    def _match(self, i, j, h):
        """full-resolution flow i->j, its inverse and where it can be trusted"""
        a, b = self.lr(i), self.lr(j)
        f = mo.settle(a.pyr, b.pyr, mo.sharpen(a.half, b.half, mo.finish(a.pyr, b.pyr, h)))
        g = mo.invert(f)
        return f, g, mo.validity(a.guides, b.guides, f, g)

    def _look(self, i, j, h):
        """_match, or None where a look at half resolution already shows that the two frames cannot be matched"""
        if mo.unexplained(self.lr(i).half, self.lr(j).half, h) > MAX_INVALID:
            self.stats["skipped"] += 1
            return None
        return self._match(i, j, h)

    def _plan(self, i, lo, hi):
        """(keyframe number, flow, inverse, validity, tile map, [p99, invalid, gain])"""
        if self._span != (lo, hi):                  # outside the timed part below
            for q in range(self.refs[lo], self.refs[hi] + 1):
                self.lr(q)
        near, far = (lo, hi) if i <= self.over[lo] else (hi, lo)
        with self.time("motion"):
            half = self._chain(lo, hi)[i]
            one = self._look(i, self.refs[near], half)
            pick, best, facts = near, one, self._facts(one)
        if 1 - facts[1] <= 0.7:                 # much is hidden: does the other keyframe show more?
            with self.time("motion"):
                two = self._look(i, self.refs[far], mo.search(self.lr(i).pyr, self.lr(self.refs[far]).pyr))
                other = self._facts(two)
            if other[1] < facts[1] - 0.1:
                pick, best, facts = far, two, other
                self.stats["far_keyframe"] += 1
        return (pick, *(best or (None, None, None)), facts)

    def _facts(self, m):
        """everything a frame's decisions need, one read-back: [p99 displacement, invalid share, gain, tile shares...]"""
        if m is None:
            return [0.0, 1.0, 0.0]
        f, _, va = m
        size = f.norm(dim=1, keepdim=True)
        p99 = torch.quantile(size[..., ::4, ::4].flatten(), 0.99)
        share = F.avg_pool2d(1 - va, TILE, ceil_mode=True).flatten()
        return torch.cat((torch.stack((p99, 1 - va.mean(), ((size > 1) * va).mean())), share)).tolist()

    def _rescue(self, x, out, va, shares):
        """Stabilising lets the matched keyframe speak louder than the frame. Where that wiped clear detail of the source, the
        area joins the hidden ones and is decoded natively. Returns (va, tile map)."""
        h, w = self.lq
        gone = F.pad(mo.lost(x[..., :h, :w], out), (0, x.shape[-1] - w, 0, x.shape[-2] - h))
        part = F.avg_pool2d(gone, TILE, ceil_mode=True).flatten().tolist()
        if max(part) <= LOST_TILE:
            return va, shares
        self.stats["rescued"] += sum(p > LOST_TILE and s <= BAD_TILE for p, s in zip(part, shares))
        near = mo.blur(F.max_pool2d((gone > 0.25).to(va.dtype), 13, 1, 6), 1.5)
        return torch.minimum(va, 1 - near), [1.0 if p > LOST_TILE else s for p, s in zip(part, shares)]

    def _tiles(self, shares, h, w):
        """tiles for the native path, all the same size so they run as one batch"""
        size_y, size_x = min(h, TILE + 2 * MARGIN), min(w, TILE + 2 * MARGIN)
        across, out = -(-w // TILE), []
        for n, share in enumerate(shares):
            if share > BAD_TILE:
                ty, tx = divmod(n, across)
                y0 = max(0, min(ty * TILE - MARGIN, h - size_y)) // 8 * 8
                x0 = max(0, min(tx * TILE - MARGIN, w - size_x)) // 8 * 8
                out.append((y0, y0 + size_y, x0, x0 + size_x))
        return out, len(out) * size_y * size_x / (h * w)

    def _patch(self, res, x, lo, hi, boxes, va, before, own, kept):
        """Decodes the hidden tiles natively in batches and lays them into res where the motion is not trusted. They get the
        same places of the frame before as history (own: that whole frame, kept: its tiles, else its tiles are decoded
        first): with the keyframes alone Flash wipes folds and seams that these do not show. Returns (res, tiles to keep)."""
        st = self.flash.latent_stride
        th, tw = (boxes[0][1] - boxes[0][0]) // st, (boxes[0][3] - boxes[0][2]) // st
        edge = MARGIN // st
        at = torch.tensor([(b[0] // st, b[2] // st) for b in boxes])
        ys, xs = at[:, :1] + torch.arange(th), at[:, 1:] + torch.arange(tw)          # [tiles, th], [tiles, tw]

        def ramp(p, size, full, shift):             # weight towards the rim of a tile, 1 at the picture's own border
            t = torch.arange(size) + shift
            up, down = (t / edge).clamp(max=1).expand(len(p), -1), ((size - 1 + 2 * shift - t) / edge).clamp(max=1).expand(len(p), -1)
            return torch.where(p[:, :1] == 0, 1.0, up) * torch.where(p[:, -1:] == full - 1, 1.0, down)
        weight, reach = [(ramp(ys, th, self.th, q)[:, :, None] * ramp(xs, tw, self.tw, q)[:, None, :]).flatten(1) for q in (0.5, 0.0)]
        index = (ys[:, :, None] * self.tw + xs[:, None, :]).flatten(1)
        up = torch.stack((index.to(torch.float32), weight, reach)).to(self.device)                  # one upload
        index, weight, reach = up[0].long(), up[1], up[2]
        n, area = len(boxes), th * tw

        def decode(img, picks, past):
            flat, m = index[picks].reshape(-1), len(picks)
            conds = [[tuple(t.view(-1, *t.shape[-2:])[flat].view(m, 1, th, tw, *t.shape[-2:]) for t in kv) for kv in self.cond(r)]
                     for r in (lo, hi)]
            lr = img.unfold(2, st, st).unfold(3, st, st).permute(0, 2, 3, 1, 4, 5).reshape(-1, 3, st, st)[flat]
            lr = lr.view(m, th, tw, 3, st, st).permute(0, 3, 1, 4, 2, 5).reshape(m, 3, th * st, tw * st)
            return fc.tokens(self.flash, lr, th, tw, self.dtype, self.freqs[:, flat], self.freqs_past[:, flat], conds, past, self.windows)
        cut = lambda hist, c: [(k[c:c + 1], v[c:c + 1]) for k, v in hist]
        if own is None:
            new = [c for c in range(n) if boxes[c] not in kept]
            for q in range(0, len(new), TILE_BATCH):
                part = new[q:q + TILE_BATCH]
                _, hist = decode(before, part, [None] * self.depth)
                kept.update((boxes[c], cut(hist, d)) for d, c in enumerate(part))
        total = torch.zeros(self.th * self.tw, 1, device=self.device)
        mix, keep = None, {}
        for q in range(0, n, TILE_BATCH):
            picks = list(range(q, min(q + TILE_BATCH, n)))
            m, flat, w_ = len(picks), index[picks].reshape(-1), weight[picks].reshape(-1, 1)
            if own is None:
                past = [tuple(torch.cat([kept[boxes[c]][b][s] for c in picks]) for s in (0, 1)) for b in range(self.depth)]
            else:
                past = [kv and tuple(t[0][flat].view(m, area, *t.shape[-2:]) for t in kv) for kv in own]
            out, hist = decode(x, picks, past)
            keep.update((boxes[c], cut(hist, d)) for d, c in enumerate(picks))
            if mix is None:
                mix = torch.zeros(self.th * self.tw, out.shape[-1], device=self.device)
            mix.index_add_(0, flat, out.reshape(m * area, -1).float() * w_)
            total.index_add_(0, flat, w_)
        mix = fc.picture((mix / total.clamp_min(1e-6))[None], self.th, self.tw)
        cover = torch.zeros(self.th * self.tw, device=self.device).index_add_(0, index.reshape(-1), reach.reshape(-1))
        cover = cover.clamp(max=1).view(1, 1, self.th, self.tw)                      # 0 on the outermost tokens of a tile
        cover = F.interpolate(cover, scale_factor=st, mode="bilinear", align_corners=False)
        return torch.lerp(res, self.reducer(mix) if self.reducer else mix, self._grow((1 - va) * cover)), keep

    # ---- decode -------------------------------------------------------------------------------------------------
    def _native(self, x, lo, hi, history, windows=None):
        with self.time("flash, native frames"):
            out, hist = fc.tokens(self.flash, x, self.th, self.tw, self.dtype, self.freqs, self.freqs_past,
                                  [self.cond(lo), self.cond(hi)], history, windows or self.windows)
            out = fc.picture(out, self.th, self.tw)
            if self.detail != 1.0:
                out = out * self.detail
            if self.reducer is None:
                return (self._bicubic(x) + out).float(), hist
        with self.time("downscale"):
            return self._bicubic(x) + self.reducer(out.float()), hist

    def _seed(self, i, lo, hi):
        """history of frame i on its own grid"""
        return fc.tokens(self.flash, self.lr(i).x, self.th, self.tw, self.dtype, self.freqs, self.freqs_past,
                         [self.cond(lo), self.cond(hi)], [None] * self.depth, WIDE)[1]

    def _pass(self, x, conds, history, windows=None):
        out, hist = fc.tokens(self.flash, x, self.th, self.tw, self.dtype, self.freqs, self.freqs_past, conds, history, windows or self.windows)
        return fc.picture(out, self.th, self.tw).float(), hist

    def _bicubic(self, x):
        if self.reducer is not None:
            return self.reducer.base(x)
        return F.interpolate(x, scale_factor=self.flash.upscale_factor, mode="bicubic", align_corners=False)

    def _reduce(self, res):
        if self.reducer is None:
            return res
        with self.time("downscale"):
            return self.reducer(res)

    def _grow(self, m):
        """a map on the source frame's pixels -> the size finished detail has here"""
        return F.interpolate(m[..., :self.lq[0], :self.lq[1]], size=self.size, mode="bilinear", align_corners=False)

    @torch.inference_mode()
    def plain(self, check=lambda: None):
        """The native schedule without stabilising, one frame at a time: history starts anew at every keyframe, which is
        decoded once more to seed it. Works for any keyframe positions."""
        pairs = list(zip(self.refs, self.refs[1:])) or [(0, 0)]
        for w, (a, b) in enumerate(pairs):
            lo, hi, history = w, min(w + 1, len(self.refs) - 1), [None] * self.depth
            self._up = {}
            self._upload(a, b)
            for i in range(a, b + 1):
                check()
                out, history = self._native(self._up[i] * 2.0 - 1.0, lo, hi, history)
                if w == 0 or i > a:
                    self.stats["native"] += 1
                    yield i, out.add_(1.0).div_(2.0).clamp_(0.0, 1.0)
            self._cond = {k: v for k, v in self._cond.items() if k >= hi}

    @torch.inference_mode()
    def frames(self, check=lambda: None):
        """Yields (frame index, [1,3,H*x,W*x] in 0..1 on the device)."""
        n, refs = self.images.shape[0], self.refs
        history = [None] * self.depth
        prev, left, last, last_key = None, 0, None, False     # last finished residual, hand-over frames still to go
        warped = False                          # the frame before was decoded on its keyframe's grid
        own, kept = None, {}                    # history of the frame before on its own grid: the whole frame, or some tiles
        for i in range(n):
            check()
            hi = next(r for r, k in enumerate(refs) if k >= i)
            lo = hi if hi == 0 else hi - 1
            if hi == 0:
                hi = min(1, len(refs) - 1)
            x = self.lr(i).x
            self.cond(lo), self.cond(hi)
            key, boxes, extra = i in refs, [], 0.0
            if key:
                r, moving, lost = refs.index(i), False, False
            else:
                r, f, g, va, (mag, invalid, gain, *shares) = self._plan(i, lo, hi)
                moving = mag >= STILL_PX and invalid <= MAX_INVALID and gain >= MIN_GAIN
                lost = not moving and invalid > 0.2     # moves, but no keyframe shows enough of it: exactly ComfyUI's own way
                if lost and warped:
                    # The history lies on the keyframe's grid, this frame does not. Rebuild it from the frame before. It is
                    # never just dropped: without it Flash copies keyframe detail to the wrong place in fast motion.
                    with self.time("history"):
                        history = own if own is not None else self._seed(i - 1, lo, hi)
            # which keyframe this frame's detail leans on; None = both alike, as the native path blends them
            source = r if key or moving else None
            warped = moving
            changed = source != last and not (last_key and source is None)
            last, last_key = source, key
            if key or prev is None:
                left = 0
            elif changed:
                left = len(HANDOVER)
            res = base = None
            if not moving:
                out, history = self._native(x, lo, hi, history, WIDE if lost else None)
                self.stats["native"] += 1
                self.stats["wide"] += lost
                own, kept = history, {}
            else:
                with self.time("flash, stabilised frames"):
                    xw = mo.warp(x, g, mode="bicubic").clamp(-1, 1)
                    res, history = self._pass(xw, [self.cond(r), self.cond(lo + hi - r)], history)
                with self.time("warp detail back"):
                    k = self.flash.upscale_factor
                    up = F.interpolate(f, scale_factor=k, mode="bilinear", align_corners=False) * k
                    res = mo.warp(res, up, mode="bicubic")
                    del up
                res = self._reduce(res)
                with self.time("detail check"):
                    base = self._bicubic(x)
                    va, shares = self._rescue(x, base + res, va, shares)
                boxes, extra = self._tiles(shares, *x.shape[-2:])
                with self.time("hidden areas"):
                    if extra > FULL_PASS:
                        boxes, extra = [], 1.0
                        m = self._grow(va)
                        t, own = self._pass(x, [self.cond(lo), self.cond(hi)], own if own is not None else self._seed(i - 1, lo, hi), WIDE)
                        kept = {}
                        res = torch.lerp(self._reduce(t), res, m)
                        del t
                    elif boxes:
                        res, kept = self._patch(res, x, lo, hi, boxes, va, self.lr(i - 1).x, own, kept)
                        own = None
                        self.stats["tiles"] += len(boxes)
                    else:
                        own, kept = None, {}
                self.stats["extra_area"] += extra
                res = res * self.detail
                self.stats["stabilised"] += 1
            if left:
                with self.time("hand-over"):
                    if res is None:
                        res = out - self._bicubic(x)
                    res = self._hand_over(i, res, prev, HANDOVER[len(HANDOVER) - left])
                    self.stats["handover"] += 1
                left -= 1
            if res is not None:
                out = (self._bicubic(x) if base is None else base) + res
            # keyframes are never faded, so nothing has to be kept for them
            prev = None if i + 1 in refs or i + 1 >= n else (res if res is not None else out - self._bicubic(x))
            yield i, out.add_(1.0).div_(2.0).clamp_(0.0, 1.0)
            keep = lambda k: i <= k <= refs[hi] or k == refs[lo]      # i itself: hand-over and _seed read the frame before
            self._lr = {k: v for k, v in self._lr.items() if keep(k)}
            self._up = {k: v for k, v in self._up.items() if keep(k)}
            if i >= refs[hi]:
                self._cond = {k: v for k, v in self._cond.items() if k >= hi}

    def _hand_over(self, i, res, prev, share):
        known = self._next.get(i - 1)
        half = mo.search(self.lr(i).pyr, self.lr(i - 1).pyr) if known is None else mo.flip(known)
        back, _, ok = self._match(i, i - 1, half)
        return torch.lerp(res, mo.warp(prev, self._grow(back) * self.ratio, mode="bicubic"), self._grow(ok * share))
