"""Float-tensor downscaling for RelayVSR, without extra dependencies.

Pixel-centre mapping, scale-adaptive kernel support, truncated/renormalized
edges. Lanczos3 and Spline36 are separable; EWA Lanczos uses a radial
Jinc-windowed Jinc (three lobes) in an elliptical source footprint.
Kernel definitions: https://github.com/haasn/libplacebo/blob/master/src/filters.c
This is a PyTorch implementation, not a libplacebo binding.
"""
import math

import torch
import torch.nn.functional as F

METHODS = ("spline36", "lanczos3", "ewa_lanczos")
_JINC_ZERO1 = 1.2196698912665045
_JINC_ZERO3 = 3.238315484166236
_LUT_SIZE = 16384


def _kernel(x, method):
    x = x.abs()
    if method == "lanczos3":
        v = torch.sinc(x) * torch.sinc(x / 3)
    else:
        # Standard three-lobe cubic spline; x is in source sample units.
        a, b = x - 1, x - 2
        v = torch.where(x < 1,
            ((13/11*x - 453/209)*x - 3/209)*x + 1,
            torch.where(x < 2,
                ((-6/11*a + 270/209)*a - 156/209)*a,
                ((1/11*b - 45/209)*b + 26/209)*b))
    return torch.where(x < 3, v, 0.)


def _jinc(x):
    t = x * math.pi
    return torch.where(t.abs() < 1e-8, 1.,
                       2 * torch.special.bessel_j1(t) / t)


def _radial(r):
    return torch.where(r < _JINC_ZERO3,
        _jinc(r) * _jinc(r * (_JINC_ZERO1 / _JINC_ZERO3)), 0.)


def _axis(n, m, radius):
    """Small CPU plan; use float64 geometry to avoid phase errors."""
    scale = n / m
    support = math.ceil(radius * scale)
    centers = (torch.arange(m, dtype=torch.float64) + .5) * scale - .5
    indices = centers.floor().long()[:, None] + torch.arange(-support, support+1)
    delta = (indices - centers[:, None]) / scale
    valid = (indices >= 0) & (indices < n)
    return indices.clamp(0, n-1), delta, valid


def _integer_axis(n, m, radius):
    stride = n // m
    pad = math.ceil(radius * stride - (stride - 1) / 2)
    k = stride + 2 * pad
    d = (torch.arange(k, dtype=torch.float64) - pad - (stride-1)/2) / stride
    base = torch.arange(m) * stride - pad
    return d, stride, pad, (-base).clamp(0, k), (n-base).clamp(0, k)


class _AxisPlan:
    def __init__(self, n, m, method, device, dim):
        self.dim = dim
        self.identity = n == m
        self.integer = n % m == 0
        if self.identity:
            return
        if self.integer:
            d, self.stride, self.pad, lo, hi = _integer_axis(n, m, 3.)
            k = _kernel(d, method)
            prefix = F.pad(k.cumsum(0), (1, 0))
            self.norm = (prefix[hi] - prefix[lo]).float().to(device)
            self.kernel = k.float().to(device).view(1, 1, 1, -1) if dim == 3 else k.float().to(device).view(1, 1, -1, 1)
        else:
            i, d, valid = _axis(n, m, 3.)
            w = _kernel(d, method) * valid
            w = w / w.sum(1, keepdim=True)
            self.indices = i.T.contiguous().to(device)
            self.weights = w.T.contiguous().float().to(device)

    def apply(self, x):
        if self.identity:
            return x
        if self.integer:
            b, c, h, w = x.shape
            if self.dim == 3:
                stride, padding = (1, self.stride), (0, self.pad)
                norm = self.norm.view(1, 1, 1, -1)
            else:
                stride, padding = (self.stride, 1), (self.pad, 0)
                norm = self.norm.view(1, 1, -1, 1)
            y = F.conv2d(x.reshape(b*c, 1, h, w), self.kernel,
                         stride=stride, padding=padding)
            y = y.reshape(b, c, *y.shape[-2:])
            return y.div_(norm)
        shape = list(x.shape)
        shape[self.dim] = self.indices.shape[1]
        y = x.new_zeros(shape)
        broadcast = [1] * 4
        broadcast[self.dim] = -1
        for index, weight in zip(self.indices, self.weights):
            y.addcmul_(x.index_select(self.dim, index), weight.view(broadcast))
        return y


class HighQualityDownscale:
    """One execution-local plan reused for all frames/windows of a video."""
    def __init__(self, h, w, dh, dw, method, device):
        if method not in METHODS or not (0 < dh <= h and 0 < dw <= w):
            raise ValueError("High-quality filters are downscale-only.")
        self.h, self.w, self.dh, self.dw = h, w, dh, dw
        self.method = method
        self.device = torch.device(device)
        self.identity = h == dh and w == dw
        if self.identity:
            return
        if method != "ewa_lanczos":
            self.xplan = _AxisPlan(w, dw, method, device, 3)
            self.yplan = _AxisPlan(h, dh, method, device, 2)
            return
        self.integer = h % dh == 0 and w % dw == 0
        if self.integer:
            yy, sy, py, yl, yh = _integer_axis(h, dh, _JINC_ZERO3)
            xx, sx, px, xl, xh = _integer_axis(w, dw, _JINC_ZERO3)
            kernel = _radial(torch.sqrt(yy[:, None]**2 + xx[None, :]**2))
            self.stride, self.padding = (sy, sx), (py, px)
            self.kernel = kernel.float().to(device).view(1, 1, *kernel.shape)
            # Exact edge normalization without convolving an extra full-size image.
            prefix = F.pad(kernel.cumsum(0).cumsum(1), (1, 0, 1, 0)).to(device)
            yl, yh, xl, xh = [t.to(device) for t in (yl, yh, xl, xh)]
            self.norm = (prefix[yh[:, None], xh] - prefix[yl[:, None], xh]
                         - prefix[yh[:, None], xl] + prefix[yl[:, None], xl]).float()
        else:
            # Precompute only 1-D coordinate tables, not a full HxWxKxK table.
            self.xi, self.xd, self.xv = [t.to(device) for t in _axis(w, dw, _JINC_ZERO3)]
            self.yi, self.yd, self.yv = [t.to(device) for t in _axis(h, dh, _JINC_ZERO3)]
            self.xd, self.yd = self.xd.float(), self.yd.float()
            # Small radial lookup table: avoids a dependency on CUDA Bessel J1.
            r = torch.linspace(0, _JINC_ZERO3, _LUT_SIZE+1, dtype=torch.float64)
            self.lut = _radial(r).float().to(device)

    def __call__(self, x):
        if x.ndim != 4 or x.shape[-2:] != (self.h, self.w):
            raise ValueError("Resize input differs from the planned BCHW geometry.")
        if x.dtype != torch.float32:
            raise TypeError("High-quality downscale expects float32 input.")
        if self.identity:
            return x
        # Disable autocast for new filters only; keep the caller's backend settings.
        with torch.autocast(device_type=x.device.type, enabled=False):
            if self.method != "ewa_lanczos":
                return self.yplan.apply(self.xplan.apply(x))
            b, c, h, w = x.shape
            if self.integer:
                # Limit the convolution to output-row strips. This avoids
                # asking cuDNN for a full-frame large 2-D convolution workspace.
                sy, sx = self.stride
                py, px = self.padding
                kh, kw = self.kernel.shape[-2:]
                rows = max(1, min(self.dh, 64_000_000 // (b*c*self.dw*kh*kw)))
                flat = x.reshape(b*c, 1, h, w)
                out = x.new_empty((b, c, self.dh, self.dw))
                for start in range(0, self.dh, rows):
                    end = min(start+rows, self.dh)
                    first = start*sy - py
                    last = (end-1)*sy - py + kh
                    part = flat[:, :, max(0, first):min(h, last), :]
                    if first < 0 or last > h:
                        part = F.pad(part, (0, 0, max(0, -first), max(0, last-h)))
                    y = F.conv2d(part, self.kernel, stride=(sy, sx), padding=(0, px))
                    out[:, :, start:end].copy_(y.reshape(b, c, end-start, self.dw).div_(self.norm[start:end]))
                    del part, y
                return out
            # Fractional scaling: gather a bounded output-pixel tile, with a true
            # 2-D elliptical footprint. No full-resolution im2col allocation.
            taps = self.xi.shape[1] * self.yi.shape[1]
            tile = max(1, min(16384, 2_000_000 // (taps * (b*c+5))))
            flat = x.reshape(b, c, h*w)
            out = x.new_empty((b, c, self.dh*self.dw))
            for start in range(0, self.dh*self.dw, tile):
                end = min(start+tile, self.dh*self.dw)
                p = torch.arange(start, end, device=x.device)
                oy, ox = p // self.dw, p % self.dw
                iy, ix = self.yi[oy], self.xi[ox]
                r = torch.sqrt(self.yd[oy, :, None].square() + self.xd[ox, None, :].square())
                pos = (r * (_LUT_SIZE / _JINC_ZERO3)).clamp(0, _LUT_SIZE)
                lo = pos.long().clamp_max(_LUT_SIZE-1)
                wt = torch.lerp(self.lut[lo], self.lut[lo+1], pos-lo)
                wt *= self.yv[oy, :, None] & self.xv[ox, None, :]
                wt = wt.reshape(end-start, taps)
                wt /= wt.sum(1, keepdim=True)
                idx = (iy[:, :, None]*w + ix[:, None, :]).reshape(-1)
                values = flat.index_select(2, idx).reshape(b, c, end-start, taps)
                values.mul_(wt)
                out[:, :, start:end] = values.sum(-1)
            return out.reshape(b, c, self.dh, self.dw)
