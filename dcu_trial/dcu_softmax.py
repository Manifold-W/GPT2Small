"""Optional gfx906 FP16 causal softmax. No library is loaded on the normal path."""
import ctypes
from functools import lru_cache
from pathlib import Path

import torch
from torch.autograd.function import once_differentiable


@lru_cache(None)
def _kernel(device):
    arch = torch.cuda.get_device_properties(device).gcnArchName.split(':')[0]
    if arch != 'gfx906':
        raise RuntimeError(f'Unsupported architecture {arch}')
    lib = ctypes.CDLL(str(Path(__file__).with_name('causal_softmax.so').resolve()))
    fn = lib.causal_rect
    fn.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
    fn.restype = ctypes.c_int
    return fn


def _launch(x, grad=None):
    height, cols = x.shape[-2:]
    if (not x.is_cuda or x.dtype != torch.float16 or height not in (256, 512, 1024)
            or cols % height or not height <= cols <= 1024):
        raise ValueError('Expected FP16 scores with a causal query tile ending at the last key')
    if not 0 < x.numel() < 2**31:
        raise ValueError('Tensor too large or empty')
    x = x.contiguous()
    if grad is not None:
        if grad.shape != x.shape or grad.dtype != x.dtype or grad.device != x.device:
            raise ValueError('Incompatible upstream gradient')
        grad = grad.contiguous()
    with torch.cuda.device(x.device):
        out = torch.empty_like(x)
        status = _kernel(x.device)(x.data_ptr(), None if grad is None else grad.data_ptr(),
                                  out.data_ptr(), x.numel() // cols, height, cols,
                                  torch.cuda.current_stream().cuda_stream)
        if status:
            raise RuntimeError(f'HIP launch error {status}')
    return out


class CausalSoftmax(torch.autograd.Function):
    @staticmethod
    def forward(ctx, scores):
        output = _launch(scores)
        ctx.save_for_backward(output)
        return output

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        return _launch(ctx.saved_tensors[0], grad)


class _PrefixAttention(torch.autograd.Function):
    """Dropout-free attention. Work backwards so the widest K/V gradient initializes all rows."""
    @staticmethod
    def forward(ctx, q, k, v, tile, recompute):
        if tile not in (256, 512) or q.shape != k.shape or q.shape != v.shape or q.size(1) != 1024:
            raise ValueError('Expected matching 1024-token Q/K/V and 256 or 512 query rows')
        y = torch.empty_like(q)
        probs = []
        for lo in range(0, 1024, tile):
            hi = lo + tile
            p = _launch(torch.bmm(q[:, lo:hi], k[:, :hi].transpose(1, 2)))
            if not recompute:
                probs.append(p)
            torch.bmm(p, v[:, :hi], out=y[:, lo:hi])
            del p
        ctx.save_for_backward(q, k, v, *probs)
        ctx.tile = tile
        ctx.recompute = recompute
        return y

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        q, k, v, *probs = ctx.saved_tensors
        grad = grad.contiguous()
        dq, dk, dv = map(torch.empty_like, (q, k, v))
        for hi in range(1024, 0, -ctx.tile):
            lo = hi - ctx.tile
            dy = grad[:, lo:hi]
            if ctx.recompute:
                p = _launch(torch.bmm(q[:, lo:hi], k[:, :hi].transpose(1, 2)))
            else:
                p = probs.pop()
            ds = _launch(p, torch.bmm(dy, v[:, :hi].transpose(1, 2)))
            torch.bmm(ds, k[:, :hi], out=dq[:, lo:hi])
            beta = 0 if hi == 1024 else 1
            dv[:, :hi].baddbmm_(p.transpose(1, 2), dy, beta=beta)
            dk[:, :hi].baddbmm_(ds.transpose(1, 2), q[:, lo:hi], beta=beta)
            del p, ds
        return dq, dk, dv, None, None


def prefix_attention(q, k, v, tile, recompute=False):
    shape = q.shape
    packed = [x.contiguous().view(-1, *shape[-2:]) for x in (q, k, v)]
    return _PrefixAttention.apply(*packed, tile, recompute).view(shape)
