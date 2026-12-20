"""FP16, 50304 classes, mean reduction with ignore_index=-1 on gfx906."""
import ctypes
from functools import lru_cache
from pathlib import Path
import torch
from torch.autograd.function import once_differentiable


@lru_cache(None)
def _kernel(device):
    if torch.cuda.get_device_properties(device).gcnArchName.split(':')[0] != 'gfx906':
        raise RuntimeError('Expected gfx906')
    lib = ctypes.CDLL(str(Path(__file__).with_name('libdcu_ce.so').resolve()))
    fn = lib.cross_entropy
    fn.argtypes = [ctypes.c_void_p]*6 + [ctypes.c_int, ctypes.c_void_p]
    fn.restype = ctypes.c_int
    return fn


def _run(x, target, norm, losses=None, scale=None, grad=None):
    with torch.cuda.device(x.device):
        ptrs = [a.data_ptr() if a is not None else None for a in
                (x, target, norm, losses, scale, grad)]
        status = _kernel(x.device)(*ptrs, target.numel(), torch.cuda.current_stream().cuda_stream)
        if status:
            raise RuntimeError(f'HIP cross entropy error {status}')


class VocabLoss(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, target):
        if (not x.is_cuda or target.device != x.device or x.dtype != torch.float16
                or target.dtype != torch.long or x.shape[:-1] != target.shape
                or x.size(-1) != 50304 or not 0 < x.numel() < 2**31):
            raise ValueError('Expected FP16 GPT-2 logits with matching int64 labels')
        x, target = x.contiguous(), target.contiguous()
        norm = torch.empty(target.numel(), 2, device=x.device, dtype=torch.float32)
        losses = torch.empty(target.numel(), device=x.device, dtype=torch.float32)
        _run(x, target, norm, losses=losses)
        valid = (target != -1).sum().float()
        ctx.save_for_backward(x, target, norm, valid)
        return losses.sum() / valid

    @staticmethod
    @once_differentiable
    def backward(ctx, upstream):
        x, target, norm, valid = ctx.saved_tensors
        grad = torch.empty_like(x)
        _run(x, target, norm, scale=upstream.float()/valid, grad=grad)
        return grad, None
