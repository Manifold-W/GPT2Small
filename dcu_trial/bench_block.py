"""Time one GPT block at the production shape with identical inputs and weights."""
from statistics import median
import torch
from model import Block, GPTConfig
from dcu_softmax import CausalSoftmax


def main():
    torch.cuda.set_per_process_memory_fraction(0.28)
    torch.manual_seed(1337)
    block = Block(GPTConfig(vocab_size=50304, bias=False, dropout=0.)).cuda()
    x = torch.randn(4, 1024, 768, device='cuda', requires_grad=True)
    dy = torch.randn_like(x) / 100
    mask = torch.ones(1024, 1024, device='cuda', dtype=torch.bool).triu_(1)
    def configure(kind):
        for key in ('dcu_mask', 'dcu_softmax'):
            if hasattr(block.attn, key):
                delattr(block.attn, key)
        if kind in ('manual', 'fused'):
            block.attn.register_buffer('dcu_mask', mask, persistent=False)
        if kind == 'fused':
            block.attn.dcu_softmax = CausalSoftmax.apply
        return torch.bfloat16 if kind == 'bf16' else torch.float16

    def micro(dtype):
        with torch.autocast('cuda', dtype=dtype):
            z = block(x)
        z.backward(dy)
        return z.detach()

    samples = {k: [] for k in ['bf16', 'fp16_sdpa', 'manual', 'fused']}
    for k in samples:
        dtype = configure(k)
        block.zero_grad(set_to_none=True)
        x.grad = None
        torch.cuda.reset_peak_memory_stats()
        output = micro(dtype)
        dx = x.grad
        if k == 'manual':
            ref_y, ref_dx = output.clone(), dx.clone()
        if k == 'fused':
            for tensor, ref in [(output, ref_y), (dx, ref_dx)]:
                rel = ((tensor-ref).norm()/ref.norm()).item()
                print('B4 relative L2', rel)
                assert rel < 0.005
        print(k, 'peak GiB', round(torch.cuda.max_memory_allocated()/2**30, 3))
    for i in range(8):
        order = list(samples)
        if i % 2:
            order.reverse()
        for k in order:
            dtype = configure(k)
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            for _ in range(5):
                micro(dtype)
            b.record()
            b.synchronize()
            samples[k].append(round(a.elapsed_time(b)/5, 4))
    for k, times in samples.items():
        print(k, times, 'median ms', median(times))


if __name__ == '__main__':
    main()
