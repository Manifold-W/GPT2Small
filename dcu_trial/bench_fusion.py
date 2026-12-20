"""Check eager vs HIP gradients and alternate matched timing runs; no optimizer."""
from statistics import median
import torch
from pathlib import Path
from model import GPT, GPTConfig
from train_sequential import enable_dcu_attention, mapped_tokens, sequential_batch
from dcu_softmax import CausalSoftmax


def compare(name, eager, fused, loops):
    values = {'eager': [], 'fused': []}
    for fn in (eager, fused):
        for _ in range(2):
            fn()
    torch.cuda.synchronize()
    for i in range(6):
        pair = [('eager', eager), ('fused', fused)]
        for label, fn in (pair if i % 2 == 0 else reversed(pair)):
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            for _ in range(loops):
                fn()
            b.record()
            b.synchronize()
            values[label].append(round(a.elapsed_time(b)/loops, 4))
    print(name, 'ms', values, 'median ratio', median(values['eager']) / median(values['fused']))


def softmax_test():
    mask = torch.ones(1024, 1024, dtype=torch.bool, device='cuda').triu_(1)
    for scale in (1., 20.):
        x = (torch.randn(1, 12, 1024, 1024, device='cuda', dtype=torch.float16) * scale).requires_grad_()
        g = torch.randn_like(x)
        def eager():
            z = x * 1.0
            p = z.masked_fill_(mask, -torch.inf).softmax(-1)
            return p, torch.autograd.grad(p, x, g)[0]
        def fused():
            p = CausalSoftmax.apply(x * 1.0)
            return p, torch.autograd.grad(p, x, g)[0]
        for a, b in zip(eager(), fused()):
            assert b.triu(1).count_nonzero().item() == 0
            print('max abs', (a-b).abs().max().item(), 'relative L2',
                  ((a-b).float().norm()/a.float().norm()).item())
            torch.testing.assert_close(a, b, rtol=0.005, atol=0.001)
        if scale == 1.:
            compare('softmax fwd+bwd', eager, fused, 30)


def model_test():
    torch.manual_seed(1337)
    m = GPT(GPTConfig(vocab_size=50304, bias=False, dropout=0.)).cuda()
    enable_dcu_attention(m)
    x, y = sequential_batch(mapped_tokens(Path('data/openwebtext/train.bin')), 0, 1024)
    def micro(fused):
        for block in m.transformer.h:
            if fused:
                block.attn.dcu_softmax = CausalSoftmax.apply
            elif hasattr(block.attn, 'dcu_softmax'):
                del block.attn.dcu_softmax
        with torch.autocast('cuda', dtype=torch.float16):
            loss = m(x, y)[1]
        (loss * (1024 / 120)).backward()
        return loss
    loss = micro(False).item()
    reference = [p.grad for p in m.parameters()]
    m.zero_grad(set_to_none=True)
    actual = micro(True).item()
    err = torch.stack([(p.grad-r).norm() for p, r in zip(m.parameters(), reference)]).norm()
    err /= torch.stack([r.norm() for r in reference]).norm()
    print('loss', loss, actual, 'all gradients relative L2', err.item())
    assert abs(loss-actual) < 0.001 and err.item() < 0.005
    del reference
    compare('GPT fwd+bwd', lambda: micro(False), lambda: micro(True), 3)


if __name__ == '__main__':
    torch.cuda.set_per_process_memory_fraction(0.28)
    torch.manual_seed(1337)
    softmax_test()
    torch.cuda.empty_cache()
    model_test()
