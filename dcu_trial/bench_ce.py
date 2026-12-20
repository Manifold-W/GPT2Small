"""Compare cross entropy on the Z100SM at production shape and on the full model."""
from pathlib import Path
import torch
from bench_fusion import compare
from dcu_ce import VocabLoss
from train_sequential import GPT, GPTConfig, enable_dcu_attention, mapped_tokens, sequential_batch


def check_rows():
    for rows, std in [(37, 24.), (1024, 1.)]:
        x = torch.randn(rows, 50304, device='cuda', dtype=torch.float16).mul_(std).requires_grad_()
        t = torch.randint(50304, (rows,), device='cuda')
        t[0], t[1], t[-1] = 0, 50303, -1
        ref = torch.nn.functional.cross_entropy(x.float(), t, ignore_index=-1)
        got = VocabLoss.apply(x, t)
        dr, dg = [torch.autograd.grad(l * (1024/120), x)[0] for l in (ref, got)]
        rel = ((dr-dg).float().norm()/dr.float().norm()).item()
        print('check', rows, ref.item(), got.item(), 'grad relative L2', rel)
        torch.testing.assert_close(ref, got, rtol=1e-5, atol=1e-5)
        assert dg[-1].count_nonzero().item() == 0 and rel < .001


def head():
    x = torch.randn(4096, 50304, device='cuda', dtype=torch.float16, requires_grad=True)
    t = torch.randint(50304, (4096,), device='cuda')
    def micro(fused):
        loss = VocabLoss.apply(x, t) if fused else torch.nn.functional.cross_entropy(x.float(), t)
        torch.autograd.grad(loss * (1024/120), x)
    for fused in [False, True]:
        torch.cuda.reset_peak_memory_stats()
        micro(fused)
        print('head including logits GiB', fused, torch.cuda.max_memory_allocated()/2**30)
    compare('B4 loss fwd+bwd', lambda: micro(False), lambda: micro(True), 3)


def full():
    torch.manual_seed(1337)
    m = GPT(GPTConfig(vocab_size=50304, bias=False, dropout=0.)).cuda()
    enable_dcu_attention(m, fused=True)
    x, y = sequential_batch(mapped_tokens(Path('data/openwebtext/train.bin')), 0, 1024)
    def micro(fused):
        if fused:
            m.dcu_loss = VocabLoss.apply
        elif hasattr(m, 'dcu_loss'):
            del m.dcu_loss
        with torch.autocast('cuda', dtype=torch.float16):
            loss = m(x, y)[1]
        (loss * (1024 / 120)).backward()
        return loss
    a = micro(False).item()
    ref = [p.grad for p in m.parameters()]
    m.zero_grad(set_to_none=True)
    b = micro(True).item()
    rel = torch.stack([(p.grad-g).norm() for p,g in zip(m.parameters(), ref)]).norm()
    rel /= torch.stack([g.norm() for g in ref]).norm()
    print('model loss', a, b, 'all grad relative L2', rel.item())
    assert abs(a-b) < .001 and rel.item() < .005
    del ref
    compare('GPT B1 fwd+bwd', lambda: micro(False), lambda: micro(True), 3)


if __name__ == '__main__':
    torch.manual_seed(1337)
    torch.cuda.set_per_process_memory_fraction(.27)
    for test in (check_rows, head, full):
        test()
        torch.cuda.empty_cache()
