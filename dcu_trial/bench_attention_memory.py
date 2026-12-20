"""Count saved storage, not views; measure 124M training with identical FP16 kernels."""
from functools import partial
from pathlib import Path
from statistics import median
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from model import Block, GPT, GPTConfig
from dcu_ce import VocabLoss
from dcu_softmax import prefix_attention
from train_sequential import enable_dcu_attention, mapped_tokens, sequential_batch


def probe():
    for dtype in (torch.bfloat16, torch.float16):
        q, k, v = torch.randn(4, 1024, 3, 12, 64, dtype=dtype, device='cuda').transpose(1, 3).unbind(2)
        for backend in [SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]:
            with sdpa_kernel(backend):
                try:
                    torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
                    print(dtype, backend, 'available')
                except RuntimeError as exc:
                    print(dtype, backend, str(exc)[:160])


def block_storage(batch):
    block = Block(GPTConfig(bias=False, dropout=0.)).cuda()
    x = torch.randn(batch, 1024, 768, device='cuda', requires_grad=True)
    for mode in ['bf16', 'prefix', 'recompute']:
        if mode != 'bf16':
            block.attn.dcu_prefix = partial(prefix_attention, tile=512, recompute=mode=='recompute')
        saved = {}
        def pack(t):
            s = t.untyped_storage()
            saved[s.data_ptr()] = (tuple(t.shape), s.nbytes()/2**20, str(t.dtype))
            return t.detach()
        dtype = torch.bfloat16 if mode == 'bf16' else torch.float16
        before = torch.cuda.memory_allocated()
        with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t), torch.autocast('cuda', dtype=dtype):
            output = block(x)
        matrices = [(s, mb, dt) for s, mb, dt in saved.values()
                    if len(s) >= 3 and s[-2] in (512, 1024) and s[-1] in (512, 1024)]
        print('block', batch, mode, 'retained MiB', (torch.cuda.memory_allocated()-before)/2**20,
              'matrix MiB', sum(mb for _, mb, _ in matrices), matrices)
        del output


def full():
    torch.manual_seed(1337)
    m = GPT(GPTConfig(vocab_size=50304, bias=False, dropout=0.)).cuda()
    m.dcu_loss = VocabLoss.apply
    enable_dcu_attention(m, fused=True, tile=512)
    x, y = sequential_batch(mapped_tokens(Path('data/openwebtext/train.bin')), 0, 4096)
    def run(recompute):
        for b in m.transformer.h:
            b.attn.dcu_prefix = partial(prefix_attention, tile=512, recompute=recompute)
        with torch.autocast('cuda', dtype=torch.float16):
            loss = m(x, y)[1]
        (loss * (1024/120)).backward()
        return loss.detach()
    # Compare all gradients on CPU so the reference does not consume device memory.
    for mode in (False, True):
        m.zero_grad(set_to_none=True)
        val = run(mode).item()
        if not mode:
            ref, grads = val, [p.grad.cpu() for p in m.parameters()]
        else:
            diff = max((p.grad.cpu()-g).abs().max().item() for p,g in zip(m.parameters(), grads))
            print('loss', ref, val, 'max abs gradient diff', diff)
            assert abs(ref-val) < 1e-5 and diff < 1e-4
            del grads
    samples = {False: [], True: []}
    for i in range(6):
        for mode in (bool(i%2), not bool(i%2)):
            torch.cuda.reset_peak_memory_stats()
            a, b = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            a.record()
            run(mode)
            b.record()
            b.synchronize()
            samples[mode].append(round(a.elapsed_time(b), 2))
            if i == 0:
                print('B4 accumulated peak MiB', mode, torch.cuda.max_memory_allocated()/2**20)
    for mode, values in samples.items():
        print('recompute', mode, 'ms', values, 'median', median(values))


if __name__ == '__main__':
    torch.cuda.set_per_process_memory_fraction(.31)
    probe()
    block_storage(4)
    block_storage(8)
    torch.cuda.empty_cache()
    full()
