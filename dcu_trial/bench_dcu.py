"""Paired attention/precision comparison on the same OWT tokens and GPT weights."""
import argparse
from pathlib import Path
from time import perf_counter

import torch
from model import GPT, GPTConfig
from train_sequential import mapped_tokens, sequential_batch, enable_dcu_attention


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--batch', type=int, default=1)
    parser.add_argument('--repeat', type=int, default=5)
    parser.add_argument('--memory-fraction', type=float, default=0.28)
    opts = parser.parse_args()
    torch.cuda.set_per_process_memory_fraction(opts.memory_fraction)
    torch.manual_seed(1337)
    model = GPT(GPTConfig(vocab_size=50304, bias=False, dropout=0.)).cuda()
    data = mapped_tokens(Path('data/openwebtext/train.bin'))
    x, y = sequential_batch(data, 0, opts.batch * 1024)
    reference = None
    for dtype, manual in [(torch.bfloat16, False), (torch.float16, False), (torch.float16, True)]:
        if manual:
            enable_dcu_attention(model)
        model.zero_grad(set_to_none=True)
        torch.cuda.reset_peak_memory_stats()

        def train_micro():
            with torch.autocast('cuda', dtype=dtype):
                loss = model(x, y)[1]
            (loss * (1024 / 120)).backward()
            return loss

        value = train_micro().item()
        grad = model.transformer.h[0].attn.c_attn.weight.grad.flatten().clone()
        if reference is None:
            baseline, reference = value, grad
        cosine = torch.nn.functional.cosine_similarity(reference, grad, dim=0).item()
        if not (abs(value - baseline) < 0.01 and cosine > 0.999):
            raise ValueError((value, cosine))
        train_micro()
        torch.cuda.synchronize()
        start = perf_counter()
        for _ in range(opts.repeat):
            train_micro()
        torch.cuda.synchronize()
        speed = opts.repeat * x.numel() / (perf_counter() - start)
        print(dtype, 'manual' if manual else 'SDPA', f'loss={value:.6f}',
              f'first_qkv_cos={cosine:.7f}', f'tokens/s={speed:.1f}',
              f'peak_GiB={torch.cuda.max_memory_allocated()/2**30:.2f}', flush=True)


if __name__ == '__main__':
    main()
