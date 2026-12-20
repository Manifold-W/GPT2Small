"""Exclusive gfx906 capacity sweep, using real tokens and resident AdamW state."""
import gc
import sys
import time
from pathlib import Path
import torch
from train_sequential import GPT, GPTConfig, enable_dcu_attention, mapped_tokens, sequential_batch
from dcu_ce import VocabLoss


def trial(data, batch, tile, recompute):
    torch.manual_seed(1337)
    m = GPT(GPTConfig(vocab_size=50304, bias=False, dropout=0.)).cuda()
    enable_dcu_attention(m, fused=True, tile=tile, recompute=recompute)
    m.dcu_loss = VocabLoss.apply
    opt = m.configure_optimizers(.1, 6e-4/2001, (.9, .95), 'cuda')
    scaler = torch.amp.GradScaler('cuda', init_scale=1024.)
    size = batch * 1024
    for step in range(3):
        if step == 1:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
        for j in range(3):
            x, y = sequential_batch(data, (3*step+j)*size, size)
            with torch.autocast('cuda', dtype=torch.float16):
                loss = m(x, y)[1]
            scaler.scale(loss / 3).backward()
        scaler.unscale_(opt)
        norm = torch.nn.utils.clip_grad_norm_(m.parameters(), 1., error_if_nonfinite=True)
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    speed = 6*size/(time.perf_counter()-start)
    print(f'PASS B={batch} tile={tile} recompute={recompute} tok/s={speed:.1f} '
          f'peak={torch.cuda.max_memory_allocated()/2**30:.3f} '
          f'reserved={torch.cuda.max_memory_reserved()/2**30:.3f} '
          f'loss={loss.item():.4f} norm={norm.item():.3f}', flush=True)


if __name__ == '__main__':
    torch.cuda.set_per_process_memory_fraction(.96)
    data = mapped_tokens(Path('data/openwebtext/train.bin'))
    for arg in sys.argv[1:]:
        batch, tile, recompute = map(int, arg.split(','))
        print('Testing', arg, flush=True)
        try:
            trial(data, batch, tile, bool(recompute))
        except torch.OutOfMemoryError as exc:
            print('OOM', arg, str(exc)[:320], flush=True)
        gc.collect()
        torch.cuda.empty_cache()
