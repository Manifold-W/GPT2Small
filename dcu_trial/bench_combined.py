"""Compare FP16 fused attention against the prefix + fused CE preset on GPT-2."""
from functools import partial
from pathlib import Path
import torch
from bench_fusion import compare
from train_sequential import GPT, GPTConfig, enable_dcu_attention, mapped_tokens, sequential_batch
from dcu_ce import VocabLoss
from dcu_softmax import prefix_attention


def main():
    torch.manual_seed(1337)
    torch.cuda.set_per_process_memory_fraction(.31)
    model = GPT(GPTConfig(vocab_size=50304, bias=False, dropout=0.)).cuda()
    enable_dcu_attention(model, fused=True)
    data = mapped_tokens(Path('data/openwebtext/train.bin'))
    prefix = partial(prefix_attention, tile=512)

    def configure(fast):
        if fast:
            model.dcu_loss = VocabLoss.apply
            for block in model.transformer.h:
                block.attn.dcu_prefix = prefix
        elif hasattr(model, 'dcu_loss'):
            del model.dcu_loss
            for block in model.transformer.h:
                del block.attn.dcu_prefix
    def micro(fast):
        configure(fast)
        with torch.autocast('cuda', dtype=torch.float16):
            loss = model(x, y)[1]
        (loss * (1024/120)).backward()
        return loss

    x, y = sequential_batch(data, 0, 1024)
    ref = micro(False).item()
    grads = [p.grad for p in model.parameters()]
    model.zero_grad(set_to_none=True)
    result = micro(True).item()
    error = torch.stack([(p.grad-g).norm() for p,g in zip(model.parameters(), grads)]).norm()
    error /= torch.stack([g.norm() for g in grads]).norm()
    print('loss', ref, result, 'grad relative L2', error.item())
    assert abs(ref-result) < .001 and error.item() < .005
    del grads
    compare('GPT B1 fwd+bwd', lambda: micro(False), lambda: micro(True), 4)
    x, y = sequential_batch(data, 0, 2048)
    compare('GPT B2 fwd+bwd', lambda: micro(False), lambda: micro(True), 2)
    configure(True)
    model.zero_grad(set_to_none=True)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    optimizer = model.configure_optimizers(0.1, 6e-4/2001, (0.9, 0.95), 'cuda')
    scaler = torch.amp.GradScaler('cuda', init_scale=1024.)
    for i in range(2):
        x, y = sequential_batch(data, i*4096, 4096)
        with torch.autocast('cuda', dtype=torch.float16):
            loss = model(x, y)[1]
        scaler.scale(loss / 2).backward()
        print('B4', i, loss.item(), 'GiB', torch.cuda.max_memory_allocated()/2**30)
    scaler.unscale_(optimizer)
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    scaler.step(optimizer)
    scaler.update()
    print('grad norm', norm.item(), 'scale', scaler.get_scale(), 'peak GiB',
          torch.cuda.max_memory_allocated()/2**30)


if __name__ == '__main__':
    main()
