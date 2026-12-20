"""Try a larger microbatch with lazy AdamW initialization, without persistent training."""
import argparse
from pathlib import Path
import torch
from train_sequential import GPT, GPTConfig, enable_dcu_attention, mapped_tokens, sequential_batch
from dcu_ce import VocabLoss


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--batch', type=int, default=6)
    parser.add_argument('--fraction', type=float, default=0.31)
    parser.add_argument('--steps', type=int, default=1)
    args = parser.parse_args()
    torch.cuda.set_per_process_memory_fraction(args.fraction)
    torch.manual_seed(1337)
    m = GPT(GPTConfig(vocab_size=50304, bias=False, dropout=0.)).cuda()
    enable_dcu_attention(m, fused=True, tile=512, recompute=True)
    m.dcu_loss = VocabLoss.apply
    data = mapped_tokens(Path('data/openwebtext/train.bin'))
    opt = m.configure_optimizers(0.1, 6e-4/2001, (0.9, 0.95), 'cuda')
    scaler = torch.amp.GradScaler('cuda', init_scale=1024.)
    size = 1024 * args.batch
    for step in range(args.steps):
        torch.cuda.reset_peak_memory_stats()
        for j in range(2):
            x, y = sequential_batch(data, (step*2+j)*size, size)
            with torch.autocast('cuda', dtype=torch.float16):
                loss = m(x, y)[1]
            scaler.scale(loss / 2).backward()
            print('B', args.batch, 'step', step+1, 'micro', j+1, 'loss', loss.item(),
                  'peak MiB', torch.cuda.max_memory_allocated()/2**20)
        scaler.unscale_(opt)
        norm = torch.nn.utils.clip_grad_norm_(m.parameters(), 1., error_if_nonfinite=True)
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        print('updated', step+1, 'norm', norm.item(), 'peak MiB', torch.cuda.max_memory_allocated()/2**20)


if __name__ == '__main__':
    main()
