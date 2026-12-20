"""Check the masked attention boundary, gradients and paired B4 training times."""
import torch
from dcu_softmax import CausalSoftmax, prefix_attention
from statistics import median


def main():
    torch.cuda.set_per_process_memory_fraction(.26)
    torch.manual_seed(1337)
    kw = dict(dtype=torch.float16, device='cuda')
    qkv = torch.randn(4, 1024, 3, 12, 64, **kw).requires_grad_()
    dy = torch.randn(4, 1024, 12, 64, **kw).transpose(1, 2)
    def run(tile):
        q, k, v = [t.transpose(1, 2) for t in qkv.unbind(2)]
        q = q * 0.125
        if tile:
            y = prefix_attention(q, k, v, tile)
        else:
            y = CausalSoftmax.apply(q @ k.transpose(-1, -2)) @ v
        return y.detach(), torch.autograd.grad(y, qkv, dy)[0]
    ref, dr = run(0)
    samples = {0: [], 512: [], 256: []}
    for tile in samples:
        torch.cuda.reset_peak_memory_stats()
        y, d = run(tile)
        errors = []
        for a, b in [(y, ref), *zip(d.unbind(2), dr.unbind(2))]:
            errors.append(((a-b).float().norm() / b.float().norm()).item())
        print('tile', tile, 'relative L2 y,q,k,v', errors, 'peak MiB', torch.cuda.max_memory_allocated()/2**20)
        assert all(e < .003 for e in errors)
        del y, d
    for i in range(9):
        order = list(samples)
        for tile in order[i%3:] + order[:i%3]:
            start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            start.record()
            for _ in range(6):
                run(tile)
            end.record()
            end.synchronize()
            samples[tile].append(round(start.elapsed_time(end)/6, 4))
    for tile, values in samples.items():
        print(tile, values, 'median ms', median(values))


if __name__ == '__main__':
    main()
