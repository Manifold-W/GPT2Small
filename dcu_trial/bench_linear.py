"""Production-shape projection floor experiment. Excludes all non-mm work."""
from statistics import median
import torch


def measure(k, n, dtype):
    # W is [out, in], just like torch.nn.Linear. Exclude allocation, casts,
    # gradient accumulation, optimizer, attention, activations and data movement.
    x, w, dy = [torch.randn(*s, dtype=dtype, device='cuda')
                for s in ((4096, k), (n, k), (4096, n))]
    y, dx, dw = map(torch.empty_like, (dy, x, w))

    def triple():
        torch.mm(x, w.T, out=y)
        torch.mm(dy, w, out=dx)
        torch.mm(dy.T, x, out=dw)
    for _ in range(2):
        triple()
    times = []
    for _ in range(7):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        for _ in range(3):
            triple()
        b.record()
        b.synchronize()
        times.append(round(a.elapsed_time(b)/3, 4))
    print(dtype, k, n, times, 'median ms', median(times))
    return median(times)


if __name__ == '__main__':
    torch.cuda.set_per_process_memory_fraction(0.28)
    torch.manual_seed(1337)
    sizes = [(768, 2304, 12), (768, 768, 12), (768, 3072, 12),
             (3072, 768, 12), (768, 50304, 1)]
    for dtype in [torch.bfloat16, torch.float16]:
        total = sum(measure(k, n, dtype)*count for k, n, count in sizes)
        print(dtype, 'weighted ms per microbatch', total, 'projection-only tokens/s', 4096000/total)
