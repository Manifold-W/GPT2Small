"""Compare two equivalent weight layouts with autocast and gradient accumulation."""
import statistics
import torch
from torch.nn.functional import linear


def measure(k, n):
    w = torch.randn(n, k, device='cuda') / k**0.5
    weights = [w.requires_grad_(), w.detach().T.contiguous().T.requires_grad_()]
    x = torch.randn(4096, k, device='cuda', requires_grad=True)
    grad = torch.randn(4096, n, device='cuda', dtype=torch.half)

    def run(i):
        with torch.autocast('cuda', dtype=torch.half):
            y = linear(x, weights[i])
        y.backward(grad)
        return y.detach()

    ref = run(0)
    dx, x.grad = x.grad, None
    y = run(1)
    for a, b in [(ref, y), (dx, x.grad), (weights[0].grad, weights[1].grad)]:
        assert ((a - b).float().norm() / a.float().norm()).item() < .003
    del dx, ref, y
    times = [[], []]
    for j in range(8):
        for i in (j % 2, 1-j % 2):
            start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            start.record()
            for _ in range(4):
                run(i)
            end.record()
            end.synchronize()
            times[i].append(round(start.elapsed_time(end) / 4, 3))
    med = list(map(statistics.median, times))
    print(k, n, med, 'ratio', round(med[0]/med[1], 3), times, flush=True)


if __name__ == '__main__':
    torch.manual_seed(1337)
    torch.cuda.set_per_process_memory_fraction(.26)
    for shape in [(768, 3072), (3072, 768), (768, 2304), (768, 768)]:
        measure(*shape)
