"""Profile one GPT training micro-batch at a time, with no optimizer update."""
import argparse
import json
from collections import Counter
from pathlib import Path
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from model import GPT, GPTConfig
from train_sequential import mapped_tokens, sequential_batch, enable_dcu_attention


class OpTimer(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.records = []
        self.phase = 'fwd'

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        shapes = [tuple(x.shape) for x in args if isinstance(x, torch.Tensor)]
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        start.record()
        result = func(*args, **(kwargs or {}))
        end.record()
        self.records.append((self.phase, func._schema.name, shapes, start, end))
        return result


def group(op, shapes):
    if op == 'aten::mm':
        return 'head_gemm' if any(50304 in s for s in shapes) else 'block_gemm'
    if op == 'aten::bmm':
        return 'attention_bmm'
    if 'nll_loss' in op or 'log_softmax' in op:
        return 'cross_entropy'
    if 'softmax' in op or 'masked_fill' in op:
        return 'attention_softmax_mask'
    if 'layer_norm' in op or 'gelu' in op:
        return 'norm_gelu'
    if 'copy' in op or 'clone' in op or 'contiguous' in op:
        return 'copies_casts'
    return 'other'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--repeat', type=int, default=3)
    parser.add_argument('--output', default='op_timings.json')
    opts = parser.parse_args()
    torch.cuda.set_per_process_memory_fraction(0.28)
    torch.manual_seed(1337)
    model = GPT(GPTConfig(vocab_size=50304, bias=False, dropout=0.)).cuda()
    x, y = sequential_batch(mapped_tokens(Path('data/openwebtext/train.bin')), 0, 1024)
    results = {}
    for kind, dtype in [('baseline', torch.bfloat16), ('fp16', torch.float16)]:
        if kind == 'fp16':
            enable_dcu_attention(model)
        def micro(timer):
            with torch.autocast('cuda', dtype=dtype):
                loss = model(x, y)[1]
            timer.phase = 'bwd'
            (loss * (1024 / 120)).backward()
        model.zero_grad(set_to_none=True)
        micro(OpTimer())
        torch.cuda.synchronize()
        totals, ops, phases = Counter(), Counter(), Counter()
        for _ in range(opts.repeat):
            with OpTimer() as timer:
                micro(timer)
            torch.cuda.synchronize()
            for phase, op, shapes, a, b in timer.records:
                ms = a.elapsed_time(b) / opts.repeat
                totals[group(op, shapes)] += ms
                ops[f'{phase} {op} {shapes}'] += ms
                phases[phase] += ms
        pct = {k: round(100*v/sum(totals.values()), 2) for k, v in totals.most_common()}
        print(kind, phases, pct, flush=True)
        print(ops.most_common(12), flush=True)
        results[kind] = dict(ms=totals, percent=pct, phase_ms=phases, ops=dict(ops.most_common()))
        Path(opts.output).write_text(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
