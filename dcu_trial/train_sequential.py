"""Single-device nanoGPT. Run from the repo root after prepare.py finishes."""
import json
import math
import os
import pickle
import time
from contextlib import nullcontext
from pathlib import Path

import torch
from model import GPT, GPTConfig

out_dir = 'runs/owt-sequential'
dataset = 'openwebtext'
init_from = 'scratch'
resume_path = ''
eval_interval = 250
eval_iters = 100
log_interval = 1  # console only
history_interval = 2500  # 0 disables historical snapshots
rolling_interval = 0  # extra latest-only saves, also save after the first two updates
wandb_log = True
wandb_project = 'owt'
wandb_run_name = 'gpt2-124M-sequential'
wandb_mode = os.getenv('WANDB_MODE', 'offline')
batch_size = 12
block_size = 1024
gradient_accumulation_steps = 40
n_layer = 12
n_head = 12
n_embd = 768
dropout = 0.0
bias = False
learning_rate = 6e-4
min_lr = 6e-5
weight_decay = 0.1
beta1 = 0.9
beta2 = 0.95
grad_clip = 1.0
warmup_iters = 2000
max_iters = 0  # optional early stop, does not rescale the schedule
device = 'cuda'
dtype = 'bfloat16'
dcu_fp16 = False
fused_causal_softmax = False
fused_vocab_loss = False
query_tile = 0
recompute_attention = False
seed = 1337
config_keys = [k for k, v in globals().items() if not k.startswith('_')
               and isinstance(v, (str, int, float, bool))]


def mapped_tokens(path):
    size = path.stat().st_size
    if size % 2 or size < 4:
        raise ValueError(f'Invalid uint16 file: {path}')
    return torch.from_file(str(path), size=size // 2, dtype=torch.uint16)


def transfer(chunk):
    if device.startswith('cuda'):
        return chunk.pin_memory().to(device, non_blocking=True)
    return chunk.to(device)


def sequential_batch(data, offset, count):
    # One extra token supplies the last target. Only the final row may be short.
    chunk = data[offset:offset + count + 1].long()
    pad = (-count) % block_size
    if pad:
        chunk = torch.nn.functional.pad(chunk, (0, pad))
    chunk = transfer(chunk)
    x = chunk[:-1].view(-1, block_size)
    y = chunk[1:].view(-1, block_size)
    if pad:
        y = y.clone()
        y[-1, -pad:] = -1  # model.py ignores these targets
    return x, y


@torch.no_grad()
def evaluate(model, splits, ctx, step):
    rng = torch.Generator().manual_seed(seed + step)
    model.eval()
    metrics = {}
    for name, data in splits.items():
        losses = torch.empty(eval_iters, device=device)
        length = min(block_size, len(data) - 1)
        for i in range(eval_iters):
            starts = torch.randint(len(data) - length, (batch_size,), generator=rng)
            rows = transfer(torch.stack([data[j:j+length+1] for j in starts.tolist()]).long())
            with ctx:
                loss = model(rows[:, :-1], rows[:, 1:].contiguous())[1]
            losses[i] = loss
        metrics[name] = losses.mean().item()
    model.train()
    metrics['val/perplexity'] = math.exp(metrics['val/loss'])
    return metrics


def get_lr(step, total):
    if step < warmup_iters:
        return learning_rate * (step + 1) / (warmup_iters + 1)
    ratio = (step - warmup_iters) / max(1, total - 1 - warmup_iters)
    return min_lr + (learning_rate - min_lr) * (1 + math.cos(math.pi * ratio)) / 2


def save(state, path):
    tmp = path.with_suffix('.tmp')
    torch.save(state, tmp)
    os.replace(tmp, path)


def enable_dcu_attention(model, fused=False, tile=0, recompute=False):
    if tile and (not fused or model.config.dropout != 0 or tile not in (256, 512)):
        raise ValueError('query_tile requires fused softmax, zero dropout and 256 or 512 rows')
    mask = torch.ones(model.config.block_size, model.config.block_size,
                      device=model.transformer.wte.weight.device, dtype=torch.bool).triu_(1)
    for block in model.transformer.h:
        block.attn.register_buffer('dcu_mask', mask, persistent=False)
        if fused:
            from dcu_softmax import CausalSoftmax
            block.attn.dcu_softmax = CausalSoftmax.apply
            if tile:
                from functools import partial
                from dcu_softmax import prefix_attention
                block.attn.dcu_prefix = partial(prefix_attention, tile=tile, recompute=recompute)


def main():
    if int(os.getenv('WORLD_SIZE', '1')) != 1:
        raise ValueError('Use a single process for sequential training')
    if min(batch_size, block_size, gradient_accumulation_steps, eval_interval,
           eval_iters, log_interval) < 1 or min(max_iters, history_interval, rolling_interval, grad_clip) < 0:
        raise ValueError('Invalid training intervals or sizes')
    cuda = device.startswith('cuda')
    if dcu_fp16 and (not cuda or dtype != 'float16'):
        raise ValueError('dcu_fp16 requires device=cuda and dtype=float16')
    if recompute_attention and not query_tile:
        raise ValueError('recompute_attention requires query_tile=256 or 512')
    if query_tile and not fused_causal_softmax:
        raise ValueError('query_tile requires fused_causal_softmax')
    if fused_causal_softmax and (not dcu_fp16 or block_size != 1024):
        raise ValueError('Fused causal softmax requires dcu_fp16 and block_size=1024')
    if cuda:
        torch.cuda.set_device(torch.device(device).index or 0)
    torch.manual_seed(seed)
    data = Path('data') / dataset
    train = mapped_tokens(data / 'train.bin')
    splits = {'train/eval_loss': train, 'val/loss': mapped_tokens(data / 'val.bin')}
    total = len(train) - 1
    micro = batch_size * block_size
    capacity = micro * gradient_accumulation_steps
    steps = math.ceil(total / capacity)
    stop = min(steps, max_iters or steps)
    config = {k: globals()[k] for k in config_keys}
    config.update(train_targets=total, tokens_per_step=capacity, lr_decay_iters=steps)
    print(f'{total:,} targets, {capacity:,} tokens/step, {steps:,} steps per pass')
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    latest = out / 'ckpt.pt'
    state = None
    step = seen = 0
    best = math.inf
    if init_from == 'resume':
        state = torch.load(resume_path or latest, map_location='cpu', weights_only=True)
        for k in ('dataset', 'train_targets', 'block_size', 'batch_size',
                  'gradient_accumulation_steps'):
            if state['config'][k] != config[k]:
                raise ValueError(f'Checkpoint mismatch: {k}')
        if state['config']['dtype'] != dtype:
            if not (dcu_fp16 and state['config']['dtype'] == 'bfloat16' and
                    resume_path and Path(resume_path).resolve().parent != out.resolve()):
                raise ValueError('Precision change requires an explicit BF16 checkpoint and a new output directory')
            print('Resuming BF16 checkpoint with FP16 autocast and a fresh loss scaler')
        step, seen, best = state['iter_num'], state['tokens_seen'], state['best_val_loss']
        if seen != min(step * capacity, total):
            raise ValueError('Invalid checkpoint cursor')
        args = state['model_args']
    elif init_from == 'scratch' and not resume_path:
        if latest.exists() or any(out.glob('metrics*.jsonl')):
            raise FileExistsError('Choose a fresh --out_dir or --init_from=resume')
        vocab = 50304
        if (data / 'meta.pkl').exists():
            with (data / 'meta.pkl').open('rb') as f:
                vocab = pickle.load(f)['vocab_size']
        args = dict(n_layer=n_layer, n_head=n_head, n_embd=n_embd, block_size=block_size,
                    vocab_size=vocab, dropout=dropout, bias=bias)
    else:
        raise ValueError('Expected scratch or resume')
    if step >= stop:
        print(f'Already at step {step}, tokens_seen={seen}')
        return
    model = GPT(GPTConfig(**args)).to(device)
    if fused_vocab_loss:
        if not dcu_fp16 or args['vocab_size'] != 50304:
            raise ValueError('fused_vocab_loss requires dcu_fp16 and 50304 classes')
        from dcu_ce import VocabLoss
        model.dcu_loss = VocabLoss.apply
    if dcu_fp16:
        enable_dcu_attention(model, fused=fused_causal_softmax, tile=query_tile,
                             recompute=recompute_attention)
    optimizer = model.configure_optimizers(weight_decay, learning_rate, (beta1, beta2),
                                           'cuda' if cuda else 'cpu')
    ctx = (torch.autocast('cuda', dtype=getattr(torch, dtype))
           if cuda and dtype != 'float32' else nullcontext())
    scaler = torch.amp.GradScaler('cuda', enabled=cuda and dtype == 'float16',
                                 init_scale=1024.0 if dcu_fp16 else 65536.0)
    run = None
    if wandb_log:
        import wandb
        run = wandb.init(project=wandb_project, name=wandb_run_name, config=config,
                         mode=wandb_mode, dir=str(out.resolve()),
                         id=state.get('wandb_id') if state and wandb_mode == 'online' else None,
                         resume='allow' if wandb_mode == 'online' else None)
        run.define_metric('iter')
        run.define_metric('*', step_metric='iter')
    if state:
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        if state['config']['dtype'] == dtype:
            scaler.load_state_dict(state['scaler'])
        torch.set_rng_state(state['rng'])
        if cuda:
            torch.cuda.set_rng_state(state['cuda_rng'])
        del state
    log = out / (f'metrics-resume-{step}-{time.time_ns()}.jsonl' if step else 'metrics.jsonl')
    print(f'Logging to {log}')

    def timed_eval():
        started = time.perf_counter()
        result = evaluate(model, splits, ctx, step)
        if cuda and fused_vocab_loss:
            # Drop evaluation-only allocator segments before large training logits.
            torch.cuda.empty_cache()
        result['perf/eval_seconds'] = time.perf_counter() - started
        return result

    def record(metrics):
        row = {'iter': step, 'data/tokens_seen': seen, 'data/epoch': seen / total, **metrics}
        with log.open('a', encoding='utf8') as f:
            print(json.dumps(row, allow_nan=False), file=f)
        if run:
            run.log(row)
        if step % log_interval == 0 or 'val/loss' in row:
            print(' '.join(f'{k}={v:.6g}' if isinstance(v, float) else f'{k}={v}'
                           for k, v in row.items()), flush=True)

    if step == 0:
        initial = timed_eval()
        best = initial['val/loss']
        record(initial)

    retries = 0
    while step < stop:
        if cuda:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        lr = get_lr(step, steps)
        for group in optimizer.param_groups:
            group['lr'] = lr
        count = min(capacity, total - seen)
        step_loss = torch.zeros((), device=device)
        x, y = sequential_batch(train, seen, min(micro, count))
        for offset in range(0, count, micro):
            size = min(micro, count - offset)
            with ctx:
                loss = model(x, y)[1]
                weighted = loss.float() * (size / count)
            step_loss.add_(weighted.detach())
            following = offset + size
            if following < count:
                x, y = sequential_batch(train, seen + following, min(micro, count - following))
            scaler.scale(weighted).backward()
        scaler.unscale_(optimizer)
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip or math.inf)
        if dcu_fp16 and not torch.isfinite(norm).item():
            # Retry the same tokens. Never advance the cursor for a skipped update.
            optimizer.zero_grad(set_to_none=True)
            if retries >= 5 or not torch.isfinite(step_loss).item():
                raise FloatingPointError(f'FP16 overflow at step {step+1}, offset {seen}')
            scaler.update(new_scale=scaler.get_scale() / 2)
            retries += 1
            print(f'Retrying step {step+1} with scale {scaler.get_scale()}', flush=True)
            continue
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        if cuda:
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        loss_value, norm_value = step_loss.item(), norm.item()
        if not math.isfinite(loss_value) or not math.isfinite(norm_value):
            raise FloatingPointError(f'Nonfinite loss or gradient at step {step+1}, offset {seen}')
        step += 1
        seen += count
        metrics = {
            'train/step_loss': loss_value, 'train/grad_norm': norm_value, 'train/lr': lr,
            'perf/tokens_per_sec': count / elapsed, 'perf/step_time': elapsed,
            'perf/peak_memory_gib': torch.cuda.max_memory_allocated() / 2**30 if cuda else 0,
        }
        do_eval = step % eval_interval == 0 or step == stop
        if dcu_fp16:
            metrics.update({'train/loss_scale': scaler.get_scale(), 'train/retries': retries})
            retries = 0
        if do_eval:
            metrics.update(timed_eval())
            best = min(best, metrics['val/loss'])
        record(metrics)
        history = history_interval and step % history_interval == 0
        rolling = rolling_interval and (step == 2 or step % rolling_interval == 0)
        if do_eval or history or rolling:
            started = time.perf_counter()
            snapshot = dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                            model_args=args, config=config, iter_num=step, tokens_seen=seen,
                            best_val_loss=best, scaler=scaler.state_dict(), rng=torch.get_rng_state(),
                            cuda_rng=torch.cuda.get_rng_state() if cuda else None,
                            wandb_id=run.id if run else None)
            save(snapshot, latest)
            if history:
                save(snapshot, out / f'ckpt_{step:06d}.pt')
            del snapshot
            print(f'Checkpoint step={step} seconds={time.perf_counter()-started:.2f}', flush=True)
    if run:
        run.finish()


if __name__ == '__main__':
    exec(Path('configurator.py').read_text())
    main()
