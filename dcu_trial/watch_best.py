"""SCNet sidecar for train_sequential.py, whose checkpoint writer uses os.replace."""
import fcntl
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time
from datetime import datetime


def log(*args):
    print(datetime.now().isoformat(timespec='seconds'), *args, flush=True)


def metadata(path):
    import torch
    state = torch.load(path, map_location='meta', mmap=True, weights_only=True)
    return state['iter_num'], state['tokens_seen'], state['best_val_loss']


def check(folder):
    path = folder / 'ckpt.pt'
    step, tokens, best = metadata(path)
    if not math.isfinite(best):
        raise ValueError('nonfinite checkpoint loss')
    # This run logs evaluation before publishing a new checkpoint. Rolling
    # saves carry the minimum too, so best_val_loss alone is insufficient.
    logs = [folder / 'metrics.jsonl', *sorted(folder.glob('metrics-resume-*.jsonl'))]
    match = None
    for file in logs:
        if not file.exists():
            continue
        with file.open() as stream:
            for line in stream:
                if not line.endswith('\n') or '"val/loss"' not in line:
                    continue
                row = json.loads(line)
                if row['iter'] == step:
                    match = row
    if not match or match['data/tokens_seen'] != tokens or match['val/loss'] != best:
        log('skip', step, 'historical minimum', best)
        return
    dest = folder / 'best.pt'
    if dest.exists() and metadata(dest)[2] <= best:
        log('keep existing best', step)
        return
    tmp = folder / '.best.pt.pending'
    tmp.unlink(missing_ok=True)
    try:
        # A hard link survives subsequent rename-over of ckpt.pt.
        try:
            os.link(path, tmp)
        except OSError:
            shutil.copyfile(path, tmp)
        if metadata(tmp) != (step, tokens, best):
            raise RuntimeError('checkpoint changed while publishing')
        os.replace(tmp, dest)
        log('saved best.pt', step, 'val/loss', best, 'tokens', tokens)
    finally:
        tmp.unlink(missing_ok=True)


def main(folder):
    with (folder / 'watch_best.pid').open('a+') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        lock.seek(0)
        lock.truncate()
        print(os.getpid(), file=lock, flush=True)
        last = None
        log('watching', folder)
        while True:
            pid = int((folder / 'train.pid').read_text())
            proc = Path(f'/proc/{pid}/cmdline')
            try:
                alive = b'train_sequential.py' in proc.read_bytes()
            except (FileNotFoundError, ProcessLookupError):
                alive = False
            path = folder / 'ckpt.pt'
            try:
                if path.exists():
                    stat = path.stat()
                    key = (stat.st_ino, stat.st_mtime_ns, stat.st_size)
                    if key != last:
                        check(folder)
                        last = key
            except Exception as error:
                log('error', repr(error))
                if alive:
                    time.sleep(15)
                    continue
                raise
            if not alive:
                log('trainer exited', pid)
                return
            time.sleep(15)


if __name__ == '__main__':
    main(Path(sys.argv[1]))
