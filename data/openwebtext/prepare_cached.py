"""Tokenize the 80 cached OWT shards sequentially, then apply prepare.py's split indices."""
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pyarrow as pa
import tiktoken

dest = Path(__file__).resolve().parent
parts = dest / 'gpt2-parts'


def encode(path):
    # Publish lengths last. A complete pair is reusable after an interruption.
    raw = parts / (path.stem + '.u16')
    idx = raw.with_suffix('.npy')
    if not idx.exists():
        enc = tiktoken.get_encoding('gpt2')
        lengths = []
        with path.open('rb') as stream, raw.open('wb') as f:
            for batch in pa.ipc.open_stream(stream):
                ids = []
                for text in batch.column('text').to_pylist():
                    tokens = enc.encode_ordinary(text)
                    ids.extend(tokens)
                    ids.append(enc.eot_token)
                    lengths.append(len(tokens) + 1)
                f.write(np.asarray(ids, dtype='<u2').tobytes())
        tmp = idx.with_suffix('.tmp')
        with tmp.open('wb') as f:
            np.save(f, np.asarray(lengths, dtype=np.int32))
        tmp.replace(idx)
    sizes = np.load(idx)
    if raw.stat().st_size != 2 * sizes.sum():
        raise ValueError(raw)
    return raw, sizes


def write_split(name, order, offsets, data):
    target = dest / (name + '.bin')
    tmp = target.with_suffix('.bin.partial')
    if target.exists():
        raise FileExistsError(target)
    with tmp.open('wb') as out:
        for i in range(0, len(order), 8192):
            rows = order[i:i+8192]
            out.write(np.concatenate([data[offsets[j]:offsets[j+1]] for j in rows]).tobytes())
            if i % 262144 == 0:
                print(name, i + len(rows), '/', len(order))
        out.flush()
        os.fsync(out.fileno())
        expected = (offsets[order+1] - offsets[order]).sum()
        if out.tell() != 2 * expected:
            raise ValueError('Incomplete output')
    tmp.rename(target)
    print(name, expected, 'tokens')


if __name__ == '__main__':
    cache = Path(sys.argv[1])
    shards = sorted(cache.glob('openwebtext-train-*.arrow'))
    if len(shards) != 80:
        raise ValueError('Expected 80 cached Arrow shards')
    indices = {}
    for path in cache.glob('cache-*.arrow'):
        with path.open('rb') as stream:
            table = pa.ipc.open_stream(stream).read_all()
            if table.column_names == ['indices'] and len(table) in (8009762, 4007):
                indices[len(table)] = table.column('indices').to_numpy().astype(np.int64)
    order = np.concatenate([indices[8009762], indices[4007]])
    if not np.array_equal(np.sort(order), np.arange(8013769)):
        raise ValueError('Invalid split indices')
    print('Verified disjoint train/val indices:', len(order))
    parts.mkdir(exist_ok=True)
    start = time.monotonic()
    results = {}
    with ProcessPoolExecutor(8) as pool:
        jobs = {pool.submit(encode, path): path for path in shards}
        for job in as_completed(jobs):
            results[jobs[job]] = job.result()
            print(len(results), '/', len(shards), jobs[job].name,
                  round(time.monotonic()-start, 1), 's')
    lengths = np.concatenate([results[path][1] for path in shards])
    if len(lengths) != len(order) or lengths.min() < 1:
        raise ValueError('Invalid cached corpus')
    offsets = np.concatenate(([0], lengths.cumsum(dtype=np.int64)))
    # ~17 GiB of RAM avoids 8 million random reads from shared storage.
    data = np.empty(offsets[-1], dtype='<u2')
    pos = 0
    for path in shards:
        raw, sizes = results[path]
        count = int(sizes.sum())
        with raw.open('rb') as stream:
            if stream.readinto(data[pos:pos+count]) != 2 * count:
                raise IOError(raw)
        pos += count
    if not np.all(data[offsets[1:]-1] == 50256):
        raise ValueError('Missing document boundaries')
    write_split('val', indices[4007], offsets, data)
    write_split('train', indices[8009762], offsets, data)
