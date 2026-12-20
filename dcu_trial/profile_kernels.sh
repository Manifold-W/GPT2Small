#!/usr/bin/env bash
# Run from the repository root with DTK env.sh loaded. Pass a new output directory.
set -eu
export TMPDIR="$PWD/.seq_tmp"
export PYTHONPATH="$(cd "$(dirname "$0")" && pwd):${PYTHONPATH:-}"
dest=${1:?Specify a fresh output directory}
mkdir -p "$TMPDIR"
mkdir "$dest"
for kind in bf16 fp16; do
    hipprof -d "$TMPDIR" -o "$dest/$kind" --hip-trace --stats python -u -c '
import sys,torch
sys.path.insert(0, __import__("os").environ["PYTHONPATH"].split(":")[0])
from train_sequential import *
torch.cuda.set_per_process_memory_fraction(.28)
torch.manual_seed(1337)
m=GPT(GPTConfig(vocab_size=50304,bias=False,dropout=0.)).cuda()
fp=sys.argv[1]=="fp16"
if fp: enable_dcu_attention(m)
x,y=sequential_batch(mapped_tokens(Path("data/openwebtext/train.bin")),0,1024)
for i in range(8):
 with torch.autocast("cuda",dtype=torch.float16 if fp else torch.bfloat16):
  loss=m(x,y)[1]
 (loss*(1024/120)).backward()
print(loss.item())
' "$kind" > "$dest/$kind.log" 2>&1
done
