# GPT-2 Small pretraining on a single DCU

This repository records a learning experiment reproducing the nanoGPT GPT-2 Small architecture on OpenWebText using one Hygon DCU. The run traversed the tokenized training data once, with checkpoint-based resumption after two instance interruptions. It builds on [nanoGPT](https://github.com/karpathy/nanoGPT).

![Training and validation loss](figures/scnet-loss-final.png)

## Results

| Item | Result |
| --- | --- |
| Training updates | 18,383 |
| Training targets | 9,035,582,488 tokens |
| Data progress | 1 pass |
| Final train evaluation loss | 3.1588 |
| Final validation loss | 3.1882 |
| Final validation perplexity | 24.2448 |
| Lowest sampled validation loss | 3.1750 at step 17,750 |
| Hardware | One Hygon Z100SM DCU, 16 GiB |
| Model | 12 layers, 12 heads, embedding dimension 768, context 1,024 |
| Vocabulary | 50,304 model outputs, GPT-2 tokenizer |
| Batch | 24 sequences per micro-batch, 20 accumulation steps |
| Optimizer | AdamW, peak LR 6e-4, cosine decay, 2,000 warmup steps |
| Precision | FP16 with gradient scaling |

Each step loss is the token-weighted mean across all micro-batches in the update. Evaluation loss is estimated on separate random samples of the train and validation sets every 250 steps. The lowest sampled validation loss is not a full-validation-set measurement.

The dashed lines in the figure mark resumption from steps 8,400 and 16,250. Overwritten updates have been removed from the combined metrics. The zoomed panel clips individual fluctuations outside its vertical range.

## Files

- `results/metrics.jsonl` contains the full per-step metrics after merging resumption segments.
- The original console log is not present in the current remote results directory and is not included.
- `figures/scnet-loss-final.csv` contains the plotted loss values. The PNG and SVG contain the final figure.
- `dcu_trial/` contains the DCU training script, configuration, HIP kernels, tests and performance experiments from the run.
- `data/openwebtext/` contains preprocessing scripts. Dataset files and model checkpoints are not included.
- `model.py`, `sample.py` and `configurator.py` provide nanoGPT inference code.

Final and historical nanoGPT-format checkpoints are hosted separately on Hugging Face. They contain optimizer and other training state as well as model parameters.

## Training environment

The original run used the `gfx906` DCU environment and Hygon DTK 26.04. The Python code uses PyTorch's CUDA-compatible interface. The custom HIP softmax and cross-entropy kernels must be compiled on a compatible device with `dcu_trial/build_dcu_kernels.sh`. The original launch script expects tokenized data under `data/openwebtext/` and a root-level `configurator.py`. Paths and environment setup may need adaptation.

The effective run options included:

```bash
python -u dcu_trial/train_sequential.py dcu_trial/dcu_prefix.py \
  --out_dir=runs/owt-z100-b24 \
  --batch_size=24 --gradient_accumulation_steps=20 \
  --query_tile=256 --recompute_attention=True \
  --eval_iters=50 --rolling_interval=50
```

The first run used offline W&B. Later resumptions used JSONL metrics with W&B disabled. `dcu_trial/launch_owt_dcu.sh` describes the original launch environment and should be reviewed before use on another machine.

## Sampling

Place a trusted final checkpoint at `runs/owt-z100-b24/ckpt.pt`, install PyTorch and `tiktoken`, and run from the repository root:

```bash
python sample.py --out_dir=runs/owt-z100-b24 --device=cuda \
  --dtype=float16 --start="Once upon a time" \
  --num_samples=1 --max_new_tokens=100 --temperature=0.8 --top_k=50
```

`sample.py` uses `tiktoken.get_encoding("gpt2")`, which may need a network connection or a populated tokenizer cache. These checkpoints use nanoGPT's format and are not directly loadable with Hugging Face `AutoModel.from_pretrained()` without conversion. The model is an English base language model, not an instruction-tuned assistant.

## License and data

The code retains the MIT license of the upstream nanoGPT project. The license for the code does not automatically cover OpenWebText or model outputs. Review the dataset's and model's applicable terms separately.
