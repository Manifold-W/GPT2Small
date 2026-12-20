import json
import os
import torch
from transformers import GPT2TokenizerFast
from model import GPT, GPTConfig

base = "runs/owt-z100-b24"
cache = ".seq_tmp/data-gym-cache"
tokenizer = GPT2TokenizerFast(
    vocab_file=os.path.join(cache, "6c7ea1a7e38e3a7f062df639a5b80947f075ffe6"),
    merges_file=os.path.join(cache, "6d1cbeee0f20b3d9449abfede4726ed8212e3aee"),
)
prompts = ["Once upon a time, in a small village,", "The scientists discovered that"]
stages = [("2500", "ckpt_002500.pt"), ("10000", "ckpt_010000.pt"), ("18383", "ckpt.pt")]
for label, filename in stages:
    checkpoint = torch.load(os.path.join(base, filename), map_location="cpu", weights_only=True)
    model = GPT(GPTConfig(**checkpoint["model_args"]))
    model.load_state_dict(checkpoint["model"])
    del checkpoint
    model.eval().to("cuda")
    for prompt in prompts:
        torch.manual_seed(1337)
        tokens = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long, device="cuda")
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
            output = model.generate(tokens, max_new_tokens=80, temperature=0.8, top_k=50)
        print(json.dumps({"step": label, "prompt": prompt, "text": tokenizer.decode(output[0].tolist())}, ensure_ascii=False), flush=True)
    del model
    torch.cuda.empty_cache()
