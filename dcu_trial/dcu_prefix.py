# Experimental gfx906 preset. Requires causal_softmax.so and libdcu_ce.so.
out_dir = 'runs/owt-dcu-prefix'
wandb_run_name = 'gpt2-124M-dcu-prefix'
dtype = 'float16'
dcu_fp16 = True
fused_causal_softmax = True
fused_vocab_loss = True
query_tile = 512
batch_size = 4
gradient_accumulation_steps = 120
eval_iters = 300
