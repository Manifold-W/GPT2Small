# Optional Z100SM profile. Use with bash run_sequential_dcu.sh config/dcu_fp16.py
out_dir = 'runs/owt-dcu-fp16'
wandb_run_name = 'gpt2-124M-dcu-fp16'
dtype = 'float16'
dcu_fp16 = True
batch_size = 4
gradient_accumulation_steps = 120
eval_iters = 300
