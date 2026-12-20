# Z100SM 性能对照

2026-12-13 测试使用同一张 16 GiB Z100SM、PyTorch 2.9.0、DTK 26.04、GPT-2 124M 和 OpenWebText。正式进程仍使用 BF16。优化版单独保存在远端项目的 `dcu_trial/`。运行过的性能测试和验证均已结束。

## 测试结果

测试每批 1 条，序列长度 1024，包含前向、交叉熵、反向和梯度累积，未计优化器、取数和评估。每组先预热 2 次，再测 5 次。独占测试用原型，最终实现把缩放移到 Q 上以降低 FP16 分数溢出风险。最终实现测试时正式进程同时占用同一张卡，因此只能在同列比较。

| 实现 | 独占原型 tokens/s | 同卡并行 tokens/s | 同卡测试峰值 GiB |
| --- | ---: | ---: | ---: |
| BF16 SDPA | 5117 | 2115 | 2.68 |
| FP16 SDPA | 8309 | 2721 | 2.68 |
| FP16 显式因果注意力 | 9472 | 3045 | 2.35 |

当前环境 SDPA 回退到数学实现。FP16 显式注意力在关闭局部 autocast 的范围内完成矩阵乘法、掩码和 softmax，模型权重和优化器状态保留 FP32。对同一批输入，BF16 和优化版 loss 分别为 10.981934 和 10.982491，第一层 QKV 权重梯度余弦相似度为 0.9999738。另用每批 1 条、累积 4 次完成两次 AdamW 更新，未触发溢出重试。还未验证 4 条 × 120 次的独占端到端速度或长期收敛。

## 复测

在项目根目录加载 DTK 并配置项目盘缓存。以下命令仅在设备空闲时使用。远端独立目录中的脚本从项目根目录读取数据和 configurator.py。

```bash
cd /path/to/nanoGPT
export HOME=/path/to/home TMPDIR="$PWD/.seq_tmp" XDG_CACHE_HOME="$PWD/.seq_tmp/cache"
export OMP_NUM_THREADS=1 WANDB_MODE=offline
source /opt/dtk/env.sh
python -u dcu_trial/bench_dcu.py --batch=4 --repeat=10 --memory-fraction=0.9
```

如需从正式 BF16 检查点分支，在确认已有完整检查点且原进程停止后使用独立输出目录。首次切换精度会新建 GradScaler，保留训练位置和优化器状态。若梯度非有限，降低缩放系数并重试原批次，最多重试 5 次。前向 loss 非有限时中止。

```bash
python -u dcu_trial/train_sequential.py dcu_trial/dcu_fp16.py \
  --init_from=resume --resume_path=runs/owt-sequential-b4/ckpt.pt \
  --out_dir=runs/owt-dcu-fp16
```

本地对应文件为 `bench_dcu.py`、`train_sequential.py`、`model.py` 和 `config/dcu_fp16.py`。本地 CPU 回归测试命令为 `python -m unittest test_sequential`。
