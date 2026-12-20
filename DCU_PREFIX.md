# Z100SM 第二轮优化记录

## 追加实验：反向传播时重算注意力概率

在本机型的 PyTorch 2.9 环境中，强制选择 Flash Attention 或 Efficient Attention 对 FP16 和 BF16 都返回无可用内核。实际 BF16 训练回退到数学实现，保留 FP32 注意力矩阵。可对照 [PyTorch 2.9 SDPA 说明](https://docs.pytorch.org/docs/2.9/generated/torch.nn.functional.scaled_dot_product_attention.html)。

下表按每层前向结束时反向传播需要保存的矩阵统计。共享底层存储的张量只计一次。12 层列按单层乘以 12，不包括 Q/K/V、残差、MLP、词表、梯度、优化器和临时空间。

| 每批条数 | BF16 数学实现，12 层 | FP16 分块，12 层 | FP16 分块并重算，12 层 |
|---|---:|---:|---:|
| 4 | 2.25 GiB | 864 MiB | 0 |
| 8 | 4.50 GiB | 1,728 MiB | 0 |

重算时保存 Q/K/V，在反向阶段按查询块再次计算概率。仍会生成临时分块矩阵，与 [FlashAttention](https://arxiv.org/abs/2205.14135) 的片上分块融合不同。该选项只改变激活保存策略。

- 每批 4 条，在已经使用 FP16 分块和融合交叉熵的基础上开启重算。124M 模型包含已有梯度的前反向峰值从 4,231 MiB 降至 3,367 MiB。相同样本 loss 和全部梯度一致。共享卡 6 轮计时中位数为 726.7 和 690.7 ms，波动明显，无法确认稳定加速。测试未包含 AdamW 状态。
- 每批 6 条，2 个微批次和首次 AdamW 更新通过，峰值 4,404 MiB。后续训练需计入 AdamW 常驻状态。每批 8 条只测过单层，整模型容量和吞吐仍需独占验证。
- 在独立配置 `dcu_prefix.py` 后追加 `--recompute_attention=True` 启用。每步保持 491,520 个目标时，候选组合有 6×80、8×60、12×40。比较不同组合时应在初始化优化器后再取多步平均吞吐。

原始数据在 [注意力显存测试](dcu_results/attn_mem.log) 和 [每批六条的更新测试](dcu_results/mem_b6.log)。在项目根目录用下文的环境配置执行 `python dcu_trial/bench_attention_memory.py`。卡空闲时可用 `python dcu_trial/bench_microbatch.py --batch=8 --steps=3 --fraction=0.85` 测试优化器状态常驻后的显存。此脚本每步只累积两次，用于测试容量。

## 前一轮分块与融合结果

2026-12-14。单卡、GPT-2 124M、上下文 1024，保持原始 OpenWebText 顺序和模型结构。远端正式任务继续使用 BF16。本次只测试 `dcu_trial/`，过程与正式进程共享同一张卡，因此适合比较交替运行的相对值，不能直接预测独占速度。

## 结论

上一版对照组使用 FP16 和融合因果 softmax。新增组合使用相同精度，增加 512 行分块和融合词表交叉熵。两者均使用 FP32 参数。

| 测试 | 上一版 | 新组合 | 解读 |
|---|---:|---:|---|
| 每批 1 条，完整前反向中位数 | 302.09 ms | 312.37 ms | 三轮吞吐比为 1.016、0.998、0.967，未稳定改善 |
| 每批 2 条，完整前反向中位数 | 495.97 ms | 461.95 ms | 交替 6 组，吞吐提升 7.36% |
| 每批 4 条，2 次累积和 1 次 AdamW | 未完成同条件对照 | 峰值分配 4.13 GiB | 验证可运行，优化器状态在该步末尾才创建 |

[完整测试记录](dcu_results/combined3.log)中，首条样本 loss 从 10.982491 变为 10.982402，所有参数梯度相对 L2 差为 0.0644%。4 条样本两批的 loss 分别为 10.979606 和 10.965179，裁剪前梯度范数 14.71，缩放系数保持 1024。没有进行独占的每批 4 条、累积 120 次的完整测速，也未检验长期稳定性。暂不据此改变正式训练的耗时估算。

## 取得了什么收益

- [分块注意力](dcu_results/prefix.log)将 1024 个查询分成两半。前 512 行只读取前 512 个键，后 512 行读取全部键，保持原因果可见范围。两次注意力矩阵乘法的元素对数减少 25%。反向从最后一块开始，累加共享前缀的 K、V 梯度。每批 4 条，单独注意力前反向中位数从 15.44 ms 降至 13.19 ms，K、V 梯度相对 L2 差均小于 0.016%。256 行分块进一步减少计算量，但启动次数增加，中位数 15.36 ms。
- [融合交叉熵](dcu_results/ce.log)按行直接读取 50,304 类 FP16 logits，用 FP32 计算最大值和指数和。反向根据保存的两个统计量重算概率，支持忽略标签 -1。每批 4 条，含 logits 的交叉熵独立测试峰值从 2.69 GiB 降至 0.77 GiB，前反向中位耗时从 32.58 ms 降至 21.27 ms。该节省量不能直接从整步显存中扣除。
- [权重布局](dcu_results/layout.log)在 MLP 升维上有约 10% 吞吐增益，其余投影没有一致改善。保留原布局。PyTorch 自动调优在单个形状上耗时过长且影响正式进程，已停止调优测试，未加载其结果。

## 复测

建议在卡空闲时执行。远端配置文件放在 `dcu_trial/dcu_prefix.py`，本地对应 `config/dcu_prefix.py`。构建脚本会生成两个与 gfx906 绑定的共享库，旧版的 causal_softmax.so 不支持矩形分块，需要与 Python 封装一起更新。

```bash
cd /path/to/nanoGPT
export HOME=/path/to/home TMPDIR="$PWD/.seq_tmp" XDG_CACHE_HOME="$PWD/.seq_tmp/cache"
export OMP_NUM_THREADS=1 WANDB_MODE=offline
source /opt/dtk/env.sh
bash dcu_trial/build_dcu_kernels.sh
python -u dcu_trial/bench_layout.py
python -u dcu_trial/bench_prefix.py
python -u dcu_trial/bench_ce.py
python -u dcu_trial/bench_combined.py
```

实验配置使用 `--fused_causal_softmax=True --fused_vocab_loss=True --query_tile=512`。只支持零 dropout、1024 上下文、50,304 类、FP16、单卡 gfx906 和一阶梯度。将 `query_tile` 设为 0 切回完整矩阵，关闭 `fused_vocab_loss` 可单独恢复 PyTorch 交叉熵。正式 BF16 训练未开启这些开关。
