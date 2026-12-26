# WenhuoLM

> 文火慢训，从零炼丹。
>
> Build a language model from scratch, one token at a time.

一个用 **纯 NumPy 手搓** 的经典 decoder-only Transformer（GPT 风格），
在本机 CPU 上做字符级预训练。没有任何深度学习框架、没有 autograd：
前向传播、解析反向传播、AdamW、LayerNorm、GELU、因果多头注意力、
交叉熵全部用 ndarray 手写，目标是把大模型的基本架构吃透。

## 结构

```
wenhoulm/
├── config.py      # GPTConfig 超参数
├── tokenizer.py   # 字符级 tokenizer（存成 JSON，随 checkpoint 保存）
├── model.py       # GPT 前向 + 手写反向（核心）
├── optim.py       # AdamW + 梯度裁剪
├── data.py        # 语料读取、切分、随机 batch 采样
├── train.py       # 预训练入口 + checkpoint 读写
└── sample.py      # 从 checkpoint 采样
tests/
├── test_gradcheck.py  # 有限差分梯度校验（所有参数张量）
└── test_model.py      # tokenizer / 前向 / 单步下降冒烟测试
data/
└── sample.txt     # 迷你示例语料（仅用于冒烟测试）
```

模型就是一个标准 GPT：

```
tokens → wte + wpe → [LN → 因果多头自注意力 → 残差 → LN → MLP(GELU) → 残差] × N
        → 最终 LN → lm_head（与 wte 权重共享）→ logits
```

默认配置（教学级，约 21 万参数）：
`d_model=64, n_layers=4, n_heads=4, d_ff=256, block_size=128`，
训练用 AdamW（warmup + cosine 学习率）+ 梯度裁剪，随机初始化。

## 快速开始

环境：Python 3 + NumPy（无需 torch）。

准备语料（任意 UTF-8 纯文本，字符级建模）：

```bash
cp /path/to/your/corpus.txt data/corpus.txt
```

训练：

```bash
python3 -m wenhoulm.train --data data/corpus.txt --steps 2000 \
    --batch-size 32 --block-size 128 \
    --d-model 64 --n-layers 4 --n-heads 4 --d-ff 256 \
    --lr 3e-3 --out-dir checkpoints
```

采样：

```bash
python3 -m wenhoulm.sample --ckpt checkpoints/ckpt.npz \
    --prompt "the lantern " --tokens 200 --temperature 0.8 --top-k 20
```

自检（不依赖语料）：

```bash
python3 tests/test_gradcheck.py   # 解析梯度 vs 数值梯度
python3 tests/test_model.py
```

用自带的迷你语料冒烟（M2 CPU 约 80 秒）：

```bash
python3 -m wenhoulm.train --data data/sample.txt --steps 300 \
    --eval-interval 100 --out-dir /tmp/wenhuo_ckpt
```

## 学习路线 / 可继续扩展

- [ ] dropout、权重初始化细节（GPT-2 scaled init）
- [ ] BPE / byte-level tokenizer
- [ ] 更完整的训练脚本：梯度累积、断点续训、学习率调度曲线
- [ ] 实验记录：参数量 / 上下文长度 / 层数 对 loss 的影响
- [ ] 推理加速 / KV cache

## 依赖

- Python 3.9+
- NumPy
