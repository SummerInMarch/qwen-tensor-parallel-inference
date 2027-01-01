# 项目 4：多卡 Tensor Parallelism 推理引擎（Qwen2.5 TP=1/2/4/8）

独立于单卡项目 1 的多卡 SPMD 张量并行推理引擎与压测套件，支持本地 CPU/Gloo 多进程数值对齐与多卡 GPU（NCCL/RCCL）扩展性压测。

## 目录结构

```text
04_多卡TensorParallel推理/
├── src/tp_engine/     # 核心包（tp_qwen2.py / tp_engine.py）
├── tests/             # test_tp.py（torchrun + gloo 正确性验证）
├── benchmarks/        # benchmark_tp.py
├── scripts/           # run_mi300x_tp.sh
├── configs/           # mi300x_32b_tp.yaml
└── results/           # 冒烟与实测 JSON/CSV
```

## 运行

```bash
# 本地 CPU/Gloo 冒烟验证
torchrun --standalone --nproc_per_node=2 tests/test_tp.py

# 多卡压测（由调度器或脚本直接调用）
bash scripts/run_mi300x_tp.sh
```
