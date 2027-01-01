# qwen-tensor-parallel-inference

[![CI](https://github.com/SummerInMarch/qwen-tensor-parallel-inference/actions/workflows/ci.yml/badge.svg)](https://github.com/SummerInMarch/qwen-tensor-parallel-inference/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

面向 Qwen2.5 的多卡 **Tensor Parallelism** 推理系统：支持按 GQA KV head 切分/复制、独立 CPU Gloo 交错权重加载屏障（规避大权重 NCCL barrier 超时）以及细粒度 `AllReduce` `CommProfiler` 剖析。

## 并行切分

```mermaid
flowchart LR
    X["Hidden States"] --> QKV["Col-Parallel Q/K/V (GQA KV shard / replicate)"]
    QKV --> Attn["Local Attention (TP=2: 4 KV, TP=4: 2 KV)"]
    Attn --> OProj["Row-Parallel O Proj"]
    OProj --> AR1["NCCL AllReduce"]
    AR1 --> MLP["Col Gate/Up -> SiLU*Mul -> Row Down"]
    MLP --> AR2["NCCL AllReduce"]
```

## RTX 4090 (48GB PCIe, 双 NUMA) 实测结果

| 模型 / 配置 | 拓扑 | Batch | 吞吐 (tok/s) | 通信占比 (`comm_ratio`) | 单卡峰值显存 (GiB) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Qwen2.5-14B BF16 · `TP=1` | 单卡 | 1 / 4 / 8 / 16 | 25.04 / 77.34 / 118.46 / 161.35 | — | — |
| Qwen2.5-14B BF16 · `TP=2` | 同 NUMA (`NODE`) | 1 / 4 / 8 / 16 | 19.08 / 65.48 / 107.08 / 163.02 | 22.7% / 20.9% / 21.7% / 17.5% | 15.8–18.5（活跃） |
| Qwen2.5-14B BF16 · `TP=2` | 跨 NUMA (`SYS`) | 1 / 4 / 8 / 16 | 19.85 / 66.69 / 108.86 / 164.06 | 22.9% / 28.3% / 32.9% / 21.4% | — |
| Qwen2.5-32B BF16 · `TP=2` | 同 NUMA (`NODE`) | 1 / 4 / 8 | 14.51 / 48.65 / 79.80 | 24.1% / 19.3% / 12.6% | 33.4 / 34.1 / 35.1 |
| Qwen2.5-32B BF16 · `TP=4` | 跨 NUMA (`mixed`) | 1 / 4 / 8 / 16 | 14.65 / 49.33 / 81.90 / 122.43 | 33.8% / 39.8% / 27.3% / 13.6% | 18.1 / 18.5 / 19.0 / 19.9 |

> 完整 CSV/JSON 见 [`results/4090_runs/`](results/4090_runs/)。

## 快速复现（CPU Gloo 正确性验证）

```bash
GLOO_SOCKET_IFNAME=lo torchrun --standalone --nproc_per_node=2 tests/test_tp.py --mode synthetic
GLOO_SOCKET_IFNAME=lo torchrun --standalone --nproc_per_node=4 tests/test_tp.py --mode synthetic
```

## 已知边界与结论

- **无 NVLink 负优化边界**：PCIe 4090 上 `14B TP=2` 在 `B=1/4/8` 均慢于 `TP=1`，主要瓶颈是 PCIe `AllReduce` 与同步开销本身。
- **容量驱动扩展**：`32B BF16` 单卡无法装下；`TP=4` 较 `TP=2` 在 `B=8` 下单卡活跃显存降 **45.9%**（`34.2 → 18.5 GiB`），得以扩至 `B=16` 并获得 **+53.4%** 吞吐（`79.8 → 122.4 tok/s`）。
- 本实验无 NVLink 机器对比，`TP=4` 均跨 NUMA（`mixed`），不能直接推广至 NVSwitch 集群。
