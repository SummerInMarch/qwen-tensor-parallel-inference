"""Qwen2.5 张量并行（Tensor Parallelism）改造模块：列并行/行并行线性层、GQA KV 切分与复制、通信计时。"""
from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_PROJ_ROOT = _Path(__file__).resolve().parents[2]
_SRC_DIR = _PROJ_ROOT / 'src' / 'tp_engine'
_EXP_ROOT_AUTO = _PROJ_ROOT.parent
for _p in (str(_SRC_DIR), str(_PROJ_ROOT), str(_EXP_ROOT_AUTO)):
    if _p not in _sys.path:
        _sys.path.insert(0, _p)

from dataclasses import dataclass
import gc
import time

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

from compat import parse_dtype


class CommProfiler:
    """轻量 AllReduce 通信计时器；关闭时零开销，开启时尽量不打断 GPU 流水线。"""

    def __init__(self, enabled: bool = False, device: torch.device | str | None = None) -> None:
        self.enabled = bool(enabled)
        self.device = torch.device(device) if device is not None else None
        self.allreduce_calls: int = 0
        self._cpu_total_ms: float = 0.0
        self._gpu_events: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []

    def reset(self) -> None:
        self.allreduce_calls = 0
        self._cpu_total_ms = 0.0
        self._gpu_events.clear()

    def run_all_reduce(self, tensor: torch.Tensor, group=None) -> None:
        if not self.enabled:
            dist.all_reduce(tensor, op=dist.ReduceOp.SUM, group=group)
            return

        self.allreduce_calls += 1
        if tensor.is_cuda:
            # 使用成对 CUDA/HIP Event 延迟收集耗时，避免在每层 forward 内 synchronize 打断执行
            start_ev = torch.cuda.Event(enable_timing=True)
            end_ev = torch.cuda.Event(enable_timing=True)
            start_ev.record()
            dist.all_reduce(tensor, op=dist.ReduceOp.SUM, group=group)
            end_ev.record()
            self._gpu_events.append((start_ev, end_ev))
        else:
            t0 = time.perf_counter()
            dist.all_reduce(tensor, op=dist.ReduceOp.SUM, group=group)
            self._cpu_total_ms += (time.perf_counter() - t0) * 1000.0

    def summary(self) -> dict[str, float | int]:
        total_ms = self._cpu_total_ms
        if self._gpu_events:
            torch.cuda.synchronize(self.device if self.device is not None else None)
            total_ms += sum(s.elapsed_time(e) for s, e in self._gpu_events)
            self._gpu_events.clear()
            self._cpu_total_ms = total_ms
        return {
            "allreduce_calls": self.allreduce_calls,
            "comm_ms": round(total_ms, 4),
        }


class ColumnParallelLinear(nn.Module):
    """列并行线性层：按输出维度（行切片）切分权重，无需输出通信。"""

    def __init__(self, weight: torch.Tensor, bias: torch.Tensor | None = None) -> None:
        super().__init__()
        self.out_features, self.in_features = weight.shape
        self.weight = nn.Parameter(weight.contiguous(), requires_grad=False)
        self.bias = (
            nn.Parameter(bias.contiguous(), requires_grad=False)
            if bias is not None
            else None
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight, self.bias)


class RowParallelLinear(nn.Module):
    """行并行线性层：按输入维度（列切片）切分权重，前向后执行 AllReduce(SUM) 再加 bias。"""

    def __init__(
        self,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        tp_size: int,
        group=None,
        comm_profiler: CommProfiler | None = None,
    ) -> None:
        super().__init__()
        self.out_features, self.in_features = weight.shape
        self.tp_size = int(tp_size)
        self.group = group
        self.comm_profiler = comm_profiler
        self.weight = nn.Parameter(weight.contiguous(), requires_grad=False)
        self.bias = (
            nn.Parameter(bias.contiguous(), requires_grad=False)
            if bias is not None
            else None
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 注意：必须先做 AllReduce 再加 bias，否则 bias 会被重复累加 tp_size 次
        out = F.linear(x, self.weight, None)
        if self.tp_size > 1:
            if self.comm_profiler is not None:
                self.comm_profiler.run_all_reduce(out, group=self.group)
            else:
                dist.all_reduce(out, op=dist.ReduceOp.SUM, group=self.group)
        if self.bias is not None:
            out = out + self.bias
        return out


@dataclass
class TPModelInfo:
    rank: int
    world_size: int
    local_q_heads: int
    local_kv_heads: int
    local_num_kv_groups: int
    kv_mode: str  # 'none' | 'shard' | 'replicate'
    comm_profiler: CommProfiler | None = None


def _slice_column_linear(linear: nn.Linear, start: int, end: int) -> ColumnParallelLinear:
    w_slice = linear.weight.data[start:end, :].clone()
    b_slice = linear.bias.data[start:end].clone() if linear.bias is not None else None
    return ColumnParallelLinear(w_slice, b_slice)


def _slice_row_linear(
    linear: nn.Linear,
    start: int,
    end: int,
    tp_size: int,
    group=None,
    comm_profiler: CommProfiler | None = None,
) -> RowParallelLinear:
    w_slice = linear.weight.data[:, start:end].clone()
    b_copy = linear.bias.data.clone() if linear.bias is not None else None
    return RowParallelLinear(w_slice, b_copy, tp_size=tp_size, group=group, comm_profiler=comm_profiler)


def apply_tensor_parallel(
    model: nn.Module,
    rank: int,
    world_size: int,
    group=None,
    comm_profiler: CommProfiler | None = None,
) -> TPModelInfo:
    """原地将 HuggingFace Qwen2ForCausalLM 替换为张量并行模块（Megatron-LM 风格，每层 2 次 AllReduce）。"""
    cfg = model.config
    if cfg.model_type != "qwen2":
        raise ValueError(f"仅支持 qwen2 模型结构，当前为 {cfg.model_type!r}")
    if world_size < 1 or not (0 <= rank < world_size):
        raise ValueError(f"非法 TP 配置: rank={rank}, world_size={world_size}")

    n_q = int(cfg.num_attention_heads)
    n_kv = int(cfg.num_key_value_heads)
    head_dim = getattr(cfg, "head_dim", cfg.hidden_size // n_q)
    inter_size = int(cfg.intermediate_size)

    if world_size == 1:
        info = TPModelInfo(
            rank=0,
            world_size=1,
            local_q_heads=n_q,
            local_kv_heads=n_kv,
            local_num_kv_groups=n_q // n_kv,
            kv_mode="none",
            comm_profiler=comm_profiler,
        )
        model._tp_info = info
        model._tp_local_kv_heads = n_kv
        return info

    if n_q % world_size != 0:
        raise ValueError(f"num_attention_heads ({n_q}) 必须能被 TP={world_size} 整除")
    if inter_size % world_size != 0:
        raise ValueError(f"intermediate_size ({inter_size}) 必须能被 TP={world_size} 整除")

    local_q_heads = n_q // world_size
    q_start = rank * local_q_heads * head_dim
    q_end = (rank + 1) * local_q_heads * head_dim

    # GQA 两种模式：
    # 1) KV 头数 >= TP 且可整除：直接切分 KV head，每组内 Q/KV 比例不变。
    # 2) TP > KV 头数且 TP 可被 KV 头数整除（如 1.5B 的 KV=2, TP=4）：
    #    每个 KV head 复制到 (TP // KV) 张卡上，每卡保留 1 个 KV head，
    #    并同步将 attn.num_key_value_groups 改写为 local_q_heads，确保 repeat_kv 对齐。
    if n_kv >= world_size and n_kv % world_size == 0:
        kv_mode = "shard"
        local_kv_heads = n_kv // world_size
        kv_start = rank * local_kv_heads * head_dim
        kv_end = (rank + 1) * local_kv_heads * head_dim
        local_num_kv_groups = n_q // n_kv
    elif world_size > n_kv and world_size % n_kv == 0:
        kv_mode = "replicate"
        local_kv_heads = 1
        kv_rank = rank // (world_size // n_kv)
        kv_start = kv_rank * head_dim
        kv_end = (kv_rank + 1) * head_dim
        local_num_kv_groups = local_q_heads
    else:
        raise ValueError(
            f"不支持的 GQA/TP 组合: num_key_value_heads={n_kv}, tp_size={world_size}"
        )

    local_inter = inter_size // world_size
    mlp_start = rank * local_inter
    mlp_end = (rank + 1) * local_inter

    for layer in model.model.layers:
        attn = layer.self_attn
        attn.q_proj = _slice_column_linear(attn.q_proj, q_start, q_end)
        attn.k_proj = _slice_column_linear(attn.k_proj, kv_start, kv_end)
        attn.v_proj = _slice_column_linear(attn.v_proj, kv_start, kv_end)
        attn.o_proj = _slice_row_linear(
            attn.o_proj, q_start, q_end, tp_size=world_size, group=group, comm_profiler=comm_profiler
        )
        attn.num_key_value_groups = local_num_kv_groups

        mlp = layer.mlp
        mlp.gate_proj = _slice_column_linear(mlp.gate_proj, mlp_start, mlp_end)
        mlp.up_proj = _slice_column_linear(mlp.up_proj, mlp_start, mlp_end)
        mlp.down_proj = _slice_row_linear(
            mlp.down_proj, mlp_start, mlp_end, tp_size=world_size, group=group, comm_profiler=comm_profiler
        )

    # embed_tokens 与 lm_head 保持全卡复制，避免词表并行带来的频繁 AllGather 与 padding 复杂度
    info = TPModelInfo(
        rank=rank,
        world_size=world_size,
        local_q_heads=local_q_heads,
        local_kv_heads=local_kv_heads,
        local_num_kv_groups=local_num_kv_groups,
        kv_mode=kv_mode,
        comm_profiler=comm_profiler,
    )
    model._tp_info = info
    model._tp_local_kv_heads = local_kv_heads
    gc.collect()
    return info


def load_tp_model(
    model_path: str,
    rank: int,
    world_size: int,
    device: str | torch.device,
    dtype: str | torch.dtype,
    group=None,
    comm_profiler: CommProfiler | None = None,
    stagger_load: bool = True,
) -> nn.Module:
    """在 CPU 侧加载并即时切分权重，再搬运到目标 rank 设备，避免多进程峰值主机内存爆炸。"""
    torch_dtype = parse_dtype(dtype)
    target_device = torch.device(device)

    def _load_and_shard() -> nn.Module:
        m = AutoModelForCausalLM.from_pretrained(
            model_path,
            dtype=torch_dtype,
            attn_implementation="sdpa",
            low_cpu_mem_usage=True,
        )
        apply_tensor_parallel(m, rank=rank, world_size=world_size, group=group, comm_profiler=comm_profiler)
        gc.collect()
        return m

    model = None
    if stagger_load and world_size > 1 and dist.is_initialized():
        # 逐 rank 交错加载并立刻释放多余分片，使 CPU RAM 峰值维持在约 1x 模型大小。
        # CPU 侧加载同步改用 gloo 组，避免默认 NCCL barrier 触发 initNCCLComm / 600s 死等超时。
        sync_group = group
        created_gloo = False
        if sync_group is None:
            try:
                if dist.get_backend() != "gloo":
                    sync_group = dist.new_group(backend="gloo")
                    created_gloo = True
            except Exception:
                sync_group = None
        try:
            for r in range(world_size):
                if rank == r:
                    model = _load_and_shard()
                dist.barrier(group=sync_group)
        finally:
            if created_gloo and sync_group is not None:
                try:
                    dist.destroy_process_group(sync_group)
                except Exception:
                    pass
    else:
        model = _load_and_shard()

    assert model is not None
    model = model.to(target_device).eval()
    return model
