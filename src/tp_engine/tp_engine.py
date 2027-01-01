"""多卡张量并行（TP）推理引擎封装：SPMD 连续批处理、Chunked Prefill 与单请求 GraphRunner。"""
from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_PROJ_ROOT = _Path(__file__).resolve().parents[2]
_SRC_DIR = _PROJ_ROOT / 'src' / 'tp_engine'
_EXP_ROOT_AUTO = _PROJ_ROOT.parent
for _p in (str(_SRC_DIR), str(_PROJ_ROOT), str(_EXP_ROOT_AUTO)):
    if _p not in _sys.path:
        _sys.path.insert(0, _p)

from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
import sys
import time
from types import SimpleNamespace
import uuid

import torch
import torch.distributed as dist
import torch.nn.functional as F
from transformers import AttentionInterface

_THIS_DIR = Path(__file__).resolve().parents[2]
_EXP_ROOT = Path(__file__).resolve().parents[3]
for _p in (str(_THIS_DIR), str(_EXP_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from compat import build_dynamic_cache, get_output_cache, iter_cache_kv, model_cache_kwarg


@dataclass
class TPRequest:
    input_ids: list[int]
    max_new_tokens: int
    eos_ids: tuple[int, ...]
    id: str = field(default_factory=lambda: uuid.uuid4().hex)
    arrived: float = field(default_factory=time.perf_counter)
    started: float | None = None
    ended: float | None = None
    tokens: list[int] = field(default_factory=list)
    times: list[float] = field(default_factory=list)
    cache: list = field(default_factory=list, repr=False)
    reason: str | None = None
    error: str | None = None
    cancelled: bool = False
    prefill_pos: int = 0

    def result(self):
        return dict(
            id=self.id,
            token_ids=self.tokens,
            finish_reason=self.reason,
            error=self.error,
            input_tokens=len(self.input_ids),
            ttft_ms=1000.0 * (self.times[0] - self.arrived) if self.times else None,
            latency_ms=1000.0 * (self.ended - self.arrived) if self.ended else None,
            queue_ms=1000.0 * (self.started - self.arrived) if self.started else None,
            token_intervals_ms=[1000.0 * (b - a) for a, b in zip(self.times, self.times[1:])],
        )


class TPEngine:
    """SPMD 多卡张量并行推理引擎；所有 rank 同步执行相同的调度与前向控制流。"""

    def __init__(
        self,
        model,
        tokenizer=None,
        *,
        policy: str = "continuous",
        max_batch: int = 4,
        max_queue: int = 64,
        cache_mb: int = 256,
        max_input: int = 512,
        max_output: int = 128,
        chunk_size: int | None = None,
        tp_rank: int = 0,
        tp_size: int = 1,
        tp_group=None,
    ) -> None:
        if policy not in ("serial", "static", "continuous"):
            raise ValueError("未知调度策略")
        if min(max_batch, max_queue, cache_mb, max_input, max_output) <= 0:
            raise ValueError("容量必须为正数")
        if chunk_size == 0:
            chunk_size = None
        if chunk_size is not None and (type(chunk_size) is not int or chunk_size <= 0):
            raise ValueError("chunk_size 必须为正整数或 None")
        if model.config.model_type != "qwen2" or getattr(model.config, "use_sliding_window", False):
            raise ValueError("仅支持 Qwen2 全注意力结构")

        self.model = model.eval()
        self.tokenizer = tokenizer
        self.device = next(model.parameters()).device
        self.policy = policy
        self.max_batch = 1 if policy == "serial" else max_batch
        self.max_queue = max_queue
        self.max_input = max_input
        self.max_output = max_output
        self.chunk_size = chunk_size
        self.tp_rank = int(tp_rank)
        self.tp_size = int(tp_size)
        self.tp_group = tp_group
        self.budget = cache_mb * 1024 ** 2

        c = model.config
        self._param_dtype = next(model.parameters()).dtype
        self._head_dim = getattr(c, "head_dim", c.hidden_size // c.num_attention_heads)
        self._cache_kwarg = model_cache_kwarg(model)
        # 关键修复：使用单卡实际保留的 KV head 数，而非全局 config.num_key_value_heads
        self.local_kv_heads = int(getattr(model, "_tp_local_kv_heads", c.num_key_value_heads))
        self.kv_bytes = (
            2
            * c.num_hidden_layers
            * self.local_kv_heads
            * self._head_dim
            * self._param_dtype.itemsize
        )
        self.waiting: deque[TPRequest] = deque()
        self.active: list[TPRequest] = []
        self.events: list[dict] = []
        self.event_count = 0
        self.peak_cache_bytes = 0

    def sync(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def submit(self, ids: list[int], count: int, eos_ids=None, arrived: float | None = None) -> TPRequest:
        if type(count) is not int or not 1 <= count <= self.max_output:
            raise ValueError(f"max_new_tokens 必须在1到{self.max_output}之间")
        if not ids or len(ids) > self.max_input or any(
            type(x) is not int or not 0 <= x < self.model.config.vocab_size for x in ids
        ):
            raise ValueError("输入 token 为空、过长或 ID 非法")
        if len(ids) + count - 1 > self.model.config.max_position_embeddings:
            raise ValueError("超出模型上下文限制")
        if 3 * self.kv_bytes * (len(ids) + count) > self.budget:
            raise ValueError("单个请求超过 KV 工作预算")
        if len(self.waiting) >= self.max_queue:
            raise OverflowError("等待队列已满")

        eos = self.model.generation_config.eos_token_id if eos_ids is None else eos_ids
        eos = () if eos is None else ((eos,) if isinstance(eos, int) else tuple(eos))
        r = TPRequest(list(ids), count, eos)
        if arrived is not None:
            r.arrived = arrived
        self.waiting.append(r)
        return r

    def event(self, phase: str, requests: list[TPRequest], **extra) -> None:
        self.event_count += 1
        row = dict(phase=phase, ids=[r.id for r in requests], batch=len(requests))
        row.update(extra)
        self.events.append(row)
        if len(self.events) > 1000:
            del self.events[:500]

    def finish(self, r: TPRequest, reason: str, error: str | None = None) -> None:
        r.reason, r.error, r.ended = reason, error, time.perf_counter()
        r.cache.clear()

    def abort_all(self, error: str = "引擎关闭") -> None:
        for r in list(self.waiting) + self.active:
            self.finish(r, "error", error)
        self.waiting.clear()
        self.active.clear()

    def fits(self, requests: list[TPRequest]) -> bool:
        length = max(len(r.input_ids) + r.max_new_tokens for r in requests)
        return 3 * self.kv_bytes * length * len(requests) <= self.budget

    def select_token(self, r: TPRequest, token: int) -> None:
        r.tokens.append(token)
        r.times.append(time.perf_counter())
        if token in r.eos_ids:
            self.finish(r, "eos")
        elif len(r.tokens) >= r.max_new_tokens:
            self.finish(r, "length")

    def _broadcast_chosen(self, logits_last: torch.Tensor) -> list[int]:
        """由 rank 0 广播本轮贪心 token ID，防止 FP16/BF16 AllReduce 浮点结合律差异引发跨卡分叉。"""
        chosen_t = logits_last.argmax(-1).to(dtype=torch.long, device=self.device).contiguous()
        if self.tp_size > 1:
            dist.broadcast(chosen_t, src=0, group=self.tp_group)
        return chosen_t.tolist()

    @torch.inference_mode()
    def forward(self, requests: list[TPRequest], prefill: bool) -> None:
        sequences = [r.input_ids if prefill else [r.tokens[-1]] for r in requests]
        old_lengths = [0 if prefill else r.cache[0][0].shape[-2] for r in requests]
        width = max(map(len, sequences))
        past_width = max(old_lengths)
        ids = torch.zeros((len(requests), width), dtype=torch.long, device=self.device)
        mask = torch.zeros((len(requests), past_width + width), dtype=torch.long, device=self.device)
        positions = torch.zeros_like(ids)
        for i, (seq, old) in enumerate(zip(sequences, old_lengths)):
            ids[i, -len(seq):] = torch.tensor(seq, device=self.device)
            mask[i, past_width - old : past_width] = 1
            mask[i, -len(seq):] = 1
            positions[i, -len(seq):] = torch.arange(old, old + len(seq), device=self.device)
        cache = None
        if not prefill:
            packed = []
            for layer in range(self.model.config.num_hidden_layers):
                packed.append(
                    tuple(
                        torch.cat(
                            [F.pad(r.cache[layer][kv], (0, 0, past_width - old, 0)) for r, old in zip(requests, old_lengths)],
                            dim=0,
                        )
                        for kv in (0, 1)
                    )
                )
            cache = build_dynamic_cache(packed)
        out = self.model(
            input_ids=ids,
            attention_mask=mask,
            position_ids=positions,
            **{self._cache_kwarg: cache},
            use_cache=True,
            logits_to_keep=1,
        )
        chosen = self._broadcast_chosen(out.logits[:, -1])
        kv_layers = list(iter_cache_kv(get_output_cache(out)))
        for i, (r, seq, old, token) in enumerate(zip(requests, sequences, old_lengths, chosen)):
            length = old + len(seq)
            r.cache = [(k[i : i + 1, :, -length:, :].clone(), v[i : i + 1, :, -length:, :].clone()) for k, v in kv_layers]
            if prefill:
                r.prefill_pos = len(r.input_ids)
            self.select_token(r, token)
        self.event("prefill" if prefill else "decode", requests)

    @torch.inference_mode()
    def _forward_prefill_chunks(self, requests: list[TPRequest], chunks: list[list[int]]) -> None:
        old_lengths = [r.prefill_pos for r in requests]
        width = max(len(seq) for seq in chunks)
        past_width = max(old_lengths)
        ids = torch.zeros((len(requests), width), dtype=torch.long, device=self.device)
        mask = torch.zeros((len(requests), past_width + width), dtype=torch.long, device=self.device)
        positions = torch.zeros_like(ids)
        for i, (seq, old) in enumerate(zip(chunks, old_lengths)):
            ids[i, -len(seq):] = torch.tensor(seq, device=self.device)
            if old > 0:
                mask[i, past_width - old : past_width] = 1
            mask[i, -len(seq):] = 1
            positions[i, -len(seq):] = torch.arange(old, old + len(seq), device=self.device)
        cache = None
        if past_width > 0:
            # 关键修复：零填充历史 KV 张量使用 self.local_kv_heads，匹配单卡切分/复制后的 KV 维度
            n_kv = self.local_kv_heads
            packed = []
            for layer in range(self.model.config.num_hidden_layers):
                ks, vs = [], []
                for r, old in zip(requests, old_lengths):
                    if old > 0:
                        ks.append(F.pad(r.cache[layer][0], (0, 0, past_width - old, 0)))
                        vs.append(F.pad(r.cache[layer][1], (0, 0, past_width - old, 0)))
                    else:
                        ks.append(torch.zeros((1, n_kv, past_width, self._head_dim), dtype=self._param_dtype, device=self.device))
                        vs.append(torch.zeros((1, n_kv, past_width, self._head_dim), dtype=self._param_dtype, device=self.device))
                packed.append((torch.cat(ks, dim=0), torch.cat(vs, dim=0)))
            cache = build_dynamic_cache(packed)
        out = self.model(
            input_ids=ids,
            attention_mask=mask,
            position_ids=positions,
            **{self._cache_kwarg: cache},
            use_cache=True,
            logits_to_keep=1,
        )
        chosen = self._broadcast_chosen(out.logits[:, -1])
        kv_layers = list(iter_cache_kv(get_output_cache(out)))
        for i, (r, seq, old, token) in enumerate(zip(requests, chunks, old_lengths, chosen)):
            L = len(seq)
            extracted = []
            for k, v in kv_layers:
                if old == 0:
                    ek = k[i : i + 1, :, -L:, :].clone()
                    ev = v[i : i + 1, :, -L:, :].clone()
                elif L == width:
                    ek = k[i : i + 1, :, -(old + L) :, :].clone()
                    ev = v[i : i + 1, :, -(old + L) :, :].clone()
                else:
                    ek = torch.cat([k[i : i + 1, :, past_width - old : past_width, :], k[i : i + 1, :, -L:, :]], dim=2).clone()
                    ev = torch.cat([v[i : i + 1, :, past_width - old : past_width, :], v[i : i + 1, :, -L:, :]], dim=2).clone()
                extracted.append((ek, ev))
            r.cache = extracted
            r.prefill_pos = old + L
            if r.prefill_pos == len(r.input_ids):
                self.select_token(r, token)
        self.event("prefill_chunk", requests, chunk_tokens=sum(len(c) for c in chunks))

    def tick(self) -> None:
        for r in self.active:
            if r.cancelled:
                self.finish(r, "cancelled")
        self.active = [r for r in self.active if r.reason is None]

        if self.chunk_size is None:
            old = list(self.active)
            admitted = []
            if self.policy == "continuous" or not self.active:
                while self.waiting and len(self.active) + len(admitted) < self.max_batch:
                    r = self.waiting[0]
                    if r.cancelled:
                        self.waiting.popleft()
                        self.finish(r, "cancelled")
                        continue
                    if not self.fits(self.active + admitted + [r]):
                        break
                    self.waiting.popleft()
                    r.started = time.perf_counter()
                    admitted.append(r)
            try:
                if admitted:
                    self.forward(admitted, True)
                if old:
                    self.forward(old, False)
                self.active.extend(admitted)
                self.active = [r for r in self.active if r.reason is None]
                used = sum(t.numel() * t.element_size() for r in self.active for pair in r.cache for t in pair)
                self.peak_cache_bytes = max(self.peak_cache_bytes, used)
            except Exception as exc:
                self.active.extend(admitted)
                self.abort_all(f"{type(exc).__name__}: {exc}")
                raise
            return

        existing_prefill = [r for r in self.active if r.prefill_pos < len(r.input_ids)]
        decode_reqs = [r for r in self.active if r.prefill_pos >= len(r.input_ids)]
        admitted = []
        if self.policy == "continuous" or not self.active:
            while self.waiting and len(self.active) + len(admitted) < self.max_batch:
                r = self.waiting[0]
                if r.cancelled:
                    self.waiting.popleft()
                    self.finish(r, "cancelled")
                    continue
                if not self.fits(self.active + admitted + [r]):
                    break
                self.waiting.popleft()
                r.started = time.perf_counter()
                admitted.append(r)

        prefill_queue = existing_prefill + admitted
        remaining = self.chunk_size
        chunk_reqs, chunk_slices = [], []
        for r in prefill_queue:
            need = len(r.input_ids) - r.prefill_pos
            take = min(need, remaining)
            if take <= 0:
                break
            chunk_reqs.append(r)
            chunk_slices.append(r.input_ids[r.prefill_pos : r.prefill_pos + take])
            remaining -= take
            if remaining <= 0:
                break

        try:
            if chunk_reqs:
                self._forward_prefill_chunks(chunk_reqs, chunk_slices)
            if decode_reqs:
                self.forward(decode_reqs, False)
            self.active.extend(admitted)
            self.active = [r for r in self.active if r.reason is None]
            used = sum(t.numel() * t.element_size() for r in self.active for pair in r.cache for t in pair)
            self.peak_cache_bytes = max(self.peak_cache_bytes, used)
        except Exception as exc:
            self.active.extend(admitted)
            self.abort_all(f"{type(exc).__name__}: {exc}")
            raise


def replay_workload(engine: TPEngine, workload: list[dict]) -> tuple[float, list[TPRequest]]:
    """多卡一致的负载回放：仅由 rank 0 判断到达时间并广播本轮到达数，消除交错到达引起的 AllReduce 死锁。"""
    jobs: list[TPRequest] = []
    engine.sync()
    if engine.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(engine.device)
    if engine.tp_size > 1:
        dist.barrier(group=engine.tp_group)

    start = time.perf_counter()
    cursor = 0
    arrive_buf = torch.zeros(1, dtype=torch.long, device=engine.device)

    while cursor < len(workload) or engine.waiting or engine.active:
        n_arrive = 0
        if cursor < len(workload):
            if engine.tp_rank == 0:
                now = time.perf_counter() - start
                while cursor + n_arrive < len(workload) and workload[cursor + n_arrive]["arrival_s"] <= now:
                    n_arrive += 1
                if n_arrive == 0 and not engine.waiting and not engine.active:
                    sleep_s = min(0.001, max(0.0, workload[cursor]["arrival_s"] - now))
                    if sleep_s > 0:
                        time.sleep(sleep_s)
                    now = time.perf_counter() - start
                    while cursor + n_arrive < len(workload) and workload[cursor + n_arrive]["arrival_s"] <= now:
                        n_arrive += 1
            if engine.tp_size > 1:
                arrive_buf[0] = n_arrive
                dist.broadcast(arrive_buf, src=0, group=engine.tp_group)
                n_arrive = int(arrive_buf.item())

        for _ in range(n_arrive):
            w = workload[cursor]
            jobs.append(
                engine.submit(w["ids"], w["max_new_tokens"], eos_ids=(), arrived=start + w["arrival_s"])
            )
            cursor += 1

        if engine.waiting or engine.active:
            engine.tick()

    engine.sync()
    elapsed = time.perf_counter() - start
    return elapsed, jobs


class TPGraphKV:
    """单请求固定地址 KV 存储，支持 TP 切分与复制后的 local_kv_heads。"""

    def __init__(self, model, capacity: int, positions: torch.Tensor) -> None:
        p = next(model.parameters())
        c = model.config
        local_kv = int(getattr(model, "_tp_local_kv_heads", c.num_key_value_heads))
        head_dim = getattr(c, "head_dim", c.hidden_size // c.num_attention_heads)
        shape = (1, local_kv, capacity, head_dim)
        self.positions = positions
        self.layers = [
            SimpleNamespace(
                keys=torch.zeros(shape, device=p.device, dtype=p.dtype),
                values=torch.zeros(shape, device=p.device, dtype=p.dtype),
            )
            for _ in range(c.num_hidden_layers)
        ]

    def update(self, key_states, value_states, layer_idx, **kwargs):
        layer = self.layers[layer_idx]
        layer.keys.index_copy_(2, self.positions.flatten(), key_states)
        layer.values.index_copy_(2, self.positions.flatten(), value_states)
        return layer.keys, layer.values

    def get_seq_length(self):
        return self.positions[0, 0]


class TPGraphRunner:
    """多卡单请求 Eager / CUDA(HIP) Graph Runner，同步 EOS 与近阈值回退状态。"""

    def __init__(
        self,
        model,
        capacity: int = 2048,
        max_output: int = 128,
        use_graph: bool = True,
        tp_rank: int = 0,
        tp_size: int = 1,
        tp_group=None,
    ) -> None:
        if (
            model.training
            or model.config.model_type != "qwen2"
            or getattr(model.config, "use_sliding_window", False)
            or not 2 <= capacity <= model.config.max_position_embeddings
            or not 1 <= max_output <= capacity
        ):
            raise ValueError("Unsupported TP graph model/configuration")

        self.model = model
        self.capacity = capacity
        self.max_output = max_output
        self.use_graph = bool(use_graph)
        self.tp_rank = int(tp_rank)
        self.tp_size = int(tp_size)
        self.tp_group = tp_group
        self.device = next(model.parameters()).device
        if self.device.type != "cuda":
            raise ValueError("TPGraphRunner requires CUDA/ROCm GPU device")

        self._cache_kwarg = model_cache_kwarg(model)
        self.positions = torch.ones((1, 1), device=self.device, dtype=torch.long)
        self.valid_length = torch.ones((), device=self.device, dtype=torch.long)
        self.cache = TPGraphKV(model, capacity, self.positions)
        self.input_ids = torch.zeros(1, 1, device=self.device, dtype=torch.long)
        self.output_ids = torch.zeros(max(max_output, 8), device=self.device, dtype=torch.long)
        self.output_index = torch.zeros(1, device=self.device, dtype=torch.long)
        self.uncertain = torch.zeros((), device=self.device, dtype=torch.bool)
        self.margin_guard = 0.125
        self.key_positions = torch.arange(capacity, device=self.device).view(1, 1, 1, -1)
        self.identifier = f"p4_tp_graph_{id(self)}"
        AttentionInterface.register(self.identifier, self._attention)
        self.graph = None
        self.capture_ms = None
        self._ready = False
        self.closed = False

    def _attention(self, module, query, key, value, attention_mask, dropout=0.0, scaling=None, **kwargs):
        if query.shape[2] != 1 or attention_mask is not None or dropout or module.training:
            raise ValueError("Captured path requires one unmasked full-attention decode token")
        mask = self.key_positions < self.valid_length
        packed = query.reshape(query.shape[0], key.shape[1], query.shape[1] // key.shape[1], query.shape[-1])
        output = F.scaled_dot_product_attention(
            packed, key, value, attn_mask=mask, is_causal=False, scale=scaling
        ).reshape_as(query)
        return output.transpose(1, 2).contiguous(), None

    def _step(self) -> None:
        self.valid_length.copy_(self.positions[0, 0])
        self.valid_length.add_(1)
        result = self.model(
            input_ids=self.input_ids,
            use_cache=True,
            position_ids=self.positions,
            attention_mask={"full_attention": None},
            logits_to_keep=1,
            **{self._cache_kwarg: self.cache},
        )
        top = result.logits[:, -1].topk(2, dim=-1)
        token = top.indices[:, :1].contiguous()
        if self.tp_size > 1:
            dist.broadcast(token, src=0, group=self.tp_group)
        self.uncertain.logical_or_((top.values[:, 0] - top.values[:, 1] < self.margin_guard).any())
        self.output_ids.index_copy_(0, self.output_index, token.flatten())
        self.input_ids.copy_(token)
        self.output_index.add_(1)
        self.positions.add_(1)

    @torch.inference_mode()
    def capture(self) -> None:
        if self.closed:
            raise RuntimeError("Runner already closed")
        start = time.perf_counter()
        self.model.set_attn_implementation(self.identifier)
        if not self.use_graph:
            for _ in range(3):
                self.positions.fill_(1)
                self.output_index.zero_()
                self._step()
            torch.cuda.synchronize(self.device)
            self.positions.zero_()
            self.valid_length.zero_()
            self.output_index.zero_()
            self.uncertain.zero_()
            self.model.set_attn_implementation("sdpa")
            self.graph = None
            self.capture_ms = 0.0
            self._ready = True
            return

        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            for _ in range(3):
                self.positions.fill_(1)
                self.output_index.zero_()
                self._step()
        torch.cuda.current_stream(self.device).wait_stream(stream)
        torch.cuda.synchronize(self.device)
        self.graph = torch.cuda.CUDAGraph()
        self.positions.fill_(1)
        self.output_index.zero_()
        with torch.cuda.graph(self.graph):
            self._step()
        torch.cuda.synchronize(self.device)
        self.capture_ms = (time.perf_counter() - start) * 1000.0
        self._ready = True

    @torch.inference_mode()
    def generate(self, ids: torch.Tensor, count: int = 64, eos_ids=()):
        if not self._ready or self.closed:
            raise RuntimeError("Call capture() before generate()")
        eos_ids = set(eos_ids)
        self.model.set_attn_implementation("sdpa")
        torch.cuda.synchronize(self.device)
        torch.cuda.reset_peak_memory_stats(self.device)
        start = time.perf_counter()

        result = self.model(input_ids=ids, use_cache=True, logits_to_keep=1)
        first = result.logits[:, -1].argmax(-1, keepdim=True).contiguous()
        if self.tp_size > 1:
            dist.broadcast(first, src=0, group=self.tp_group)
        for static, (dyn_k, dyn_v) in zip(self.cache.layers, iter_cache_kv(get_output_cache(result))):
            static.keys[:, :, : ids.shape[1]].copy_(dyn_k)
            static.values[:, :, : ids.shape[1]].copy_(dyn_v)
        self.positions.fill_(ids.shape[1])
        self.input_ids.copy_(first)
        self.output_ids[0].copy_(first.squeeze())
        self.output_index.fill_(1)
        self.uncertain.zero_()
        del result
        torch.cuda.synchronize(self.device)
        prefill = time.perf_counter() - start
        decode_start = time.perf_counter()
        emitted = 1
        try:
            if not eos_ids or first.item() not in eos_ids:
                if not self.use_graph:
                    self.model.set_attn_implementation(self.identifier)
                for _ in range(count - 1):
                    if self.use_graph:
                        self.graph.replay()
                    else:
                        self._step()
                    emitted += 1
                    if eos_ids and self.input_ids.item() in eos_ids:
                        break
                if not self.use_graph:
                    self.model.set_attn_implementation("sdpa")
            torch.cuda.synchronize(self.device)
            decode = time.perf_counter() - decode_start
            tokens = self.output_ids[:emitted].cpu().tolist()
            length = int(self.positions.item())

            if self.tp_size > 1:
                unc_flag = self.uncertain.to(dtype=torch.int32)
                dist.all_reduce(unc_flag, op=dist.ReduceOp.MAX, group=self.tp_group)
                fallback = bool(unc_flag.item())
            else:
                fallback = bool(self.uncertain.item())

            if fallback:
                fallback_start = time.perf_counter()
                result = self.model(input_ids=ids, use_cache=True, logits_to_keep=1)
                reference_cache = get_output_cache(result)
                next_id = result.logits[:, -1].argmax(-1, keepdim=True).contiguous()
                if self.tp_size > 1:
                    dist.broadcast(next_id, src=0, group=self.tp_group)
                reference = [next_id]
                for _ in range(count - 1):
                    if eos_ids and next_id.item() in eos_ids:
                        break
                    result = self.model(
                        input_ids=next_id,
                        use_cache=True,
                        logits_to_keep=1,
                        **{self._cache_kwarg: reference_cache},
                    )
                    reference_cache = get_output_cache(result)
                    next_id = result.logits[:, -1].argmax(-1, keepdim=True).contiguous()
                    if self.tp_size > 1:
                        dist.broadcast(next_id, src=0, group=self.tp_group)
                    reference.append(next_id)
                torch.cuda.synchronize(self.device)
                tokens = torch.cat(reference, dim=1)[0].tolist()
                length = reference_cache.get_seq_length()
                decode += time.perf_counter() - fallback_start
                del result, reference_cache, reference, next_id

            return {
                "token_ids": tokens,
                "prefill_ms": prefill * 1000.0,
                "decode_ms": decode * 1000.0,
                "total_ms": (prefill + decode) * 1000.0,
                "decode_step_ms": decode * 1000.0 / max(len(tokens) - 1, 1),
                "cache_length": length,
                "capacity": self.capacity,
                "mode": ("graph_" if self.use_graph else "eager_") + "sdpa",
                "use_graph": self.use_graph,
                "near_tie_fallback": fallback,
                "peak_allocated_MiB": torch.cuda.max_memory_allocated(self.device) / 2 ** 20,
            }
        finally:
            if not self.use_graph:
                self.model.set_attn_implementation("sdpa")
            self.positions.zero_()
            self.valid_length.zero_()
            self.uncertain.zero_()
            self.output_index.zero_()

    def close(self) -> None:
        if not self.closed:
            torch.cuda.synchronize(self.device)
            self.model.set_attn_implementation("sdpa")
            AttentionInterface._global_mapping.pop(self.identifier, None)
            self.graph = self.cache = None
            self.input_ids = self.output_ids = self.output_index = self.key_positions = None
            self.positions = self.valid_length = self.uncertain = None
            self.closed = True
