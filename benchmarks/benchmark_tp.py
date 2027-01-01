"""多卡 Tensor Parallelism 统一压测脚本（支持本地 CPU/Gloo 验证与 MI300X ROCm/RCCL 压测）。"""
from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_PROJ_ROOT = _Path(__file__).resolve().parents[1]
_SRC_DIR = _PROJ_ROOT / 'src' / 'tp_engine'
_EXP_ROOT_AUTO = _PROJ_ROOT.parent
for _p in (str(_SRC_DIR), str(_PROJ_ROOT), str(_EXP_ROOT_AUTO)):
    if _p not in _sys.path:
        _sys.path.insert(0, _p)

import argparse
import csv
import json
import os
from pathlib import Path
import statistics
import sys
import time

import torch
import torch.distributed as dist

if (
    "-h" not in sys.argv
    and "--help" not in sys.argv
    and not ("--device" in sys.argv and "cpu" in sys.argv)
    and torch.cuda.is_available()
):
    _early_lr = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(_early_lr)
    _ = torch.empty(1, device=f"cuda:{_early_lr}")

from transformers import AutoModelForCausalLM, AutoTokenizer

THIS_DIR = Path(__file__).resolve().parents[1]
EXP_ROOT = THIS_DIR.parent
for _p in (str(THIS_DIR), str(EXP_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from compat import (
    device_info,
    load_yaml_config,
    parse_dtype,
    percentile,
    resolve_model_path,
    safe_empty_cache,
)
from tp_engine import TPEngine, TPGraphRunner, replay_workload
from tp_qwen2 import CommProfiler, load_tp_model

CSV_COLUMNS = [
    "suite",
    "case",
    "tp_size",
    "kv_mode",
    "local_kv_heads",
    "policy",
    "execution_mode",
    "batch_size",
    "chunk_size",
    "prompt_len",
    "output_len",
    "dtype",
    "repeats",
    "ttft_p50_ms",
    "ttft_p99_ms",
    "tpot_p50_ms",
    "tpot_p99_ms",
    "short_tpot_p99_ms",
    "throughput_tok_s",
    "comm_ms",
    "comm_ratio",
    "allreduce_calls",
    "peak_mem_mib",
    "peak_reserved_mib",
    "capture_ms",
    "correctness_passed",
]

SEED_PROMPTS = [
    "请解释大模型推理中 KV Cache 的作用、显存开销来源，以及连续批处理如何提升吞吐。",
    "用简明中文说明 Prefill 与 Decode 阶段的计算与访存特征差异，以及它们对 TTFT 和 TPOT 的影响。",
    "只输出 Python 代码：实现一个线程安全的固定容量 LRU 缓存类，包含 get 与 put 方法并附带简要注释。",
    "在张量并行推理中，为什么每层只需要两次 AllReduce，GQA KV 头数小于 TP 时如何处理？",
]


def _round_opt(val: float | None, digits: int = 3) -> float | None:
    return None if val is None else round(float(val), digits)


def _parse_int_list(raw) -> list[int]:
    if isinstance(raw, (list, tuple)):
        return [int(x) for x in raw]
    return [int(x) for x in str(raw).replace(",", " ").split() if x.strip()]


def _parse_str_list(raw) -> list[str]:
    if isinstance(raw, (list, tuple)):
        return [str(x).strip() for x in raw if str(x).strip()]
    return [t.strip() for t in str(raw).replace(",", " ").split() if t.strip()]


def make_prompt_ids(tokenizer, target_len: int, variant: int = 0) -> list[int]:
    base = SEED_PROMPTS[variant % len(SEED_PROMPTS)]
    repeated = (base + "\n") * max(4, (target_len // 12) + 2)
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": repeated}],
        tokenize=False,
        add_generation_prompt=True,
    )
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    while len(ids) < target_len:
        ids = ids + ids
    return ids[:target_len]


def _resolve_tp_model_path(raw: str) -> str:
    p = Path(raw)
    if p.exists():
        return str(p.resolve())
    if (THIS_DIR / raw).exists():
        return str((THIS_DIR / raw).resolve())
    return resolve_model_path(raw, EXP_ROOT)


def _peak_mem_mib(device: torch.device, world_size: int) -> tuple[float | None, float | None]:
    if device.type != "cuda":
        return None, None
    alloc = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
    resv = torch.cuda.max_memory_reserved(device) / (1024 ** 2)
    if world_size > 1:
        t = torch.tensor([alloc, resv], dtype=torch.float64, device=device)
        dist.all_reduce(t, op=dist.ReduceOp.MAX)
        alloc, resv = float(t[0].item()), float(t[1].item())
    return round(alloc, 2), round(resv, 2)


@torch.inference_mode()
def _single_gpu_greedy(model, ids_list: list[int], count: int, device: torch.device) -> list[int]:
    ids = torch.tensor([ids_list], dtype=torch.long, device=device)
    out = model(input_ids=ids, use_cache=True, logits_to_keep=1)
    cache = getattr(out, "cache", None) or getattr(out, "past_key_values", None)
    nxt = out.logits[:, -1].argmax(-1, keepdim=True)
    res = [int(nxt.item())]
    for _ in range(count - 1):
        out = model(input_ids=nxt, use_cache=True, logits_to_keep=1, cache=cache)
        cache = getattr(out, "cache", None) or getattr(out, "past_key_values", None)
        nxt = out.logits[:, -1].argmax(-1, keepdim=True)
        res.append(int(nxt.item()))
    return res


def _compute_refs(
    model_path: str,
    device: torch.device,
    dtype: str,
    prompts_with_lens: list[tuple[list[int], int]],
    rank: int,
    world_size: int,
) -> list[list[int]]:
    refs: list[list[int]] = []
    if rank == 0:
        ref_model = AutoModelForCausalLM.from_pretrained(
            model_path, dtype=parse_dtype(dtype), attn_implementation="sdpa", low_cpu_mem_usage=True
        ).to(device).eval()
        try:
            for ids, out_len in prompts_with_lens:
                refs.append(_single_gpu_greedy(ref_model, ids, out_len, device))
        finally:
            del ref_model
            safe_empty_cache()
    if world_size > 1:
        dist.barrier()
    return refs


def _prealloc_cuda_pool(device: torch.device, target_mb: int, rank: int) -> None:
    if target_mb <= 0 or device.type != "cuda":
        return
    free_bytes, _total_bytes = torch.cuda.mem_get_info(device)
    reserved_bytes = torch.cuda.memory_reserved(device)
    cap_mb = max(0, int((free_bytes + reserved_bytes) // (1024 ** 2)) - 4096)
    eff_mb = min(int(target_mb), cap_mb)
    need_bytes = eff_mb * (1024 ** 2) - reserved_bytes
    if need_bytes > 0:
        buf = torch.empty(need_bytes, dtype=torch.uint8, device=device)
        del buf
    torch.cuda.reset_peak_memory_stats(device)
    print(
        f"[rank={rank}] prealloc_pool_ok target_mb={target_mb} eff_mb={eff_mb} "
        f"reserved_mib={torch.cuda.memory_reserved(device) / 1048576:.1f}",
        flush=True,
    )


def run_engine_suite(
    engine: TPEngine,
    tp_info,
    comm_profiler: CommProfiler,
    cfg: dict,
    refs: list[list[int]] | None,
    verify: bool,
    smoke_test: bool,
) -> list[dict]:
    prompt_pool = [make_prompt_ids(engine.tokenizer, cfg["prompt_len"], i) for i in range(4)]
    max_b = max(cfg["batch_sizes"])

    if engine.tp_rank == 0:
        print(f"[tp={tp_info.world_size}] engine_warmup_start", flush=True)
    for _ in range(cfg["warmup"]):
        engine.policy = "continuous"
        engine.max_batch = min(2, max_b)
        engine.chunk_size = None
        replay_workload(engine, [dict(ids=prompt_pool[0], max_new_tokens=min(4, cfg["output_len"]), arrival_s=0.0)])
    if engine.tp_rank == 0:
        print(f"[tp={tp_info.world_size}] engine_warmup_done", flush=True)

    rows = []
    for policy in cfg["policies"]:
        b_list = [1] if policy == "serial" else cfg["batch_sizes"]
        for B in b_list:
            if engine.tp_rank == 0:
                print(f"[tp={tp_info.world_size}] engine_start policy={policy} B={B}", flush=True)
            n_reqs = max(B * 2, 4) if not smoke_test else max(B, 2)
            workload = [
                dict(ids=prompt_pool[i % len(prompt_pool)], max_new_tokens=cfg["output_len"], arrival_s=0.0)
                for i in range(n_reqs)
            ]
            ttfts, tpots, throughputs, allocs, resvs = [], [], [], [], []
            comm_profiler.reset()
            wall_ms_total = 0.0
            ok = True if verify else None
            for _ in range(cfg["repeats"]):
                engine.policy = policy
                engine.max_batch = 1 if policy == "serial" else B
                engine.chunk_size = None
                engine.events.clear()
                engine.peak_cache_bytes = 0
                elapsed, jobs = replay_workload(engine, workload)
                wall_ms_total += elapsed * 1000.0
                total_out = sum(len(r.tokens) for r in jobs)
                throughputs.append(total_out / elapsed)
                for idx, r in enumerate(jobs):
                    res = r.result()
                    if res["ttft_ms"] is not None:
                        ttfts.append(res["ttft_ms"])
                    tpots.extend(res["token_intervals_ms"])
                    if verify and engine.tp_rank == 0 and refs is not None:
                        if r.tokens != refs[idx % len(refs)]:
                            ok = False
                            raise AssertionError(f"TP engine mismatch: policy={policy}, B={B}, req={idx}")
                a_mib, r_mib = _peak_mem_mib(engine.device, engine.tp_size)
                if a_mib is not None:
                    allocs.append(a_mib)
                    resvs.append(r_mib)

            comm_stat = comm_profiler.summary() if comm_profiler.enabled else {"comm_ms": None, "allreduce_calls": None}
            comm_ratio = (
                round(comm_stat["comm_ms"] / wall_ms_total, 4)
                if comm_stat["comm_ms"] is not None and wall_ms_total > 0
                else None
            )
            rows.append({
                "suite": "engine",
                "case": f"tp{tp_info.world_size}_{policy}_b{B}",
                "tp_size": tp_info.world_size,
                "kv_mode": tp_info.kv_mode,
                "local_kv_heads": tp_info.local_kv_heads,
                "policy": policy,
                "execution_mode": "eager",
                "batch_size": B,
                "chunk_size": 0,
                "prompt_len": cfg["prompt_len"],
                "output_len": cfg["output_len"],
                "dtype": cfg["dtype"],
                "repeats": cfg["repeats"],
                "ttft_p50_ms": _round_opt(percentile(ttfts, 0.50)),
                "ttft_p99_ms": _round_opt(percentile(ttfts, 0.99)),
                "tpot_p50_ms": _round_opt(percentile(tpots, 0.50)),
                "tpot_p99_ms": _round_opt(percentile(tpots, 0.99)),
                "short_tpot_p99_ms": None,
                "throughput_tok_s": _round_opt(statistics.median(throughputs), 2),
                "comm_ms": _round_opt(comm_stat["comm_ms"], 3),
                "comm_ratio": comm_ratio,
                "allreduce_calls": comm_stat["allreduce_calls"],
                "peak_mem_mib": max(allocs) if allocs else None,
                "peak_reserved_mib": max(resvs) if resvs else None,
                "capture_ms": None,
                "correctness_passed": ok,
            })
            if engine.tp_rank == 0:
                print(
                    f"[tp={tp_info.world_size} engine] {policy} B={B}: tok/s={rows[-1]['throughput_tok_s']} "
                    f"TTFT_p50={rows[-1]['ttft_p50_ms']}ms TPOT_p50={rows[-1]['tpot_p50_ms']}ms "
                    f"comm_ratio={rows[-1]['comm_ratio']}",
                    flush=True,
                )
    return rows


def run_chunked_suite(
    engine: TPEngine,
    tp_info,
    comm_profiler: CommProfiler,
    cfg: dict,
    refs: list[list[int]] | None,
    verify: bool,
    smoke_test: bool,
) -> list[dict]:
    short_n = 2 if smoke_test else 4
    long_n = 2
    short_ids = [make_prompt_ids(engine.tokenizer, cfg["short_prompt_len"], i) for i in range(short_n)]
    long_ids = [make_prompt_ids(engine.tokenizer, cfg["long_prompt_len"], i + 2) for i in range(long_n)]

    workload = []
    for i in range(short_n):
        workload.append(dict(ids=short_ids[i], max_new_tokens=cfg["output_len"], arrival_s=0.0, kind="short"))
    for j in range(long_n):
        workload.append(dict(ids=long_ids[j], max_new_tokens=cfg["short_output_len"], arrival_s=0.015 + 0.04 * j, kind="long"))
    workload.sort(key=lambda w: w["arrival_s"])

    for _ in range(cfg["warmup"]):
        engine.policy = "continuous"
        engine.max_batch = max(4, len(workload))
        engine.chunk_size = None
        replay_workload(engine, [dict(ids=short_ids[0], max_new_tokens=min(4, cfg["output_len"]), arrival_s=0.0)])

    rows = []
    for cs in cfg["chunk_sizes"]:
        cs_val = None if cs <= 0 else int(cs)
        ttfts, tpots, short_tpots, throughputs, allocs, resvs = [], [], [], [], [], []
        comm_profiler.reset()
        wall_ms_total = 0.0
        ok = True if verify else None
        for _ in range(cfg["repeats"]):
            engine.policy = "continuous"
            engine.max_batch = max(4, len(workload))
            engine.chunk_size = cs_val
            engine.events.clear()
            engine.peak_cache_bytes = 0
            elapsed, jobs = replay_workload(engine, workload)
            wall_ms_total += elapsed * 1000.0
            total_out = sum(len(r.tokens) for r in jobs)
            throughputs.append(total_out / elapsed)
            for idx, (w, r) in enumerate(zip(workload, jobs)):
                res = r.result()
                if res["ttft_ms"] is not None:
                    ttfts.append(res["ttft_ms"])
                tpots.extend(res["token_intervals_ms"])
                if w["kind"] == "short":
                    short_tpots.extend(res["token_intervals_ms"])
                if verify and engine.tp_rank == 0 and refs is not None:
                    if r.tokens != refs[idx]:
                        ok = False
                        raise AssertionError(f"TP chunked mismatch at chunk_size={cs}, req={idx}")
            a_mib, r_mib = _peak_mem_mib(engine.device, engine.tp_size)
            if a_mib is not None:
                allocs.append(a_mib)
                resvs.append(r_mib)

        comm_stat = comm_profiler.summary() if comm_profiler.enabled else {"comm_ms": None, "allreduce_calls": None}
        comm_ratio = (
            round(comm_stat["comm_ms"] / wall_ms_total, 4)
            if comm_stat["comm_ms"] is not None and wall_ms_total > 0
            else None
        )
        rows.append({
            "suite": "chunked",
            "case": f"tp{tp_info.world_size}_chunk_{cs}",
            "tp_size": tp_info.world_size,
            "kv_mode": tp_info.kv_mode,
            "local_kv_heads": tp_info.local_kv_heads,
            "policy": "continuous",
            "execution_mode": "eager",
            "batch_size": len(workload),
            "chunk_size": cs,
            "prompt_len": f"{cfg['short_prompt_len']}/{cfg['long_prompt_len']}",
            "output_len": f"{cfg['output_len']}/{cfg['short_output_len']}",
            "dtype": cfg["dtype"],
            "repeats": cfg["repeats"],
            "ttft_p50_ms": _round_opt(percentile(ttfts, 0.50)),
            "ttft_p99_ms": _round_opt(percentile(ttfts, 0.99)),
            "tpot_p50_ms": _round_opt(percentile(tpots, 0.50)),
            "tpot_p99_ms": _round_opt(percentile(tpots, 0.99)),
            "short_tpot_p99_ms": _round_opt(percentile(short_tpots, 0.99)),
            "throughput_tok_s": _round_opt(statistics.median(throughputs), 2),
            "comm_ms": _round_opt(comm_stat["comm_ms"], 3),
            "comm_ratio": comm_ratio,
            "allreduce_calls": comm_stat["allreduce_calls"],
            "peak_mem_mib": max(allocs) if allocs else None,
            "peak_reserved_mib": max(resvs) if resvs else None,
            "capture_ms": None,
            "correctness_passed": ok,
        })
        if engine.tp_rank == 0:
            print(
                f"[tp={tp_info.world_size} chunked] chunk_size={cs}: short_TPOT_p99={rows[-1]['short_tpot_p99_ms']}ms "
                f"tok/s={rows[-1]['throughput_tok_s']}",
                flush=True,
            )
    return rows


def run_graph_suite(
    model,
    tokenizer,
    tp_info,
    comm_profiler: CommProfiler,
    cfg: dict,
    refs: list[list[int]] | None,
    verify: bool,
    device: torch.device,
) -> list[dict]:
    if device.type != "cuda":
        if tp_info.rank == 0:
            print("[tp graph] Skipping graph suite on CPU device", flush=True)
        return []

    modes = ["eager", "graph"] if cfg["execution_mode"] == "both" else [cfg["execution_mode"]]
    ids_list = make_prompt_ids(tokenizer, cfg["prompt_len"], 0)
    ids_t = torch.tensor([ids_list], dtype=torch.long, device=device)
    cap = max(cfg["kv_capacity"], cfg["prompt_len"] + cfg["output_len"] + 16)
    rows = []

    for mode in modes:
        runner = TPGraphRunner(
            model,
            capacity=cap,
            max_output=max(cfg["output_len"], cfg["max_output"]),
            use_graph=(mode == "graph"),
            tp_rank=tp_info.rank,
            tp_size=tp_info.world_size,
        )
        try:
            runner.capture()
            for _ in range(cfg["warmup"]):
                runner.generate(ids_t, min(8, cfg["output_len"]))
            ttfts, tpots, throughputs, allocs, resvs = [], [], [], [], []
            comm_profiler.reset()
            wall_ms_total = 0.0
            ok = True if verify else None
            for _ in range(cfg["repeats"]):
                res = runner.generate(ids_t, cfg["output_len"])
                if verify and tp_info.rank == 0 and refs is not None and res["token_ids"] != refs[0]:
                    ok = False
                    raise AssertionError(f"TPGraphRunner token mismatch in mode={mode}")
                ttfts.append(res["prefill_ms"])
                tpots.append(res["decode_step_ms"])
                throughputs.append(len(res["token_ids"]) / (res["total_ms"] / 1000.0))
                wall_ms_total += res["total_ms"]
                a_mib, r_mib = _peak_mem_mib(device, tp_info.world_size)
                allocs.append(a_mib)
                resvs.append(r_mib)
            comm_stat = comm_profiler.summary() if (comm_profiler.enabled and mode == "eager") else {"comm_ms": None, "allreduce_calls": None}
            comm_ratio = (
                round(comm_stat["comm_ms"] / wall_ms_total, 4)
                if comm_stat["comm_ms"] is not None and wall_ms_total > 0
                else None
            )
            rows.append({
                "suite": "graph",
                "case": f"tp{tp_info.world_size}_{mode}_sdpa",
                "tp_size": tp_info.world_size,
                "kv_mode": tp_info.kv_mode,
                "local_kv_heads": tp_info.local_kv_heads,
                "policy": "direct",
                "execution_mode": mode,
                "batch_size": 1,
                "chunk_size": None,
                "prompt_len": cfg["prompt_len"],
                "output_len": cfg["output_len"],
                "dtype": cfg["dtype"],
                "repeats": cfg["repeats"],
                "ttft_p50_ms": _round_opt(percentile(ttfts, 0.50)),
                "ttft_p99_ms": _round_opt(percentile(ttfts, 0.99)),
                "tpot_p50_ms": _round_opt(percentile(tpots, 0.50)),
                "tpot_p99_ms": _round_opt(percentile(tpots, 0.99)),
                "short_tpot_p99_ms": None,
                "throughput_tok_s": _round_opt(statistics.median(throughputs), 2),
                "comm_ms": _round_opt(comm_stat["comm_ms"], 3),
                "comm_ratio": comm_ratio,
                "allreduce_calls": comm_stat["allreduce_calls"],
                "peak_mem_mib": max(allocs) if allocs else None,
                "peak_reserved_mib": max(resvs) if resvs else None,
                "capture_ms": _round_opt(runner.capture_ms, 2),
                "correctness_passed": ok,
            })
        finally:
            runner.close()
    return rows


def build_config() -> tuple[dict, argparse.Namespace]:
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", default=None)
    known, _ = pre.parse_known_args()
    ycfg = load_yaml_config(known.config)

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default=None)
    p.add_argument("--suite", default="engine", choices=["all", "engine", "chunked", "graph"])
    p.add_argument("--smoke-test", action="store_true")
    p.add_argument("--verify", action="store_true")
    p.add_argument("--profile-comm", action="store_true", help="统计 RowParallel AllReduce 通信耗时占比")
    p.add_argument("--model", default=ycfg.get("model", "../01_单卡LLM推理引擎/models/Qwen2.5-0.5B-Instruct"))
    p.add_argument("--device", default=ycfg.get("device", "cuda"), choices=["cuda", "cpu"])
    p.add_argument("--dtype", default=ycfg.get("dtype", "bfloat16"), choices=["float16", "bfloat16", "float32"])
    p.add_argument("--execution-mode", default=ycfg.get("execution_mode", "eager"), choices=["eager", "graph", "both"])
    p.add_argument("--batch-sizes", nargs="+", default=ycfg.get("batch_sizes", [1, 4, 8, 16]))
    p.add_argument("--prompt-len", type=int, default=int(ycfg.get("prompt_len", 512)))
    p.add_argument("--short-prompt-len", type=int, default=int(ycfg.get("short_prompt_len", 128)))
    p.add_argument("--long-prompt-len", type=int, default=int(ycfg.get("long_prompt_len", 2048)))
    p.add_argument("--output-len", type=int, default=int(ycfg.get("output_len", 128)))
    p.add_argument("--short-output-len", type=int, default=int(ycfg.get("short_output_len", 32)))
    p.add_argument("--max-input", type=int, default=int(ycfg.get("max_input", 4096)))
    p.add_argument("--max-output", type=int, default=int(ycfg.get("max_output", 512)))
    p.add_argument("--cache-mb", type=int, default=int(ycfg.get("cache_mb", 32768)))
    p.add_argument("--prealloc-pool-mb", type=int, default=int(ycfg.get("prealloc_pool_mb", 0)))
    p.add_argument("--kv-capacity", type=int, default=int(ycfg.get("kv_capacity", 4608)))
    p.add_argument("--chunk-sizes", nargs="+", default=ycfg.get("chunk_sizes", [0, 256, 512]))
    p.add_argument("--policies", nargs="+", default=ycfg.get("policies", ["continuous"]))
    p.add_argument("--repeats", type=int, default=int(ycfg.get("repeats", 3)))
    p.add_argument("--warmup", type=int, default=int(ycfg.get("warmup", 1)))
    p.add_argument("--output-dir", default=ycfg.get("output_dir", "results"))
    p.add_argument("--tag", default=None)
    args = p.parse_args()

    batch_sizes = _parse_int_list(" ".join(str(x) for x in args.batch_sizes))
    chunk_sizes = _parse_int_list(" ".join(str(x) for x in args.chunk_sizes))
    policies = _parse_str_list(" ".join(str(x) for x in args.policies))

    cfg = {
        "model": args.model,
        "device": args.device,
        "dtype": args.dtype,
        "execution_mode": args.execution_mode,
        "batch_sizes": batch_sizes,
        "prompt_len": args.prompt_len,
        "short_prompt_len": args.short_prompt_len,
        "long_prompt_len": args.long_prompt_len,
        "output_len": args.output_len,
        "short_output_len": args.short_output_len,
        "max_input": args.max_input,
        "max_output": args.max_output,
        "cache_mb": args.cache_mb,
        "prealloc_pool_mb": args.prealloc_pool_mb,
        "kv_capacity": args.kv_capacity,
        "chunk_sizes": chunk_sizes,
        "policies": policies,
        "repeats": args.repeats,
        "warmup": args.warmup,
        "output_dir": args.output_dir,
        "profile_comm": bool(args.profile_comm),
    }

    if args.smoke_test:
        cfg["repeats"] = 1
        cfg["warmup"] = 1
        cfg["policies"] = ["continuous"]
        cfg["batch_sizes"] = sorted(set([batch_sizes[0], min(2, max(batch_sizes))]))
        cfg["chunk_sizes"] = [0, 64]
        cfg["prompt_len"] = min(cfg["prompt_len"], 64)
        cfg["short_prompt_len"] = min(cfg["short_prompt_len"], 32)
        cfg["long_prompt_len"] = min(cfg["long_prompt_len"], 192)
        cfg["output_len"] = min(cfg["output_len"], 16)
        cfg["short_output_len"] = min(cfg["short_output_len"], 8)

    return cfg, args


def main() -> None:
    cfg, args = build_config()
    verify = bool(args.verify or args.smoke_test)

    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))

    backend = "gloo" if cfg["device"] == "cpu" else "nccl"
    if world_size > 1:
        if cfg["device"] == "cuda":
            torch.cuda.set_device(local_rank)
            _ = torch.empty(1, device=f"cuda:{local_rank}")
            try:
                dist.init_process_group(backend=backend, device_id=torch.device(f"cuda:{local_rank}"))
            except TypeError:
                dist.init_process_group(backend=backend)
        else:
            dist.init_process_group(backend=backend)
    elif cfg["device"] == "cuda":
        torch.cuda.set_device(0)
        # 立即初始化极小 CUDA 上下文，使 nvidia-smi/NVML 在 CPU 读盘加载权重期间即可看到本进程，避免多人抢卡撞车 OOM
        _ = torch.empty(1, device="cuda:0")

    device = torch.device(f"cuda:{local_rank}" if cfg["device"] == "cuda" else "cpu")
    t0 = time.perf_counter()
    print(f"[rank={rank}] pg_init_ok backend={backend} world_size={world_size} device={device}", flush=True)
    _prealloc_cuda_pool(device, cfg["prealloc_pool_mb"], rank)
    if cfg["device"] == "cpu":
        torch.set_num_threads(max(1, (os.cpu_count() or 4) // max(1, world_size)))

    try:
        model_path = _resolve_tp_model_path(cfg["model"])
        tokenizer = AutoTokenizer.from_pretrained(model_path)

        suites = ["engine", "chunked", "graph"] if args.suite == "all" else [args.suite]
        engine_refs = None
        chunked_refs = None
        if verify:
            if "engine" in suites or "graph" in suites:
                p_pool = [make_prompt_ids(tokenizer, cfg["prompt_len"], i) for i in range(4)]
                engine_refs = _compute_refs(
                    model_path, device, cfg["dtype"], [(p, cfg["output_len"]) for p in p_pool], rank, world_size
                )
            if "chunked" in suites:
                short_n = 2 if args.smoke_test else 4
                long_n = 2
                short_ids = [make_prompt_ids(tokenizer, cfg["short_prompt_len"], i) for i in range(short_n)]
                long_ids = [make_prompt_ids(tokenizer, cfg["long_prompt_len"], i + 2) for i in range(long_n)]
                wl = [dict(ids=short_ids[i], out=cfg["output_len"], arrival_s=0.0) for i in range(short_n)] + [
                    dict(ids=long_ids[j], out=cfg["short_output_len"], arrival_s=0.015 + 0.04 * j)
                    for j in range(long_n)
                ]
                wl.sort(key=lambda x: x["arrival_s"])
                chunked_refs = _compute_refs(
                    model_path, device, cfg["dtype"], [(w["ids"], w["out"]) for w in wl], rank, world_size
                )

        comm_profiler = CommProfiler(enabled=cfg["profile_comm"], device=device)
        print(f"[rank={rank}] loading_tp_model path={model_path}", flush=True)
        model = load_tp_model(
            model_path,
            rank=rank,
            world_size=world_size,
            device=device,
            dtype=cfg["dtype"],
            comm_profiler=comm_profiler,
        )
        print(f"[rank={rank}] tp_model_loaded elapsed={time.perf_counter() - t0:.2f}s", flush=True)
        tp_info = model._tp_info

        max_b = max(max(cfg["batch_sizes"]), 6)
        engine = TPEngine(
            model,
            tokenizer=tokenizer,
            policy="continuous",
            max_batch=max_b,
            max_queue=max(64, max_b * 4),
            cache_mb=cfg["cache_mb"],
            max_input=cfg["max_input"],
            max_output=cfg["max_output"],
            tp_rank=rank,
            tp_size=world_size,
        )

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        all_rows = []
        for s in suites:
            if s == "engine":
                all_rows.extend(run_engine_suite(engine, tp_info, comm_profiler, cfg, engine_refs, verify, args.smoke_test))
            elif s == "chunked":
                all_rows.extend(run_chunked_suite(engine, tp_info, comm_profiler, cfg, chunked_refs, verify, args.smoke_test))
            elif s == "graph":
                all_rows.extend(run_graph_suite(model, tokenizer, tp_info, comm_profiler, cfg, engine_refs, verify, device))

        if rank == 0:
            tag = args.tag or (f"tp{world_size}_smoke" if args.smoke_test else f"tp{world_size}_{args.suite}")
            out_dir = Path(cfg["output_dir"])
            if not out_dir.is_absolute():
                out_dir = THIS_DIR / out_dir
            out_dir.mkdir(parents=True, exist_ok=True)
            json_path = out_dir / f"{tag}.json"
            csv_path = out_dir / f"{tag}.csv"
            env_meta = device_info(cfg["device"])
            payload = {
                "meta": {
                    "tp_size": world_size,
                    "kv_mode": tp_info.kv_mode,
                    "local_kv_heads": tp_info.local_kv_heads,
                    "suite": args.suite,
                    "verify": verify,
                    "config": cfg,
                    "environment": env_meta,
                },
                "results": all_rows,
            }
            json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
                writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
                writer.writeheader()
                for r in all_rows:
                    writer.writerow({col: r.get(col) for col in CSV_COLUMNS})
            print(f"\nSaved JSON -> {json_path}", flush=True)
            print(f"Saved CSV  -> {csv_path}", flush=True)
    finally:
        if world_size > 1 and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
