"""多卡 Tensor Parallelism 本地 CPU/Gloo 正确性测试（支持合成 Qwen2 TP=2/4/8 与真实 0.5B/1.5B 模型）。"""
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
import os
from pathlib import Path
import subprocess
import sys

import torch
import torch.distributed as dist
from transformers import AutoModelForCausalLM, Qwen2Config, Qwen2ForCausalLM

THIS_DIR = Path(__file__).resolve().parents[1]
EXP_ROOT = THIS_DIR.parent
for _p in (str(THIS_DIR), str(EXP_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from compat import parse_dtype
from tp_engine import TPEngine, replay_workload
from tp_qwen2 import CommProfiler, apply_tensor_parallel, load_tp_model


@torch.inference_mode()
def _ref_greedy(model, prompt: list[int], steps: int) -> list[int]:
    ids = torch.tensor([prompt], dtype=torch.long)
    out = model(input_ids=ids, use_cache=True, logits_to_keep=1)
    cache = getattr(out, "cache", None) or getattr(out, "past_key_values", None)
    nxt = out.logits[:, -1].argmax(-1, keepdim=True)
    res = [int(nxt.item())]
    for _ in range(steps - 1):
        out = model(input_ids=nxt, use_cache=True, logits_to_keep=1, cache=cache)
        cache = getattr(out, "cache", None) or getattr(out, "past_key_values", None)
        nxt = out.logits[:, -1].argmax(-1, keepdim=True)
        res.append(int(nxt.item()))
    return res


def run_synthetic_worker(rank: int, world_size: int) -> None:
    torch.manual_seed(42)
    cfg = Qwen2Config(
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=2,
        num_attention_heads=16,
        num_key_value_heads=2,
        vocab_size=256,
        max_position_embeddings=128,
        use_sliding_window=False,
    )
    ref_model = Qwen2ForCausalLM(cfg).eval()
    ref_model.set_attn_implementation("sdpa")

    # 1. 单步 logits 最大绝对误差校验（直接覆盖 KV shard 与 KV replicate 分支）
    inp = torch.tensor([[5, 19, 43, 87, 121], [11, 22, 33, 44, 55]], dtype=torch.long)
    with torch.inference_mode():
        ref_logits = ref_model(input_ids=inp, use_cache=False).logits

    tp_model = Qwen2ForCausalLM(cfg).eval()
    tp_model.set_attn_implementation("sdpa")
    tp_model.load_state_dict(ref_model.state_dict())

    profiler = CommProfiler(enabled=True, device="cpu")
    info = apply_tensor_parallel(tp_model, rank=rank, world_size=world_size, comm_profiler=profiler)
    expected_mode = "shard" if world_size <= 2 else "replicate"
    assert info.kv_mode == expected_mode, f"Expected kv_mode={expected_mode}, got {info.kv_mode}"
    assert info.local_kv_heads == 1

    profiler.reset()
    with torch.inference_mode():
        tp_logits = tp_model(input_ids=inp, use_cache=False).logits
    max_err = (tp_logits - ref_logits).abs().max().item()
    assert max_err < 1e-4, f"TP={world_size} rank={rank} logits max_err={max_err}"
    assert profiler.summary()["allreduce_calls"] == 2 * cfg.num_hidden_layers

    # 2. 连续批处理 & 分块 Prefill（含交错到达时间）逐 token 对齐校验
    prompts = [
        [3, 17, 45, 92, 111, 8, 29],
        [4, 18, 46],
        [7, 21, 55, 66, 77, 88, 99, 100, 101],
        [12, 24, 36, 48],
    ]
    out_lens = [6, 5, 4, 6]
    refs = [_ref_greedy(ref_model, p, n) for p, n in zip(prompts, out_lens)]
    del ref_model

    engine = TPEngine(
        tp_model,
        policy="continuous",
        max_batch=2,
        cache_mb=32,
        max_input=64,
        max_output=16,
        tp_rank=rank,
        tp_size=world_size,
    )

    wl_cont = [dict(ids=p, max_new_tokens=n, arrival_s=0.0) for p, n in zip(prompts, out_lens)]
    _, jobs_cont = replay_workload(engine, wl_cont)
    for idx, (job, ref) in enumerate(zip(jobs_cont, refs)):
        assert job.tokens == ref, f"TP={world_size} continuous mismatch req={idx}: {job.tokens} vs {ref}"

    engine.chunk_size = 4
    wl_chunk = [
        dict(ids=prompts[0], max_new_tokens=out_lens[0], arrival_s=0.0),
        dict(ids=prompts[1], max_new_tokens=out_lens[1], arrival_s=0.0),
        dict(ids=prompts[2], max_new_tokens=out_lens[2], arrival_s=0.02),
        dict(ids=prompts[3], max_new_tokens=out_lens[3], arrival_s=0.04),
    ]
    _, jobs_chunk = replay_workload(engine, wl_chunk)
    for idx, (job, ref) in enumerate(zip(jobs_chunk, refs)):
        assert job.tokens == ref, f"TP={world_size} chunked mismatch req={idx}: {job.tokens} vs {ref}"

    if rank == 0:
        print(
            f"[PASS] Synthetic Qwen2 TP={world_size} (kv_mode={info.kv_mode}, max_err={max_err:.2e}, "
            f"allreduce_calls={2 * cfg.num_hidden_layers}/step, continuous+chunked exact match)",
            flush=True,
        )


def run_real_worker(rank: int, world_size: int, model_rel: str, dtype_name: str, expected_mode: str) -> None:
    model_path = str((EXP_ROOT / model_rel).resolve())
    prompts = [
        [151644, 8948, 198, 2610, 525, 1207, 16948, 11, 3465, 553, 54364, 14817, 13, 151645, 198, 151644, 872, 198, 3838, 374, 220, 16, 10, 16, 30, 151645, 198, 151644, 77091, 198],
        [151644, 872, 198, 108386, 101037, 104130, 11319, 151645, 198, 151644, 77091, 198],
    ]
    out_len = 8

    # 仅 rank 0 先算参考答案并释放，控制主机内存峰值
    refs: list[list[int]] = []
    if rank == 0:
        ref_model = AutoModelForCausalLM.from_pretrained(
            model_path, dtype=parse_dtype(dtype_name), attn_implementation="sdpa", low_cpu_mem_usage=True
        ).eval()
        refs = [_ref_greedy(ref_model, p, out_len) for p in prompts]
        del ref_model
        import gc
        gc.collect()
    dist.barrier()

    tp_model = load_tp_model(
        model_path, rank=rank, world_size=world_size, device="cpu", dtype=dtype_name, stagger_load=True
    )
    info = tp_model._tp_info
    assert info.kv_mode == expected_mode, f"Expected {expected_mode}, got {info.kv_mode}"

    engine = TPEngine(
        tp_model,
        policy="continuous",
        max_batch=2,
        cache_mb=256,
        max_input=128,
        max_output=32,
        tp_rank=rank,
        tp_size=world_size,
    )
    wl = [dict(ids=p, max_new_tokens=out_len, arrival_s=0.0) for p in prompts]
    _, jobs = replay_workload(engine, wl)
    if rank == 0:
        for idx, (job, ref) in enumerate(zip(jobs, refs)):
            assert job.tokens == ref, f"Real {model_rel} TP={world_size} req={idx} mismatch: {job.tokens} vs {ref}"
        print(
            f"[PASS] Real {Path(model_rel).name} TP={world_size} dtype={dtype_name} "
            f"(kv_mode={info.kv_mode}, local_kv_heads={info.local_kv_heads}) exact token match: {jobs[0].tokens}",
            flush=True,
        )


def run_driver() -> None:
    torchrun = str(Path(sys.executable).parent / "torchrun")
    env = os.environ.copy()
    env["GLOO_SOCKET_IFNAME"] = "lo"

    cases = [
        ("2", ["--mode", "synthetic"]),
        ("4", ["--mode", "synthetic"]),
        ("8", ["--mode", "synthetic"]),
        ("2", ["--mode", "real05b"]),
        ("4", ["--mode", "real15b"]),
    ]
    for nproc, extra in cases:
        cmd = [torchrun, "--standalone", f"--nproc_per_node={nproc}", str(Path(__file__).resolve()), *extra]
        print(f"Running: {' '.join(cmd)}", flush=True)
        subprocess.run(cmd, env=env, check=True)


def main() -> None:
    if "WORLD_SIZE" not in os.environ:
        run_driver()
        return

    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", required=True, choices=["synthetic", "real05b", "real15b"])
    args = parser.parse_args()

    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    torch.set_num_threads(max(1, (os.cpu_count() or 4) // max(1, world_size)))
    dist.init_process_group(backend="gloo")
    try:
        if args.mode == "synthetic":
            run_synthetic_worker(rank, world_size)
        elif args.mode == "real05b":
            run_real_worker(rank, world_size, "01_单卡LLM推理引擎/models/Qwen2.5-0.5B-Instruct", "float32", "shard")
        elif args.mode == "real15b":
            run_real_worker(rank, world_size, "02_成本感知投机解码/models/Qwen2.5-1.5B-Instruct", "bfloat16", "replicate")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
