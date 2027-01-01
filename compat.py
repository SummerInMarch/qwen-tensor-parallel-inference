"""Shared hardware, dtype, YAML config, and Transformers cache compatibility helpers."""
from __future__ import annotations

import gc
import inspect
from pathlib import Path
import platform
import subprocess

import torch
import transformers
from transformers import DynamicCache

try:
    import yaml
except ImportError:  # pragma: no cover - PyYAML is expected, but fail lazily if YAML is requested
    yaml = None


_DTYPE_MAP = {
    "float16": torch.float16,
    "fp16": torch.float16,
    "half": torch.float16,
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
    "float32": torch.float32,
    "fp32": torch.float32,
}

_CACHE_KWARG_BY_CLASS: dict[type, str] = {}


def is_rocm() -> bool:
    """Return True when PyTorch is built against AMD ROCm/HIP."""
    return bool(getattr(torch.version, "hip", None))


def gpu_backend() -> str:
    """Identify active compute backend: 'rocm', 'cuda', or 'cpu'."""
    if not torch.cuda.is_available():
        return "cpu"
    return "rocm" if is_rocm() else "cuda"


def parse_dtype(dtype_name: str | torch.dtype) -> torch.dtype:
    """Parse string dtype aliases into a torch.dtype."""
    if isinstance(dtype_name, torch.dtype):
        return dtype_name
    key = str(dtype_name).strip().lower()
    if key not in _DTYPE_MAP:
        raise ValueError(f"Unsupported dtype: {dtype_name!r}; expected float16/bfloat16/float32")
    return _DTYPE_MAP[key]


def safe_smi_output() -> str | None:
    """Best-effort GPU status output via rocm-smi or nvidia-smi."""
    commands = (
        [["rocm-smi", "--showproductname", "--showmeminfo", "vram"]]
        if is_rocm()
        else [["nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.used", "--format=csv"]]
    )
    for cmd in commands:
        try:
            return subprocess.check_output(cmd, text=True, stderr=subprocess.STDOUT, timeout=5).strip()
        except Exception:
            continue
    return None


def device_info(device: str = "cuda") -> dict:
    """Collect structured environment and device metadata across CUDA/ROCm/CPU."""
    backend = gpu_backend()
    has_gpu = torch.cuda.is_available() and str(device).startswith("cuda")
    props = torch.cuda.get_device_properties(0) if has_gpu else None
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "gpu_backend": backend,
        "cuda_version": getattr(torch.version, "cuda", None),
        "hip_version": getattr(torch.version, "hip", None),
        "gpu_name": torch.cuda.get_device_name(0) if has_gpu else "CPU",
        "total_memory_mib": round(props.total_memory / (1024 ** 2), 2) if props is not None else None,
        "smi_output": safe_smi_output() if has_gpu else None,
    }


def load_yaml_config(path: str | Path | None) -> dict:
    """Load a YAML configuration file into a dict (empty dict when path is None)."""
    if path is None:
        return {}
    if yaml is None:
        raise RuntimeError("PyYAML is required to load --config YAML files (pip install pyyaml)")
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Config file not found: {p}")
    data = yaml.safe_load(p.read_text(encoding="utf-8"))
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"Config file must define a mapping at top level: {p}")
    return data


def resolve_model_path(path_or_id: str | Path, base_dir: Path) -> str:
    """Resolve local model paths against CWD or base_dir while passing HF repo IDs through."""
    text = str(path_or_id)
    direct = Path(text)
    if direct.exists():
        return str(direct.resolve())
    rel = base_dir / text
    if rel.exists():
        return str(rel.resolve())
    return text


def model_cache_kwarg(model) -> str:
    """Return 'cache' (Transformers 5.x) or 'past_key_values' (Transformers 4.x / custom)."""
    cls = type(model)
    cached = _CACHE_KWARG_BY_CLASS.get(cls)
    if cached is not None:
        return cached
    try:
        params = inspect.signature(model.forward).parameters
    except (TypeError, ValueError):
        params = {}
    kwarg = "cache" if "cache" in params else "past_key_values"
    _CACHE_KWARG_BY_CLASS[cls] = kwarg
    return kwarg


def get_output_cache(out):
    """Extract cache object from model output across Transformers 4.x and 5.x."""
    cache = getattr(out, "cache", None)
    if cache is not None:
        return cache
    return getattr(out, "past_key_values", None)


def iter_cache_kv(cache):
    """Yield per-layer (keys, values) tensors across DynamicCache 5.x, 4.x, or legacy tuples."""
    if cache is None:
        return
    layers = getattr(cache, "layers", None)
    if layers is not None:
        for layer in layers:
            yield layer.keys, layer.values
        return
    key_cache = getattr(cache, "key_cache", None)
    value_cache = getattr(cache, "value_cache", None)
    if key_cache is not None and value_cache is not None:
        for k, v in zip(key_cache, value_cache):
            yield k, v
        return
    for pair in cache:
        yield pair[0], pair[1]


def build_dynamic_cache(packed):
    """Build a DynamicCache from per-layer (key, value) tuples across Transformers versions."""
    try:
        return DynamicCache(packed)
    except TypeError:
        if hasattr(DynamicCache, "from_legacy_cache"):
            return DynamicCache.from_legacy_cache(packed)
        raise


def percentile(values, q: float) -> float | None:
    """Linear-interpolated percentile (0 <= q <= 1); returns None for empty input."""
    if not values:
        return None
    if not 0.0 <= q <= 1.0:
        raise ValueError(f"Percentile q must be in [0, 1], got {q}")
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return ordered[0]
    pos = (len(ordered) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(ordered) - 1)
    frac = pos - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def safe_empty_cache() -> None:
    """Release Python references and empty CUDA/ROCm allocator cache."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
