"""Pick the best available device and record the machine used for a run.

Order of preference: CUDA GPU, then Apple GPU (MPS), then CPU.
The recorded information goes into results.json and into the report, so the
hardware stated in the report is always the hardware that really ran.
"""
import os
import platform
import subprocess
import sys


def pick_device(preference="auto"):
    """Return 'cuda', 'mps' or 'cpu'. 'auto' picks the fastest one present."""
    try:
        import torch
    except ImportError:
        return "cpu"
    has_cuda = torch.cuda.is_available()
    has_mps = bool(getattr(torch.backends, "mps", None)) and torch.backends.mps.is_available()
    if preference == "auto":
        return "cuda" if has_cuda else ("mps" if has_mps else "cpu")
    if preference == "cuda" and not has_cuda:
        raise SystemExit("--device cuda was asked for, but no CUDA GPU is available.")
    if preference == "mps" and not has_mps:
        raise SystemExit("--device mps was asked for, but Apple MPS is not available.")
    return preference


def _run(cmd):
    try:
        return subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return None


def _cpu_model():
    if sys.platform == "darwin":
        return _run(["sysctl", "-n", "machdep.cpu.brand_string"]) or platform.processor()
    if sys.platform.startswith("linux"):
        try:
            for line in open("/proc/cpuinfo"):
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
        except OSError:
            pass
    return platform.processor() or platform.machine()


def _ram_gb():
    try:
        if sys.platform == "darwin":
            return round(int(_run(["sysctl", "-n", "hw.memsize"])) / 2**30, 1)
        if sys.platform.startswith("linux"):
            for line in open("/proc/meminfo"):
                if line.startswith("MemTotal"):
                    return round(int(line.split()[1]) / 2**20, 1)
        import psutil
        return round(psutil.virtual_memory().total / 2**30, 1)
    except Exception:
        return None


def _version(name):
    try:
        from importlib.metadata import version
        return version(name)
    except Exception:
        return None


def environment(device):
    """Facts about the machine and the libraries, for the report."""
    info = {
        "device": device,
        "cpu_model": _cpu_model(),
        "cpu_logical_cores": os.cpu_count(),
        "ram_gb": _ram_gb(),
        "os": f"{platform.system()} {platform.release()}",
        "python": platform.python_version(),
        "torch": _version("torch"),
        "sentence_transformers": _version("sentence-transformers"),
        "rank_bm25": _version("rank-bm25"),
        "numpy": _version("numpy"),
        "datasets": _version("datasets"),
        "gpu_name": None,
        "gpu_memory_gb": None,
    }
    try:
        import torch
        if device == "cuda":
            p = torch.cuda.get_device_properties(0)
            info["gpu_name"] = p.name
            info["gpu_memory_gb"] = round(p.total_memory / 2**30, 1)
        elif device == "mps":
            info["gpu_name"] = "Apple GPU via Metal (MPS), shares memory with the CPU"
    except Exception:
        pass
    return info


def set_seeds(seed):
    import random
    import numpy as np
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
