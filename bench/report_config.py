# Copyright 2026 origami-65537
# SPDX-License-Identifier: Apache-2.0
"""Print the effective runtime configuration as JSON for benchmark reports."""
import json
import os
import subprocess
import sys
import sysconfig
from dataclasses import asdict
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "engine"))

import torch  # noqa: E402
from b16 import flags  # noqa: E402


def _package_version(name):
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def _git(args):
    try:
        out = subprocess.run(
            ["git", "-C", str(ROOT), *args],
            check=False, capture_output=True, text=True, timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def _cuda_report():
    report = {
        "available": torch.cuda.is_available(),
        "torch_cuda_version": torch.version.cuda,
        "device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
    }
    devices = []
    if torch.cuda.is_available():
        for index in range(torch.cuda.device_count()):
            major, minor = torch.cuda.get_device_capability(index)
            devices.append({
                "index": index,
                "name": torch.cuda.get_device_name(index),
                "capability": f"{major}.{minor}",
                "total_memory_gib": round(
                    torch.cuda.get_device_properties(index).total_memory / 2**30, 2),
            })
    report["devices"] = devices
    return report


def _relevant_environment():
    prefixes = ("B16_", "LOSA_", "LB_")
    exact = {
        "CUDA_HOME",
        "CUDA_VISIBLE_DEVICES",
        "FLASHINFER_WORKSPACE_BASE",
        "HF_HUB_OFFLINE",
        "NVCC_PREPEND_FLAGS",
        "PYTORCH_ALLOC_CONF",
        "TORCH_CUDA_ARCH_LIST",
        "TORCHINDUCTOR_CACHE_DIR",
        "TRANSFORMERS_OFFLINE",
    }
    return {
        key: os.environ[key]
        for key in sorted(os.environ)
        if key.startswith(prefixes) or key in exact
    }


def _harness_config_report():
    from harness import HarnessConfig

    return {
        "profile_b16_stage": asdict(HarnessConfig.from_env(
            chunks_default=10, warmup_default=2)),
        "profile_b16_kernel": asdict(HarnessConfig.from_env(
            chunks_default=4, warmup_default=2)),
        "quality": asdict(HarnessConfig.from_env(
            chunks_default=8, warmup_default=0)),
        "render_mp4": asdict(HarnessConfig.from_env(
            chunks_default=8, warmup_default=0)),
        "vram_live": asdict(HarnessConfig.from_env(
            chunks_default=1, warmup_default=0)),
    }


def main():
    report = {
        "python": {
            "version": sys.version.split()[0],
            "executable": sys.executable,
            "platform": sysconfig.get_platform(),
        },
        "git": {
            "commit": _git(["rev-parse", "HEAD"]),
            "dirty": bool(_git(["status", "--porcelain"])),
        },
        "packages": {
            "torch": torch.__version__,
            "flashinfer-python": _package_version("flashinfer-python"),
            "sageattention": _package_version("sageattention"),
        },
        "cuda": _cuda_report(),
        "environment": _relevant_environment(),
        "b16_effective_config": flags.effective_snapshot(),
        "b16_benchmark_harness_config": _harness_config_report(),
    }
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
