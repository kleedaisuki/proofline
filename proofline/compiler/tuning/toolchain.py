"""Toolchain for op_autoopt."""

from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from proofline.compiler.forge.policy import ptxas_timeout
from proofline.compiler.tuning.search import _resolve_gpu
from proofline.config import effective_settings
from proofline.hardware.arch_specs import get_arch_capability
from proofline.hardware.devices import GPU


def compile_and_extract_ptx_evidence(
    ptx_source: str,
    gpu: str | GPU | None = None,
    *,
    timeout_s: float | None = None,
    threads_per_cta: int | None = None,
    dynamic_smem_bytes: int | None = None,
) -> dict[str, Any]:
    """Compile PTX source offline with `ptxas --verbose --gpu-name=<arch>` and parse via `ptx_perf.parse_ptxas_log`.

    Returns `{"available": False, "reason": "ptxas_not_found"}` cleanly when `ptxas` is not on PATH.
    """
    options: dict[str, Any] = effective_settings("autoopt")
    gpu = options["gpu"] if gpu is None else gpu
    if not isinstance(ptx_source, str) or not ptx_source.strip():
        raise ValueError("ptx_source must be a non-empty PTX source string")
    to_s: float = ptxas_timeout(timeout_s)
    dev = _resolve_gpu(gpu)

    ptxas_bin = shutil.which("ptxas")
    if not ptxas_bin:
        return {"available": False, "reason": "ptxas_not_found"}

    cap = get_arch_capability(dev)
    arch_raw = str(cap.arch).strip().lower()
    m_arch = re.fullmatch(r"sm_?(\d+[a-z]?)", arch_raw)
    if not m_arch:
        return {
            "available": False,
            "reason": f"unsupported_non_nvidia_arch:{cap.arch}",
            "device": dev.name,
            "arch": cap.arch,
        }
    ptxas_arch = f"sm_{m_arch.group(1)}"
    if not ptxas_arch.endswith("a") and re.search(rf"\.target\s+{re.escape(ptxas_arch)}a\b", ptx_source):
        ptxas_arch = f"{ptxas_arch}a"

    from proofline.evidence.ptx_perf import parse_ptxas_log

    with tempfile.TemporaryDirectory(prefix="proofline_ptxas_") as tmpdir:
        ptx_path = Path(tmpdir) / "kernel.ptx"
        cubin_path = Path(tmpdir) / "kernel.cubin"
        ptx_path.write_text(ptx_source, encoding="utf-8")
        cmd = [ptxas_bin, "--verbose", f"--gpu-name={ptxas_arch}", "-o", str(cubin_path), str(ptx_path)]
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=to_s,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return {
                "available": True,
                "compiled": False,
                "reason": "ptxas_timeout",
                "device": dev.name,
                "arch": ptxas_arch,
                "ptxas_path": ptxas_bin,
            }
        except OSError as exc:
            return {
                "available": True,
                "compiled": False,
                "reason": f"ptxas_exec_error:{exc}",
                "device": dev.name,
                "arch": ptxas_arch,
                "ptxas_path": ptxas_bin,
            }

    combined_log = "\n".join(part for part in (proc.stderr.strip(), proc.stdout.strip()) if part)
    if proc.returncode != 0:
        return {
            "available": True,
            "compiled": False,
            "reason": "ptxas_compile_failed",
            "device": dev.name,
            "arch": ptxas_arch,
            "ptxas_path": ptxas_bin,
            "returncode": int(proc.returncode),
            "ptxas_log": combined_log,
            "parsed": None,
            "kernels": [],
            "any_spill": None,
            "registers": None,
            "smem_bytes": None,
            "stack_bytes": None,
            "spill_store_bytes": None,
            "spill_load_bytes": None,
        }

    parsed = parse_ptxas_log(
        combined_log,
        threads_per_cta=threads_per_cta,
        dynamic_smem_bytes=dynamic_smem_bytes,
        device=dev,
    )
    kernels = list(parsed.get("kernels") or [])
    k0 = kernels[0] if kernels else {}
    return {
        "available": True,
        "compiled": True,
        "reason": None,
        "device": dev.name,
        "arch": ptxas_arch,
        "ptxas_path": ptxas_bin,
        "returncode": 0,
        "ptxas_log": combined_log,
        "parsed": parsed,
        "status": parsed.get("status"),
        "evidence": parsed.get("evidence"),
        "n_kernels": int(parsed.get("n_kernels", len(kernels))),
        "any_spill": parsed.get("any_spill"),
        "kernels": kernels,
        "registers": k0.get("registers"),
        "smem_bytes": k0.get("smem_bytes"),
        "stack_bytes": k0.get("stack_bytes"),
        "spill_store_bytes": k0.get("spill_store_bytes"),
        "spill_load_bytes": k0.get("spill_load_bytes"),
    }
