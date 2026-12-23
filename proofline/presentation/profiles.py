"""Reference workloads, calibration scorecards and portable profile submission."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

from proofline.config import Catalog
from proofline.hardware.devices import GPU, GPU_PRESETS, Cost, score
from proofline.hardware.formats import format_spec


@dataclass(frozen=True)
class _Reference:
    workload: str
    spec_preset: str
    cal_preset: str
    dtype: str
    W_GFLOP: float
    Q_MB: float
    stages: int
    measured_us: float
    source: str

    def floor_us(self, preset: str) -> float:
        cost: Cost = Cost(
            self.workload, self.W_GFLOP * 1e9, self.Q_MB * 1e6, self.stages, self.dtype
        )
        return 1e6 * score(cost, GPU_PRESETS[preset], use_graph_tau=True)


def _reference(key: str, row: Mapping[str, Any]) -> _Reference:
    item: _Reference = _Reference(**row)
    for field in ("workload", "dtype", "source", "spec_preset", "cal_preset"):
        if not isinstance(row[field], str) or not row[field].strip():
            raise ValueError(f"{field} must be a nonempty string")
    for preset in (item.spec_preset, item.cal_preset):
        if preset not in GPU_PRESETS:
            raise ValueError(f"unknown reference device {preset!r}")
    if format_spec(item.dtype) is None:
        raise ValueError(f"unknown reference format {item.dtype!r}")
    for field in ("W_GFLOP", "Q_MB", "measured_us"):
        value: Any = row[field]
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError(f"{field} must be finite and nonnegative")
    if item.measured_us == 0:
        raise ValueError("measured_us must be positive")
    if type(item.stages) is not int or item.stages < 0:
        raise ValueError("stages must be a nonnegative integer")
    return item


_REFERENCES: Catalog[_Reference] = Catalog("scorecard", _reference)


def get_validation_scorecard() -> dict[str, Any]:
    """Compare vendor datasheet Roofline floors vs. real measured wall-clock across verified hardware profiles."""
    rows: list[dict[str, Any]] = []
    attain_list: list[float] = []
    spec_errs: list[float] = []
    for item in _REFERENCES.values():
        t_spec_us: float = item.floor_us(item.spec_preset)
        t_cal_us: float = item.floor_us(item.cal_preset)
        t_meas_us: float = item.measured_us
        eff_pct: float = 100.0 * t_spec_us / t_meas_us
        err_spec_pct: float = abs(t_spec_us - t_meas_us) / t_meas_us * 100.0
        attain_list.append(eff_pct)
        spec_errs.append(err_spec_pct)
        rows.append(
            {
                "workload": item.workload,
                "device": GPU_PRESETS[item.spec_preset].name,
                "T_spec_floor_us": round(t_spec_us, 2),
                "T_cal_floor_us": round(t_cal_us, 2),
                "T_measured_us": round(t_meas_us, 2),
                "roofline_attainment_pct": round(eff_pct, 1),
                "spec_gap_pct": round(err_spec_pct, 1),
                "source": item.source,
            }
        )
    return {
        "n_benchmarks": len(rows),
        "mean_datasheet_attainment_pct": round(sum(attain_list) / max(1, len(attain_list)), 1),
        "mean_datasheet_gap_pct": round(sum(spec_errs) / max(1, len(spec_errs)), 1),
        "rows": rows,
    }


def format_profile_submission(profile_path: str | Path) -> dict[str, Any]:
    """Sanitize a calibrated profile JSON and generate a GitHub submission snippet for `profiles/`."""
    from proofline.hardware.profiles import decode_profile

    p: Path = Path(profile_path)
    raw: dict[str, Any] = json.loads(p.read_text(encoding="utf-8"))
    gpu, _, _ = decode_profile(raw, source=str(p))

    # Include the complete hardware vocabulary, in particular legacy t-only
    # profiles, but do not copy opaque measurement metadata into the submission.
    safe_keys: set[str] = {field.name for field in fields(GPU)} | {
        "device_name",
        "backend",
        "vram_unit",
        "vram_detected",
        "F_bf16",
        "F_fp16",
        "bw_kernel",
        "tensor_gemm_dtype",
        "torch_version",
        "tau_graph_measured",
        "tau_graph_method",
        "mps_recommended_max_gb",
    }

    def _sanitize_json_val(v: Any) -> Any:
        if isinstance(v, float) and not math.isfinite(v):
            return None
        if isinstance(v, dict):
            return {k: _sanitize_json_val(val) for k, val in v.items()}
        if isinstance(v, list):
            return [_sanitize_json_val(val) for val in v]
        return v

    sanitized: dict[str, Any] = {k: _sanitize_json_val(v) for k, v in raw.items() if k in safe_keys}
    # Flatten references so the recipient does not need the sender's private catalogs.
    if "extends" in raw:
        sanitized.update(asdict(gpu), vram_unit="GiB")
    sanitized.setdefault("device_name", gpu.name)
    slug = re.sub(r"[^a-z0-9]+", "-", gpu.name.lower()).strip("-") or "custom-device"
    suggested_file = f"profiles/{slug}.json"
    markdown = (
        f"### Hardware Calibration Profile: `{gpu.name}`\n\n"
        f"- Suggested path: `{suggested_file}`\n"
        f"- Summary: `{gpu}` | SMs/Cores={gpu.sm_count} | VRAM={gpu.vram_gb:.2f} GiB | unified={gpu.unified_memory}\n\n"
        f"```json\n{json.dumps(sanitized, indent=2, allow_nan=False)}\n```\n"
    )
    return {
        "suggested_file": suggested_file,
        "device": gpu.name,
        "sanitized_profile": sanitized,
        "github_markdown": markdown,
        "submit_url": "https://github.com/kongtou20070406/proofline/issues/new?title="
        + f"Hardware+profile:+{slug}",
    }
