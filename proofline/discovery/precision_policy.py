"""Typed, configuration-scoped precision and error policies; no tensor imports."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, cast

from proofline._compat import publish_records
from proofline._native import precision as _native
from proofline._utils import strict_bool, strict_float, strict_int
from proofline.config import Catalog, current_config, settings
from proofline.engine.expression import Expression, compile_expression
from proofline.evidence.formats import ALIASES
from proofline.hardware.formats import (
    NumericFormat,
    _dtype_key,
    dtype_bytes,
    format_spec,
)


@dataclass(frozen=True)
class FormatDefaults:
    fmt: str | None
    sparse_24: bool
    group_size: int
    keep_norms_high_precision: bool
    norm_dtype: str


@dataclass(frozen=True)
class PrecisionSpec:
    """Resolve omitted fields at construction, retaining the chosen policy after scope exit."""

    fmt: str = field(
        default_factory=lambda: format_defaults().fmt or settings("analysis")["dtype"]
    )
    sparse_24: bool = field(default_factory=lambda: format_defaults().sparse_24)
    group_size: int = field(default_factory=lambda: format_defaults().group_size)
    keep_norms_high_precision: bool = field(
        default_factory=lambda: format_defaults().keep_norms_high_precision
    )
    norm_dtype: str = field(default_factory=lambda: format_defaults().norm_dtype)

    @property
    def key(self) -> str:
        return _dtype_key(self.fmt)

    @property
    def label(self) -> str:
        tag: str = self.key.upper()
        if self.key in guards().group_scaled and self.group_size > 0:
            tag += f"(g{self.group_size})"
        if self.sparse_24:
            tag += "+2:4"
        return tag

    def effective_norm_dtype(self) -> str:
        if self.key in ("fp32", "fp64"):
            return self.key
        return (
            _dtype_key(self.norm_dtype)
            if _dtype_key(self.norm_dtype) in ("fp32", "bf16", "fp16")
            else "bf16"
        )

    def weight_bytes_per_elem(self) -> float:
        k: str = self.key
        base: float = float(dtype_bytes(k))
        if self.sparse_24 and k not in ("fp32", "fp64"):
            # 2:4 keeps 50% weights + 2-bit index per nonzero (0.125 B per original elem)
            base = 0.5 * base + 0.125
        # Only add external group-scale overhead when dtype_bytes(k) does not already bake in micro-scaling metadata
        if (
            k in guards().group_scaled
            and k not in guards().pre_scaled
            and self.group_size > 0
        ):
            # FP16/BF16 group scale = 2 bytes per group_size elements
            base += storage_policy().scale_bytes / float(self.group_size)
        return base

    def act_bytes_per_elem(self) -> float:
        k: str = self.key
        layout: NumericFormat | None = format_spec(k)
        return storage_policy().activation_overrides.get(
            k, layout.activation_bytes if layout is not None else dtype_bytes(k)
        )


@dataclass(frozen=True)
class AccuracyRecipe:
    recipe_id: str
    label: str
    category: str  # "baseline" | "lossless_or_near" | "low_precision" | "micro_scaled" | "approx_alg"
    weight_dtype: str
    act_dtype: str
    accum_dtype: str  # "fp32" | "fp16"
    compute_dtype: str  # key accepted by GPU.peak_flops
    weight_bytes: float
    act_bytes: float
    out_bytes: float
    block_size: int = (
        0  # 0 = per-tensor / IEEE native; >0 = micro-scaling group/block size
    )
    scale_dtype: str | None = None
    sparse_24: bool = False
    fast_math_sfu: bool = False
    approx_alg: str = "direct"
    rank_ratio: float | None = None
    kv_dtype: str | None = None
    hadamard_rotation: bool = False
    quant_overhead_ratio: float = (
        0.0  # extra dynamic quant/rotation memory+compute tax fraction
    )
    notes: str = ""

    def to_autoopt_override(
        self, *, tol_rtol: float | None = None, tol_atol: float | None = None
    ) -> dict[str, Any]:
        ov: dict[str, Any] = {
            "dtype": self.compute_dtype,
            "weight_dtype": self.weight_dtype,
            "act_dtype": self.act_dtype,
            "fp32_accum": self.accum_dtype == "fp32",
            "allow_tf32": self.compute_dtype == "tf32",
            "fast_math_sfu": self.fast_math_sfu,
            "sparse_24": self.sparse_24,
            "block_size": self.block_size,
            "approx_alg": self.approx_alg,
            "hadamard_rotation": self.hadamard_rotation,
            "recipe_id": self.recipe_id,
        }
        if self.rank_ratio is not None:
            ov["rank_ratio"] = self.rank_ratio
        if self.kv_dtype is not None:
            ov["kv_dtype"] = self.kv_dtype
        if tol_rtol is not None:
            ov["tol_rtol"] = tol_rtol
        if tol_atol is not None:
            ov["tol_atol"] = tol_atol
        return ov


@dataclass(frozen=True)
class Guards:
    names: tuple[str, ...]
    tokens: tuple[str, ...]
    kinds: tuple[str, ...]
    reductions: tuple[str, ...]
    quantized_kinds: tuple[str, ...]
    group_scaled: tuple[str, ...]
    pre_scaled: tuple[str, ...]
    dense_formats: tuple[str, ...]

    def sensitive(self, name: str, kind: str) -> bool:
        low: str = name.lower()
        return (
            kind in self.kinds
            or low in self.names
            or any(token in low for token in self.tokens)
            or (kind == "reduce" and low in self.reductions)
        )


@dataclass(frozen=True)
class Search:
    verify_cpu: bool
    sparsity_calibrated: bool
    include_sparse: bool
    include_low_rank: bool
    include_winograd: bool
    verify_end_to_end_cpu: bool
    auto_tighten: bool
    include_cast_boundary_cost: bool
    use_cuda_graph: bool
    operator_budgets: tuple[float, ...]
    layer_budgets: tuple[float, ...]
    buckets: int
    sensitivity_perturbation: float
    cast_traffic_ratio: float
    tolerance_floor: float
    tolerance_factor: float


@dataclass(frozen=True)
class Noise:
    operand_rms: Mapping[str, float]
    crest: float
    tensor_penalty: float
    block_penalty: float
    e8m0_multiplier: float
    e4m3_multiplier: float
    small_block_multiplier: float
    sparse_rms: float
    calibrated_sparse_rms: float
    svd_tail_scale: float
    svd_decay: float


def _text(value: object, key: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{key} must be a nonempty string")


@dataclass(frozen=True)
class Storage:
    activation_overrides: Mapping[str, float]
    scale_bytes: float


@dataclass(frozen=True)
class Cost:
    family: str
    shape: Mapping[str, int | bool]
    model: _native.CostModel
    accumulator_tile: int
    variance: Expression


def _cost(name: str, row: Mapping[str, Any]) -> Cost:
    formulas: tuple[str, ...] = ("work", "traffic", "special", "steps", "throughput")
    extra: set[str] = set(row) - {
        "family",
        "shape",
        "accumulator_tile",
        "variance",
        *formulas,
    }
    if extra:
        raise ValueError(f"Unknown precision cost fields {sorted(extra)}")
    family: str = row["family"]
    if not name or name != name.lower().strip():
        raise ValueError("use lowercase cost model names")
    required: set[str]
    if family in ("gemm", "mlp"):
        required = {"m", "n", "k", "batch"}
    elif family in ("reduction", "rmsnorm", "layernorm", "softmax"):
        required = {"num_rows", "hidden_dim"}
    elif family == "attention":
        required = {
            "head_dim",
            "q_len",
            "kv_len",
            "causal",
            "batch",
            "num_q_heads",
            "num_kv_heads",
        }
    elif family == "moe":
        required = {
            "total_tokens",
            "top_k_experts",
            "num_experts",
            "hidden_dim",
            "ffn_dim",
        }
    elif family == "conv2d":
        required = {"c_in", "c_out", "batch", "h", "w", "kernel_size", "groups"}
    else:
        raise ValueError(f"Unknown numerical reference family {family!r}")
    shape: Mapping[str, int | bool] = row["shape"]
    if not isinstance(shape, Mapping):
        raise ValueError("shape must map dimension names to sizes")
    missing: set[str] = required - shape.keys()
    if missing:
        raise ValueError(f"Missing shape fields {sorted(missing)} for {family!r}")
    for key, size in shape.items():
        if key == "causal":
            strict_bool(size, key)
        else:
            strict_int(size, key, min_val=1)
    names: tuple[str, ...] = (
        *shape,
        "weight_bytes",
        "act_bytes",
        "out_bytes",
        "kv_bytes",
        "rank",
        "winograd_2",
        "winograd_4",
        "peak",
        "scalar_peak",
        "fp16_accum",
    )
    model: _native.CostModel = _native.CostModel(
        *(compile_expression(row[field], names) for field in formulas)
    )
    tile: int = strict_int(row["accumulator_tile"], "accumulator_tile", min_val=1)
    variance: Expression = compile_expression(
        row["variance"], ("weight_rms", "act_rms", "accum_rms", "sfu_u", "kv_only")
    )
    return Cost(family, shape, model, tile, variance)


COSTS: Catalog[Cost] = Catalog("precision_costs", _cost)
Policy = Guards | Search | Noise | Storage | FormatDefaults


def _policy(name: str, row: Mapping[str, Any]) -> Policy:
    if name == "spec":
        spec: FormatDefaults = FormatDefaults(**row)
        if spec.fmt is not None:
            _text(spec.fmt, "fmt")
            if format_spec(spec.fmt) is None:
                raise ValueError(f"Unknown format {spec.fmt!r}")
        _text(spec.norm_dtype, "norm_dtype")
        if _dtype_key(spec.norm_dtype) not in ("fp32", "bf16", "fp16"):
            raise ValueError("norm_dtype must select fp32, bf16 or fp16")
        strict_int(spec.group_size, "group_size", min_val=0)
        strict_bool(spec.sparse_24, "sparse_24")
        strict_bool(spec.keep_norms_high_precision, "keep_norms_high_precision")
        return spec
    if name == "storage":
        storage: Storage = Storage(**row)
        strict_float(storage.scale_bytes, "scale_bytes", min_val=0)
        if not isinstance(storage.activation_overrides, Mapping):
            raise ValueError("activation_overrides must map formats to byte counts")
        for fmt, size in storage.activation_overrides.items():
            strict_float(size, fmt, exclusive_min=0.0)
        return storage
    if name == "guards":
        for key, items in row.items():
            if not isinstance(items, tuple):
                raise ValueError(f"{key} must be a list of names")
            for item in items:
                _text(item, key)
        return Guards(**row)
    if name == "search":
        search: Search = Search(**row)
        for key in (
            "verify_cpu",
            "sparsity_calibrated",
            "include_sparse",
            "include_low_rank",
            "include_winograd",
            "verify_end_to_end_cpu",
            "auto_tighten",
            "include_cast_boundary_cost",
            "use_cuda_graph",
        ):
            strict_bool(row[key], key)
        for key in ("operator_budgets", "layer_budgets"):
            if not isinstance(row[key], tuple):
                raise ValueError(f"{key} must be a list of error budgets")
            for value in row[key]:
                strict_float(value, key, exclusive_min=0.0)
        strict_float(
            search.sensitivity_perturbation,
            "sensitivity_perturbation",
            exclusive_min=0.0,
        )
        strict_int(search.buckets, "buckets", min_val=1)
        for key in ("cast_traffic_ratio", "tolerance_floor", "tolerance_factor"):
            strict_float(row[key], key, min_val=0)
        return search
    if name == "noise":
        noise: Noise = Noise(**row)
        if not isinstance(noise.operand_rms, Mapping):
            raise ValueError("operand_rms must map dtype names to error levels")
        for fmt, rms in noise.operand_rms.items():
            strict_float(rms, f"operand_rms.{fmt}", min_val=0)
        for key in row.keys() - {"operand_rms"}:
            strict_float(row[key], key, min_val=0, exclusive_min=(key == "crest"))
        return noise
    raise ValueError(f"Unknown precision policy section {name!r}")


def _recipe(name: str, row: Mapping[str, Any]) -> AccuracyRecipe:
    group: str
    rid: str
    group, _, rid = name.partition("-")
    if (
        group not in ("gemm", "layer", "attention", "reduction", "conv")
        or not rid.strip()
    ):
        raise ValueError("Expected <gemm|layer|attention|reduction|conv>-<recipe_id>")
    # Keep packed hardware rate keys distinct from operand quantizer names.
    fields: dict[str, Any] = dict(row)
    for dtype in ("weight_dtype", "act_dtype", "accum_dtype"):
        value: str = fields[dtype]
        _text(value, dtype)
        fields[dtype] = ALIASES.get(value, value)
    recipe: AccuracyRecipe = AccuracyRecipe(recipe_id=rid, **fields)
    for key in (
        "label",
        "category",
        "weight_dtype",
        "act_dtype",
        "compute_dtype",
        "approx_alg",
    ):
        _text(getattr(recipe, key), key)
    for key in ("scale_dtype", "kv_dtype"):
        if row.get(key) is not None:
            _text(row[key], key)
    if format_spec(recipe.compute_dtype) is None:
        raise ValueError(f"Unknown compute_dtype {recipe.compute_dtype!r}")
    if recipe.kv_dtype is not None and format_spec(recipe.kv_dtype) is None:
        raise ValueError(f"Unknown kv_dtype {recipe.kv_dtype!r}")
    for operand in (recipe.weight_dtype, recipe.act_dtype):
        if operand not in noise_policy().operand_rms:
            raise ValueError(f"Missing precision_policy.noise.operand_rms.{operand}")
    if group == "layer" and recipe.approx_alg != "direct":
        raise ValueError(
            "CPU layer recipes require a direct Linear or Conv2d implementation"
        )
    if recipe.accum_dtype not in ("fp32", "fp16"):
        raise ValueError("accum_dtype must be fp32 or fp16")
    if not isinstance(recipe.notes, str):
        raise ValueError("notes must be a string")
    for key in ("act_bytes", "weight_bytes", "out_bytes"):
        strict_float(row[key], key, exclusive_min=0.0)
    strict_float(recipe.quant_overhead_ratio, "quant_overhead_ratio", min_val=0.0)
    strict_int(recipe.block_size, "block_size", min_val=0)
    for key in ("sparse_24", "fast_math_sfu", "hadamard_rotation"):
        strict_bool(getattr(recipe, key), key)
    if recipe.rank_ratio is not None or recipe.approx_alg == "low_rank_svd":
        strict_float(recipe.rank_ratio, "rank_ratio", exclusive_min=0.0, max_val=1.0)
    return recipe


def _format(name: str, row: Mapping[str, Any]) -> PrecisionSpec:
    spec: PrecisionSpec = PrecisionSpec(**row)
    _text(spec.fmt, "fmt")
    _text(spec.norm_dtype, "norm_dtype")
    if format_spec(spec.fmt) is None:
        raise ValueError(f"Unknown format {spec.fmt!r}")
    strict_int(spec.group_size, "group_size", min_val=0)
    strict_bool(spec.sparse_24, "sparse_24")
    strict_bool(spec.keep_norms_high_precision, "keep_norms_high_precision")
    return spec


_POLICIES: Catalog[Policy] = Catalog("precision_policy", _policy)
_RECIPES: Catalog[AccuracyRecipe] = Catalog("precision_recipes", _recipe)
_FORMATS: Catalog[PrecisionSpec] = Catalog("precision_sweep", _format)


def storage_policy() -> Storage:
    return cast(Storage, _POLICIES["storage"])


def format_defaults() -> FormatDefaults:
    return cast(FormatDefaults, _POLICIES["spec"])


def guards() -> Guards:
    return cast(Guards, _POLICIES["guards"])


def search_policy() -> Search:
    return cast(Search, _POLICIES["search"])


def noise_policy() -> Noise:
    return cast(Noise, _POLICIES["noise"])


def _recipe_groups() -> dict[str, tuple[AccuracyRecipe, ...]]:
    groups: dict[str, list[AccuracyRecipe]] = {}
    for key, rec in _RECIPES.items():
        groups.setdefault(key.partition("-")[0], []).append(rec)
    return {group: tuple(recipes) for group, recipes in groups.items()}


def recipes(group: str) -> tuple[AccuracyRecipe, ...]:
    return current_config().memoize(_recipe_groups)[group]


def default_formats() -> tuple[PrecisionSpec, ...]:
    return tuple(_FORMATS.values())


def resolve_format(name: str) -> PrecisionSpec:
    """Named sweep rows take precedence over shorthand physical formats."""
    return _FORMATS[name] if name in _FORMATS else PrecisionSpec(name)


publish_records("proofline.precision", PrecisionSpec)
publish_records("proofline.accuracy_pareto", AccuracyRecipe)
