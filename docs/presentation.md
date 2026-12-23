# Configurable reports and launch plans

The presentation layer receives measured, modeled or trace-derived inputs. Its
public functions are still exported by `proofline.reporting` and
`proofline.ecosystem`. The same [configuration snapshot](configuration.md)
controls these outputs in Python, the CLI and MCP.

## Native comparison contract

The [performance context](../cpp/include/proofline/performance/comparison.hpp)
owns metric selection, qualification, label collisions and gate decisions.
C++ consumers submit a typed comparison request; a missing field is
`std::nullopt` and an invalid reading is `Reading{}`. Optional trace errors
disqualify both sides. The application returns the exact signed changes,
indices in request order and an explicit gate reason. Its signed ratios
use unsigned little-endian magnitudes, so implementations can compare
percentages by cross multiplication even for adjacent unbounded counters.
A rounded binary64 view of the result is presentation data only.

```cpp
using namespace proofline::performance;
ComparisonRequest request;
request.metrics = {{"tokens", "Throughput", 1, true, 400, 395}};
request.limit_pct = 1;
const ComparisonResult result = compare(request);
// regression = 1.25%, ordering = +1, passed = false
```

[Python](../proofline/presentation/comparison.py) binds a policy to metric
definitions, projects report fields and renders native results. The CLI,
MCP and Python API all use the same gate; rendering a rounded number never
changes the decision.

## Interpreting a comparison

A partial forward execution yields evidence about a prefix. A prefix is not an
estimate for a full model. When either side is incomplete, `diff_reports`
returns `gate_status="UNEVALUABLE_INCOMPLETE_TRACE"`, `gate_passed=false`, an
empty `metrics` list, and a `trace_errors` mapping keyed by `baseline` and/or
`candidate`. The CLI exits 1. HTML and Markdown identify the failing side instead
of charting the apparent speedup. A completed trace with dynamic assumptions
remains comparable, with its caveats attached.

Use a [metric policy](../proofline/config/data/metrics.json) to compare an
application-specific measurement. Positive priorities are tried in ascending
order; zero is a fallback. With a budget, the baseline determines the primary
metric before invalid or missing candidate values are discarded. Explicit
`primary_metric=` takes precedence. Decisions use the exact rational values of
the supplied numbers, independently of display rounding.

```python
from typing import Any
from proofline import diff_reports
from proofline.config import use_config

policy: dict[str, Any] = {
    "catalogs": {
        "metrics": {
            "images_per_sec": {
                "label": "Image throughput", "unit": "img/s",
                "higher_is_better": True, "priority": 1,
            }
        }
    }
}
with use_config(policy):
    result: dict[str, Any] = diff_reports(
        {"images_per_sec": 400}, {"images_per_sec": 395},
        max_regression_pct=1.0,
    )
    assert result["primary_regression_pct"] == 1.25
    assert result["gate_status"] == "FAIL_REGRESSION_EXCEEDED"
```

[Offline reports](../proofline/presentation/assets) package chart scripts and
style sheets as ordinary resources. The renderer inlines them alongside
JSON-encoded chart data. Share the resulting HTML file directly; the viewer
needs only a browser.

## Adding a launch command

For example, customize a deployment plan in a local `proofline.toml`:

```toml
[defaults.launch]
max_parallel = 8

[catalogs.launch.lab]
command = "lab-server --model {model} --ctx {context} --workers {parallel}"
options = [
  {when = "tp > 1", args = "--shards {tp}"},
  {quant = ["fp8"], when = "supports_fp8", args = "--fp8"},
]
```

Run `proofline fit deepseek-v3 --gpu 8xb200 --quant fp8 --json` to read
`launch_configs.commands.lab`. Commands are formatted, not executed. Templates
are split with POSIX shell tokenization before substitution and re-quoted
afterward, keeping a model path with spaces in one argument. String
placeholders are `model`, `quant` and `gguf`. Numeric placeholders and
[predicate inputs](expressions.md) are `tp`, `pp`, `dp`, `ep`, `gpus`,
`context`, `batch`, `parallel`, `gpu_layers`, `expert_parallel`, `moe`,
`supports_fp8`, `fits` and `pinned`. A rule with both filters requires a matching
quantization name and a true predicate. See the [shipped templates](../proofline/config/data/launch.json).

## Workload models

- [Scorecard records](../proofline/config/data/scorecard.json) name a spec device,
  calibrated device, precision, workload (GFLOP, decimal MB, stages), observation
  (microseconds) and source. Both predicted floors use the same hardware kernel
  as other cost requests. A profile exported from a catalog overlay contains the
  resolved device so it can be reloaded outside that configuration.
- [ONNX recipes](../proofline/config/data/onnx.json) map operator names to shape
  rules, cost expressions, gradient ratios and activation retention. For a
  shape-preserving vendor op, set `extends = "Relu"` and
  `work = "3 * elements"` in `[catalogs.onnx.VendorOp]`. Expressions can read
  `elements`, flattened matrix extents `M`, `N`, `K`, and `batch`, `sequence`,
  `width`, `input_spatial`. Unrecognized operators are reported in
  `auto_inferred_ops`. The [reader](../proofline/graph/onnx.py) uses ONNX's
  [integer attributes](https://github.com/onnx/onnx/blob/main/onnx/onnx.proto),
  [transposed convolution output sizes](https://onnx.ai/onnx/operators/onnx__ConvTranspose.html)
  and [quantized matmul operand order](https://onnx.ai/onnx/operators/onnx__QLinearMatMul.html).
- [Triton lint recipes](../proofline/config/data/triton_lint.json) provide
  default tile geometries, operator classifications, wave-fill thresholds and
  per-program demand expressions. Inputs are `M`, `N`, `K`, `stages`,
  `element_bytes`, `loops`, `loads`, `stores`, `dots`, `special`, `reductions`.
  Explicit tensor traffic supersedes the estimate. The AST supplies counts;
  the native expression engine evaluates the policy.

## Reproduction

On 2026-12-22, CPython 3.13.5 with CPU PyTorch 2.16.0 and ONNX 1.24.0:
[ONNX fixtures](../tests/graph/test_onnx_recipes.py) validated grouped
dilated convolution and broadcast matrix multiplication. The
[report tests](../tests/presentation) exercise incomplete traces, exact gates,
launch commands, portable profiles, calibration and custom cost policies.
A temporary differential harness compared 1,800 paired reports and Markdown
outputs with commit `29fd769` across both throughput and latency, including
subnormal floats, missing data and 5,001-digit integers. Every pair agreed
for reports without trace failures. Browser checks in Chromium used the example
TransformerBlock (1 × 256 × 512), a 2,048-device cluster hierarchy and an
incomplete comparison: SVG charts rendered, the Roofline hover inspector and
bank-layout selector updated, and the partial report showed a diagnostic only.
