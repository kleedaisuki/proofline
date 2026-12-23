# Changelog

All notable changes to Proofline are documented here.

## v2.3.0 — Native engine and editable PyTorch source

### Installation and migration

- Install a platform wheel or run `python -m pip install -e .` from the checkout
  with Python 3.10+ and a C++23 compiler. Reinstall after editing native sources.
  The [standalone CMake target](docs/architecture.md#c-without-python) also
  supports C++ consumers independently of Python.
- Python modules are organized by domain. Existing public imports and saved
  record identities remain available. Edit presets through [scoped overlays](docs/configuration.md)
  instead of modifying the packaged lookup tables in place.

### Added

- `proofline skill` reads the [bundled agent guide](proofline/skills/proofline/SKILL.md).
  Select a workflow by command name or use `--list`, `--json` and `--path`
  for agent discovery from the local installation.
- The [C++23 engine](cpp/include/proofline/proofline.hpp) exposes typed use cases
  for seven [bounded contexts](docs/domain-map.md). The installed
  `proofline::engine` and original `proofline::kernel` share one static library.
  The Python extension activates context bindings on demand.
- `proofline.Engine` and `proofline.capture` support repeated analysis and
  optimization of a pinned program. `plan_source`, `compile`, `export_source`,
  the `proofline compile` command and the `proofline_compile` MCP tool expose
  [editable source, Git patches and independent replay](docs/source-export.md).
- [Guarded Triton and CUDA implementations](docs/specialization.md) preserve
  the original branch predicate, select variants from weighted workloads
  and execute the original expression on misses. Training exports can
  select checkpoint regions under a saved-activation budget.
- `proofline config show` and `config validate` resolve TOML and JSON overlays;
  `--field` traces a value back to its source. Use `proofline solve`,
  `compile_program()`, or the `proofline_solve` MCP tool for
  [new cost models](docs/program.md), including correlated cases, independent
  axes, resource constraints and multiple objectives.

### Changed

- Graph partitioning, transformation selection, backward replay, target
  scheduling, deployment planning and evidence attribution consume typed
  native decisions. The CLI, MCP server and library share host adapters.
- Incomplete PyTorch traces produce diagnostics and a failing `check` exit
  status. A comparison requiring a partial trace reports insufficient evidence
  rather than ranking partial work against a completed run.
- Forward certificates use the requested phase and storage format. Calibrated
  profiles preserve price and capabilities. Prefill-only studies use input
  throughput and time to first token instead of pricing nonexistent output.

## v2.2.0

### Added
- **1k–10k+ GPU Production Cluster Engine (`proofline/cluster_scale.py`, `proofline cluster`, `proofline_cluster` MCP, `render_cluster_html_report`)**:
  - **AI-Cluster "Numbers Everyone Should Know" Latency Hierarchy (`cluster_latency_numbers`, `format_cluster_latency_numbers`)**: Parametric sub-nanosecond-to-hour latency & bandwidth ladder across Register/SMEM/L2/HBM, CUDA Graph/Eager launch, NVLink/NVL72/XGMI/ICI scale-up domains, Grace C2C/PCIe host transfers, Leaf-rail & oversubscribed Spine/Clos RDMA, 1-sequence MLA/GQA KV transfers, local NVMe & parallel FS full-model checkpoints, synchronous straggler tails, cross-DC WAN RTT, and cluster MTBF fault recovery.
  - **4-Tier Topology & Congestion-Aware Collectives (`ClusterTopologySpec`, `CLUSTER_TOPOLOGY_PRESETS`, `analyze_cluster_collective`)**: Presets for `gb200_nvl72_ib_xdr`, `h100_8gpu_ib_ndr_rail`, `h100_8gpu_ib_ndr_oversub2x`, `b200_8gpu_roce400`, `mi355x_8gpu_roce400`, and `tpu_v6e_pod`; models scale-up domain locality, leaf radix, spine oversubscription, ECMP hash polarization, PFC congestion penalties, DeepEP hierarchical overlap, and concurrent EP + DP/FSDP fabric sharing.
  - **Production Training Loops, Stragglers & Reliability ETTR (`analyze_cluster_training`, `recommend_cluster_training`, `prove_cluster_training_z3`)**: Models 6D parallelism across `1,024–32,768+` GPUs with `1F1B`, `interleaved_1f1b`, `zero_bubble`, and `dualpipe` overlap schedules, DeepEP async overlap, Gumbel/normal extreme-value straggler tails, GPU/node MTBF scaling, async NVMe vs. sync Lustre/object-store checkpoints, Young–Daly optimal checkpoint intervals, wall-clock Goodput MFU (`ETTR`), ranked ROI sensitivity levers, and Z3 UNSAT conflict-core verification.
  - **Production Disaggregated Inference & Adaptive-Depth Looped Models (`analyze_cluster_inference`, `analyze_adaptive_depth_batching`)**: Models Colocated vs. Prefill–Decode (PD) Disaggregated fleets (`64–10,000+` GPUs) with Wide-EP decode, Prefill→Decode KV-cache transfer paths (`scale_up_nvlink`, `leaf_rdma_nixl`, `spine_rdma_nixl`) & fabric saturation, layerwise KV streaming, Allen–Cunneen `G/G/c` & overflow-safe Erlang-C P50/P95/P99 TTFT/TPOT queuing bounds, distributed prefix-cache router hit decay (`kv_aware_hash` vs. `round_robin`), and exact order-statistic modeling for adaptive-depth / looped transformers (`synchronous` straggler waste vs. `continuous_depth` batching).
  - **Cluster Production Evidence Parsers & Reconciliation (`parse_nccl_trace`, `parse_flight_recorder`, `parse_cluster_training_log`, `parse_serving_latency_log`, `reconcile_cluster_evidence`)**: Pure-Python zero-NumPy parsers for Kineto/NCCL Chrome traces (with exact interval-union compute/comm overlap), PyTorch Flight Recorder collective dumps, and training/serving JSON/JSONL/CSV telemetry, emitting `CONFIRMED`/`WARN`/`REFUTED`/`UNVERIFIED` checks and 9-bucket gap attribution.
  - **Offline Cluster HTML Visualizer (`render_cluster_html_report`)**: Self-contained HTML/SVG reports across all cluster subcommands (`--html`).
- **Algorithmic Discovery & Multi-Level HBL I/O Bounds (`proofline/alg_discover.py`, `proofline discover`, `proofline_discover` MCP)**:
  - `TensorEGraph` / `discover_egraph_rewrites` / `discover_egraph_from_expr`: Pure-Python Union-Find equality saturation with **DAG-aware shared-subexpression cost extraction** and an AST-safe arbitrary tensor expression frontend (`expr`), automatically discovering MLA weight absorption, LoRA / distributive factoring, RMSNorm/LayerNorm affine absorption, Softmax scale absorption, Kronecker-vec, and Woodbury low-rank solves with randomized Schwartz–Zippel witnesses while rejecting numerically unstable FP16/BF16 traps (`Winograd F(4x4,3x3)`, catastrophic one-pass variance, sub-crossover Strassen).
  - `solve_hbl_io_bound` / `solve_einsum_and_hbl_io` / `synthesize_einsum_kernel`: Exact rational (`fractions.Fraction`) Bland-rule Simplex solver certifying primal/dual multi-level Red-Blue Pebble / Shearer / Hölder–Brascamp–Lieb I/O lower bounds, HBL arithmetic-intensity ceiling vs. GPU ridge classification, optimal Einsum contraction trees, and AST-verified runnable `run_optimal_einsum` + HBL-tiled `@triton.jit` kernel synthesis (`einsum --out`).
  - `analyze_semiring_and_recurrence` / `detect_recurrence_semiring_in_module`: Certifies semiring associativity for linear/affine recurrences comparing Sequential vs. executable `blelloch_affine_scan_torch` $O(\log T)$ Parallel Prefix Scan vs. Chunkwise SSD Dual (solving optimal chunk size $C^*$ + AST-verified Triton scaffold), automatically scans unrolled PyTorch FX modules to pinpoint exact nonlinear blocking ops (`recurrence-fx`), falsifies nonlinear recurrences honestly, and certifies online reduction monoids.
  - `discover_fx_rewrites`: Multi-consumer PyTorch FX lowering covering shared `RMSNorm`/`LayerNorm` affine absorption across QKV/SwiGLU consumers, MLA Q/K and V/O weight absorption, attention scalar scale absorption, FLOP-beneficial consecutive linear chain collapse (preserving narrow low-rank bottlenecks), residual identity folding (`x + Linear(x)`), LoRA merges, and live CPU FP32 parity + promotion-regression safety gates.
- **Launch-Aware Executable Kernel Forge (`proofline/kernel_forge.py`, `proofline forge`, `proofline_forge` MCP)**:
  - `plan_launch_strategy`: Jointly models kernel execution floors with 6 dispatch regimes (`eager_triton_python`, `eager_cpp_aot_launcher`, `cuda_graph_capture`, Hopper/Blackwell `pdl_cuda_graph_chain`, `grouped_single_launch`, `persistent_megakernel`), quantifying launch tax and ROI vs. inner-kernel micro-tuning.
  - `synthesize_kernel_scaffold`: Emits AST-verified runnable Triton & CUDA/CuTe kernel scaffolds with solved tile/swizzle configs and integrated launch wrappers across `gemm`, `attention`, `reduction`, `moe`, `fused_mlp`, and `recurrent_megakernel`.
  - `forge_iterate`: Unified closed-loop kernel refinement step prioritizing soundness (PTX), numerical parity (`locate-error`), launch overhead, and `ptxas`/SASS/NCU microarchitecture mutations up to a model-floor stopping oracle.
- **Assisted Autonomous Operator Optimizer (`proofline/op_autoopt.py`, `proofline autoopt`, `proofline_autoopt` MCP)**:
  - `auto_optimize_operator`: Unites algorithmic discovery (`family`, `einsum`, `egraph`, `semiring`) with multi-candidate portfolio synthesis, 4 zero-GPU hard pruning gates (AST/lint, SMEM/register occupancy via `compute_sm_occupancy`, numerical stability, Pareto/config deduplication), and executable benchmark harness generation.
  - `mutate_kernel_from_evidence`: Maps real PTX, `ptxas`, SASS, NCU, `locate-error`, and `bench` evidence via `forge_iterate` into concrete mutated schedule parameters (`max_regs_per_thread`, `num_stages`, `BLOCK_M`, `split_k`, `swizzle_xor`, `vectorize_128b`, `launch_mode`, `allow_tf32`, `fp32_accum`) and re-synthesizes AST-verified runnable kernel scaffolds.
  - `OperatorOptSession` & `emit_operator_bench_harness`: JSON-persisted stateful multi-round optimization harness with lossless GPU serialization, online median residual calibration & LOO MAPE tracking, strict parity-before-speedup promotion, config-signature deduplication, L2-flushed interleaved paired benchmark + FP32 parity script export, and a 4-state stopping oracle (`STOP_NEAR_MODEL_FLOOR`, `STOP_DIMINISHING_RETURNS`, `STOP_BUDGET_REACHED`, `CONTINUE`).

### Changed
- Expanded CLI to 19 task-oriented subcommands (`+ cluster`, `+ discover`, `+ forge`, `+ autoopt`) and MCP server to 18 tools (`+ proofline_cluster`, `+ proofline_discover`, `+ proofline_forge`, `+ proofline_autoopt`).

## v2.1.0

### Added
- **General-Purpose Auto-Optimization Loop (`proofline/autoloop.py`, `proofline autoloop`, `proofline_autoloop` MCP)**:
  - `calibrate_for_autoloop`: Live single-GPU hardware calibration helper measuring sustained compute (`TFLOP/s`), memory bandwidth (`GB/s`), eager launch overhead (`tau_eager`), and CUDA Graph launch overhead (`tau_graph`) for closed-loop optimization.
  - `OnlineResidualCalibrator`: Online regime-bucketed / scale / affine residual calibrator with leave-one-out (LOO) error tracking that adapts zero-GPU analytical latency estimates to live measured workloads.
  - `prune_and_rank_candidates`: Zero-GPU feasibility pruning (SMEM/register/memory budget) and Pareto candidate ranking before spending GPU benchmark time.
  - `diagnose_optimization_gap`: Decomposes measured-vs-floor latency gaps across hardware/compiler evidence and evaluates patience-based stopping criteria (`target_efficiency`, `min_headroom`).
  - `OptimizationSession` & `format_autoloop_report`: Stateful multi-round hypothesis/verify/promote optimization controller (`init`, `prune`, `diagnose`, `eval`) integrating paired benchmarking, FP32 numerical parity gates, and 95% bootstrap confidence intervals.
- **Operator Numerical Error Locator (`proofline/error_locator.py`, `proofline locate-error`, `proofline_locate_error` MCP, plus callable/state isolation hardening in `proofline/bench.py`)**:
  - `locate_operator_error` & `format_error_localization_report`: Pinpoints which layer/operator and root cause drives numerical discrepancies between reference and candidate PyTorch modules or custom kernels.
  - Exact output witness comparison covering finite/nonfinite divergences, extended-precision `Fraction` tolerance checks (`longdouble`/`clongdouble`/`uint64`), structured NumPy padding views, storage aliasing, and C-primitive subclass guards.
  - Hook-based forward divergence tracing, causal FP32 layer substitution, counterfactual quantized-input controls (separating pure downstream precision amplification from genuine culprits), controlled root-cause probes (`TF32_MANTISSA_TRUNCATION`, `NONFINITE_NAN_OR_OVERFLOW`, `PRECISION_ACCUM_OR_DTYPE_LOSS`, `NONDETERMINISM_OR_RACE`, `SEMANTIC_OR_FORMULA_BUG`), and optional static PTX/ULP round-off cross-checks.
- **End-to-End Verification**:
  - Added comprehensive test coverage in `tests/test_v21_autoloop.py` (207/207 zero-GPU repository tests passing across Python 3.10–3.12) and live CUDA validation on NVIDIA A100-SXM4-80GB (`calibrate_for_autoloop`, `OptimizationSession` `1.55x` SDPA promotion, `OnlineResidualCalibrator` MAPE `96.88% -> 3.68%`, and `locate_operator_error` TF32/FP16 overflow/causal BF16 substitution).

### Changed
- Expanded CLI to 15 task-oriented subcommands (`+ autoloop`, `+ locate-error`) and MCP server to 14 tools (`+ proofline_autoloop`, `+ proofline_locate_error`).

## v2.0.0

### Added
- **Hardware Evidence Reconciliation Loop (`proofline/hw_evidence.py`, `proofline gap --ncu-csv/--sass/--inductor-cache`, `proofline_reconcile` MCP)**:
  - `parse_ncu_csv`: Parses Nsight Compute `ncu --csv` (both `--page details` long format and `--page raw` wide tables with unit normalization) into `MEASURED` duration, occupancy, registers, SMEM, SM/DRAM throughput, L1/L2 hit rates, global load sectors/req, SMEM bank conflicts, and warp stall distributions.
  - `parse_sass_dump`: Parses `cuobjdump --dump-sass` / `nvdisasm` disassembly into `COMPILED` local-memory spill (`LDL`/`STL`) detection, `LDG`/`STG` 128b/256b vectorization share, `LDGSTS`/TMA, Tensor Core MMA, SFU (`MUFU.*`), and operand register lower bounds.
  - `inspect_inductor_cache`: Recursively inspects TorchInductor debug directories and `.triton/cache` trees (zero-GPU file parsing by default; optional `cuobjdump` cubin disassembly), linking `output_code.py` kernels and PyTorch source lines to compiled Triton JSON metadata, `.ptx`, `.sass`, and `ptxas` logs.
  - `reconcile_hardware_evidence`: Cross-checks Proofline predictions against NCU/SASS/Inductor/`ptxas` evidence (`CONFIRMED`, `REFUTED`, `WARN`, `UNVERIFIED`).
- **Non-GEMM Low-Level Schedule Solvers (`proofline/non_gemm_solvers.py`, `proofline schedule`, `proofline_schedule` MCP, auto-wired in `optimize_module`)**:
  - `solve_attention_schedule`: FlashAttention / GQA / MQA / DeepSeek MLA / FlashDecoding `split_kv` / Paged KV solver modeling `(Br, Bc, num_warps, num_stages, split_kv)`, SMEM caps, XOR swizzle, register occupancy, SFU `exp2` (`MUFU.EX2`) vs MMA throughput ratio, and causal diagonal imbalance.
  - `solve_moe_grouped_gemm_schedule`: Compares `persistent_grouped_gemm`, `padded_batched_gemm`, and `per_expert_loop` under explicit or analytically skewed expert routing histograms.
  - `solve_fused_reduction_schedule`: Solves exact `persistent_register` vs `persistent_smem` vs `looped_two_pass` crossovers for `rmsnorm`, `layernorm`, `softmax`, `cross_entropy`, and `rmsnorm_residual_rope` with 16B vectorization and small-batch `split_row` support.
- **Paired Idle-GPU Benchmark & FP32 Parity Gate (`proofline/bench.py`, `proofline bench`, `proofline_bench` MCP)**:
  - Runs pre-timing same-dtype & FP32 numerical parity verification, idle-GPU checks, `2x L2` cache flushes on CUDA, interleaved A/B & B/A paired sampling, and deterministic 2000-resample paired 95% bootstrap CIs (`FASTER` / `SLOWER` / `INCONCLUSIVE_NOISE` / `PARITY_FAILED` / `REGRESSION_EXCEEDED`).
  - `attach_bench_to_plan` upgrades `optimize_module` provenance strictly from `UNMEASURED` to `MEASURED` when parity passes.
- **Interactive Offline HTML Visualizers (`render_optimize_html_report`, `render_blueprint_html_report`, `--html` on `optimize` & `blueprint`)**:
  - Zero-dependency interactive HTML/SVG reports featuring counterfactual effort-vs-latency Pareto bars, exact architecture register-occupancy cliff curves, 32-bank SMEM naive vs CuTe XOR-swizzle visualizers, Sequential-vs-Persistent-Megakernel boundary timelines, kernel latency/resource charts, and hardware reconciliation tables.
- **Inter-Kernel Boundary & Persistent Megakernel Analyzer (`proofline/megakernel.py`, wired into `optimize_module` & `render_optimize_html_report`)**:
  - `analyze_inter_kernel_boundaries` decomposes sequential inter-kernel boundary tax (CUDA Graph/eager launches, dependent grid-drain/L2 barriers, internal SM tail-wave bubbles, and Roofline-conserving `Store-activations || Load-next-weights` overlap & L2 handoff) against persistent megakernel atomic tile-sync overhead and falsifiable SMEM/register-union walls (`P4_persistent_megakernel`, strictly floored at `T_abs_floor_us`).
- **Layered Low-Level GPU Optimization Stack (`arch_specs.py`, `layout_analyzer.py`, `schedule_solver.py`, `ptx_perf.py`, `optimizer.py`)**:
  - Architecture-specific ISA & occupancy modeling (`sm75`–`sm120`, `cdna3`/`cdna4`, Apple, TPU, DaVinci, x86 CPU), including calibrated `sm120` RTX 5090 limits (`100 KiB/SM`, `99 KiB/CTA` opt-in, `48 warps/SM`, `24 CTAs/SM`, TMA + `mma.sync.aligned`, no `wgmma`/`tcgen05`/TMEM).
  - Exact 32-bank SMEM padding & CuTe `Swizzle<B,M,S>` verification, competitive GEMM/1x1-Conv schedule search (`data_parallel`, `split_k_two_stage`, exact $O(n_c)$ `stream_k_persistent`, `warp_specialized_persistent`), lossless rational Z3 schedule feasibility checks, and static PTX/ptxas/Inductor performance audits.

### Changed
- Standardized positioning around zero-GPU Roofline profiling, low-level kernel optimization, hardware evidence reconciliation, CPU CI PR gating, and practical Z3 constraint-conflict/counterexample checks (retaining `proofs/*.lean` as an optional algebraic-model reference).
- Expanded CLI to 13 task-oriented subcommands and MCP server to 12 tools.

## v1.9.0

- Added joint forward + backward fusion blueprints (`--backward`), activation rematerialization (`--recompute auto|store_all|recompute_cheap`, `--mem-budget-mb`), compact FlashAttention LSE saves, critical-path `dX` vs parallel `dW` scheduling, and `verify-ptx` static/symbolic PTX & Triton verification.
