[English](README.md) · 简体中文

# Proofline

**描述工作负载，替换硬件或调度方案，在 CPU 上比较成本。**
Proofline 面向 PyTorch、Hugging Face、GGUF 和 ONNX 做性能分析与优化规划。
C++23 引擎负责性能建模、变换选择、源码改写和特化算子生成。Python 为静态工程提供语法树，也可以对接框架对象、追踪模型并展示结果。实际推理可以交给 vLLM、SGLang、llama.cpp 或 1CatRT。

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](pyproject.toml)
[![CI](https://github.com/kongtou20070406/proofline/actions/workflows/ci.yml/badge.svg)](https://github.com/kongtou20070406/proofline/actions/workflows/ci.yml)

**给编程智能体（agent）使用：** 让它先运行 `proofline skill`，再按任务读取一页，
例如 `proofline skill compile` 生成源码，或 `proofline skill fit` 规划部署。
[技能文件](proofline/skills/proofline/SKILL.md)随 CLI 交付，`proofline skill --list` 列出全部主题。

## 原生引擎与可编辑工作负载

在仓库根目录，用新的 Python 3.10+ 环境和支持 C++23 的编译器安装。
pip 会准备 CMake 构建后端和 pybind11。原生引擎在 CPU 上运行。

```bash
python -m pip install -e .
proofline skill
proofline check llama3-8b --gpu h100 --json
```

用仓库中的示例替换模型、硬件或调度方案：

```bash
proofline config validate examples/lab.toml
proofline --config examples/lab.toml check
proofline --config examples/lab.toml fit
proofline --config examples/lab.toml schedule gemm --policy lab
proofline solve examples/lab.toml --set m=1024
proofline solve examples/offload.toml --frontier --json
proofline solve examples/checkpoint.toml
```

[实验配置](examples/lab.toml) 在一份文件中定义设备、模型、输入、分块搜索空间和成本公式。
[专家卸载示例](examples/offload.toml) 在配置中添加主机链路、并行分支与汇合点，权衡吞吐量、常驻显存与价格。
[检查点存储示例](examples/checkpoint.toml) 把带宽、启动延迟和价格绑定为三档服务，直接比较并发写入方案，整个模型独立于 GPU。
可以先继承现有设备，再覆盖实测带宽；也可以自行定义资源、工作量和约束。在下一次加载时生效。

配置优先级从低到高为：随包默认值 → 当前目录下的 `proofline.toml` → `PROOFLINE_CONFIG` 指向的文件 → `--config` 指定的配置 → 显式命令参数。详见[配置与继承](docs/configuration.md)、[求解语言](docs/program.md)、[架构与 API 导航](docs/architecture.md)及[分析器性能实测](docs/performance.md)。

### 直接优化 Python 文件

给[静态前端](docs/source-ir.md)传入 Python 文件或目录。CPython 提供抽象语法树（AST），C++ 引擎解析跨文件继承和调用关系，优化计算图，再按源码位置[导出工程副本和 Git 补丁](docs/source-deployment.md)。构建过程独立于 PyTorch 运行时和模型初始化。

```bash
proofline source extract examples/source_ir
proofline source optimize examples/source_ir --entry Projection --input x=256,16:fp32 \
  --semantics algebraic --project-root examples --emit-source build/optimized \
  --emit-patch build/static.patch -o build/static.json
git apply --check --directory=examples build/static.patch
```

打开 `build/optimized/source_ir/model.py`：[原来的调用方](examples/source_ir/model.py)把第一次矩阵乘法交给辅助函数，改写后直接计算 `x @ (self.up @ self.down)`。原工程保持原样。
[把输入改为 8 行](docs/tensor-ir.md#when-doing-more-work-lowers-the-peak)，加上 `--objective memory` 优先降低额外显存峰值：多做 3.125% 的浮点运算，就能将中间张量从 8 KiB 缩至 1 KiB。改用 `--memory-budget 1KiB`，则在这份额度内优先提速。

- **文本生成**：`--decode-steps 16` 表示在提示词之后生成 16 个新词元（token），自动启用推理模式。可比较[重算前缀与单次请求内的键值缓存（KV cache）](docs/source-decode.md)，包括 [CUDA 图回放（CUDA Graph replay）](docs/decode-graph.md)。单次前向中还可按[末行需求](docs/row-demand.md)缩小最后一层的查询。
- **显存取舍**：推理时可[分条处理图像](docs/source-spatial.md)，训练时用 `--training` 比较[激活重计算（activation recomputation）](docs/train-memory.md)方案。按[完整训练步实测峰值](docs/train-programs.md)选择时，预算也覆盖激活以外的分配。
- **反复比较**：用 [`SourceSession`](docs/source-incremental.md) 复用同一工程的解析结果，切换硬件与优化目标。

PyTorch 运行时前端则会导入指定工厂，在虚拟张量上执行前向路径。此时估算结果取决于追踪路径、硬件参数和成本模型。追踪中断时，`check` 给出失败原因并返回退出码 1，`diff` 将该次比较标为无法评估。可从 `trace_assumptions` 查看数据依赖分支与推断算子的假设。

## 从 PyTorch 模型生成可编辑源码

[示例模型](examples/source_export.py)按张量求和的正负选择计算路径。估算描述采样路径，
导出的源码保留**两个分支**。正分支把逐元素操作融合成 Triton 算子，负分支按输入形状选择矩阵乘法的结合顺序。
在 256×16 的输入上，后者将计算量从 4,194,304 降到 262,144 FLOPs。运行时守卫（runtime guard）会根据实际参数选择特化实现或原始表达式。

```python
import proofline as pl
from examples.source_export import DynamicProjection

model = DynamicProjection().eval()
program = pl.capture(model, (256, 16), target="h100")
print(program.region.assumptions, program.estimate().binding)
plan = program.optimize(backend="triton", semantics="algebraic", specialize="hybrid")
print(plan.plan_id, plan.explain()["decisions"])
optimized = plan.compile()
assert optimized.up is model.up
plan.export("build/projection", patch="build/projection.patch")
```

同样的源码包和补丁也可以直接从命令行生成：

```bash
proofline compile examples/source_export.py:DynamicProjection \
  --gpu h100 --input 256,16 --dtype fp32 --backend triton \
  --semantics algebraic --specialize hybrid \
  --output build/projection --emit-patch build/projection.patch
git apply --check build/projection.patch
python build/projection/validation.py --device cpu
```

导出的包可独立于 Proofline 使用，自带优化清单、验证脚本和配对基准测试。选择 `--backend cuda` 生成 CUDA 源码，
选择 `--backend python` 生成可移植的 PyTorch 改写。默认 `exact` 策略保留矩阵乘法顺序；
`algebraic` 允许重新结合以及相应的浮点误差。用于训练时，可以按[检查点示例](docs/source-export.md)设置保存激活的内存预算，由规划器选择重计算的块。

参阅[源码导出](docs/source-export.md)、[带守卫的特化与动态分派](docs/specialization.md)和[七个界限上下文](docs/domain-map.md)。
C++ 应用可以直接链接 [`proofline::engine`](docs/architecture.md#c-without-python)，在纯原生环境中从类型化程序生成算子。

## 快速上手

**1. 零权重下载完成多卡选型、`$/1M tok` 排序，并生成直接可跑的部署命令：**

```bash
proofline fit deepseek-v3 --gpu 8xb200 --quant fp8 --compare-gpus 8xh200,8xb200,8xmi355x
```

实际输出（精确建模 MLA `kv_lora_rank=512+64` 与前 3 层 Dense + 58 层 MoE）：

```text
[Fit] DeepSeek-V3-671B on 8xB200 (FP8/KV-FP8, L0=4096, gen=512, SLO: TTFT<=1000ms, TPOT<=50ms)
  VRAM weights=624.94 GiB | KV/seq=154.41 MiB | TP=8 DP=1 | fits=True | mode=colocated
  Goodput=152649.7 out tok/s | Cost=$0.0801/1M out tok (fleet $44.00/hr)

[Serving Economics Ranking]
Device               GPUs   SLO?       Mode   Out(tok/s)     $/1M out
----------------------------------------------------------------------
MI355X                  8    yes  colocated   149150.4       0.0670
B200                    8    yes  colocated   152649.7       0.0801
H200                    8    yes  colocated    63492.8       0.1190

[Ready-to-Run Commands]
  vLLM     : vllm serve deepseek-v3 --tensor-parallel-size 8 --max-model-len 4608 --max-num-seqs 4446 --gpu-memory-utilization 0.90 --enable-prefix-caching --enable-chunked-prefill --quantization fp8 --kv-cache-dtype fp8 --enable-expert-parallel
  SGLang   : python -m sglang.launch_server --model-path deepseek-v3 --tp 8 --context-length 4608 --mem-fraction-static 0.88 --chunked-prefill-size 8192 --quantization fp8 --kv-cache-dtype fp8_e5m2 --ep-size 8
  llama.cpp: llama-server -m deepseek-v3-FP8.gguf -c 4608 --parallel 16 -fa on -ngl 999 -ctk q8_0 -ctv q8_0
```

**2. 一键体检或底层优化 PyTorch 模块、HuggingFace `config.json`、`.gguf` 或 `.onnx`（支持 HTML 报告与 Triton 脚手架）：**

```bash
proofline check examples/quickstart_models.py:transformer_block --input 1,256,512 --gpu rtx5090_measured --advise --html report.html
proofline optimize examples/quickstart_models.py:transformer_block --input 1,256,512 --gpu rtx5090_measured --depth warp --emit-triton
proofline check ./my-model/config.json --gpu h200 --quant fp8
proofline check ./model.onnx --gpu rtx5090_measured
```

**3. 在免费 CPU CI 上做架构/算子 PR 性能门禁（延迟退化超 5% 自动 `exit 1`）：**

```bash
proofline diff examples/quickstart_models.py:mlp_block examples/quickstart_models.py:transformer_block \
  --input 1,256,512 --gpu rtx5090_measured --markdown --fail-on-regression 5
```

**在 CPU 上复现两个性能问题**

克隆仓库后，在根目录执行 `python -m pip install -e .`，然后运行以下示例。

```bash
python -m examples.expert_roofline --rows 144 192 800
proofline diff examples/mask_variants.py:MaskedFill examples/mask_variants.py:Where --input 1,32,2048,2048 --dtype bf16 --markdown
```

- **同一专家在两款卡上的瓶颈不同。** 假设权重从显存读入，[BF16 单专家示例](examples/expert_roofline.py) 在 192 行时的算术强度为 181.89 FLOP/B。代入[两款 RTX PRO 6000 的持续实测速率](https://github.com/EfficientMoE/MoE-Infinity/issues/307#issuecomment-6730700148)，Max-Q 的计算项较大，Server 的带宽项较大。这组估算不包括路由、启动开销和中间缓冲读写。
- **模型估时相同，实测可能不同。** [两种掩码写法](examples/mask_variants.py) 在阶段模型中耗时相近。部分 eager 后端执行非原地 `masked_fill` 时会额外复制输入，见 [PyTorch 实例](https://github.com/pytorch/pytorch/issues/207404)。check 和 diff 会提示这一风险，估算中不收取固定的复制开销。

已有 `torch.profiler` 导出的 Chrome trace 时，运行 `proofline gap --from-trace trace.json`。输出的 `device_to_device_copies` 只统计明确标注的 GPU 设备内复制。每步忙碌时间取复制区间的并集，独占时间再扣除与其他 GPU 活动重叠的部分。两者已包含在 GPU 忙碌时间内。事件数和载荷字节统计整个选定窗口，遇到截断或缺失大小时字节返回 null。具体来自哪个算子仍需核对时间线，由计算内核执行的复制可能没有独立的 memcpy 事件。

**Python API：**

```python
from proofline import (
    GPU_PRESETS,
    analyze,
    compare_serving_economics,
    dag_from_torch_module,
    deepseek_v3_config,
    emit_launch_configs,
    prove_lower_bound_z3,
)
from examples.quickstart_models import transformer_block

gpu = GPU_PRESETS["rtx5090_measured"]
rep = analyze(transformer_block(), (1, 256, 512), gpu, dtype="bf16")
z3_cert = prove_lower_bound_z3(dag_from_torch_module(transformer_block(), (1, 256, 512), dtype="bf16", gpu=gpu), gpu)
econ = compare_serving_economics(deepseek_v3_config(), ["8xh200", "8xb200", "8xmi355x"], quant="fp8")
cmds = emit_launch_configs(deepseek_v3_config(), "8xh200", quant="fp8")
```

## 实际项目优化

### CleanJepa · 哪些 token 需要跑最后一层 MLP？

在 [CleanJepa 的 I-JEPA 预测器](https://github.com/HappyFox001/CleanJepa/blob/97e4fd019b5c19a0cd86b15426fa566746a8821e/cleanjepa/models/masked_predictor.py#L186-L209)里，4 个目标块分别对同一组上下文做 attention。最后一次 attention 残差相加后，只有目标 token 参与损失计算。补丁让上下文 token 跳过最后的 MLP，同时省去拼接前的一次上下文复制。

| 测量范围 | 结果 |
| --- | --- |
| 预测器前向，Proofline 估算 | 1,108.2 → 1,030.5 GFLOP |
| 预测器前后向，RTX 5090 实测 | 配对耗时降幅的中位数为 4.61%（100 对，95% CI 2.69%–6.60%） |
| 完整训练步，RTX 5090 实测 | 正反两种运行顺序下，峰值显存分配均减少 309.4 MiB |

[PR #258 的基准测试](https://github.com/HappyFox001/CleanJepa/pull/258)使用 BF16 AMP，batch size 为 128，每个样本有 64 个上下文 token，每个目标块有 32 个 token。整步耗时受运行顺序影响，4.61% 只适用于预测器。

<details>
<summary>在 CPU 上复现前向计算量估算</summary>

安装 Proofline 和 CleanJepa 的依赖后，在 CleanJepa 仓库根目录分别用 [97e4fd0](https://github.com/HappyFox001/CleanJepa/commit/97e4fd019b5c19a0cd86b15426fa566746a8821e) 和 [56acea8](https://github.com/HappyFox001/CleanJepa/commit/56acea83009b092171c91e208c8393de5b07d950) 两个版本运行以下代码。

```python
import torch
from cleanjepa.models import MaskedPredictor
from proofline import GPU_PRESETS, analyze

model = MaskedPredictor(
    num_tokens=196, enc_dim=768, pred_dim=384, depth=6, heads=12,
    pos_embed_type="sincos", norm_eps=1e-6, independent_targets=True,
)
ctx = torch.empty(128, 64, 768)
ctx_idx = torch.arange(64).expand(128, -1)
targets = torch.arange(64, 192).reshape(1, 4, 32).expand(128, -1, -1)
report = analyze(model, (ctx, ctx_idx, targets), GPU_PRESETS["rtx5090_measured"], dtype="bf16")
assert report["ok"], report["error"]
print(round(report["W_GFLOP"], 1))
```

</details>

## 命令入口与多格式前端

Proofline 提供 24 个[任务命令](docs/commands.md)，保留历史 `--model` / `--llm` 语法：

| 子命令 | 用途 | 支持对象 |
| --- | --- | --- |
| `proofline config <show\|validate>` | 显示生效值及字段来源，或校验整份配置 | TOML、JSON、当前配置 |
| `proofline solve [program]` | 编译公式、遍历候选、输出可行方案的帕累托前沿（Pareto frontier） | [资源与阶段组成的程序](docs/program.md) |
| `proofline source <index\|extract\|compile\|link\|analyze\|optimize>` | 提取模型类及源码位置，跨文件链接、分析计算量、变换张量中间表示（IR）并[导出工程或补丁](docs/source-deployment.md) | [Python 文件、模型规格、运行时轨迹、已保存的 IR](docs/source-ir.md) |
| `proofline pareto` | 比较不同精度配方的代价与误差 | [算子与混合精度规划](docs/precision.md) |
| `proofline check <target>` | 一键诊断延迟下界、显存、瓶颈、`--advise`（仅 PyTorch 支持 `--backward`）、`--formal-z3` 与 `--html` | PyTorch `file.py:Class(k=v)`、HF `config.json`/目录/仓库（`--online`）、LLM 预设、`.gguf`、`.onnx` |
| `proofline fit <target>` | 算卡数（如 `4xh200`）、量化扫描、MoE 卸载、SLO 吞吐、`$/1M tok`、PD 分离与启动命令 | LLM 预设、HF `config.json`/目录/仓库 |
| `proofline diff <A> <B>` | 双模型或双硬件（`--gpu-b`）并排对比、PR Markdown 表格、`--fail-on-regression PCT` | 任意 `check` 对象 |
| `proofline gap [target]` | 实测校准记分卡（`--scorecard`）、TorchInductor 融合断层对比（`--inductor-code`）、Chrome Trace 归因（`--from-trace`），以及真实硬件证据对账（`--ncu-csv`、`--sass`、`--inductor-cache`、`--ptxas-log`） | PyTorch 模型 / profiler JSON / NCU CSV / SASS / Inductor 缓存 |
| `proofline plan <target>` | `--mode lora`（LoRA/QLoRA）、`grpo`（RLVR 后训练）、`diffusion`（多步去噪/CFG）、`train`（6 阶段训练饱和）、`parallel`（6D 并行推荐）、`fuse`（融合蓝图，`--backward`） | PyTorch 模块、LLM 预设、HF `config.json` |
| `proofline cluster <numbers\|train\|recommend-train\|serve\|reconcile>` | 千卡至万卡级集群延迟天梯（`numbers`，AI 集群版 Jeff Dean 延迟表）、四层 NVL72/Clos 训练有效吞吐与 DualPipe/DeepEP/慢节点/ETTR 及 Z3 核验（`train`、`recommend-train`）、PD 分离 KV 传输网/P99 排队/自适应循环深度推理（`serve`），以及 NCCL/Flight Recorder/训练与推理生产日志对账（`reconcile`），全系支持 `--html` | LLM 预设、HF `config.json`、Kineto/NCCL JSON、Flight Recorder 转储、CSV/JSONL 日志 |
| `proofline discover <egraph\|expr\|einsum\|semiring\|fx\|recurrence-fx>` | 理论级算法发现与多级 I/O 下界引擎：DAG 感知张量 E-Graph 等价饱和（覆盖预设与任意自定义表达式 `egraph`/`expr`）+ FP16/BF16 条件数门禁、广义 Einsum 最优缩并树与精确有理数 Shearer/HBL 多级 I/O 下界、算术强度上限及可运行核合成（`einsum --out`）、半环结合律 / Blelloch 并行扫描 / Chunkwise SSD 对偶（`semiring`）、多消费者 PyTorch FX 自动改图（`fx`）与 FX 递推半环自动判定（`recurrence-fx`） | E-Graph 预设、自定义张量表达式、任意 Einsum 方程、递推规格或可追踪 PyTorch `nn.Module` |
| `proofline forge <launch\|scaffold\|iterate>` | 计入启动开销的可执行 Kernel 合成与闭环改核引擎：对比 6 档启动模式（Eager Triton、C++ AOT、CUDA Graph、Hopper/Blackwell PDL、Grouped 单次启动、持久 Megakernel），输出经 AST 校验的 Triton/CUDA 可运行骨架与启动封装，并将 PTX/`ptxas`/SASS/NCU/数值门禁证据映射为优先级改核动作 | `gemm`、`attention`、`reduction`、`moe`、`fused_mlp`、`recurrent_megakernel` 与硬件/数值证据 |
| `proofline autoopt <plan\|init\|propose\|record\|harness\|status\|export>` | 辅助自动算子优化引擎：串联理论算法发现、4 道零 GPU 硬门禁剪枝（AST、SMEM/寄存器 Occupancy、数值稳定性、Pareto 去重）、可执行 L2 清缓存配对实测 + FP32 数值门禁脚本、在线 LOO 残差校准、基于 `ptxas`/SASS/NCU/数值证据的实体改核与四态停止神谕 | 算子族（`gemm`/`attention`/`reduction`/`moe`/`fused_mlp`/`recurrent_megakernel`）、Einsum 方程、E-Graph 预设/表达式或递推规格 |
| `proofline blueprint <target> --input SHAPE` | 零 GPU 启发式融合蓝图规划器：2D SRAM Halo 分块、Min-Cut L2 粗尺度割边、FlashAttention/FlashDecoding（`Br, Bc, split_kv, GQA`）、Eval 静态缓存（`Cached 2D FFT`）、`--backward` 前反向联合 `dX`/`dW` 拆解与激活重计算、`--html` 交互报告、Mermaid 拓扑与成对 `torch.autograd.Function` 任务单 | 可追踪 PyTorch `nn.Module`（`file.py:Class`） |
| `proofline compile <target> --output DIR` | [可编辑 PyTorch 源码包与 Git 补丁](docs/source-export.md)、带守卫的 Triton/CUDA 变体、验证与基准脚本 | Python 源文件、模块工厂或 @配方 |
| `proofline optimize <target> --input SHAPE` | 分层底层 GPU 优化规划器（`--depth graph\|kernel\|warp\|instruction`）：张量步长/16B 向量化与 32B Warp 合并、32-bank SMEM 填充与 CuTe XOR Swizzle、GEMM/1x1-Conv + Attention/归约调度搜索、跨核边界与持久 Megakernel 分析（`P0..P4`）、寄存器悬崖 Occupancy、`--html` 交互图表、`--z3`、`--emit-triton`，以及 `--ptx` / `--ptxas-log` / `--ncu-csv` / `--sass` / `--inductor-cache` / `--from-trace` 对账 | 可追踪 PyTorch `nn.Module`（`file.py:Class`） |
| `proofline schedule <family>` | 独立零 GPU 底层调度求解器：支持 `attention`（FA/GQA/MLA/Paged-KV/split-KV + SFU `exp2` 占比）、`moe`（Grouped GEMM 路由偏斜）、`reduction`（RMSNorm/LayerNorm/Softmax/CE 持久驻留与两趟归约拐点）与 `gemm` | 独立算子形状与路由分布参数 |
| `proofline bench <A> <B> --input SHAPE` | 可选配对空卡（或 CPU）实测门禁：测前同精度与 FP32 数值对拍、`2x L2` 缓存刷新、交替 A/B-B/A 95% Bootstrap 置信区间（`--fail-on-regression PCT`） | 任意两个已实例化 PyTorch 模型/函数 |
| `proofline autoloop <init\|prune\|diagnose\|eval>` | 面向通用优化的自动闭环引擎：零 GPU 可行性剪枝与 Pareto 排序、在线残差延迟校准、Roofline 差距归因与早停判定、有状态配对实测晋级会话 | PyTorch 基线/候选模型或调度 JSON |
| `proofline locate-error <A> <B> --input SHAPE` | 算子数值误差定位器：精确见证对拍、逐层 Hook 偏差追踪、FP32 因果替换与量化输入反事实对照、TF32/非有限/非确定性/公式错误归因探针及可选 PTX ULP 复核 | 任意两个已实例化 PyTorch 模型/函数（可选 `--ptx`） |
| `proofline verify-ptx <target>` | 静态/符号 PTX 与 Triton 规则审计：HB 屏障顺序、SMEM/TMA/`wgmma` 数据竞争、分支死锁、Z3 `int32`/循环/TMA 反例与归纳浮点舍入界，以及 `--perf` 静态 PTX 性能与 `--ptxas-log` 编译期寄存器/溢写审计（`--strict`、`--json`） | `.ptx` 文件或 `@triton.jit`（`file.py:kernel`） |
| `proofline lint-triton <fn>` | 上卡前静态审计 `@triton.jit` 核的 Roofline、SM 波次填充、SMEM 上限、2 的幂、原子操作与掩码 | `@triton.jit` 核函数（`file.py:kernel`） |
| `proofline calibrate` | `--measure` 15 秒实机标定、`--inspect <json>` 核验、`--submit <json>` 生成社区脱敏提交片段 | 本地 CUDA / MPS / CPU |
| `proofline mcp` | [通过标准输入输出传输 JSON-RPC 请求](docs/mcp.md)，可通过 `proofline_solve` 运行配置程序 | MCP 客户端 |

融合蓝图、分层优化、非 GEMM 调度、配对实测、自动优化闭环与算子误差定位运行示例：

```bash
proofline blueprint examples/quickstart_models.py:transformer_block --input 1,256,512 --gpu rtx5090_measured --html bp.html
proofline optimize examples/quickstart_models.py:transformer_block --input 1,256,512 --gpu rtx5090_measured --depth instruction --z3 --emit-triton --html opt.html
proofline schedule attention --batch 1 --heads 32 --kv-heads 8 --q-len 1 --kv-len 8192 --head-dim 128 --gpu rtx5090_measured
proofline schedule moe --experts 64 --tokens 128 --top-k-experts 8 --hidden 4096 --ffn 14336 --skew 2.5 --gpu h200
proofline gap --ncu-csv ncu.csv --sass kernel.sass --inductor-cache .triton/cache
proofline bench baseline.py:Model candidate.py:Model --input 1,256,512 --dtype bf16 --fail-on-regression 2
proofline autoloop prune --baseline baseline.py:Model --candidates cand1.py:Model cand2.py:Model --input 1,256,512 --gpu rtx5090_measured
proofline locate-error baseline.py:Model candidate.py:Model --input 4,128,512 --dtype bf16
proofline cluster numbers --gpu gb200 --world-size 2048 --html cluster_ladder.html
proofline cluster train deepseek-v3 --gpu gb200 --world-size 2048 --tp 1 --pp 16 --ep 64 --quant fp8 --schedule dualpipe --deepep --z3
proofline cluster serve deepseek-v3 --gpu gb200 --world-size 1024 --decode-ep 64 --loop-depth-dist 1:0.7,4:0.2,8:0.08,16:0.02
proofline discover egraph mla_decode --gpu h100 --dtype bf16
proofline discover expr "RMSNorm(X, g) @ W1 + RMSNorm(X, g) @ W2" --tensors '{"X":{"shape":[64,512]},"g":{"shape":[512],"const":true},"W1":{"shape":[512,512],"const":true},"W2":{"shape":[512,512],"const":true}}' --gpu h100
proofline discover einsum "ijk,jr,kr->ir" --dims i=256,j=256,k=256,r=64 --gpu h100 --verify-z3 --out einsum_opt.py
proofline discover semiring mamba2 --gpu h100 --seq-len 4096 --out ssd_dual.py
proofline forge scaffold reduction --gpu h100 --op-kind rmsnorm_residual_rope --rows 128 --hidden 4096 --out fused_norm.py
proofline forge launch --exec-us 1.5 --gpu h100 --kernels 8 --megakernel
proofline autoopt plan --mode family --family gemm --gpu h100 --harness-out bench_gemm.py
proofline autoopt init --state gemm_opt.json --mode family --family gemm --gpu h100
proofline verify-ptx kernel.ptx --arch sm_120 --perf --ptxas-log ptxas.log --strict
```

纯标准库多格式前端无需额外依赖包：
- **HuggingFace `config.json` 与 `safetensors`**（`load_hf_config`、`inspect_safetensors_header`）：零权重加载读取本地 `config.json`、模型目录、本地 HF 缓存或远程仓库（`--online`），以及 `.safetensors` / `.index.json` 头信息，覆盖 Dense/GQA、**MLA**（DeepSeek-V2/V3/R1、Kimi-K2）、**混合 Dense+MoE**（`first_k_dense_replace`、`moe_layer_freq`）、**滑窗注意力**（Gemma 2/3、Mistral）、混合 SSM/DeltaNet 与 **多模态 VLM**（`vision_config` + `text_config`）。
- **纯 Python ONNX 读取器**（`inspect_onnx_file`、`analyze_onnx_file`）：零 `onnx` 依赖直接解码 ONNX 二进制 protobuf，投影到统一 `ComputeDAG` 并计算 Roofline 与微架构五项约束。
- **GGUF 读取器**（`inspect_gguf_header`、`analyze_gguf_generation`、`advise_gguf_graph`）：零显存读取 `.gguf` 头与逐张量 GGML 量化格式。

## 核心下界与瓶颈诊断

在保持数学定义与数值精度不变的前提下，Proofline 输出三档硬件延迟下界：

| 下界 | 公式 / 模型 | 对应的优化目标 |
| --- | --- | --- |
| `T_abs_floor` | $\max(W_{\text{tot}}/F_{\text{eff}},\, Q_{\min}/B,\, S_{\text{crit}}\tau_{\text{graph}})$ | 跨层持久核 / SRAM 驻留理论下界（Hong–Kung I/O + 关键路径），基于显式 `(F_eff, B, tau)` 屋顶线/调度公理与固定 `(W, Q)`（代数等价重写见 `--canonical` 与 `--rewrite-opt`）。 |
| `T_stage_fwd` / `T_stage_train` | $\sum_{\ell} \max(W_\ell/F_{\text{eff}},\, Q_\ell/B,\, \tau_{\text{graph}})$ | 良好调优的 Triton / `torch.compile` + CUDA Graph 执行，融合逐元素/残差链并尊重张量依赖。 |
| `T_eager` | 阶段时间 $+ N_{\text{kernels}} \cdot \tau_{\text{eager}}$ | 未融合的 Eager PyTorch 调度参考线；与 `T_stage` 的差值即算子融合的剩余空间。 |

纯元数据视图算子（`view`、`reshape`、`permute`、`transpose`、`slice`、`unfold`、`chunk`）计为 `0 FLOP`、`0 B`、`0` 次启动，非连续内存拷贝会自动识别。

每个瓶颈标签直接对应明确的工程抓手：
- **`compute`**：减少 FLOPs 或提高算术强度；升级 Tensor Core / 切 FP8 直接见效。
- **`memory`**：融合算子并在 SRAM 内分块；单纯删减 MAC 几乎不降耗时。
- **`serial`**：缩短串行深度或跨循环步融合；单纯堆 TFLOP/s 收益极小。

## 安装方式

可以直接安装对应平台的 wheel，或使用 C++23 编译器构建当前仓库。纯 CPU 环境可先安装相应的 PyTorch CPU 包。

```bash
python -m pip install .
```

安装可选 Z3 约束冲突/反例检索与 SymPy 符号公式扩展：

```bash
python -m pip install ".[formal]"
```

## 内置硬件预设与实测校准记分卡

[可编辑设备目录](proofline/config/data/devices.json) 内置 38 项预设。`check` 接受单卡或标定 JSON 路径，集群和部署命令可用 `4xh200` 等多卡写法：

| 预设名 | 厂商 / 架构 | SMs/核数 | 显存/统一内存 | L2 / 缓存 | BF16 / FP32 峰值 | 显存带宽 | 状态 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `rtx5090_measured` | NVIDIA `sm120` | 170 | 32 GiB | 96 MB | 195.7 / 95.0 TF | 1,508 GB/s | **实测** |
| `rtx5090` | NVIDIA `sm120` | 170 | 32 GiB | 96 MB | 209.5\* / 104.8 TF | 1,792 GB/s | 规格书 |
| `rtx_pro_6000` / `rtx5080` | NVIDIA `sm120` | 188 / 84 | 96 / 16 GiB | 128 / 64 MB | 252.0 / 112.5 TF | 1,792 / 960 GB/s | 规格书 |
| `h200` / `h100` | NVIDIA `sm90` | 132 | 141 / 80 GiB | 50 MB | 989.4 / 67.0 TF | 4,800 / 3,350 GB/s | 规格书 |
| `b300` / `gb200` / `b200` | NVIDIA `sm100` | 160 / 148 | 288 / 192 GiB | 128 MB | 2,500 / 2,250 TF | 8,000 GB/s | 规格书 |
| `l40s` / `a100` / `l4` / `a10g` / `t4` | NVIDIA | 142–40 | 48–16 GiB | 96–4 MB | 362–65 TF | 2,039–300 GB/s | 规格书 |
| `mi355x` / `mi325x` / `mi300x` | AMD `cdna4`/`3` | 256 / 304 | 288 / 256 / 192 GiB | 256 MB | 2,500 / 1,307 TF | 8,000 / 6,000 / 5,300 GB/s | 规格书 |
| `ascend_910c` / `ascend_910b` | 华为达芬奇 | 48 / 24 | 128 / 64 GiB | 64 / 32 MB | 800 / 320 TF | 3,200 / 1,200 GB/s | 规格书 |
| `tpu_v6e` / `tpu_v5p` | Google TPU | 2 / 8 MXUs | 31.25 / 95 GiB | 64 / 128 MB | 918 / 459 TF | 1,638 / 2,765 GB/s | 规格书 |
| `apple_m4_pro_measured` | Apple `apple_m4` | 16 | 24 GiB | 24 MB | 5.99 / 5.26 TF | 213.5 GB/s | **实测**（[`profiles/apple-m4-pro.json`](profiles/apple-m4-pro.json)） |
| `apple_m3_measured` | Apple `apple_m3` | 10 | 16 GiB | 8 MB | 2.53 / 2.32 TF | 85.8 GB/s | **实测**（[`profiles/apple-m3.json`](profiles/apple-m3.json)） |
| `m4_ultra` / `m3_ultra` / `m4_max` / `apple_m4` | Apple Silicon | 80 / 40 / 10 | 256–16 GiB | 96–12 MB | 33.2–4.1 TF | 819–120 GB/s | 规格书 |
| `cpu_epyc_9654` / `cpu_xeon_8592` | x86 AVX-512/AMX | 96 / 64 | 512 GiB | 384 / 320 MB | 5.5 / 4.8 TF | 460 / 307 GB/s | 规格书 |

> *\*RTX 5090 理论规格书峰值（`sm120`，170 SM @ 2.41 GHz，100 KiB SMEM/SM / 99 KiB opt-in/CTA，48 warps/SM，24 CTAs/SM，TMA + `mma.sync.aligned`，512-bit 28 Gbps GDDR7 = 1,792 GB/s）：FP32 累加下稠密 BF16/FP16 Tensor Core 为 **209.5 TF**（PyTorch/cuBLAS 默认路径；`rtx5090_measured` 实测 195.7 TF 达成 93.4%，FP32 95.0/104.8 TF 达成 90.6%，GDDR7 1,508/1,792 GB/s 达成 84.2%），FP16 累加或稠密 FP8 为 **419.0 TF**（稠密 NVFP4 / 2:4 稀疏 FP8 为 `838.0 TF`）。*

**规格书屋顶线 vs. 实机测量达成率记分卡**（`proofline gap --scorecard`，规格书平均达成率 **85.1%**，跑一次 15 秒 `proofline calibrate --measure` 即可消除其余 14.9% 规格书偏差）：

| 负载 | 设备 | 规格书下界 (us) | 标定后 (us) | 实测 (us) | 达成率 |
| --- | --- | ---: | ---: | ---: | ---: |
| GEMM（`4096^3`, bf16） | RTX5090 | 656.0 | 702.3 | 702.3 | 93.4% |
| GEMM（`4096^3`, fp32） | RTX5090 | 1,311.4 | 1,446.7 | 1,446.7 | 90.7% |
| GDDR7 STREAM 拷贝（512 MB） | RTX5090 | 571.4 | 679.0 | 679.0 | 84.2% |
| GEMM（`4096^3`, bf16） | Apple-M4-Pro | 21,144.5 | 22,956.2 | 22,956.0 | 92.1% |
| 统一内存拷贝（256 MB） | Apple-M4-Pro | 1,875.5 | 2,398.3 | 2,398.3 | 78.2% |
| GEMM（`4096^3`, bf16） | Apple-M3 | 38,715.2 | 54,216.6 | 54,217.0 | 71.4% |
| 统一内存拷贝（256 MB） | Apple-M3 | 5,120.0 | 5,967.4 | 5,967.4 | 85.8% |

两行命令标定并贡献你的设备档案：

```bash
proofline calibrate --measure --out profiles/my-gpu.json
proofline calibrate --submit profiles/my-gpu.json
```

## 大模型推理、MLA/MoE、SLO 成本与后训练规划

- **自回归 Prefill + Decode、MLA、滑窗与混合 MoE**（`proofline/serving/llm_moe.py`）：支持常规 GQA/MQA/MHA、**MLA**（`kv_lora_rank + qk_rope_head_dim` 潜空间压缩，DeepSeek-V3 KV 显存较朴素 MHA 降低约 57 倍）、**滑窗注意力**（`Gemma-3` 交替全局/局部 KV 上限）、**混合 Dense+MoE 层**（`first_k_dense_replace`、`moe_layer_freq`）、3:1 Gated-DeltaNet + QSA 稀疏注意力（`Qwen3.8-Flash-Next`、`Qwen3.5-122B-A10B`）、多模态 VLM（`num_images`），以及 Top-$K$ 专家路由倾斜与 GPU+DDR5 分级卸载（`-ot ".ffn_.*_exps.=CPU"`）。
- **连续批处理、Prefix Cache、PD 分离与 `$/1M tok` 成本对比**（`analyze_serving_slo`、`compare_serving_economics`）：在 `(TTFT, TPOT)` SLO 约束和 KV 池利用率下搜索最优 `(TP, DP)` 与最大并发，计入前缀缓存命中率，对比混部与 Prefill/Decode 分离部署，按 `$/1M output tokens` 排硬件集群，并直接产出 `vllm`、`sglang`、`llama-server`、`torchrun` 启动命令（`emit_launch_configs`）。
- **LoRA / QLoRA、GRPO 后训练与多步扩散生成**（`proofline/fleet/training_and_concurrency.py`）：建模冻结量化基座（`nf4`/`fp8`/`bf16`）+ 低秩适配器的显存节省与步耗时（`analyze_lora_training`）、GRPO/RLVR 三阶段（`Rollout 采样 + Ref 前向 + 策略更新`，`analyze_grpo_step`），以及多步 CFG 扩散/视频生成（`analyze_diffusion_generation`）。

## CI 性能门禁、交互式 HTML 报告与 MCP 服务

- **零 GPU GitHub Actions PR 性能回归门禁**（[`.github/actions/proofline-gate/action.yml`](.github/actions/proofline-gate/action.yml)）：在免费 CPU runner 上几秒跑完基线与候选分支对比，自动输出 Markdown 表格至 `$GITHUB_STEP_SUMMARY`，延迟下界退化超过 `max-regression-pct` 即返回非零退出码。
- **单文件离线交互式 HTML 报告（`--html report.html`）**：已覆盖 `check`、`fit`、`diff`、`optimize`、`blueprint` 与 `cluster`，零外部 CDN 依赖，内嵌对数 Roofline 散点图、AI 集群延迟天梯、寄存器 Occupancy 悬崖曲线、32-bank SMEM 朴素 vs. CuTe XOR Swizzle 可视化、顺序核 vs. 持久 Megakernel 边界时间轴、反事实 Pareto 柱状图、核函数资源条与硬件/集群证据对账表。
- **[MCP 服务](docs/mcp.md)**：`proofline mcp` 通过标准输入输出提供 21 个工具，包含 `proofline_compile`、 `proofline_pareto` 和 `proofline_solve`。工具调用和命令行使用相同的配置与应用层。
- **辅助自动算子优化引擎（`proofline autoopt`、`proofline_autoopt` MCP，v2.2.0）**：面向编码代理与 CLI 工作流闭合端到端算子自动优化循环（`proofline/compiler/op_autoopt.py`，核心零 NumPy 依赖）——把理论算法发现（`family`/`einsum`/`egraph`/`semiring`）串联成多候选组合，上卡前经 4 道硬门禁剪枝（AST 合法性、SMEM/寄存器 Occupancy、数值稳定性、Pareto 去重），一键输出可运行的 L2 清缓存交替配对实测与 FP32 数值门禁脚本（`emit_operator_bench_harness`），根据 `ptxas`/SASS/NCU/PTX/`locate-error` 实测证据具体改写 Triton/CUDA 调度参数并重新合成骨架（`mutate_kernel_from_evidence`），在 JSON 持久化多轮会话中执行在线 LOO 残差校准、先数值通过再晋级加速与四态停止神谕（`OperatorOptSession`：`STOP_NEAR_MODEL_FLOOR`、`STOP_DIMINISHING_RETURNS`、`STOP_BUDGET_REACHED`、`CONTINUE`）。
- **理论级算法发现与多级 HBL I/O 下界（`proofline discover`、`proofline_discover` MCP，v2.2.0）**：位于 `proofline forge` 上游，在写核之前先寻找复杂度更优的数学等价算法（`proofline/discovery/alg_discover.py`，核心零 NumPy 依赖）——内置纯 Python **DAG 感知张量 E-Graph 等价饱和引擎**（`discover_egraph_rewrites` 与任意表达式解析器 `discover_egraph_from_expr`：按规范等价类去重共享子表达式，自动发现 MLA 权重吸收、LoRA 与分配律折叠、RMSNorm/LayerNorm 仿射权重吸收、Softmax 缩放吸收、Kronecker-vec 与 Woodbury 低秩求逆，并由**数值条件数与 FP16/BF16 稳定性门禁**自动拦截高阶 Winograd、单遍方差大数相消与跨界前 Strassen）、**精确有理数 Shearer/HBL 多级红蓝石子 I/O 下界、算术强度上限与 Einsum 核合成求解器**（`solve_einsum_and_hbl_io` / `synthesize_einsum_kernel`：原对偶强对偶证明 Register/SMEM/L2 三级流量下界与 GPU 脊点归类，导出 FlashAttention `O(N^2 d^2 / M)` 并直接输出可运行 `run_optimal_einsum` 与 HBL 分块 Triton 核）、**半环结合律、可执行 Blelloch 扫描与 FX 自动检测**（`analyze_semiring_and_recurrence` / `detect_recurrence_semiring_in_module`：对比串行、Blelloch $O(\log T)$ 扫描与 Chunkwise SSD 分块矩阵乘对偶并求解最优块长 $C^*$ 与 AST 校验骨架，自动扫描 FX 递推图定位非线性阻断节点并如实证伪），以及面向真实 PyTorch 模型的 **多消费者 FX 自动改图与 CPU FP32 数值见证**（`discover_fx_rewrites`：支持共享 Norm→QKV/SwiGLU 吸收、MLA Q/K 与 V/O 吸收、缩放因子吸收、低秩瓶颈保护的连续线性链折叠与残差恒等折叠）。
- **计入启动开销的可执行 Kernel Forge（`proofline forge`、`proofline_forge` MCP，v2.2.0）**：把核内算力/显存下界与 6 档真实启动模式联合计价（`eager_triton_python`、`eager_cpp_aot_launcher`、`cuda_graph_capture`、Hopper/Blackwell `pdl_cuda_graph_chain`、`grouped_single_launch` 与 `persistent_megakernel`），直接输出经 AST 校验的 Triton/CUDA 可运行骨架与启动封装（`synthesize_kernel_scaffold`），并打通静态 PTX、`ptxas`、SASS、NCU、数值误差定位（`locate-error`）与配对实测闭环，按优先级给出下一轮精确改核指令（`forge_iterate`）。
- **千卡至万卡级集群训练、推理与生产日志对账（`proofline cluster`、`proofline_cluster` MCP，v2.2.0）**：将 Proofline 扩展至数千至数万张 GPU 的生产环境循环与推理分析（`proofline/fleet/cluster_scale.py`，核心零 NumPy 依赖）——内置参数化 **AI 集群版“每个系统工程师都该知道的数字”延迟天梯**（`cluster_latency_numbers`，横跨亚纳秒寄存器、NVL72、Leaf/Spine Clos、NVMe/Lustre 检查点、跨数据中心 WAN 与集群 MTBF）、**四层拥塞感知集合通信**（`analyze_cluster_collective`，覆盖 NVL72/XGMI/ICI 超节点域、Clos 超售比、ECMP 哈希极化、PFC 拥塞折损与 EP+DP 并发 Spine 带宽竞争）、**万卡生产训练有效吞吐与 ETTR**（`analyze_cluster_training` / `recommend_cluster_training` / `prove_cluster_training_z3`，涵盖 `1F1B`/`Interleaved`/`Zero-Bubble`/`DualPipe`、DeepEP 异步重叠、极值慢节点拖尾、Young–Daly 最优检查点周期与工程抓手 ROI 排序）、**大规模分离式推理与自适应深度批处理**（`analyze_cluster_inference` / `analyze_adaptive_depth_batching`，涵盖 Prefill→Decode KV 缓存 RDMA/NIXL 传输与链路饱和、G/G/c P50/P95/P99 排队延迟、多副本 Prefix Cache 路由衰减，以及变步长循环模型的同步拖尾 vs. 连续深度批处理收益），以及 **生产级轨迹与遥测对账**（`reconcile_cluster_evidence`，解析 Kineto/NCCL Trace、PyTorch Flight Recorder 转储与训练/推理生产日志并归因至 9 个瓶颈桶）。
- **通用自动优化闭环与算子误差定位器（`proofline autoloop`、`proofline locate-error`，v2.1.0）**：将 Roofline 分析升级为可驱动自动优化的闭环底座（`proofline/experiments/autoloop.py`）——在 CPU 端完成可行性剪枝与 Pareto 候选排序，利用带留一误差（LOO）追踪的在线残差校准器（`OnlineResidualCalibrator`）实时贴合实测延迟，结合 Roofline 差距归因与早停判据（`diagnose_optimization_gap`）在有状态 `OptimizationSession` 中只晋级通过数值门禁与 95% 置信区间的真实加速；同时配套算子级数值误差定位器（`proofline/experiments/error_locator.py`），通过逐层前向 Hook 偏差追踪、FP32 因果替换与量化输入反事实对照（区分单纯放大上游误差的层与真正源头）、可控根因探针（TF32 截断、非有限溢出、精度/累加损失、非确定性竞争、公式缺陷）及可选静态 PTX/ULP 复核，直接给出罪魁祸首层与根因分类。
- **分层底层 GPU 优化与硬件证据闭环（`proofline optimize`、`proofline schedule`、`proofline bench`，v2.0.0）**：把图级下界下沉到核函数/Warp/指令四层——含分架构 ISA 与 Occupancy 模型（`proofline/hardware/arch_specs.py`）、张量步长/16B 对齐/32B Warp 扇区与 32-bank SMEM 填充及 CuTe XOR Swizzle（`proofline/scheduling/layout_analyzer.py`）、GEMM/1x1-Conv（`proofline/scheduling/schedule_solver.py`）以及 **Attention/GQA/MLA/Paged-KV**、**MoE Grouped GEMM** 与 **行融合归约** 求解器（`proofline/scheduling/non_gemm_solvers.py`）、**跨核边界税与持久 Megakernel 分析**（`proofline/compiler/megakernel.py`——拆解核启动、Grid Drain、尾波气泡与 `Store || Load` 掩盖，并给出 SMEM/寄存器并集可行性墙）、真实 **Nsight Compute CSV + SASS 反汇编 + TorchInductor/Triton 缓存对账**（`proofline/evidence/hw_evidence.py`），以及可选的 **L2 清缓存交替配对实测 + FP32 数值门禁与 95% 置信区间**（`proofline/experiments/bench.py`）。所有输出均按条款标注证据等级（`STATIC` / `DERIVED` / `ESTIMATED` / `COMPILED` / `MEASURED`，成对候选加速在验证通过前严格保持 `UNMEASURED`）。
- **零 GPU 融合蓝图规划器（`proofline blueprint`、`plan_fusion_blueprint`，v1.9.0）**：自动把可追踪 PyTorch 计算图划分为启发式融合蓝图，输出 SM 资源合约（SMEM + 寄存器压力与 Occupancy 护栏）、2D 重叠 SRAM Halo 分块（识别循环步 `k=0..3` 寄存器复用）、Min-Cut 粗尺度 L2 驻留割边（自动将 `BilinearUp` 融进下游消费核）、`eval, no_grad` 静态权重缓存（`Cached 2D FFT`）、**Online-Softmax FlashAttention / Split-KV FlashDecoding + GQA** 分块方案（`Br, Bc, split_kv` 及 `causal/softcap/bias` 在线融合），以及 **前反向联合与激活重计算规划（`--backward`、`--recompute auto|store_all|recompute_cheap`，`auto` 下按 `--mem-budget-mb` 预算自动降级）**——权衡 `save_to_hbm` 与 `recompute_in_bwd`（注意力仅存紧凑 `LSE`、跳过 $N^2$ 分数矩阵），分离关键路径 `dX` 与并行旁路 `dW`（DWConv 拆为独立两阶段归约核），融合残差扇入梯度累加，直接产出含 `Forward`/`Backward` 子图的 Mermaid 流程图与成对 `torch.autograd.Function` 实现任务单。
- **TorchInductor 融合断层对比与 `@triton.jit` 静态体检**：`analyze_inductor_gap` 解析 TorchInductor `output_code.py` 与规范最优图 $G^*$ 对拍额外核启动与中间 HBM 溢写；`proofline lint-triton` 在上卡前静态检查 SM 波次填充率、SMEM 超限、非 2 次幂 `BLOCK_*`、全局原子操作与缺掩码加载。

### 上卡前 PTX 与 Triton 静态/符号审计（`proofline verify-ptx`）

`proofline/evidence/ptx_verify.py` 与 `proofline/evidence/ptx_perf.py`（`proofline verify-ptx` 与 MCP `proofline_verify_ptx`）对 `.ptx` 汇编与 `@triton.jit` 核执行**上卡前静态规则、符号反例与性能特征审计**：
- **能力边界**：覆盖静态 happens-before 屏障/同步/竞争/死锁规则（缺失 `bar.sync`、Hopper `mbarrier`/`wgmma`/`cp.async.bulk` 序关系、分支不一致屏障、循环相互等待）、Z3 符号反例搜索（`int32` 偏移溢出、循环回绕、非对齐 TMA 覆写；安装可选 `proofline[formal]` / `z3-solver` 时启用 Z3，未安装或 `--no-z3` 时自动回退到确定性纯 Python `static_fallback`）、归纳浮点舍入界（`infer_fp_error_bound`），以及 `--perf` / `--ptxas-log` 静态 PTX 指令分布、基本块级 RAW 依赖链和匹配 `ptxas --verbose` 寄存器/溢写/Occupancy 诊断。对 `file.py:kernel` 目标，Proofline 会导入受信任的 Python 模块并审计附带的 `.asm["ptx"]`。`pass` 仅表示所执行的规则集未报出问题——它**并非**全自动 PTX 定理证明器或硬件仿真器。

## 微架构约束、多精度改图、优化瀑布与多卡并行

- **五项微架构约束与跨芯片横评（`--compare-gpus --microarch`）**：建模 SM 波次量化 / TPU MXU 填充、三单元执行屋顶（`Tensor Core` / `FP32 ALU` / `SFU`）、三级存储层级（`SMEM+TMEM` / `L2` / `HBM`）、Grid/Cluster 同步开销与显存溢出 PCIe 卸载（`--kv-cache-gb`）。
- **多精度扫描、L2 驻留与等价改图（`--precision-sweep`、`--rewrite-opt`、`--canonical`）**：扫描 `FP32`/`BF16`/`FP8`/`INT8`/`INT4` 与 2:4 稀疏并保持归一化/Softmax 高精度；将计算图规范化为实现无关的最优图 $G^*$（零/恒等消除、CSE、矩阵链结合律 DP、同源投影合并、FlashAttention 折叠、`Conv+BN` 吸收），并通过 `optimize_fx_module` 输出可执行 `torch.fx.GraphModule`。
- **零配置自定义 CUDA/Triton 自动推断（`proofline/graph/auto_custom.py`）**：无需手动注册即可静态解析未见过的 `@triton.jit` 核（Python AST + grid 推导）、`torch.autograd.Function`（自动搜寻同模块纯 PyTorch 参考实现或按签名综合）及 `TORCH_LIBRARY` 算子。
- **改图优化瀑布与训练/多卡规划（`--advise`、`--train-saturate`、`--pack-jobs`、`--dist`、`--recommend-parallel`）**：按节省微秒数排序图优化建议，检测循环权重 L2 复用（`B_free`），将离线 `torch.profiler` Chrome Trace 拆解为 4 个归因桶，规划 6 阶段训练饱和与多作业混部，并建模 6D 分布式并行（`DP`/`ZeRO`/`FSDP`、`TP+SP`、`CP`、`PP`、`EP`）与 Ring/Tree 及 NCCL 2.27/2.28 对称内存集合通信（[Every Microsecond Matters, arXiv:2607.16100](https://arxiv.org/abs/2607.16100)）。

## 显式模型假设与约束核验

Proofline 的所有下界与优化规划均建立在**显式理想化屋顶线与调度模型**之上。约束求解只验证模型公理下的算术与逻辑一致性，并不独立验证真实芯片微码、驱动行为或编译器通道。每条下界都依赖三层显式假设：
1. **DAG 追踪保真度**：`FakeTensorMode` / FX / ONNX / HF 配置解析准确捕获了运行时算子、张量形状与依赖关系（未追踪的 Python 副作用或数据相关动态控制流不在此列）。
2. **强制计算与访存量（$W, Q$）**：所统计的 FLOPs 与内存流量在固定算法、精度或声明的等价重写族 $\mathcal{R}_{\text{exact}}$ 下确实不可省略。
3. **理想化硬件模型**：抽象硬件常数（$F_{\text{eff}}, B, \text{L2}, N_{\text{SM}}, \tau$）及调度/缓存/融合公理与目标硬件及编译态一致。

在此显式模型下：
- **Z3 约束冲突与反例定位器（`prove_lower_bound_z3`、`prove_microarch_bound_z3`、`prove_schedule_z3`、`prove_rewrite_family_z3`、`prove_distributed_step_z3`、`prove_concurrent_makespan_z3`）**：编码分单元资源守恒、DAG 偏序依赖、有限离散 GEMM 调度域与显存鸽巢溢写约束；目标延迟不可达时通过最小 `unsat_core` 定位具体卡点（Tensor Core / HBM / 99 KiB SMEM / 寄存器 / Occupancy），可达时给出具体 `SAT` 调度见证（并在 `verify-ptx` 中搜索 `int32`/循环/TMA 越界反例）。
- **SymPy 符号公式（`derive_symbolic_bounds`）**：输出闭式 `W_fwd`、`W_train`、Hong–Kung 分块 `Q_hk` 与算术强度拐点（`F / BW`）。
- **可选模型代数参考（`proofs/`）**：仓库附带独立的 Lean 4 参考文件（[`proofs/`](proofs/OperationalBounds.lean)，运行期完全不需要安装 Lean 4），仅用于核对上述理想化 Roofline、缓存 I/O、MoE、并发与分布式不等式在抽象模型内的算术一致性。

## 参与贡献与开源协议

欢迎提交 Issue、PR 或实机硬件标定档案（`proofline calibrate --measure --out profiles/<device>.json`），详见 [CONTRIBUTING.md](CONTRIBUTING.md) 与 [CHANGELOG.md](CHANGELOG.md)。本项目基于 [MIT + NO CLAUDE License (MITNC-1.0)](LICENSE)（`LicenseRef-MITNC-1.0`）发布。
