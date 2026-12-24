#include "graph_fusion_runtime.hpp"
#include "../kernels/emission_internal.hpp"
#include "graph_fusion_rotary.hpp"

#include <limits>

#include "proofline/semantics/source_map.hpp"

namespace proofline::transformation::graph_fusion {
namespace {

// Reuse the native emitters' guards and launch tables. The ordinary export
// dispatcher deliberately defers during capture. Static source instead allows
// capture of an already launched specialization, including shared preludes.
constexpr std::string_view runtime = R"PY(
_compiling = getattr(getattr(torch, "compiler", None), "is_compiling", lambda: False)
_guards = getattr(getattr(torch._C, "_dynamo", None), "guards", None)
_TensorGuards = getattr(_guards, "TensorGuards", None)
_current_device = getattr(torch._C, "_cuda_getDevice", torch.cuda.current_device)
_Layout = tuple[int, int, int, int, int]


def _linear_layout(x: torch.Tensor, t: torch.Tensor) -> _Layout | None:
    # Row-major output index i maps to
    # row * rowstep + (i % run) * step, where row = i // period.
    # Skipped axes broadcast a row, gaps between rows represent slices
    # of a packed tensor, and an outer broadcast repeats the row table.
    if t.ndim > x.ndim:
        return None
    shape: tuple[int, ...] = (1,) * (x.ndim - t.ndim) + t.shape
    strides: tuple[int, ...] = (0,) * (x.ndim - t.ndim) + t.stride()
    step: int | None = None
    rowstep: int | None = None
    run = period = rows = 1
    wrap: int = 0
    for axis in reversed(range(x.ndim)):
        size: int = x.shape[axis]
        if shape[axis] not in (1, size):
            return None
        if size == 1:
            continue
        stride: int = 0 if shape[axis] == 1 else strides[axis]
        if step is None:
            step = stride
        if rowstep is None:
            if period == run and stride == run * step:
                run *= size
                period = run
                continue
            if stride == 0:
                period *= size
                continue
            rowstep = stride
        if stride == 0:
            wrap = rows
            continue
        if wrap or stride != rows * rowstep:
            return None
        rows *= size
    return step or 0, run, period, rowstep or 0, wrap


def _strided(site: _Dispatch, args: tuple[torch.Tensor, ...]) -> tuple[_Layout, ...] | None:
    # The dense guard stopped at its first layout mismatch. Check all
    # operands against the strided kernel's domain, including later ports.
    x: torch.Tensor = args[0]
    layout: list[_Layout] = []
    for i, t in enumerate(args):
        if (type(t) not in _PLAIN or t.device != x.device or t.dtype != site.dtype
                or t.layout != torch.strided or t.is_neg()
                or (torch.is_grad_enabled() and t.requires_grad)
                or not 0 < t.numel() <= site.max_elements
                or (i not in site.broadcast and t.shape != x.shape)):
            return None
        mapping = _linear_layout(x, t)
        if mapping is None:
            return None
        layout.append(mapping)
    return tuple(layout)


def _bind(
    site: _Dispatch, rank: int | None, width: int | None,
    prefix: int, dynamic_eps: bool, packed: bool, rotary: bool = False,
) -> Callable[..., Any]:
    # Cache a prepared kernel, never its tensors or the caller's stream.
    # The shape index is only a prediction: the native guard checks every
    # tensor's type, dispatch keys, device, dtype, gradients, size and stride.
    warm: OrderedDict[tuple[Any, ...], Any] = OrderedDict()
    recent: dict[_Shape, Any] = {}
    operands: int = 1 if packed else prefix
    triton_site: bool = site.backend == "triton"
    record = site._record

    def run(reference: Callable[[], Any], *values: Any) -> Any:
        if _compiling():
            return reference()
        x: torch.Tensor = values[0]
        if type(x) not in _PLAIN or not (x.is_cuda or _INTERPRET):
            record("reference:device")
            return reference()
        args: tuple[torch.Tensor, ...] = values
        if dynamic_eps:
            eps: Any = values[-1]
            if type(eps) not in (int, float) or not 0 <= eps <= 3.4028234663852886e38:
                record("reference:epsilon")
                return reference()
            args = values[:-1]
            if type(eps) is int:
                values = (*args, float(eps))

        entry = recent.get(x.shape)
        if entry is not None:
            check, device, context, needs_grad, aligned, path, launch = entry
            if (not (needs_grad and torch.is_grad_enabled())
                    and not _pl_execution_mode() and check(*args)
                    and device == _current_device()
                    and (triton_site or context == _cuda_context())):
                # Unaligned code also accepts aligned inputs. The converse
                # requires a fresh specialization, even at the same stride.
                for i in aligned:
                    if args[i].data_ptr() & 15:
                        break
                else:
                    result = launch(values)
                    record(path)
                    return result
        return specialize(reference, args, values)

    def specialize(reference: Callable[[], Any], args: tuple[torch.Tensor, ...],
                   values: tuple[Any, ...]) -> Any:
        x = args[0]
        matrix = args
        if packed:
            if (_pl_execution_mode() or x.layout != torch.strided or x.ndim < 2
                    or x.shape[-1] % prefix):
                record("reference:packed")
                return reference()
            k: int = x.shape[-1] // prefix
            matrix = (x.view(*x.shape[:-1], prefix, k), *args[1:])
        elif operands > 1:
            matrix = (x, *args[operands:])
        miss: str | None = site._guard(matrix)
        layout: tuple[_Layout, ...] | None = None
        if ((triton_site or rotary) and site.family == "pointwise"
                and (miss in ("layout", "broadcast") or (rotary and miss is None))):
            layout = _strided(site, args)
            miss = None if layout is not None else miss or "layout"
        if miss is None and rank is not None and x.ndim != rank:
            miss = "rank"
        if miss is None and width is not None and matrix[0].shape[-1:] != (width,):
            miss = "width"
        if miss is None and operands > 1:
            for peer in args[1:operands]:
                if (type(peer) not in _PLAIN or peer.shape != x.shape
                        or peer.device != x.device or peer.dtype != x.dtype
                        or peer.layout != torch.strided or peer.is_neg()
                        or not peer.is_contiguous()
                        or (torch.is_grad_enabled() and peer.requires_grad)):
                    miss = "prelude"
                    break
        if miss is not None:
            record("reference:" + miss)
            return reference()

        with torch.cuda.device(x.device) if x.is_cuda else nullcontext():
            device = x.get_device()
            context = None if triton_site else _cuda_context()
            aligned = tuple(i for i, t in enumerate(args) if triton_site and not t.data_ptr() & 15)
            signature = (device, context, aligned, *((t.shape, t.stride()) for t in args))
            entry = warm.get(signature)
            if entry is None:
                if x.is_cuda and torch.cuda.is_current_stream_capturing():
                    record("reference:cold_capture")
                    return reference()
                path, tile = site._choose(tuple(x.shape), x.numel())
                if tile is None:
                    record("reference:" + path)
                    return reference()
                prepare = site.launcher.prepare
                if layout is not None:
                    result, launch = prepare(values, *tile, layout)
                else:
                    result, launch = prepare(values, *tile)
                backend = site.backend if x.is_cuda else "triton_interpreter"
                path = f"{backend}:graph:{tile[0]}x{tile[1]}"
                warm[signature] = path, launch
                if len(warm) > 64:
                    previous, _ = warm.popitem(last=False)
                    recent.pop(previous[3][0], None)
            else:
                path, launch = entry
                result = launch(values)

        if x.is_cuda and _TensorGuards is not None:
            try:
                check = _TensorGuards(*args, dynamic_dims_sizes=None,
                                      dynamic_dims_strides=None).check
            except (TypeError, AttributeError):
                pass  # Older PyTorch builds use the portable dispatch path.
            else:
                if check(*args):
                    needs_grad = any(t.requires_grad for t in args)
                    recent[x.shape] = check, device, context, needs_grad, aligned, path, launch
        record(path)
        return result

    return run
)PY";

// Names are deterministic across processes and independent of checkout paths.
// The relative path distinguishes module names with case or punctuation.
std::string
key_for(std::string_view text) {
    return "k" + semantics::source_key(text);
}

std::string
loader(const std::string& alias, const std::string& module) {
    // Load by location for scripts and importlib consumers, which may have no
    // package or sys.path entry. Triton needs the kernel's real source file.
    return "def "
           + alias
           + R"PY(_load() -> object:
    import importlib.util
    from pathlib import Path
    import sys
    name: str = __name__ + '.)PY"
           + module
           + R"PY('
    path: Path = Path(__file__).with_name(')PY"
           + module
           + R"PY(.py')
    spec = importlib.util.spec_from_file_location(name, path)
    helper = importlib.util.module_from_spec(spec)
    sys.modules[name] = helper
    try:
        spec.loader.exec_module(helper)
    except BaseException:
        del sys.modules[name]
        raise
    return helper

)PY"
           + alias
           + " = "
           + alias
           + "_load()\ndel "
           + alias
           + "_load\n";
}

std::string
dimension(std::optional<std::size_t> value) {
    return value ? std::to_string(*value) : "None";
}

std::optional<DeviceSite>
device_site(
    const deploy::Context& context,
    std::size_t file,
    const Kernel& kernel,
    const std::string& key,
    const kernels::KernelProgram* prelude,
    bool dynamic_epsilon,
    bool packed,
    bool rotary = false
) {
    using kernels::Backend;
    using kernels::KernelFamily;
    const auto selected = context.settings.backend;
    if (selected == deploy::Backend::Inductor || selected == deploy::Backend::Torch)
        return {};
    const auto backend = selected == deploy::Backend::Cuda ? Backend::Cuda : Backend::Triton;
    const auto dtype = semantics::element_name(context.settings.dtype);
    const std::string_view numerics = contract(context.policy.numerics);
    auto program = kernel.program;
    // PyTorch reduces half and bfloat16 RMSNorm inputs in float32 and
    // uses the epsilon of that operation type when none is specified.
    if (program.family == KernelFamily::RmsNorm && !dynamic_epsilon && !program.epsilon)
        program.epsilon = std::numeric_limits<float>::epsilon();
    if (dynamic_epsilon
        && (backend != Backend::Triton
            || program.family != KernelFamily::RmsNorm
            || program.epsilon))
        return {};
    if (prelude) {
        if (backend != Backend::Triton
            || program.family != KernelFamily::Gemm
            || prelude->family != KernelFamily::Pointwise
            || !prelude->broadcast_inputs.empty()
            || (packed && prelude->input_count < 2))
            return {};
        const auto spec = kernels::kernel_spec(*prelude, backend, dtype, numerics);
        if (!kernels::plan_kernel(spec, {}).supported)
            return {};
    }
    const auto launch = [&](const std::string& name) {
        using kernels::emission::TritonForm;
        if (rotary)
            return rotary_launcher(name, backend);
        if (backend == Backend::Cuda)
            return kernels::emission::cuda_graph_launcher(program, name);
        const auto form = packed                                 ? TritonForm::PackedGemm
                          : dynamic_epsilon                      ? TritonForm::DynamicNorm
                          : program.family == KernelFamily::Gemm ? TritonForm::TiledGemm
                                                                 : TritonForm::Standard;
        return kernels::emission::triton_graph_launcher(program, name, form, prelude);
    };
    const std::string shared = key_for(launch("shared"));
    kernels::LaunchDomain domain;
    domain.masked_tails = true;
    auto binding = kernels::emit_binding(program, backend, dtype, numerics, domain, key, shared);
    if (!binding.guard.supported)
        return {};

    const std::string alias = context.prefix(file) + "gpu";
    const std::string module = alias + "_" + key_for(context.files[file].path);
    const std::string sidecar = module + ".py";
    const std::string entry = "run_" + key;
    binding.source += "\n"
                      + entry
                      + " = _bind(dispatch_"
                      + key
                      + ", "
                      + dimension(kernel.rank)
                      + ", "
                      + dimension(kernel.width)
                      + ", "
                      + std::to_string(prelude ? prelude->input_count : 1)
                      + (dynamic_epsilon ? ", True" : ", False")
                      + (packed ? ", True" : ", False")
                      + (rotary ? ", True)\n" : ")\n");

    DeviceSite site;
    site.callable = alias + "." + entry;
    site.helpers = {
        {file, "gpu.import", loader(alias, module), {}},
        {file,
         "gpu.0.runtime",
         kernels::kernel_preamble(backend)
             + (backend == Backend::Triton ? kernels::emission::triton_graph_runtime()
                                           : kernels::emission::cuda_graph_runtime())
             + std::string(runtime),
         sidecar},
        {file, "gpu.1." + shared, launch(shared), sidecar},
        {file, "gpu.2." + key, std::move(binding.source), sidecar},
    };
    return site;
}

} // namespace

std::optional<DeviceSite>
emit_site(
    const deploy::Context& context,
    std::size_t file,
    const Kernel& kernel,
    const std::string& key,
    const kernels::KernelProgram* prelude,
    bool dynamic_epsilon
) {
    return device_site(context, file, kernel, key, prelude, dynamic_epsilon, false);
}

std::optional<DeviceSite>
emit_packed_site(
    const deploy::Context& context,
    std::size_t file,
    const Kernel& kernel,
    const std::string& key,
    const kernels::KernelProgram& prelude
) {
    return device_site(context, file, kernel, key, &prelude, false, true);
}

std::optional<DeviceSite>
emit_rotary_site(const deploy::Context& context, std::size_t file, const std::string& key) {
    // Both results share the same four source ports and tile geometry.
    using kernels::Op;
    Kernel pair{
        {kernels::KernelFamily::Pointwise,
         4,
         {{Op::Mul, {0, 2}}, {Op::Mul, {1, 3}}, {Op::Sub, {4, 5}}}},
        {},
        {}
    };
    pair.program.broadcast_inputs = {2, 3};
    return device_site(context, file, pair, key, nullptr, false, false, true);
}

} // namespace proofline::transformation::graph_fusion
