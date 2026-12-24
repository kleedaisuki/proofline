#include "graph_fusion_runtime.hpp"

#include <limits>

#include "proofline/semantics/source_map.hpp"

namespace proofline::transformation::graph_fusion {
// Names are deterministic across processes and independent of checkout paths.
// The relative path distinguishes module names with case or punctuation.
static std::string
key_for(std::string_view text) {
    return "k" + semantics::source_key(text);
}

Companion
companion(const deploy::Context& context, std::size_t file) {
    const auto alias = context.prefix(file) + "gpu";
    return {alias, alias + "_" + key_for(context.files[file].path) + ".py"};
}

std::string
loader(const Companion& site) {
    const std::string& alias = site.alias;
    const auto module = site.sidecar.substr(0, site.sidecar.size() - 3);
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
join(std::span<const std::string> expressions, std::string_view separator) {
    std::string result;
    for (const auto& expression : expressions) {
        if (!result.empty())
            result += separator;
        result += expression;
    }
    return result;
}

std::string
DeviceSite::original() const {
    return assignment + reference;
}

std::string
DeviceSite::fast(std::string result) const {
    if (reverse)
        result += "[::-1]";
    return assignment + result;
}

std::string
DeviceSite::expression(const deploy::Context& ctx) const {
    const bool direct = ctx.settings.dispatch == deploy::Dispatch::Static;
    const std::string invoke =
        alias + (direct ? ".run_" : ".region_") + key + "(" + join(arguments) + ")";
    if (direct)
        return fast(invoke);
    // The fallback stays in the caller's lexical scope, rather than a thunk
    // allocated for each successful launch. Only tensors and tuples are hits.
    const std::string out = ctx.prefix(span.file) + "result_" + std::to_string(span.begin);
    return assignment
           + "("
           + out
           + (reverse ? "[::-1]" : "")
           + " if ("
           + out
           + " := "
           + invoke
           + ") is not None else "
           + reference
           + ")";
}

namespace {
Device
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
    auto guard = kernels::plan_kernel(kernels::kernel_spec(program, backend, dtype, numerics), {});
    if (!guard.supported)
        return {};
    auto site = std::make_shared<DeviceSite>();
    static_cast<Companion&>(*site) = companion(context, file);
    site->key = key;
    site->kernel = kernel;
    site->kernel.program = std::move(program);
    site->guard = std::move(guard);
    if (prelude)
        site->prelude = *prelude;
    site->dynamic_epsilon = dynamic_epsilon;
    site->packed = packed;
    site->rotary = rotary;
    return site;
}

} // namespace

Device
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

Device
emit_packed_site(
    const deploy::Context& context,
    std::size_t file,
    const Kernel& kernel,
    const std::string& key,
    const kernels::KernelProgram& prelude
) {
    return device_site(context, file, kernel, key, &prelude, false, true);
}

Device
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
