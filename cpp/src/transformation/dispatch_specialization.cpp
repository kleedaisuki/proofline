#include "dispatch_specialization.hpp"
#include "dispatch_regions.hpp"

#include <algorithm>
#include <charconv>

namespace proofline::transformation::deploy::detail {
using graph_fusion::DeviceSite;
using kernels::KernelFamily;
using kernels::emission::InputMap;
using semantics::RefinedType;
using Number = std::optional<std::int64_t>;

static Number
extent(std::string_view text) {
    std::int64_t value{};
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
    if (error == std::errc{} && end == text.data() + text.size() && value > 0)
        return value;
    return {};
}

Number
width(const RefinedType& facts) {
    const auto& shape = facts.type.shape;
    if (shape && !shape->empty())
        return extent(shape->back());
    if (const auto it = facts.axes.find(-1); it != facts.axes.end())
        return extent(it->second);
    return {};
}

Number
elements(const RefinedType& facts, bool rows) {
    if (!facts.type.shape)
        return {};
    const auto& shape = *facts.type.shape;
    if (rows && shape.size() < 2)
        return {};
    std::int64_t value = 1;
    for (std::size_t n = 0; n < shape.size() - rows; ++n) {
        const auto size = extent(shape[n]);
        if (!size || *size > kernels::Guard::max_elements / value)
            return {};
        value *= *size;
    }
    return value;
}

namespace {
Evidence
inspect(const semantics::FunctionFacts* summary, const DeviceSite& site, std::size_t port) {
    Evidence out;
    if (!summary || port >= site.kernel.inputs.size())
        return out;
    const auto input = site.kernel.inputs[port];
    const auto read = [&](const semantics::Refinements& facts) {
        for (const Id user : site.kernel.members) {
            if (const auto it = facts.uses.find({user, input}); it != facts.uses.end())
                return it->second;
        }
        const auto* value = facts.value(input);
        return value ? *value : RefinedType{};
    };
    out.invariant = read(summary->invariants);
    out.workload = read(summary->refinements);
    if (site.linear) {
        // The extra Linear ports are virtual weights, not SSA names.
        const auto left = site.packed || !site.prelude ? 1 : site.prelude->input_count;
        if (port >= left)
            return {};
        if (site.packed) {
            // Adjacent projections multiply the pitch but preserve the number
            // of rows. The logical panel's other facts do not describe the pack.
            out.packed_rows = elements(out.invariant, true);
            out.invariant = {};
            out.invariant.contiguous = true;
            out.workload.contiguous = true;
            out.workload.dense_input_strides.reset();
        }
    }
    return out;
}

bool
reachable(const Context& ctx, const semantics::FunctionFacts& summary, const DeviceSite& site) {
    const bool direct = ctx.settings.dispatch == Dispatch::Static;
    const auto& kernel = site.kernel;
    const auto& program = kernel.program;
    const auto& scope = direct ? summary.refinements : summary.invariants;
    if (!scope.unreachable_blocks.empty()) {
        const auto* fn = ctx.function(summary.symbol);
        if (fn && std::ranges::any_of(fn->terms, [&](const semantics::Term& t) {
                return scope.unreachable_blocks.contains(t.block)
                       && std::ranges::find(kernel.members, t.id) != kernel.members.end();
            }))
            return false;
    }
    const auto dtype = semantics::element_name(ctx.settings.dtype);
    for (std::size_t n = 0; n < kernel.inputs.size(); ++n) {
        const auto facts = inspect(&summary, site, n);
        const auto& value = direct ? facts.workload : facts.invariant;
        if (value.cuda == false || value.none == true || value.tensor == false)
            return false;
        if (!value.type.dtype.empty() && semantics::element_name(value.type.dtype) != dtype)
            return false;
        if (!direct && value.contiguous == false && program.family != KernelFamily::Pointwise)
            return false;
        if (value.type.shape
            && std::ranges::find(*value.type.shape, "0") != value.type.shape->end())
            return false; // An empty grid has no device work to install.
        if (n == 0) {
            if (value.rank && kernel.rank && value.rank != kernel.rank)
                return false;
            if (site.guard.max_width) {
                if (value.rank == 0)
                    return false;
                // One-block reductions require the whole row. A static
                // program with a free trailing axis keeps the library's
                // general reduction instead of truncating a wide input.
                if (direct && !kernel.width && !width(value) && !width(facts.invariant))
                    return false;
                if (const auto w = width(value);
                    w
                    && (*w > site.guard.max_width || (kernel.width && *w != Number(*kernel.width))))
                    return false;
            }
            if (program.family == KernelFamily::Gemm && value.rank && *value.rank < 2)
                return false;
        }
    }
    return true;
}

Tile
select_tile(const DeviceSite& site, const Evidence& first, const Runtime& runtime) {
    const auto family = site.kernel.program.family;
    const auto size = [&](const RefinedType& facts) -> Number {
        if (family == KernelFamily::Pointwise)
            return elements(facts);
        if (family == KernelFamily::Gemm)
            return elements(facts, true);
        return site.kernel.width ? Number(*site.kernel.width) : width(facts);
    };

    const auto fixed = site.packed ? first.packed_rows : size(first.invariant);
    const auto preferred = size(first.workload);
    // A masked GEMM tile remains legal when the row count changes, but
    // decode can use only a fraction of a prefill tile. Bind geometry on
    // the same cold miss that already specializes the executable. A static
    // one-shape contract still emits literal launch arguments.
    const bool row = site.guard.max_width != 0;
    const bool product = family == KernelFamily::Gemm;
    const bool variable = runtime.direct
                              ? runtime.triton && product && (runtime.phased || !preferred)
                              : runtime.adaptive || !preferred || row || product || site.rotary;
    const bool dynamic = !fixed && variable && site.guard.buckets.size() > 1;
    const auto limit = fixed ? fixed : preferred;
    if (limit)
        for (const auto& [bound, block, warps] : site.guard.buckets)
            if (*limit <= bound)
                return {block, warps, dynamic};
    return {site.guard.block, site.guard.warps, dynamic};
}

using Dims = std::vector<std::int64_t>;

std::optional<Dims>
concrete(const RefinedType& value) {
    if (!elements(value))
        return {};
    Dims dims;
    for (const auto& axis : *value.type.shape)
        dims.push_back(*extent(axis));
    return dims;
}

bool
dense(const Dims& shape, const Dims& strides) {
    std::int64_t step = 1;
    for (std::size_t n = shape.size(); n-- > 0;) {
        if (shape[n] > 1 && strides[n] != step)
            return false;
        step *= shape[n];
    }
    return true;
}

Dims
row_major(const Dims& shape) {
    Dims result(shape.size());
    std::int64_t step = 1;
    for (std::size_t n = shape.size(); n-- > 0;) {
        result[n] = step;
        step *= shape[n];
    }
    return result;
}

// Align the logical axes once. A repeated row is an ordinary zero-stride
// axis, so combinations of slicing, permutation and broadcast compose.
std::optional<InputMap>
project(const Dims& output, const Dims& input, const Dims& strides) {
    if (input.size() > output.size() || output.empty())
        return {};
    const auto offset = output.size() - input.size();
    InputMap result{output, Dims(output.size())};
    for (std::size_t n = 0; n < input.size(); ++n) {
        if (input[n] == output[offset + n])
            result.strides[offset + n] = strides[n];
        else if (input[n] != 1)
            return {};
    }
    return result;
}

void
layout(KernelCall& call) {
    const auto& site = call.site();
    if (site.rotary)
        return; // The two outputs already use their own live stride ABI.
    const auto& program = call.program;
    const bool product = program.family == KernelFamily::Gemm;
    const auto full = concrete(call.facts.front().workload);
    for (std::size_t n = 0; n < call.count(); ++n) {
        const auto& facts = call.facts[n].workload;
        const auto dims = concrete(facts);
        const auto& strides = facts.dense_input_strides;
        const bool broadcast =
            std::ranges::find(program.broadcast_inputs, n) != program.broadcast_inputs.end();
        const bool affine = dims && strides && dims->size() == strides->size();
        const bool view = affine ? !dense(*dims, *strides)
                                 : facts.contiguous != true
                                       && (facts.contiguous == false
                                           || facts.type.layout == "strided"
                                           || facts.type.layout.starts_with("channels_last")
                                           || (facts.storage
                                               && n < site.kernel.inputs.size()
                                               && *facts.storage != site.kernel.inputs[n]));
        if (view || broadcast) {
            std::optional<InputMap> index;
            if (affine && product) {
                index = InputMap{*dims, *strides};
            } else if (full && dims && (affine || !view)) {
                index = project(*full, *dims, affine ? *strides : row_major(*dims));
            }
            if (index && !index->shape.empty()) {
                if (call.maps.empty())
                    call.maps.resize(call.count());
                call.maps[n] = std::move(*index);
            } else if (view) {
                // A fixed executable must not reinterpret a dynamic view as
                // dense. Canonicalize just this port at the original call.
                call.materialize.push_back(n);
            }
        }
    }
}

std::optional<graph_fusion::RotaryAxes>
rotary_axes(std::span<const Evidence> facts) {
    const auto& full = facts.front().workload.type.shape;
    if (!full || full->empty())
        return {};
    graph_fusion::RotaryAxes axes{full->size()};
    for (std::size_t n = 0; n < axes.inputs.size(); ++n) {
        const auto& shape = facts[n].workload.type.shape;
        if (!shape || shape->size() > axes.rank)
            return {};
        const auto leading = axes.rank - shape->size();
        for (std::size_t i = 0; i < shape->size(); ++i) {
            const auto& dim = (*shape)[i];
            if (n >= 2 && dim == "1")
                continue;
            if (dim.empty() || dim != (*full)[leading + i])
                return {};
            axes.inputs[n].push_back({leading + i, i});
        }
    }
    return axes;
}

} // namespace

KernelCall::KernelCall(
    const RegionLaunch& source,
    const semantics::FunctionFacts* summary,
    const Runtime& runtime
)
    : launch(source),
      program(source.site->kernel.program) {
    for (std::size_t i = 0; i < count(); ++i) {
        auto fact = inspect(summary, site(), i);
        facts.push_back(std::move(fact));
    }
    tile = select_tile(site(), facts.front(), runtime);
    const auto type = [&](std::size_t i) -> const RefinedType& {
        return runtime.direct ? facts[i].workload : facts[i].invariant;
    };
    if (site().guard.max_width) {
        fixed_width = site().kernel.width;
        if (!fixed_width)
            fixed_width = width(facts.front().invariant);
        if (!fixed_width && runtime.direct)
            fixed_width = width(facts.front().workload);
    }
    if (program.family == KernelFamily::Gemm) {
        // The first SSA input denotes one logical panel even if several
        // panels share the packed activation at the actual device boundary.
        product.k = width(type(0));
        const auto right = site().prelude && !site().packed ? site().prelude->input_count : 1;
        const auto& weight = type(right).type.shape;
        if (weight && weight->size() == 2) {
            if (!product.k)
                product.k = extent((*weight)[program.transpose_b ? 1 : 0]);
            product.n = extent((*weight)[program.transpose_b ? 0 : 1]);
        }
        if (!product.n && summary && site().result) {
            const auto& scope = runtime.direct ? summary->refinements : summary->invariants;
            if (const auto* result = scope.value(*site().result))
                product.n = width(*result);
        }
    }
    if (!site().rotary && elements(type(0))) {
        std::erase_if(program.broadcast_inputs, [&](std::size_t n) {
            return type(0).type.shape == type(n).type.shape;
        });
    }
    const bool pointwise = program.family == KernelFamily::Pointwise;
    const bool dense_inputs = std::ranges::all_of(facts, [](const auto& item) {
        return item.invariant.contiguous == true;
    });
    strided = site().rotary || (pointwise && runtime.triton && !runtime.direct && !dense_inputs);
    if (runtime.direct) {
        if (site().rotary) {
            rotary = rotary_axes(facts);
            strided = !rotary;
        }
        layout(*this);
        if (summary && site().result && (pointwise || program.family == KernelFamily::RmsNorm)) {
            const auto* value = summary->refinements.value(*site().result);
            if (value && value->dense_input_strides) {
                const auto shape = concrete(*value);
                const auto& strides = *value->dense_input_strides;
                if (shape && shape->size() == strides.size() && !dense(*shape, strides))
                    output = {*shape, strides};
            }
        }
    }
}

std::string
KernelCall::launcher(kernels::Backend backend, const std::string& key, bool direct) const {
    const auto& source = site();
    using kernels::emission::TritonForm;
    if (source.rotary)
        return graph_fusion::rotary_launcher(key, backend, direct, rotary);
    if (backend == kernels::Backend::Cuda)
        return kernels::emission::cuda_graph_launcher(
            program,
            key,
            direct,
            fixed_width,
            maps,
            output,
            product
        );
    const auto form = source.packed                                   ? TritonForm::PackedGemm
                      : source.dynamic_epsilon                        ? TritonForm::DynamicNorm
                      : program.family == kernels::KernelFamily::Gemm ? TritonForm::TiledGemm
                                                                      : TritonForm::Standard;
    return kernels::emission::triton_graph_launcher(
        program,
        key,
        form,
        source.prelude ? &*source.prelude : nullptr,
        direct,
        strided,
        fixed_width,
        maps,
        output,
        strided && !direct,
        product,
        direct && tile.dynamic ? std::span<const kernels::LaunchBucket>(source.guard.buckets)
                               : std::span<const kernels::LaunchBucket>{}
    );
}

bool
KernelCall::broadcast() const {
    return !site().rotary && std::ranges::any_of(program.broadcast_inputs, [&](std::size_t n) {
        return maps.empty() || maps.at(n).shape.empty();
    });
}

void
specialize(const Context& ctx, Families& families) {
    const auto& summaries = ctx.linked.functions;
    std::erase_if(families, [&](Family& family) {
        if (std::ranges::none_of(family.alternatives, [](const Alternative& a) {
                return !a.devices.empty();
            }))
            return false;
        const auto it =
            std::ranges::find(summaries, family.symbol, &semantics::FunctionFacts::symbol);
        if (it == summaries.end())
            return false;
        std::erase_if(family.alternatives, [&](const Alternative& variant) {
            return std::ranges::any_of(variant.devices, [&](const auto& device) {
                return !reachable(ctx, *it, *device);
            });
        });
        return family.alternatives.empty();
    });
}

} // namespace proofline::transformation::deploy::detail
