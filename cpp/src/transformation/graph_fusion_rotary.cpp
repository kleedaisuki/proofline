#include "graph_fusion_rotary.hpp"
#include "../kernels/emission_internal.hpp"

#include "deployment_profile.hpp"
#include "graph_fusion_runtime.hpp"
#include "proofline/semantics/source_map.hpp"
#include "source_syntax.hpp"

#include <array>
#include <charconv>
#include <unordered_map>

namespace proofline::transformation::graph_fusion {
namespace {
using deploy::Node;
using semantics::Id;
using semantics::Term;
namespace syntax = deploy::syntax;

struct Operand {
    Id id;
    std::string_view name;
    const semantics::Shape* shape;

    bool
    operator==(const Operand& other) const {
        return id == other.id && name == other.name;
    }
};

struct Component {
    const Term* root;
    const Node* expression;
    std::array<Operand, 4> inputs;
};

bool
binary(const Term& term) {
    const auto kind = term.attributes.find("value_kind");
    return term.effect == semantics::Effect::Pure
           && !term.alias
           && term.writes.empty()
           && term.dependencies.empty()
           && term.inputs.size() == 2
           && (kind == term.attributes.end() || kind->second == "tensor");
}

std::optional<Component>
component(
    const deploy::Context& ctx,
    const std::unordered_map<Id, const Term*>& terms,
    const Term& term
) {
    if ((term.op != "add" && term.op != "sub") || !binary(term))
        return {};
    const Node* expr = ctx.node(term.location, "BinOp");
    if (!expr)
        return {};
    Component part{&term, expr, {}};
    const auto children = syntax::operands(expr, term);
    for (std::size_t p = 0; p < 2; ++p) {
        const auto it = terms.find(term.inputs[p]);
        if (it == terms.end()
            || it->second->op != "mul"
            || !binary(*it->second)
            || children[p]->kind != "BinOp"
            || children[p]->location != it->second->location)
            return {};
        const auto inputs = syntax::operands(children[p], *it->second);
        for (std::size_t j = 0; j < 2; ++j) {
            if (inputs[j]->kind != "Name")
                return {};
            const Id id = it->second->inputs[j];
            const auto arg = terms.find(id);
            const auto* shape =
                arg != terms.end() && arg->second->type.shape ? &*arg->second->type.shape : nullptr;
            part.inputs[2 * p + j] = {id, ctx.text(inputs[j]->location), shape};
        }
    }
    return part;
}

// Infer the two complex factors from the diagonal and cross products, not
// variable names. Preserve each occurrence's source spelling across aliases.
std::optional<std::array<Operand, 4>>
factors(const Component& real, const Component& imag) {
    const auto& d = real.inputs;
    const auto& cross = imag.inputs;
    const auto product = [&](std::size_t p, Operand a, Operand b) {
        return (cross[p] == a && cross[p + 1] == b) || (cross[p] == b && cross[p + 1] == a);
    };
    // Either factor may occur on the left. The data factor covers the
    // output shape, while cosine and sine may broadcast along the heads.
    const auto full = [&](const Operand& op) {
        return op.shape && real.root->type.shape && *op.shape == *real.root->type.shape;
    };
    for (std::size_t b : {2u, 3u})
        for (std::size_t p : {0u, 2u})
            if (product(p, d[0], d[5 - b]) && product(2 - p, d[b], d[1])) {
                if (!full(d[0]) && full(d[1]))
                    return std::array{d[1], d[5 - b], d[0], d[b]};
                return std::array{d[0], d[b], d[1], d[5 - b]};
            }
    return {};
}

std::optional<deploy::TextEdit>
destination(const deploy::Context& ctx, const Node* first, const Node* second) {
    const Node* a = ctx.parent(first);
    const Node* b = ctx.parent(second);
    if (!a || !b || first->location.begin >= second->location.begin)
        return {};
    if (a == b && a->kind == "Tuple" && a->children("elts").size() == 2)
        return deploy::TextEdit{a->location, ""};
    if (a->kind != "Assign" || b->kind != "Assign")
        return {};
    const Node* x = syntax::assigned(a);
    const Node* y = syntax::assigned(b);
    const Node* suite = ctx.parent(a);
    if (!suite
        || suite != ctx.parent(b)
        || !x
        || !y
        || x->kind != "Name"
        || y->kind != "Name"
        || x->text("id") == y->text("id"))
        return {};
    for (const auto& field : suite->fields) {
        const auto siblings = field.children();
        const auto pos = std::ranges::find(siblings, a);
        if (pos != siblings.end() && pos + 1 != siblings.end() && *(pos + 1) == b)
            return deploy::TextEdit{
                {a->location.file, a->location.begin, b->location.end},
                std::string(ctx.text(x->location))
                    + ", "
                    + std::string(ctx.text(y->location))
                    + " = "
            };
    }
    return {};
}

std::optional<double>
elements(const semantics::Shape* shape) {
    if (!shape)
        return {};
    double count = 1;
    for (const auto& dim : *shape) {
        std::size_t extent{};
        const auto [end, error] = std::from_chars(dim.data(), dim.data() + dim.size(), extent);
        if (error != std::errc{} || end != dim.data() + dim.size() || !extent)
            return {};
        count *= static_cast<double>(extent);
    }
    return count;
}

void
price(
    const deploy::Context& ctx,
    const Term& root,
    const std::array<Operand, 4>& inputs,
    deploy::Family& family
) {
    const auto count = elements(root.type.shape ? &*root.type.shape : nullptr);
    if (!count)
        return;
    double reads = 0;
    for (const auto& input : inputs) {
        const auto size = elements(input.shape);
        if (!size)
            return;
        reads += *size;
    }
    machine::Target nominal;
    nominal.element_bytes = semantics::element_name(ctx.settings.dtype) == "fp32" ? 4 : 2;
    const auto& target = ctx.target ? *ctx.target : nominal;
    const auto bytes = static_cast<double>(target.element_bytes);
    // Four products read each operand twice. Each component then reads
    // two full-size temporaries and writes one common output. Count each
    // broadcast operand at its own size, just as for single-output cuts.
    family.original = machine::estimate(
        target,
        {.work = 6 * *count,
         .bytes = (2 * reads + 10 * *count) * bytes,
         .launches = 6,
         .peak_bytes = 2 * *count * bytes}
    );
    family.alternatives.front().cost = machine::estimate(
        target,
        {.work = 6 * *count, .bytes = (reads + 2 * *count) * bytes, .launches = 1, .peak_bytes = 0}
    );
}

void
pair(
    const deploy::Context& ctx,
    const semantics::Function& original,
    const Component& first,
    const Component& second,
    deploy::Families& result
) {
    if (first.root->op == second.root->op)
        return;
    const bool reversed = first.root->op == "add";
    const auto inputs = reversed ? factors(second, first) : factors(first, second);
    if (!inputs)
        return;
    auto edit = destination(ctx, first.expression, second.expression);
    if (!edit || !syntax::contains(original.location, edit->span))
        return;
    const auto anchor = edit->span;
    auto site = emit_rotary_site(ctx, anchor.file, "rotary_" + std::to_string(anchor.begin));
    if (!site)
        return;
    site->span = anchor;
    site->assignment = std::move(edit->replacement);
    site->reverse = reversed;
    site->reference = "("
                      + syntax::expression(ctx, first.expression)
                      + ", "
                      + syntax::expression(ctx, second.expression)
                      + ")";
    for (const auto& input : *inputs) {
        site->arguments.emplace_back(input.name);
        site->kernel.inputs.push_back(input.id);
    }
    edit->replacement = site->expression(ctx);
    deploy::Family family{"gpu_rotary", original.symbol, anchor, {}, {}, {}, {}};
    for (const Term* term : {first.root, second.root})
        family.origins.insert(family.origins.end(), {term->inputs[0], term->inputs[1], term->id});
    family.alternatives.push_back(
        {ctx.settings.backend == deploy::Backend::Cuda ? "cuda.rotary" : "triton.rotary",
         {std::move(*edit)},
         {},
         5,
         {},
         "Compute both complex components in one launch sharing four tensor loads"}
    );
    site->kernel.members = family.origins;
    family.alternatives.front().devices.push_back(std::move(site));
    price(ctx, *first.root, *inputs, family);
    if (deploy::detail::offer_device(ctx, family, family.alternatives.front()))
        result.push_back(std::move(family));
}
} // namespace

void
append_rotary(
    const deploy::Context& ctx,
    const semantics::Function& original,
    const tensor_ir::Function& ssa,
    deploy::Families& result
) {
    for (const auto& block : ssa.blocks) {
        std::unordered_map<Id, const Term*> terms;
        std::optional<Component> previous;
        for (const auto& instruction : block.instructions) {
            const auto& term = instruction.term;
            terms.emplace(term.id, &term);
            if (auto part = component(ctx, terms, term)) {
                if (previous)
                    pair(ctx, original, *previous, *part, result);
                previous = part;
            }
        }
    }
}

namespace {
// Rank and correspondence of the live strides are compile-time facts.
// Keep only the extents which map a flat offset to an axis. Dimension 0
// is the final quotient, so a change of batch needs no extra parameter.
struct RankedAccess {
    std::string signature, coordinates, parameters;
    std::array<std::string, 4> address;

    RankedAccess(const RotaryAxes& shape, bool cuda) {
        const auto parameter = [&](const std::string& name, const std::string& source) {
            signature += ", int " + name;
            parameters += ", " + source;
            return name;
        };
        std::string current = cuda ? "i" : "offsets";
        for (auto axis = shape.rank; axis-- > 0;) {
            const auto idx = std::to_string(axis);
            const auto coord = "axis" + idx;
            const auto line = [&](const std::string& name, const std::string& value) {
                coordinates += cuda ? "    unsigned long long " + name + " = " + value + ";\n"
                                    : "        " + name + " = " + value + "\n";
            };
            if (axis) {
                const auto dim = cuda ? parameter("d" + idx, "args[0].shape[" + idx + "]")
                                      : "DIMS[" + std::to_string(axis - 1) + "]";
                line(coord, current + " % " + dim);
                const auto quotient = "row" + idx;
                line(quotient, current + (cuda ? " / " : " // ") + dim);
                current = quotient;
            } else {
                line(coord, current);
            }
        }
        for (std::size_t n = 0; n < address.size(); ++n) {
            const auto arg = std::to_string(n);
            std::vector<std::string> terms;
            for (const auto& [axis, stride] : shape.inputs[n]) {
                const auto dim = std::to_string(stride);
                const auto scale =
                    cuda ? parameter("s" + arg + "_" + dim, "args[" + arg + "].stride(" + dim + ")")
                         : "STEPS[" + arg + "][" + dim + "]";
                terms.push_back("axis" + std::to_string(axis) + " * " + scale);
            }
            if (terms.empty())
                address[n] = cuda ? "0" : "offsets * 0";
            else
                address[n] = join(terms, " + ");
        }
        if (!cuda)
            signature = ", DIMS: tl.constexpr, STEPS: tl.constexpr";
    }
};

std::string
cuda_rotary(bool direct, const std::optional<RankedAccess>& ranked) {
    std::string source = R"PY(
_rotary_KEY = _cuda_storage + r"""
extern "C" __global__ void region(
    const scalar* x0, const scalar* x1, const scalar* x2, const scalar* x3,
    scalar* real, scalar* imag, int size)PY";
    if (ranked)
        source += ranked->signature;
    source += R"PY(
) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= size) return;
)PY";
    if (ranked)
        source += ranked->coordinates;
    constexpr std::string_view names = "abcs";
    for (std::size_t n = 0; n < 4; ++n) {
        const auto idx = std::to_string(n);
        source += std::string("    float ")
                  + names[n]
                  + " = decode(x"
                  + idx
                  + "["
                  + (ranked ? ranked->address[n] : "INDEX" + idx)
                  + "]);\n";
    }
    source += R"PY(    real[i] = encode(rounded(a * c) - rounded(b * s));
    imag[i] = encode(rounded(a * s) + rounded(b * c));
}
"""


def _launch_KEY(args: tuple[torch.Tensor, ...], block: int, warps: int)PY";
    if (!ranked)
        source += ",\n                layout: tuple[_Layout, ...]";
    source += direct ? ") -> tuple[torch.Tensor, torch.Tensor]:\n" : ") -> _CudaPrepared:\n";
    source += "    source: str = _rotary_KEY\n";
    if (!ranked)
        source += R"PY(    for port, (step, run, period, rowstep, wrap) in enumerate(layout):
        row: str = f"(i / {period}u)"
        if wrap:
            row = f"({row} % {wrap}u)"
        address: str = f"{row} * {rowstep}ull + (i % {run}u) * {step}ull"
        source = source.replace("INDEX" + str(port), address)
)PY";
    source += "    size: int = args[0].numel()\n";
    if (direct)
        return source
               + "    real: torch.Tensor = args[0].new_empty(args[0].shape)\n"
               + "    dims = (size"
               + (ranked ? ranked->parameters : "")
               + ",)\n"
               + R"PY(    imag: torch.Tensor = _cuda_run(source, (*args, real), tuple(real.shape), dims,
                                   (size + block - 1) // block, block)
    return real, imag
)PY";
    return source + R"PY(    return _cuda_prepare(source, args, tuple(args[0].shape), (size,),
                         (size + block - 1) // block, block, outputs=2)
)PY";
}

std::string
triton_rotary(bool direct, const std::optional<RankedAccess>& ranked) {
    std::string source = R"(    @triton.jit
    def _kernel_KEY(x0, x1, x2, x3, out_r, out_i, size)";
    source += ranked ? ranked->signature : ", LAYOUT: tl.constexpr";
    source += R"(, BLOCK: tl.constexpr):
        offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        mask = offsets < size
)";
    if (ranked)
        source += ranked->coordinates;
    for (int i = 0; i < 4; ++i) {
        const std::string index = std::to_string(i);
        if (!ranked)
            source += kernels::emission::triton_offset(index, "        ");
        const auto address = ranked ? ranked->address[i] : "offset_" + index;
        source += "        v"
                  + index
                  + " = tl.load(x"
                  + index
                  + " + "
                  + address
                  + ", mask=mask, other=0.).to(tl.float32)\n";
    }
    source += R"(        ac = (v0 * v2).to(out_r.dtype.element_ty).to(tl.float32)
        bs = (v1 * v3).to(out_r.dtype.element_ty).to(tl.float32)
        a_s = (v0 * v3).to(out_r.dtype.element_ty).to(tl.float32)
        bc = (v1 * v2).to(out_r.dtype.element_ty).to(tl.float32)
        tl.store(out_r + offsets, ac - bs, mask=mask)
        tl.store(out_i + offsets, a_s + bc, mask=mask)
)";
    source = kernels::emission::triton_definition(std::move(source), direct);
    if (direct)
        source += "\n_bound_KEY: dict = {}\n";
    source += R"(

def _launch_KEY(args: tuple[torch.Tensor, ...], block: int, warps: int)";
    if (!ranked)
        source += ",\n                layout: tuple[_Layout, ...]";
    source += ") -> ";
    source += direct ? "tuple[torch.Tensor, torch.Tensor]:\n"
                     : "tuple[tuple[torch.Tensor, torch.Tensor], Callable[[tuple[torch.Tensor, "
                       "...]], tuple[torch.Tensor, torch.Tensor]]]:\n";
    if (direct) {
        if (ranked)
            source += "    steps = (args[0].stride(), args[1].stride(), args[2].stride(), "
                      "args[3].stride())\n";
        source += kernels::emission::triton_direct_lookup(
            "KEY",
            4,
            ranked ? ", block, warps, steps" : ", block, warps, layout"
        );
        if (ranked)
            source += "    dims = tuple(args[0].shape[1:])\n";
    }
    source += R"(    size: int = args[0].numel()
    grid: tuple[int] = (triton.cdiv(size, block),)
    out_r: torch.Tensor = torch.empty_like(args[0], memory_format=torch.contiguous_format)
    out_i: torch.Tensor = torch.empty_like(out_r)
)";
    const std::string parameters = ranked ? ", dims, steps" : ", layout";
    source += "    compiled = _kernel_KEY[grid](*args, out_r, out_i, size"
              + parameters
              + ", BLOCK=block, num_warps=warps, enable_fp_fusion=False)\n"
                "    run = _triton_runner(compiled, grid[0], args[0].device.index)\n"
                "    if run is None:\n";
    source += direct ? "        return out_r, out_i\n"
                     : "        return (out_r, out_i), lambda values: _launch_KEY(values, block, "
                       "warps, layout)[0]\n";
    source += R"(
    def warmed(args: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, torch.Tensor]:
        r: torch.Tensor = torch.empty_like(args[0], memory_format=torch.contiguous_format)
        i: torch.Tensor = torch.empty_like(r)
        run(args[0], args[1], args[2], args[3], r, i, size)"
              + parameters
              + R"(, block)
        return r, i

)";
    return source
           + (direct ? "    _retain(_bound_KEY, signature, warmed)\n    return out_r, out_i\n"
                     : "    return (out_r, out_i), warmed\n");
}
} // namespace

std::string
rotary_launcher(
    const std::string& shared_key,
    kernels::Backend backend,
    bool direct,
    const std::optional<RotaryAxes>& axes
) {
    std::optional<RankedAccess> ranked;
    if (direct && axes)
        ranked.emplace(*axes, backend == kernels::Backend::Cuda);
    std::string source = backend == kernels::Backend::Cuda ? cuda_rotary(direct, ranked)
                                                           : triton_rotary(direct, ranked);
    for (auto pos = source.find("KEY"); pos != source.npos;
         pos = source.find("KEY", pos + shared_key.size()))
        source.replace(pos, 3, shared_key);
    return source;
}

} // namespace proofline::transformation::graph_fusion
