#include "refinement_transfer.hpp"

#include <algorithm>

namespace proofline::semantics::refinement {
namespace {

using Terms = std::unordered_map<Id, const Term*>;
using Inputs = std::span<const RefinedType* const>;

std::string_view
attr(const Attributes& attrs, std::string_view key) {
    const auto it = attrs.find(key);
    return it == attrs.end() ? std::string_view{} : it->second;
}

bool
one_of(std::string_view value, std::initializer_list<std::string_view> names) {
    return std::ranges::find(names, value) != names.end();
}

// Python evaluates keyword values in source order. Distinguish an omitted
// option (inherit the input) from a dynamic one (forget that component).
struct Options {
    const Term& call;
    const Terms& terms;

    const Term*
    get(std::string_view key, std::size_t position = std::string_view::npos) const {
        const auto index = option_slot(call.inputs.size(), call.attributes, position, key);
        return index ? terms.at(call.inputs[*index]) : nullptr;
    }

    std::string_view
    symbol(const Term& arg) const {
        if (arg.op == "attribute" || arg.op == "global")
            return arg.target;
        if (arg.op == "constant") {
            auto text = attr(arg.attributes, "value");
            if (text.size() >= 2
                && (text.front() == '\'' || text.front() == '"')
                && text.back() == text.front())
                return text.substr(1, text.size() - 2);
            return text;
        }
        if (arg.target == "torch.device" && arg.inputs.size() == 1) {
            const Term& name = *terms.at(arg.inputs[0]);
            if (name.op == "constant")
                return symbol(name);
        }
        return {};
    }

    void
    dtype(ValueType& type, std::size_t position = std::string_view::npos) const {
        if (const Term* arg = get("dtype", position)) {
            if (arg->op == "dtype" && arg->inputs.size() == 1 && arg->inputs[0] == call.inputs[0])
                return;
            const auto name = symbol(*arg);
            if (name != "None")
                type.dtype = name.starts_with("torch.") ? element_name(name) : "";
        }
    }

    void
    device(RefinedType& out, std::size_t position = std::string_view::npos) const {
        if (const Term* arg = get("device", position)) {
            if (arg->op == "device" && arg->inputs.size() == 1 && arg->inputs[0] == call.inputs[0])
                return;
            const auto name = symbol(*arg);
            if (name != "None") {
                out.type.device = name.find_first_of("0123456789") == 0 ? "" : name;
                out.cuda.reset();
            }
        }
    }
};

void
memory_format(RefinedType& out, const RefinedType& x, const Options& options) {
    const bool contiguous = options.call.op == "contiguous";
    const Term* arg = options.get("memory_format", contiguous ? 1 : std::string_view::npos);
    const auto format = arg          ? options.symbol(*arg)
                        : contiguous ? "torch.contiguous_format"
                                     : "torch.preserve_format";
    // preserve_format may densify a stepped slice. Only positive
    // contiguity survives both the no-copy and the copying path.
    if (format == "torch.contiguous_format"
        || (format == "torch.preserve_format" && x.contiguous == true)) {
        out.type.layout = "contiguous";
        out.contiguous = true;
    } else if (format == "torch.channels_last" || format == "torch.channels_last_3d") {
        out.type.layout = format.substr(6);
    } else {
        out.type.layout =
            format == "torch.preserve_format" && x.type.layout == "strided" ? "strided" : "";
    }
}

void
convert(RefinedType& out, Inputs inputs, const Options& options) {
    const auto& op = options.call.op;
    if (op == "cpu" || op == "cuda") {
        out.type.device = op;
        if (op == "cuda") {
            if (const auto* device = options.get("device", 1)) {
                const auto name = options.symbol(*device);
                if (name.starts_with("cuda:"))
                    out.type.device = name;
                else if (attr(device->attributes, "kind") == "int")
                    out.type.device += ":" + std::string(name);
            }
        }
    } else if (op == "to" || op == "type_as") {
        const auto other = option_slot(inputs.size(), options.call.attributes, 1, "other");
        const Term* first = options.get("other", 1);
        const auto name = first ? options.symbol(*first) : std::string_view{};
        if (other
            && inputs[*other]
            && (op == "type_as" || inputs[*other]->tensor == true || options.get("other"))) {
            const auto& y = *inputs[*other];
            out.type.dtype = y.type.dtype;
            out.type.device = y.type.device;
            out.cuda = y.cuda;
        } else if (first && (name.starts_with("torch.") || first->op == "dtype")) {
            // Tensor.to(dtype, non_blocking, copy), not (device, dtype).
            options.dtype(out.type, 1);
        } else {
            // For an unknown positional overload, even the first argument
            // could be another tensor. Explicit keywords constrain one axis.
            if (first && name.empty() && first->op != "device" && first->target != "torch.device")
                out.type.dtype.clear();
            options.device(out, 1);
            options.dtype(out.type, 2);
        }
    } else {
        out.type.dtype = element_name(op);
    }
}

void
same_shape(RefinedType& out, const RefinedType& x) {
    out.tensor = true;
    out.type.shape = x.type.shape;
    out.rank = x.rank;
    out.axes = x.axes;
    out.type.dtype = x.type.dtype;
    out.type.device = x.type.device;
    out.cuda = x.cuda;
}

bool
integer(std::string_view dtype) {
    return dtype == "bool" || dtype.starts_with("int") || dtype.starts_with("uint");
}

void
operator_facts(
    RefinedType& out,
    const Term& term,
    Inputs inputs,
    const Terms& terms,
    const Member* member
) {
    const auto& x = *inputs.front();
    const std::string_view op = term.op;
    const bool cast = one_of(
        op,
        {"to",
         "type_as",
         "cuda",
         "cpu",
         "half",
         "float",
         "bfloat16",
         "double",
         "long",
         "int",
         "bool"}
    );
    const bool like = op.ends_with("_like");
    if (cast || preserves_extents(op) || op == "isfinite" || op == "logical_not") {
        same_shape(out, x);
        const Options options{term, terms};
        if (cast)
            convert(out, inputs, options);
        if (like) {
            options.device(out);
            options.dtype(out.type);
        }
        if (cast || like || op == "contiguous" || op == "clone")
            memory_format(out, x, options);
        if (op == "detach") {
            out.type.layout = x.type.layout;
            out.contiguous = x.contiguous;
        }
        if (op == "isfinite" || op == "logical_not")
            out.type.dtype = "bool";
        if (op == "softmax" || op == "log_softmax")
            options.dtype(out.type, term.target.starts_with("torch.nn.functional.") ? 3 : 2);
        if (integer(out.type.dtype)
            && one_of(
                op,
                {"sin",
                 "cos",
                 "tan",
                 "tanh",
                 "sqrt",
                 "rsqrt",
                 "log",
                 "log1p",
                 "log2",
                 "log10",
                 "reciprocal",
                 "exp",
                 "exp2",
                 "expm1",
                 "sigmoid",
                 "erf"}
            ))
            out.type.dtype.clear(); // Depends on torch.get_default_dtype().
        if (op == "abs" && x.type.dtype.starts_with("complex"))
            out.type.dtype = x.type.dtype == "complex128"  ? "fp64"
                             : x.type.dtype == "complex64" ? "fp32"
                                                           : "fp16";
    } else if (
        one_of(
            op,
            {"sum",
             "mean",
             "prod",
             "amax",
             "amin",
             "reshape",
             "view",
             "flatten",
             "unsqueeze",
             "squeeze",
             "expand",
             "t",
             "transpose",
             "permute"}
        )
    ) {
        out.tensor = true;
        out.type.device = x.type.device;
        out.cuda = x.cuda;
        out.type.dtype = x.type.dtype;
        if (op == "sum" || op == "prod" || op == "mean") {
            if (op != "mean" && integer(x.type.dtype))
                out.type.dtype = "int64";
            Options{term, terms}.dtype(out.type);
        }
        if (one_of(op, {"t", "transpose", "permute"})
            || (op == "view" && term.attributes.contains("name")))
            out.rank = x.rank;
        else if (
            x.contiguous == true
            && one_of(op, {"reshape", "view", "flatten", "unsqueeze", "squeeze"})
        )
            out.type.layout = "contiguous";
        if (op == "view" && one_of(attr(term.attributes, "name"), {"real", "imag"})) {
            out.type.shape = x.type.shape;
            if (x.type.dtype.starts_with("complex"))
                out.type.dtype = x.type.dtype == "complex128"  ? "fp64"
                                 : x.type.dtype == "complex64" ? "fp32"
                                                               : "fp16";
        }
    } else if (
        op == "call_module"
        && member
        && member->target.starts_with("torch.nn.")
        && preserves_extents(member->target)
    ) {
        same_shape(out, x);
        if (member->target == "torch.nn.Identity") {
            out.contiguous = x.contiguous;
            out.type.layout = x.type.layout;
        }
        if (integer(out.type.dtype)
            && one_of(member->target, {"torch.nn.Sigmoid", "torch.nn.Tanh"}))
            out.type.dtype.clear();
    } else if (
        op == "linear" || (op == "call_module" && member && member->target == "torch.nn.Linear")
    ) {
        out.tensor = true;
        out.rank = x.rank;
        if (out.type.device.empty())
            out.type.device = x.type.device;
        out.cuda = x.cuda;
        if (out.type.dtype.empty())
            out.type.dtype = x.type.dtype;
        if (!out.type.shape) {
            // Linear replaces only the trailing axis; batch and token
            // extents remain useful even before the input rank is known.
            for (const auto& [index, extent] : x.axes)
                if (index < -1)
                    out.axes[index] = extent;
            if (member && member->attributes.contains("out_features"))
                out.axes[-1] = member->attributes.at("out_features");
            else if (
                inputs.size() > 1
                && inputs[1]
                && inputs[1]->type.shape
                && inputs[1]->type.shape->size() == 2
            )
                out.axes[-1] = inputs[1]->type.shape->front();
        }
    } else if (op == "call_module" && member && member->target == "torch.nn.Embedding") {
        out.tensor = true;
        if (!out.type.shape && member->attributes.contains("embedding_dim"))
            out.axes[-1] = member->attributes.at("embedding_dim");
        if (out.type.dtype.empty())
            out.type.dtype = element_name(member->type.dtype);
        if (out.type.device.empty())
            out.type.device = member->type.device;
    } else if (
        one_of(op, {"mm", "bmm", "matmul", "addmm", "baddbmm", "scaled_dot_product_attention"})
    ) {
        out.tensor = true;
        const auto index = op == "scaled_dot_product_attention"
                               ? option_slot(inputs.size(), term.attributes, 0, "query")
                               : std::optional<std::size_t>{0};
        if (index && inputs[*index]) {
            const auto& query = *inputs[*index];
            if (out.type.device.empty())
                out.type.device = query.type.device;
            if (out.type.dtype.empty())
                out.type.dtype = query.type.dtype;
            out.cuda = query.cuda;
        }
        if (op == "mm" || op == "addmm" || term.target == "torch.mm")
            out.rank = 2;
        if (op == "bmm" || op == "baddbmm" || term.target == "torch.bmm")
            out.rank = 3;
    } else if (op == "div" && integer(out.type.dtype)) {
        out.type.dtype.clear();
    }
}

} // namespace

RefinedType
transfer(
    const Term& term,
    const TensorFacts& result,
    Inputs operands,
    const Terms& terms,
    const Member* member
) {
    RefinedType out{.type = result.type};
    if (term.op == "parameter" || term.op == "buffer") {
        out.tensor = true;
    } else if (term.op == "constant") {
        out.tensor = false;
        out.none = attr(term.attributes, "kind") == "NoneType";
    } else if (
        !operands.empty()
        && operands.front()
        && !term.attributes.contains("starred")
        && !result.scalar
        && !result.dimensions
        && term.effect != Effect::Write
    ) {
        operator_facts(out, term, operands, terms, member);
    }

    // Workload bindings replace argument declarations. A Python annotation
    // alone is not evidence that an isinstance branch is always taken.
    const ValueType& declared = term.op == "argument" ? result.type : term.type;
    if (declared.shape)
        out.type.shape = declared.shape;
    if (!declared.dtype.empty())
        out.type.dtype = element_name(declared.dtype);
    if (!declared.device.empty())
        out.type.device = declared.device;
    if (!declared.layout.empty()) {
        out.type.layout = declared.layout;
        out.contiguous.reset();
    }
    if (out.type.shape) {
        out.rank = out.type.shape->size();
        out.axes.clear();
    }
    if (out.type.layout == "contiguous")
        out.contiguous = true;
    const std::string_view backend =
        std::string_view(out.type.device).substr(0, out.type.device.find(':'));
    if (one_of(backend, {"cuda", "cpu", "mps", "xpu", "hpu", "meta", "xla"}))
        out.cuda = backend == "cuda";
    if (out.rank || !out.type.dtype.empty() || !out.type.device.empty() || !out.type.layout.empty())
        out.tensor = true;
    if (result.scalar
        || result.dimensions
        || (term.op != "argument" && attr(term.attributes, "value_kind") == "scalar")
        || one_of(
            term.op,
            {"tuple",
             "list",
             "shape",
             "size",
             "ndim",
             "dim",
             "dtype",
             "device",
             "device_type",
             "layout",
             "is_cuda",
             "is_tensor",
             "is_contiguous"}
        ))
        out.tensor = false;
    if (out.tensor.has_value() && !out.none)
        out.none = false;
    return out;
}

} // namespace proofline::semantics::refinement
