#include "proofline/semantics/python/operators.hpp"

#include <unordered_set>

namespace proofline::semantics::python {
namespace {
using Names = std::unordered_set<std::string_view>;

std::optional<std::size_t>
inplace_slot(std::string_view name) {
    if (name == "relu"
        || name == "relu6"
        || name == "silu"
        || name == "mish"
        || name == "hardswish"
        || name == "hardsigmoid")
        return 1;
    if (name == "leaky_relu")
        return 2;
    if (name == "rrelu" || name.find("dropout") != name.npos)
        return 3;
    return std::nullopt;
}
} // namespace

std::optional<Operator>
torch_operator(std::string_view target, bool method) {
    if (!method && target == "torch.is_tensor")
        return Operator{"is_tensor"};
    constexpr std::string_view functional = "torch.nn.functional.";
    const bool is_functional = target.starts_with(functional);
    if (!method) {
        if (is_functional)
            target.remove_prefix(functional.size());
        else if (target.starts_with("torch."))
            target.remove_prefix(6);
        else
            return std::nullopt;
    }

    // Keep semantic categories aligned with proofline/semantics/fx.py. A view is
    // a possible alias, including operations such as contiguous and to which
    // return the receiver for some inputs. Unknown operations remain opaque.
    static const Names views{
        "t",
        "transpose",
        "permute",
        "moveaxis",
        "movedim",
        "swapaxes",
        "swapdims",
        "view",
        "view_as",
        "reshape",
        "reshape_as",
        "flatten",
        "unflatten",
        "squeeze",
        "unsqueeze",
        "detach",
        "split",
        "split_with_sizes",
        "chunk",
        "unbind",
        "expand",
        "expand_as",
        "narrow",
        "select",
        "as_strided",
        "diagonal",
        "unfold",
        "contiguous",
        "to",
        "type_as",
        "float",
        "double",
        "half",
        "bfloat16",
        "long",
        "int",
        "bool",
        "real",
        "imag",
        "conj",
        "resolve_conj",
        "resolve_neg",
        "view_as_real",
        "view_as_complex",
        "cpu",
        "cuda",
        "type"
    };
    static const Names arithmetic{
        "abs",
        "add",
        "addmm",
        "addcmul",
        "addcdiv",
        "sub",
        "mul",
        "div",
        "true_divide",
        "floor_divide",
        "neg",
        "clamp",
        "clamp_min",
        "clamp_max",
        "clip",
        "pow",
        "square",
        "sqrt",
        "rsqrt",
        "reciprocal",
        "sin",
        "cos",
        "tan",
        "tanh",
        "sigmoid",
        "exp",
        "exp2",
        "expm1",
        "log",
        "log1p",
        "log2",
        "log10",
        "erf",
        "relu",
        "relu6",
        "leaky_relu",
        "gelu",
        "silu",
        "mish",
        "hardswish",
        "hardsigmoid",
        "softplus",
        "softmax",
        "log_softmax",
        "maximum",
        "minimum",
        "where",
        "masked_fill",
        "logical_not",
        "logical_and",
        "logical_or",
        "eq",
        "ne",
        "lt",
        "le",
        "gt",
        "ge",
        "isfinite",
        "matmul",
        "bmm",
        "mm",
        "baddbmm",
        "mv",
        "linear",
        "conv1d",
        "conv2d",
        "conv3d",
        "conv_transpose1d",
        "conv_transpose2d",
        "conv_transpose3d",
        "einsum",
        "layer_norm",
        "group_norm",
        "rms_norm",
        "sum",
        "mean",
        "amax",
        "amin",
        "max",
        "min",
        "std",
        "prod",
        "var",
        "var_mean",
        "norm",
        "zeros",
        "zeros_like",
        "ones",
        "ones_like",
        "full",
        "full_like",
        "new_ones",
        "new_zeros",
        "arange",
        "tril",
        "triu",
        "clone",
        "cat",
        "stack",
        "repeat",
        "repeat_interleave",
        "index_select",
        "gather",
        "size",
        "dim",
        "numel",
        "stride",
        "is_contiguous",
        "pad",
        "interpolate",
        "adaptive_avg_pool2d",
        "max_pool2d",
        "avg_pool2d",
        "normalize",
        "cumsum"
    };
    static const Names stochastic{
        "rand",
        "rand_like",
        "randn",
        "randn_like",
        "randint",
        "randint_like",
        "randperm",
        "normal",
        "bernoulli",
        "multinomial",
        "poisson",
        "rrelu",
        "dropout",
        "dropout1d",
        "dropout2d",
        "dropout3d",
        "alpha_dropout",
        "feature_alpha_dropout"
    };

    Operator op{std::string(target)};
    if (is_functional)
        op.inplace_slot = inplace_slot(target);
    if (views.contains(target))
        op.view = true;
    else if (target.ends_with('_') && !target.ends_with("__"))
        op.effect = Effect::Write;
    else if (stochastic.contains(target))
        op.effect = Effect::Random;
    else if (
        target == "item" || target == "tolist" || target == "numpy" || target == "cuda.synchronize"
    )
        op.effect = Effect::Host;
    else if (target == "scaled_dot_product_attention")
        op.effect = Effect::Random; // refined from dropout_p at the call site
    else if (target == "batch_norm" || target == "embedding")
        op.effect = Effect::State;
    else if (target == "mm" || target == "bmm")
        op.name = "matmul";
    else if (!arithmetic.contains(target))
        return std::nullopt;
    return op;
}
} // namespace proofline::semantics::python
