#include "proofline/semantics/tensor_facts.hpp"
#include "proofline/semantics/dimension.hpp"
#include "refinement_strides.hpp"
#include "refinement_transfer.hpp"

#include <algorithm>
#include <charconv>
#include <limits>
#include <string_view>

namespace proofline::semantics {
namespace {
using Inputs = std::span<const TensorFacts>;
using Dims = std::span<const std::string>;

std::string
attr(const Attributes& attrs, std::string_view key, std::string fallback = {}) {
    const auto it = attrs.find(key);
    return it == attrs.end() ? std::move(fallback) : it->second;
}

template <class T>
std::optional<T>
number(std::string_view text) {
    if (text.empty())
        return {};
    T value{};
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
    if (error == std::errc{} && end == text.data() + text.size())
        return value;
    return {};
}

std::string
factor(const std::string& value) {
    return value.find_first_of(" +-*/%") == std::string::npos ? value : "(" + value + ")";
}

// Fold constants in the integer domain. Retain the product itself if its
// coefficient exceeds the host word size; the equation is still meaningful.
std::string
product(Dims dims, std::uint64_t coefficient = 1) {
    std::string symbols;
    for (const std::string& dim : dims) {
        const auto size = number<std::uint64_t>(dim);
        if (size && *size == 0)
            return "0";
        if (size && coefficient <= std::numeric_limits<std::uint64_t>::max() / *size)
            coefficient *= *size;
        else {
            if (!symbols.empty())
                symbols += "*";
            symbols += factor(dim);
        }
    }
    if (symbols.empty())
        return std::to_string(coefficient);
    return coefficient == 1 ? symbols : std::to_string(coefficient) + "*" + symbols;
}

std::optional<std::size_t>
axis(std::size_t rank, std::string_view s) {
    auto index = number<std::int64_t>(s);
    if (!index)
        return {};
    if (*index < 0)
        *index += static_cast<std::int64_t>(rank);
    if (*index < 0 || static_cast<std::size_t>(*index) >= rank)
        return {};
    return static_cast<std::size_t>(*index);
}

void
require_equal(TensorFacts& facts, const std::string& a, const std::string& b) {
    if (a != b)
        facts.constraints.push_back(a + " == " + b);
}

Shape
broadcast(TensorFacts& facts, Dims a, Dims b) {
    Shape result(std::max(a.size(), b.size()));
    for (std::size_t i = 1; i <= result.size(); ++i) {
        const std::string x = i > a.size() ? "1" : a[a.size() - i];
        const std::string y = i > b.size() ? "1" : b[b.size() - i];
        std::string& dim = result[result.size() - i];
        if (x == y || y == "1")
            dim = x;
        else if (x == "1")
            dim = y;
        else {
            facts.constraints.push_back("broadcastable(" + x + ", " + y + ")");
            dim = "broadcast(" + x + ", " + y + ")";
        }
    }
    return result;
}

void
matmul(TensorFacts& result, Dims a, Dims b, std::string_view op) {
    const bool linear = op == "linear";
    const bool batched = op == "bmm" || op == "baddbmm";
    if (batched && (a.size() != 3 || b.size() != 3))
        return;
    if ((op == "mm" || op == "addmm") && (a.size() != 2 || b.size() != 2))
        return;
    if (a.empty() || b.empty() || (linear && b.size() != 2))
        return;
    const auto k = a.back();
    require_equal(result, k, linear || b.size() == 1 ? b.back() : b[b.size() - 2]);
    // Vector operands contribute a unit row/column for the contraction
    // but that dimension disappears from the observable result.
    Shape out;
    if (batched) {
        require_equal(result, a.front(), b.front());
        out.push_back(a.front());
    } else {
        out = broadcast(
            result,
            a.first(a.size() > 2 ? a.size() - 2 : 0),
            b.first(b.size() > 2 ? b.size() - 2 : 0)
        );
    }
    if (a.size() >= 2)
        out.push_back(a[a.size() - 2]);
    if (b.size() >= 2)
        out.push_back(linear ? b[0] : b.back());
    result.type.shape = out;
    out.push_back(k);
    result.flops = product(out, 2);
}

void
attention(TensorFacts& result, Dims q, Dims k, Dims v, bool grouped) {
    if (q.size() < 2 || k.size() < 2 || v.size() < 2)
        return;
    require_equal(result, q.back(), k.back());
    require_equal(result, k[k.size() - 2], v[v.size() - 2]);
    const std::size_t suffix = grouped ? 3 : 2;
    if (std::min({q.size(), k.size(), v.size()}) < suffix)
        return;
    Shape batch = broadcast(result, q.first(q.size() - suffix), k.first(k.size() - suffix));
    Shape out = broadcast(result, batch, v.first(v.size() - suffix));
    if (grouped) {
        const auto& heads = q[q.size() - 3];
        const auto& kv = k[k.size() - 3];
        require_equal(result, kv, v[v.size() - 3]);
        require_equal(result, simplify_dimension(factor(heads) + "%" + factor(kv)), "0");
        out.push_back(heads);
    }
    out.push_back(q[q.size() - 2]);
    out.push_back(v.back());
    result.type.shape = out;
    // Dense QK^T and P V only; a causal or sparse implementation may
    // realize a different amount of work. Normalization is separate.
    out.back() = k[k.size() - 2];
    if (q.back() == v.back()) {
        out.push_back(q.back());
        result.flops = product(out, 4);
    } else {
        out.push_back(q.back());
        result.flops = product(out, 2);
        out.back() = v.back();
        result.flops += " + " + product(out, 2);
    }
}

std::optional<Shape>
dimensions(Inputs args) {
    if (args.size() == 1 && args[0].dimensions)
        return args[0].dimensions;
    Shape dims;
    for (const auto& arg : args) {
        if (!arg.scalar)
            return {};
        dims.push_back(*arg.scalar);
    }
    return dims;
}

void
reshape(TensorFacts& result, Dims shape, Shape target) {
    auto inferred = std::find(target.begin(), target.end(), "-1");
    if (inferred != target.end()) {
        *inferred = "1";
        const std::string known = product(target);
        const std::string total = product(shape);
        const auto numerator = number<std::uint64_t>(total);
        const auto denominator = number<std::uint64_t>(known);
        if (known == "0" || std::find(target.begin(), target.end(), "-1") != target.end())
            return;
        if (numerator && denominator && *numerator % *denominator == 0) {
            *inferred = std::to_string(*numerator / *denominator);
        } else {
            *inferred = known == "1" ? total : factor(total) + "//" + factor(known);
            result.constraints.push_back(known + " > 0");
        }
    }
    require_equal(result, product(shape), product(target));
    result.type.shape = std::move(target);
}

void
permute(TensorFacts& result, Dims shape, const Shape& order) {
    if (order.size() != shape.size())
        return;
    Shape out;
    std::vector<bool> used(shape.size());
    for (const auto& dim : order) {
        const auto i = axis(shape.size(), dim);
        if (!i || used[*i])
            return;
        used[*i] = true;
        out.push_back(shape[*i]);
    }
    result.type.shape = std::move(out);
    result.type.layout = "strided";
}

const TensorFacts*
slot(Inputs args, const Attributes& attrs, std::size_t position, std::string_view key) {
    const auto index = refinement::option_slot(args.size(), attrs, position, key);
    return index ? &args[*index] : nullptr;
}

// A model spec supplies attributes directly. A trace preserves the same
// metadata under trace.* and records tensor operands only. In particular,
// an omitted trace axis is unknown, not Python's reduce-all default.
const std::string*
metadata(const Attributes& attrs, std::string_view key) {
    auto it = attrs.find(key);
    if (it == attrs.end() && attrs.contains("trace.input_parents"))
        it = attrs.find("trace." + std::string(key));
    return it == attrs.end() ? nullptr : &it->second;
}

std::string
option(
    Inputs args,
    const Attributes& attrs,
    std::size_t position,
    std::string_view key,
    std::string fallback = {}
) {
    if (const auto* value = slot(args, attrs, position, key))
        return value->scalar.value_or("");
    if (const auto* value = metadata(attrs, key))
        return *value;
    return fallback;
}

// The exchange adapter retains list/tuple spellings, including "(1,)".
// Only decode flat dimensional data. Unknown expressions remain opaque.
std::optional<Shape>
dimension_list(std::string_view value) {
    if (value.empty())
        return {};
    if (value == "None")
        return Shape{};
    if (value.front() != '(' && value.front() != '[')
        return Shape{std::string(value)};
    if (value.back() != ')' && value.back() != ']')
        return {};
    value.remove_prefix(1);
    value.remove_suffix(1);
    Shape result;
    while (!value.empty()) {
        const auto sep = value.find(',');
        const auto item = value.substr(0, sep);
        const auto start = item.find_first_not_of(" \t");
        if (start == item.npos)
            return {};
        const auto end = item.find_last_not_of(" \t");
        result.emplace_back(item.substr(start, end - start + 1));
        if (sep == value.npos)
            break;
        value.remove_prefix(sep + 1);
    }
    return result;
}

void
reduction(TensorFacts& result, Dims shape, Inputs args, const Attributes& attrs) {
    const bool trace = attrs.contains("trace.input_parents");
    std::optional<Shape> dims;
    if (const auto* arg = slot(args, attrs, 0, "dim"))
        dims = dimensions({arg, 1});
    else if (const auto* dim = metadata(attrs, "dim"))
        dims = dimension_list(*dim);
    else if (const auto* axes = metadata(attrs, "reduce_dims"))
        dims = dimension_list(*axes);
    else if (!trace)
        dims = Shape{};
    if (!dims)
        return;

    // The existing ATen tracer saves reduce_dims and the observed shape,
    // but usually omits keepdim. Only a rank-preserving reduction keeps axes.
    bool keep = trace && result.type.shape && result.type.shape->size() == shape.size();
    const auto setting = option(args, attrs, 1, "keepdim", keep ? "True" : "False");
    keep = setting == "True" || setting == "true" || setting == "1";
    if (!keep && setting != "False" && setting != "false" && setting != "0")
        return;
    std::vector<bool> reduced(shape.size(), dims->empty());
    for (const std::string& dim : *dims) {
        const auto i = axis(shape.size(), dim);
        if (!i || reduced[*i])
            return;
        reduced[*i] = true;
    }
    Shape out;
    for (std::size_t i = 0; i < shape.size(); ++i) {
        if (!reduced[i])
            out.push_back(shape[i]);
        else if (keep)
            out.emplace_back("1");
    }
    result.type.shape = std::move(out);
}

std::optional<Shape>
spatial(std::string text, std::size_t rank) {
    if (text.empty())
        return {};
    if (text.front() != '(' && text.front() != '[')
        return Shape(rank, text);
    auto result = dimension_list(text);
    if (!result || result->size() != rank)
        return {};
    for (auto& dim : *result)
        dim = simplify_dimension(dim);
    return result;
}

// Pooling and convolution use the same sliding-window geometry. In ceil
// mode the last candidate is discarded when it starts in right padding;
// ceildiv(input + left_padding, stride) is that upper bound (ATen Pool.h).
std::string
window(
    const std::string& extent,
    const std::string& kernel,
    const std::string& stride,
    const std::string& padding,
    const std::string& dilation,
    bool ceil
) {
    if (stride == "1"
        && dilation == "1"
        && simplify_dimension("2*" + factor(padding) + "+1") == kernel)
        return extent;
    const auto span =
        factor(extent) + "+2*" + factor(padding) + "-" + factor(dilation) + "*(" + kernel + "-1)-1";
    if (!ceil)
        return simplify_dimension("(" + span + ")//" + factor(stride) + "+1");
    return simplify_dimension(
        "min(ceildiv("
        + span
        + ", "
        + stride
        + ")+1, ceildiv("
        + factor(extent)
        + "+"
        + factor(padding)
        + ", "
        + stride
        + "))"
    );
}

void
convolution(
    TensorFacts& facts,
    Dims x,
    const Attributes& config,
    std::size_t rank,
    bool transposed
) {
    const auto kernel = spatial(attr(config, "kernel_size"), rank);
    const auto stride = spatial(attr(config, "stride", "1"), rank);
    const auto dilation = spatial(attr(config, "dilation", "1"), rank);
    std::string mode = attr(config, "padding", "0");
    if (mode == "'valid'" || mode == R"("valid")")
        mode = "0";
    const bool same = mode == "'same'" || mode == R"("same")";
    const auto padding = spatial(mode, rank);
    const auto extra = spatial(attr(config, "output_padding", "0"), rank);
    const auto channels = attr(config, "out_channels");
    if ((x.size() != rank + 1 && x.size() != rank + 2)
        || channels.empty()
        || !kernel
        || !stride
        || !dilation
        || !padding
        || !extra)
        return;
    Shape out(x.begin(), x.end());
    const std::size_t c = x.size() - rank - 1;
    require_equal(facts, x[c], attr(config, "in_channels", x[c]));
    out[c] = channels;
    for (std::size_t i = 0; i < rank && !same; ++i) {
        const std::size_t j = c + 1 + i;
        if (transposed)
            out[j] = simplify_dimension(
                "("
                + x[j]
                + "-1)*"
                + factor((*stride)[i])
                + "-2*"
                + factor((*padding)[i])
                + "+"
                + factor((*dilation)[i])
                + "*("
                + (*kernel)[i]
                + "-1)+"
                + factor((*extra)[i])
                + "+1"
            );
        else
            out[j] = window(x[j], (*kernel)[i], (*stride)[i], (*padding)[i], (*dilation)[i], false);
    }
    facts.type.shape = out;
    const auto groups = attr(config, "groups", "1");
    if (groups != "1") {
        require_equal(facts, simplify_dimension(factor(x[c]) + "%" + factor(groups)), "0");
        require_equal(facts, simplify_dimension(factor(channels) + "%" + factor(groups)), "0");
    }
    // A transposed convolution scatters a kernel from each input point.
    if (transposed)
        out.assign(x.begin(), x.end());
    const auto& reduction = transposed ? channels : x[c];
    out.push_back(
        groups == "1" ? reduction : simplify_dimension(factor(reduction) + "//" + factor(groups))
    );
    out.insert(out.end(), kernel->begin(), kernel->end());
    facts.flops = product(out, 2);
}

void
pool(
    TensorFacts& facts,
    Dims x,
    const Attributes& attrs,
    Inputs args,
    std::size_t rank,
    bool adaptive,
    bool maximum,
    bool module
) {
    if (x.size() != rank + 1 && x.size() != rank + 2)
        return;
    const auto read = [&](std::size_t pos,
                          std::string_view key,
                          std::string fallback = {}) -> std::optional<Shape> {
        if (const auto* input = slot(args, attrs, pos, key); input && input->dimensions)
            return input->dimensions->size() == rank ? input->dimensions : std::nullopt;
        return spatial(option(args, attrs, pos, key, std::move(fallback)), rank);
    };
    const auto off = x.size() - rank;
    Shape out(x.begin(), x.end());
    if (maximum
        && option(
               args,
               attrs,
               adaptive ? 1
               : module ? 4
                        : 5,
               "return_indices",
               "False"
           ) != "False")
        return;
    if (adaptive) {
        const auto size = read(0, "output_size");
        if (!size)
            return;
        for (std::size_t i = 0; i < rank; ++i)
            if ((*size)[i] != "None")
                out[off + i] = (*size)[i];
    } else {
        const auto kernel = read(0, "kernel_size");
        const auto stride = read(1, "stride", "None");
        const auto padding = read(2, "padding", "0");
        const auto dilation =
            maximum ? read(3, "dilation", "1") : std::optional<Shape>{Shape(rank, "1")};
        const auto ceil = option(args, attrs, maximum ? (module ? 5 : 4) : 3, "ceil_mode", "False");
        if (!kernel || !stride || !padding || !dilation || (ceil != "True" && ceil != "False"))
            return;
        for (std::size_t i = 0; i < rank; ++i)
            out[off + i] = window(
                x[off + i],
                (*kernel)[i],
                (*stride)[i] == "None" ? (*kernel)[i] : (*stride)[i],
                (*padding)[i],
                (*dilation)[i],
                ceil == "True"
            );
    }
    facts.type.shape = std::move(out);
}

void
flatten(TensorFacts& result, Dims shape, const std::string& first, const std::string& last) {
    const auto i = axis(shape.size(), first);
    const auto j = axis(shape.size(), last);
    if (shape.empty())
        result.type.shape = Shape{"1"};
    else if (i && j && *i <= *j) {
        Shape out(shape.begin(), shape.begin() + *i);
        out.push_back(product(shape.subspan(*i, *j - *i + 1)));
        out.insert(out.end(), shape.begin() + *j + 1, shape.end());
        result.type.shape = std::move(out);
    }
}

bool
matches(std::string_view value, std::initializer_list<std::string_view> names) {
    return std::find(names.begin(), names.end(), value) != names.end();
}

void
pixel_shuffle(TensorFacts& result, const ValueType& input, const std::string& scale, bool inverse) {
    if (!input.shape || input.shape->size() < 3 || scale.empty())
        return;
    const auto value = number<std::int64_t>(scale);
    if (!value || *value <= 0) {
        result.constraints.push_back(factor(scale) + " > 0");
        if (value)
            return;
    }
    // Both operations permute the same elements across the final C,H,W axes.
    // PyTorch's CPU unshuffle returns a clone before resizing empty inputs.
    Shape out = *input.shape;
    result.flops = "0";
    if (scale != "1"
        && !(inverse && input.device == "cpu" && std::ranges::find(out, "0") != out.end())) {
        const auto square = simplify_dimension(factor(scale) + "**2");
        for (std::size_t i = out.size() - 3; i < out.size(); ++i) {
            const bool channel = i == out.size() - 3;
            const auto& ratio = channel ? square : scale;
            if (channel != inverse) {
                const auto divisor = factor(ratio);
                require_equal(result, simplify_dimension(factor(out[i]) + "%" + divisor), "0");
                out[i] = simplify_dimension(factor(out[i]) + "//" + divisor);
            } else {
                out[i] = product(Shape{ratio, out[i]});
            }
        }
    }
    result.type.shape = std::move(out);
}

void
module(TensorFacts& result, const Member& member, const ValueType& input) {
    const Shape& shape = *input.shape;
    std::string_view name = member.target;
    if (!name.starts_with("torch.nn."))
        return;
    name.remove_prefix(9);
    const Attributes& attrs = member.attributes;
    if (name == "Linear" && attrs.contains("out_features") && !shape.empty()) {
        const Shape weights{attrs.at("out_features"), attr(attrs, "in_features", shape.back())};
        matmul(result, shape, weights, "linear");
    } else if (
        matches(
            name,
            {"Conv1d", "Conv2d", "Conv3d", "ConvTranspose1d", "ConvTranspose2d", "ConvTranspose3d"}
        )
    ) {
        convolution(
            result,
            shape,
            attrs,
            static_cast<std::size_t>(name[name.size() - 2] - '0'),
            name.starts_with("ConvTranspose")
        );
    } else if (name == "Flatten") {
        flatten(result, shape, attr(attrs, "start_dim", "1"), attr(attrs, "end_dim", "-1"));
    } else if (name == "PixelShuffle" || name == "PixelUnshuffle") {
        const bool inverse = name == "PixelUnshuffle";
        pixel_shuffle(
            result,
            input,
            attr(attrs, inverse ? "downscale_factor" : "upscale_factor"),
            inverse
        );
    } else if (name.ends_with("Pool1d") || name.ends_with("Pool2d") || name.ends_with("Pool3d")) {
        const auto kind = name.substr(0, name.size() - 2);
        if (matches(kind, {"AvgPool", "AdaptiveAvgPool", "MaxPool", "AdaptiveMaxPool"}))
            pool(
                result,
                shape,
                attrs,
                {},
                static_cast<std::size_t>(name[name.size() - 2] - '0'),
                name.starts_with("Adaptive"),
                name.contains("Max"),
                true
            );
    } else if (name == "Embedding" && attrs.contains("embedding_dim")) {
        result.type.shape = Shape(shape.begin(), shape.end());
        result.type.shape->push_back(attrs.at("embedding_dim"));
        result.type.dtype = member.type.dtype;
    } else if (refinement::preserves_extents(member.target)) {
        result.type.shape = Shape(shape.begin(), shape.end());
        if (name == "Identity")
            result.flops = "0";
    }
}

std::optional<std::string>
scalar_arithmetic(std::string_view op, const std::string& a, const std::string& b) {
    std::string_view symbol;
    if (op == "add")
        symbol = "+";
    else if (op == "sub")
        symbol = "-";
    else if (op == "mul")
        symbol = "*";
    else if (op == "floor_divide" || op == "floordiv")
        symbol = "//";
    else if (op == "mod")
        symbol = "%";
    else
        return {};
    return simplify_dimension(factor(a) + std::string(symbol) + factor(b));
}

std::optional<std::string>
scalar_comparison(std::string_view op, std::string_view a, std::string_view b) {
    const auto lhs = number<std::int64_t>(a), rhs = number<std::int64_t>(b);
    if (!lhs || !rhs || !matches(op, {"eq", "ne", "lt", "le", "gt", "ge"}))
        return {};
    const bool match = op == "eq"   ? *lhs == *rhs
                       : op == "ne" ? *lhs != *rhs
                       : op == "lt" ? *lhs < *rhs
                       : op == "le" ? *lhs <= *rhs
                       : op == "gt" ? *lhs > *rhs
                                    : *lhs >= *rhs;
    return match ? "1" : "0";
}

void
binary(TensorFacts& result, const std::string& op, const TensorFacts& a, const TensorFacts& b) {
    if (op == "add" && a.dimensions && b.dimensions) {
        result.dimensions = a.dimensions;
        result.dimensions
            ->insert(result.dimensions->end(), b.dimensions->begin(), b.dimensions->end());
        return;
    }
    if (a.scalar && b.scalar) {
        result.scalar = scalar_arithmetic(op, *a.scalar, *b.scalar);
        if (!result.scalar)
            result.scalar = scalar_comparison(op, *a.scalar, *b.scalar);
        return;
    }
    if (a.type.shape && b.type.shape) {
        result.type.shape = broadcast(result, *a.type.shape, *b.type.shape);
        if (a.type.dtype != b.type.dtype)
            result.type.dtype.clear();
    } else if (a.type.shape && b.scalar)
        result.type.shape = a.type.shape;
    else if (a.scalar && b.type.shape) {
        result.type = b.type;
        result.type.layout.clear();
    }
    if (result.type.shape && matches(op, {"mul", "add", "sub", "div"}))
        result.flops = product(*result.type.shape);
}

// A dimension map zips shape vectors and broadcasts scalar operands over
// their axes. Predicates compare ordinal values, not the tensor data; an
// unresolved comparison leaves the projection open until the next link.
std::optional<std::string>
axis_operation(std::string_view op, std::span<const std::string* const> values) {
    const auto& a = *values.front();
    const auto number_at = [&](std::size_t i) { return number<std::int64_t>(*values[i]); };
    if (op == "where" && values.size() == 3) {
        if (const auto test = number_at(0))
            return *values[*test ? 1 : 2];
        return {};
    }
    if (op == "and" || op == "or") {
        for (std::size_t i = 0; i < values.size(); ++i) {
            const auto v = number_at(i);
            if (!v)
                return {};
            if ((*v != 0) == (op == "or"))
                return *values[i];
        }
        return *values.back();
    }
    if (op == "in" || op == "not_in") {
        if (!number_at(0))
            return {};
        for (std::size_t i = 1; i < values.size(); ++i) {
            if (!number_at(i))
                return {};
            if (a == *values[i])
                return op == "in" ? "1" : "0";
        }
        return op == "in" ? "0" : "1";
    }
    if (op == "neg")
        return simplify_dimension("-" + factor(a));
    if (op == "not" && number_at(0))
        return *number_at(0) ? "0" : "1";
    if (values.size() != 2)
        return {};
    const auto& b = *values[1];
    if (op == "collect")
        return b;
    if (auto result = scalar_arithmetic(op, a, b))
        return result;
    return scalar_comparison(op, a, b);
}

TensorFacts
map_axes(const Term& term, Inputs inputs) {
    TensorFacts result;
    if (inputs.empty())
        return result;
    if (term.op == "shape_rank" || term.op == "shape_indices") {
        if (!inputs.front().dimensions)
            return result;
        const auto rank = inputs.front().dimensions->size();
        if (term.op == "shape_rank") {
            result.scalar = std::to_string(rank);
            return result;
        }
        std::string start = "0";
        if (attr(term.attributes, "bound") == "range") {
            // Only index-aligned ranges can read the entire source shape:
            // range(rank), range(0,rank), or range(-rank,0).
            if (inputs.size() < 2 || !inputs.back().scalar)
                return {};
            if (inputs.size() > 2)
                start = inputs[1].scalar.value_or("");
            const auto& stop = *inputs.back().scalar;
            if (!(start == "0" && stop == std::to_string(rank))
                && !(start == "-" + std::to_string(rank) && stop == "0"))
                return {};
        } else if (inputs.size() > 1) {
            if (!inputs[1].scalar)
                return {};
            start = *inputs[1].scalar;
        }
        result.dimensions.emplace();
        for (std::size_t i = 0; i < rank; ++i)
            result.dimensions->push_back(
                start == "0" ? std::to_string(i)
                             : simplify_dimension(factor(start) + "+" + std::to_string(i))
            );
        return result;
    }
    std::optional<std::size_t> rank;
    for (const auto& input : inputs) {
        if (input.dimensions) {
            if (rank && *rank != input.dimensions->size())
                return {};
            rank = input.dimensions->size();
        } else if (!input.scalar)
            return {};
    }
    const std::string op = attr(term.attributes, "operation");
    std::vector<const std::string*> values(inputs.size());
    if (rank)
        result.dimensions.emplace();
    for (std::size_t i = 0; i < rank.value_or(1); ++i) {
        for (std::size_t j = 0; j < inputs.size(); ++j)
            values[j] = inputs[j].dimensions ? &(*inputs[j].dimensions)[i] : &*inputs[j].scalar;
        auto value = axis_operation(op, values);
        if (!value)
            return {};
        if (rank)
            result.dimensions->push_back(std::move(*value));
        else
            result.scalar = std::move(value);
    }
    return result;
}

TensorFacts
derive(const Term& term, Inputs operands, const Member* member) {
    TensorFacts result;
    result.type = term.type;
    const std::string& op = term.op;
    const auto& attrs = term.attributes;
    if (op == "argument")
        return result;
    if (op == "shape_map" || op == "shape_indices" || op == "shape_rank")
        return map_axes(term, operands);
    if (op == "parameter" || op == "member" || op == "buffer") {
        if (member && member->type.shape)
            result.type = member->type;
        if (member && !result.type.shape && member->attributes.contains("value"))
            result.scalar = member->attributes.at("value");
        return result;
    }
    if (op == "constant") {
        const auto kind = attr(attrs, "kind");
        if (attrs.contains("value") && matches(kind, {"int", "float", "bool", ""}))
            result.scalar = attrs.at("value");
        return result;
    }
    if (op == "tuple" || op == "list") {
        result.dimensions = dimensions(operands);
        return result;
    }
    if (op == "shape_sequence" && operands.size() == 1) {
        result.dimensions = operands.front().dimensions;
        return result;
    }
    if (op == "loop_arg" && operands.size() == 2) {
        result.type = operands.back().type;
        return result;
    }
    if (op == "phi" || op == "loop_result") {
        if (op == "phi" && operands.size() == 3 && operands.front().scalar) {
            const auto& test = *operands.front().scalar;
            if (matches(test, {"1", "0", "True", "False"})) {
                const auto& value = operands[test == "1" || test == "True" ? 1 : 2];
                return {.type = value.type, .dimensions = value.dimensions, .scalar = value.scalar};
            }
        }
        if (operands.size() == 3 && operands[1].type == operands[2].type)
            result.type = operands[1].type;
        return result;
    }
    if (operands.empty()
        || attrs.contains("starred")
        || attr(attrs, "keywords").find("**") != std::string::npos)
        return result;
    if (op == "scaled_dot_product_attention") {
        const auto* q = slot(operands, attrs, 0, "query");
        const auto* k = slot(operands, attrs, 1, "key");
        const auto* v = slot(operands, attrs, 2, "value");
        const auto grouped = option(operands, attrs, 7, "enable_gqa", "False");
        if (q
            && k
            && v
            && q->type.shape
            && k->type.shape
            && v->type.shape
            && (grouped == "True" || grouped == "False")) {
            attention(result, *q->type.shape, *k->type.shape, *v->type.shape, grouped == "True");
            result.type.dtype = q->type.dtype;
            result.type.device = q->type.device;
        }
        return result;
    }
    if (op == "addmm" || op == "baddbmm") {
        const auto* left = slot(operands, attrs, 1, op == "addmm" ? "mat1" : "batch1");
        const auto* right = slot(operands, attrs, 2, op == "addmm" ? "mat2" : "batch2");
        if (left && right && left->type.shape && right->type.shape) {
            matmul(result, *left->type.shape, *right->type.shape, op);
            result.type.dtype = left->type.dtype;
            result.type.device = left->type.device;
            const auto* bias = slot(operands, attrs, 0, "input");
            if (bias && bias->type.shape && result.type.shape) {
                // Bias may expand into the product, never vice versa.
                const auto& output = *result.type.shape;
                const auto combined = broadcast(result, *bias->type.shape, output);
                if (combined.size() > output.size())
                    require_equal(
                        result,
                        std::to_string(combined.size()),
                        std::to_string(output.size())
                    );
                else
                    for (std::size_t i = 0; i < output.size(); ++i)
                        require_equal(result, combined[i], output[i]);
            }
        }
        return result;
    }
    const TensorFacts& x = operands[0];
    const Inputs args = operands.subspan(1);
    if (term.target == "torch.eye" && x.scalar) {
        const auto m = option(operands, attrs, 1, "m", *x.scalar);
        if (!m.empty())
            result.type.shape = Shape{*x.scalar, m};
        return result;
    }
    if (op == "neg" && x.scalar)
        result.scalar = simplify_dimension("-" + factor(*x.scalar));
    if (op == "getitem" && x.dimensions) {
        const auto i = axis(
            x.dimensions->size(),
            attr(attrs, "index", args.empty() ? "" : args[0].scalar.value_or(""))
        );
        if (i)
            result.scalar = (*x.dimensions)[*i];
    }
    const bool comparison =
        matches(op, {"lt", "le", "gt", "ge", "eq", "ne", "logical_and", "logical_or"});
    if (!args.empty()
        && (comparison
            || matches(
                op,
                {"add",
                 "sub",
                 "mul",
                 "div",
                 "floor_divide",
                 "floordiv",
                 "mod",
                 "pow",
                 "minimum",
                 "maximum"}
            ))) {
        result.type.dtype = x.type.dtype;
        result.type.device = x.type.device;
        binary(result, op, x, args[0]);
        if (comparison && result.type.shape)
            result.type.dtype = "bool";
        return result;
    }
    if (!x.type.shape && (op == "reshape" || op == "view") && !args.empty()) {
        // The producer may be opaque, but view(b, t, -1) still determines
        // rank and two extents. A downstream Linear can constrain the last
        // axis without guessing how many elements the producer returned.
        auto dims = dimensions(args);
        if (dims && std::ranges::count(*dims, "-1") <= 1) {
            for (std::size_t i = 0; i < dims->size(); ++i)
                if ((*dims)[i] == "-1")
                    (*dims)[i] = "view" + std::to_string(term.id) + "_axis" + std::to_string(i);
            result.type.shape = std::move(dims);
            result.type.dtype = x.type.dtype;
            result.type.device = x.type.device;
        }
        return result;
    }
    if (!x.type.shape)
        return result;
    const Shape& shape = *x.type.shape;
    if (op == "shape" || op == "size") {
        if (args.empty())
            result.dimensions = shape;
        else if (const auto i = axis(shape.size(), args[0].scalar.value_or("")))
            result.scalar = shape[*i];
        return result;
    }
    if (op == "dim" || op == "ndim")
        result.scalar = std::to_string(shape.size());
    if (op == "numel")
        result.scalar = product(shape);

    if (term.target == "torch.diag"
        && shape.size() == 1
        && option(args, attrs, 0, "diagonal", "0") == "0") {
        result.type.shape = Shape{shape.front(), shape.front()};
    } else if (
        term.target == "torch.nn.Parameter" || term.target == "torch.nn.parameter.Parameter"
    ) {
        result.type = x.type;
    } else if (op == "call_method" && attr(attrs, "member") == "inverse" && shape.size() >= 2) {
        require_equal(result, shape[shape.size() - 2], shape.back());
        result.type.shape = shape;
    } else if (matches(op, {"float", "half", "bfloat16", "double", "bool", "int", "long"})) {
        result.type.shape = shape;
        result.type.dtype = element_name(op);
    } else if (op == "type_as" && !args.empty()) {
        result.type.shape = shape;
        result.type.dtype = args[0].type.dtype;
        result.type.device = args[0].type.device;
        return result;
    } else if (matches(op, {"isfinite", "logical_not"})) {
        result.type.shape = shape;
        result.type.dtype = "bool";
    } else if (op == "call_module" && member) {
        module(result, *member, x.type);
    } else if (
        matches(op, {"matmul", "linear", "mm", "bmm"}) && !args.empty() && args[0].type.shape
    ) {
        matmul(result, shape, *args[0].type.shape, op);
        if (x.type.dtype.empty())
            result.type.dtype = args[0].type.dtype;
        if (x.type.device.empty())
            result.type.device = args[0].type.device;
    } else if (matches(op, {"sum", "mean", "amax", "amin", "prod"})) {
        reduction(result, shape, args, attrs);
    } else if ((op == "view" && attrs.contains("name")) || op == "t") {
        const auto name = attr(attrs, "name", "T");
        if (name == "T") {
            result.type.shape = Shape(shape.rbegin(), shape.rend());
            result.type.layout = "strided";
        } else if (name == "mT" && shape.size() >= 2) {
            result.type.shape = shape;
            std::swap(result.type.shape->back(), (*result.type.shape)[shape.size() - 2]);
            result.type.layout = "strided";
        }
    } else if (op == "flatten") {
        if (attrs.contains("trace.input_parents")
            && !metadata(attrs, "start_dim")
            && !metadata(attrs, "end_dim"))
            return result;
        flatten(
            result,
            shape,
            option(args, attrs, 0, "start_dim", "0"),
            option(args, attrs, 1, "end_dim", "-1")
        );
    } else if (matches(op, {"adaptive_avg_pool2d", "avg_pool2d", "max_pool2d"})) {
        pool(
            result,
            shape,
            attrs,
            args,
            2,
            op.starts_with("adaptive_"),
            op.starts_with("max_"),
            false
        );
    } else if (matches(op, {"reshape", "view", "permute"})) {
        std::optional<Shape> dims;
        if (!args.empty())
            dims = dimensions(args);
        else if (const auto* shape_arg = metadata(attrs, op == "permute" ? "dims" : "shape"))
            dims = dimension_list(*shape_arg);
        else if (const auto* size = metadata(attrs, "size"); op == "view" && size)
            dims = dimension_list(*size);
        if (dims) {
            if (op == "permute")
                permute(result, shape, *dims);
            else
                reshape(result, shape, *dims);
        }
    } else if (op == "expand") {
        auto dims = dimensions(args);
        if (dims && dims->size() >= shape.size()) {
            const auto offset = dims->size() - shape.size();
            for (std::size_t i = 0; i < dims->size(); ++i) {
                if ((*dims)[i] == "-1") {
                    if (i < offset)
                        return result;
                    (*dims)[i] = shape[i - offset];
                } else if (i >= offset && shape[i - offset] != "1")
                    require_equal(result, shape[i - offset], (*dims)[i]);
            }
            result.type.shape = std::move(dims);
            result.type.layout = "strided";
        }
    } else if (op == "transpose") {
        const auto a = axis(shape.size(), option(args, attrs, 0, "dim0"));
        const auto b = axis(shape.size(), option(args, attrs, 1, "dim1"));
        if (a && b) {
            result.type.shape = shape;
            std::swap((*result.type.shape)[*a], (*result.type.shape)[*b]);
            result.type.layout = "strided";
        }
    } else if (
        op == "getitem"
        && !shape.empty()
        && (attrs.contains("index") || (!args.empty() && args[0].scalar))
    ) {
        result.type.shape = Shape(shape.begin() + 1, shape.end());
        result.type.layout = "strided";
    } else if (op == "squeeze") {
        if (const auto order = refinement::squeezed_axes(shape, args)) {
            result.type.shape.emplace();
            for (const auto i : *order)
                result.type.shape->push_back(shape[i]);
        }
    } else if (op == "unsqueeze") {
        if (const auto i = axis(shape.size() + 1, option(args, attrs, 0, "dim"))) {
            result.type.shape = shape;
            result.type.shape->insert(result.type.shape->begin() + *i, "1");
        }
    } else if (refinement::preserves_extents(op)) {
        result.type.shape = shape;
        if (op == "contiguous")
            result.type.layout = "contiguous";
        if (op == "square" || op == "neg")
            result.flops = product(shape);
    }
    // A linked local call already has its return type. Never infer facts for
    // an opaque call from the first input just because it has a known rank.
    if (result.type.shape && !term.type.shape) {
        if (result.type.dtype.empty() && (!member || member->target != "torch.nn.Embedding"))
            result.type.dtype = x.type.dtype;
        if (result.type.device.empty())
            result.type.device = x.type.device;
    }
    return result;
}

} // namespace

// Python evaluates keyword arguments in source order. Resolve slots locally
// without reordering the semantic term's input occurrences.
std::optional<std::size_t>
refinement::option_slot(
    std::size_t size,
    const Attributes& attrs,
    std::size_t position,
    std::string_view key
) {
    std::string_view names;
    if (const auto it = attrs.find("keywords"); it != attrs.end())
        names = it->second;
    const std::size_t count = names.empty() ? 0 : 1 + std::count(names.begin(), names.end(), ',');
    if (count > size)
        return {};
    if (position < size - count)
        return position;
    for (std::size_t i = size - count; i < size; ++i) {
        const auto sep = names.find(',');
        if (names.substr(0, sep) == key)
            return i;
        if (sep == names.npos)
            break;
        names.remove_prefix(sep + 1);
    }
    return {};
}

bool
refinement::preserves_extents(std::string_view op) {
    if (op.starts_with("torch.nn."))
        return matches(
            op.substr(9),
            {"LayerNorm",
             "RMSNorm",
             "BatchNorm1d",
             "BatchNorm2d",
             "BatchNorm3d",
             "GroupNorm",
             "ReLU",
             "ReLU6",
             "Hardswish",
             "Hardsigmoid",
             "LeakyReLU",
             "GELU",
             "SiLU",
             "Identity",
             "Dropout",
             "Softmax",
             "Tanh",
             "Sigmoid"}
        );
    return matches(
        op,
        {"contiguous",
         "detach",
         "clone",
         "abs",
         "relu",
         "relu6",
         "hardswish",
         "hardsigmoid",
         "leaky_relu",
         "gelu",
         "silu",
         "sigmoid",
         "exp",
         "tanh",
         "log",
         "softmax",
         "log_softmax",
         "rsqrt",
         "sqrt",
         "square",
         "neg",
         "dropout",
         "rms_norm",
         "layer_norm",
         "batch_norm",
         "group_norm",
         "ones_like",
         "zeros_like",
         "full_like",
         "rand_like",
         "randn_like",
         "mish",
         "softplus",
         "sin",
         "cos",
         "tan",
         "erf",
         "log1p",
         "log2",
         "log10",
         "expm1",
         "exp2",
         "reciprocal",
         "tril",
         "triu"}
    );
}

TensorFacts
infer_tensor(const Term& term, Inputs operands, const Member* member) {
    TensorFacts result = derive(term, operands, member);
    // A trace or spec may carry a more precise type than the operator rule.
    // Keep that observation, and expose any required symbolic equalities.
    const ValueType& declared = term.type;
    if (declared.shape && result.type.shape != declared.shape) {
        if (result.type.shape) {
            const auto& derived = *result.type.shape;
            if (declared.shape->size() != derived.size())
                require_equal(
                    result,
                    std::to_string(declared.shape->size()),
                    std::to_string(derived.size())
                );
            else
                for (std::size_t i = 0; i < derived.size(); ++i)
                    require_equal(result, declared.shape->at(i), derived[i]);
        }
        result.type.shape = declared.shape;
    }
    if (!declared.dtype.empty())
        result.type.dtype = declared.dtype;
    if (!declared.device.empty())
        result.type.device = declared.device;
    if (!declared.layout.empty())
        result.type.layout = declared.layout;
    return result;
}
} // namespace proofline::semantics
