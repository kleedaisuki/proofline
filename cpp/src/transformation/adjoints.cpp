#include "proofline/transformation/primals.hpp"

#include <algorithm>
#include <functional>
#include <initializer_list>
#include <numeric>
#include <string_view>

namespace proofline::transformation {
namespace {
bool
matches(std::string_view value, std::initializer_list<std::string_view> names) {
    return std::find(names.begin(), names.end(), value) != names.end();
}

bool
linear_input(const PrimalOperation& op) {
    return op.kind == "fft"
           || op.name.find("fft") != std::string::npos
           || matches(
               op.name,
               {"upsample_bilinear2d",
                "upsample_nearest2d",
                "upsample_bicubic2d",
                "upsample_linear1d",
                "upsample_trilinear3d",
                "interpolate",
                "avg_pool2d",
                "avg_pool1d",
                "adaptive_avg_pool2d",
                "add",
                "sub",
                "rsub",
                "neg",
                "sum",
                "mean",
                "cat",
                "stack",
                "flip",
                "roll",
                "repeat",
                "repeat_interleave",
                "constant_pad_nd",
                "reflection_pad1d",
                "reflection_pad2d",
                "reflection_pad3d",
                "replication_pad1d",
                "replication_pad2d",
                "replication_pad3d",
                "clone",
                "contiguous",
                "to",
                "_to_copy",
                "type_as"}
           );
}

bool
product(const PrimalOperation& op) {
    return op.kind == "gemm"
           || matches(op.name, {"linear", "addmm", "baddbmm", "mm", "bmm", "matmul"});
}

bool
convolution(const PrimalOperation& op) {
    return op.kind == "conv" || op.name.find("conv") != std::string::npos;
}
} // namespace

bool
requires_input_for_dw(const PrimalOperation& op) {
    if (!op.parameter_grad || linear_input(op))
        return false;
    if (product(op)) {
        // Old captures lack weight_grad: a bias-only reduction is cheaper than
        // a full weight product at nontrivial contraction widths.
        return op.weight_grad.value_or(
            op.parameter_work > 0 && (op.inner < 2 || op.parameter_work >= 1.5 * op.products)
        );
    }
    if (convolution(op))
        return op.weight_grad.value_or(op.parameter_work > 0);
    return true;
}

bool
requires_parameter_for_dw(const PrimalOperation& op) {
    return op.name == "pow"
           || (op.parameter_grad
               && matches(
                   op.name,
                   {"exp",
                    "exp2",
                    "sin",
                    "cos",
                    "tan",
                    "tanh",
                    "sigmoid",
                    "gelu",
                    "silu",
                    "div",
                    "true_divide"}
               ));
}

bool
recomputable(const PrimalOperation& op) {
    if (op.inplace || op.host_sync || op.impure || (op.custom && !op.allow_replay))
        return false;
    if (op.kind == "scatter_atomic" || op.kind == "linalg_decomp")
        return false;
    for (const std::string_view token : {"dropout", "bernoulli", "rand"})
        if (op.name.find(token) != std::string::npos)
            return false;
    return !op.batch_training || op.name.find("batch_norm") == std::string::npos;
}

AdjointRequirements
adjoint_requirements(const PrimalOperation& op, bool dx, bool dw, bool materialized) {
    AdjointRequirements req;
    if (!dx && !dw)
        return req;
    const auto& operands = op.operands;
    const auto n = operands.size();
    const auto& name = op.name;
    const auto wants = [&](std::size_t i) {
        if (i >= n)
            return true;
        const auto& operand = operands[i];
        return operand.carries_grad
               && ((dx && dw) || (dx ? !operand.parameter && !operand.buffer : operand.parameter));
    };
    const auto save = [&](std::size_t i) {
        if (i >= n || operands[i].parameter)
            return;
        auto& target = operands[i].buffer ? req.buffers : req.activations;
        if (target.empty() || target.back() != i)
            target.push_back(i);
    };
    const auto count = op.tensor_inputs ? op.tensor_inputs : n;

    if (name == "native_dropout" || name == "_fused_dropout") {
        if (op.dropout_mask) {
            const PrimalShape& shape = op.auxiliary_shape.empty() ? op.output : op.auxiliary_shape;
            double size = op.auxiliary_bytes;
            if (size <= 0 && !shape.empty())
                size = std::accumulate(shape.begin(), shape.end(), 1., std::multiplies<>{});
            req.extra = AuxiliarySave{
                "t" + std::to_string(op.id) + "_mask",
                shape,
                size,
                "mandatory boolean dropout mask for exact backward replay"
            };
        }
    } else if (name == "native_batch_norm") {
        if (op.batch_training) {
            save(0);
            PrimalShape shape = op.auxiliary_shape;
            double size = op.auxiliary_bytes;
            if (size <= 0) {
                shape = {op.output.size() > 1 ? op.output[1] : 1};
                size = 8. * shape.front();
            }
            req.extra = AuxiliarySave{
                "t" + std::to_string(op.id) + "_bn_stats",
                std::move(shape),
                size,
                "mandatory training BatchNorm saved (mean, invstd) stats"
            };
        } else if (dw && op.batch_weight_grad.value_or(true))
            save(0);
    } else if (matches(name, {"index_select", "gather", "take", "embedding"})) {
        for (std::size_t i = 0; i < n; ++i)
            if (!operands[i].differentiable)
                save(i);
        if (req.activations.empty() && req.buffers.empty())
            save(1);
    } else if (linear_input(op)) {
        return req;
    } else if (name == "where")
        save(0);
    else if (name == "masked_fill" || name == "masked_fill_")
        save(1);
    else if (name == "div" || name == "true_divide") {
        if (count <= 1) {
            if (op.scalar_numerator && wants(0))
                save(0);
        } else if (op.constant_operand != 1) {
            if (op.constant_operand == 0) {
                if (wants(1))
                    save(1);
            } else {
                if (wants(1))
                    save(0);
                if (wants(0) || wants(1))
                    save(1);
            }
        }
    } else if (name == "mul") {
        if (count >= 2 && !op.constant_operand) {
            if (wants(1))
                save(0);
            if (wants(0))
                save(1);
        }
    } else if (name == "pow") {
        if (count <= 1) {
            if (!op.trivial_power && wants(0))
                save(0);
        } else if (wants(0) || wants(1)) {
            save(0);
            save(1);
        }
    } else if (product(op)) {
        if (name == "linear") {
            if (dw && requires_input_for_dw(op))
                save(0);
        } else if (n >= 2) {
            if (wants(n - 1))
                save(n - 2);
            if (wants(n - 2))
                save(n - 1);
        }
    } else if (convolution(op)) {
        if (dw && requires_input_for_dw(op))
            save(0);
    } else if (
        dx
        && !dw
        && materialized
        && matches(
            name,
            {"sigmoid", "tanh", "relu", "softmax", "_softmax", "_safe_softmax", "_log_softmax"}
        )
    ) {
        req.output = true;
    } else {
        for (const std::string_view token :
             {"layer_norm", "group_norm", "rms_norm", "batch_norm", "instance_norm"})
            if (name.find(token) != std::string::npos) {
                save(0);
                return req;
            }
        for (std::size_t i = 0; i < n; ++i)
            save(i);
    }
    return req;
}

} // namespace proofline::transformation
