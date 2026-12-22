#include "proofline/transformation/replay.hpp"
#include <array>

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <type_traits>

namespace proofline::bindings {
namespace py = pybind11;

namespace {
using namespace proofline::transformation;
using Id = PrimalId;
using Shape = PrimalShape;

template <class T>
T
field(const py::dict& attrs, const char* key, T fallback = {}) {
    const py::str name(key);
    if (!attrs.contains(name))
        return fallback;
    const auto value = attrs[name];
    if (value.is_none())
        return fallback;
    // Some flags carry their provenance as a payload (e.g. gqa_expand_clone).
    if constexpr (std::is_same_v<T, bool>)
        return py::bool_(value);
    else
        return value.cast<T>();
}

template <class T>
T
at(const std::vector<T>& values, std::size_t i, T fallback = {}) {
    return i < values.size() ? values[i] : fallback;
}

PrimalOperation
operation(py::handle node) {
    PrimalOperation op;
    op.id = node.attr("id").cast<Id>();
    op.name = node.attr("name").attr("lower")().cast<std::string>();
    op.display_name = node.attr("name").cast<std::string>();
    op.kind = node.attr("kind").cast<std::string>();
    op.parameter_grad = node.attr("requires_grad_param").cast<bool>();
    op.parameter_work = node.attr("W_bwd_dw").cast<double>();
    op.fft = op.kind == "fft" || op.name.find("fft") != std::string::npos;
    const auto attrs = node.attr("attrs").cast<py::dict>();
    op.weight_grad = field<std::optional<bool>>(attrs, "weight_requires_grad");
    if (op.kind == "gemm"
        || op.name == "linear"
        || op.name == "matmul"
        || op.name.ends_with("mm")) {
        const auto dim = [&](const char* key) {
            const auto x = field<Id>(attrs, key, 1);
            return x ? x : Id{1};
        };
        op.inner = dim("k");
        op.products = double(dim("batch")) * dim("m") * dim("n") * op.inner;
    }
    op.inplace = field<bool>(attrs, "is_inplace");
    op.host_sync = field<bool>(attrs, "is_host_sync");
    op.custom = field<bool>(attrs, "is_custom_op");
    op.allow_replay = field<bool>(attrs, "recomputable");
    op.batch_training = field<bool>(attrs, "bn_training", true);
    return op;
}

void
operands(PrimalOperation& op, py::handle node) {
    const auto attrs = node.attr("attrs").cast<py::dict>();
    op.output = field<Shape>(attrs, "out_shape");
    const auto parents = field<std::vector<std::optional<Id>>>(attrs, "input_parents");
    const auto roots = field<std::vector<std::optional<Id>>>(attrs, "operand_root_ids");
    const auto parameters = field<std::vector<bool>>(attrs, "operand_is_param");
    const auto buffers = field<std::vector<bool>>(attrs, "operand_is_buffer");
    const auto diff = field<std::vector<bool>>(attrs, "operand_is_diff_dtype");
    const auto grad = field<std::vector<bool>>(attrs, "operand_carries_grad");
    const auto shapes = field<std::vector<Shape>>(attrs, "in_shapes");
    const auto bytes = field<std::vector<double>>(attrs, "operand_bytes");
    for (std::size_t i = 0; i < parents.size(); ++i)
        op.operands.push_back(
            {parents[i],
             at(roots, i),
             at(parameters, i),
             at(buffers, i),
             at(diff, i, true),
             at(grad, i, true),
             at(shapes, i),
             at(bytes, i)}
        );
    op.tensor_inputs = field<std::size_t>(attrs, "n_tensor_inputs");
    op.constant_operand = field<std::optional<int>>(attrs, "const_tensor_pos");
    op.scalar_numerator = field<int>(attrs, "pos_scalar_idx", -1) == 0;
    if (op.name == "pow") {
        const auto scalars = field<py::object>(attrs, "scalar_args");
        if (scalars && py::len(scalars) > 0) {
            const py::object exponent = scalars[py::int_(0)];
            op.trivial_power = exponent.equal(py::int_(0)) || exponent.equal(py::int_(1));
        }
    }
    if (op.name == "native_batch_norm") {
        op.batch_weight_grad = field<std::optional<bool>>(attrs, "bn_weight_requires_grad");
        op.running_mean_bytes = field<double>(attrs, "bn_running_mean_bytes");
        op.running_variance_bytes = field<double>(attrs, "bn_running_var_bytes");
        op.running_shape = field<Shape>(attrs, "bn_running_shape");
        op.auxiliary_shape = field<Shape>(attrs, "bn_stats_shape");
        op.auxiliary_bytes = field<double>(attrs, "bn_save_stats_bytes");
    } else if (op.name == "native_dropout" || op.name == "_fused_dropout") {
        op.dropout_mask =
            field<double>(attrs, "dropout_p") > 0 && field<bool>(attrs, "dropout_train", true);
        op.auxiliary_shape = field<Shape>(attrs, "dropout_mask_shape");
        op.auxiliary_bytes = field<double>(attrs, "dropout_mask_bytes");
    }
}

using External = std::tuple<std::string, std::optional<Id>, bool, Shape, double, std::string>;
using Operation = std::tuple<
    py::object,
    std::optional<std::size_t>,
    bool,
    bool,
    bool,
    bool,
    bool,
    std::vector<External>
>;
using Kernel = std::tuple<
    std::string,
    std::string,
    double,
    std::vector<Id>,
    std::vector<Id>,
    std::string,
    std::string,
    std::string,
    py::dict,
    bool
>;

std::pair<std::vector<PrimalOperation>, std::vector<PrimalKernel>>
prepare(const std::vector<Operation>& rows, const std::vector<Kernel>& kernels) {
    std::vector<PrimalOperation> ops;
    ops.reserve(rows.size());
    for (const auto& [node, owner, external, invariant, dx, dw, impure, inputs] : rows) {
        auto& op = ops.emplace_back(operation(node));
        operands(op, node);
        const auto attrs = node.attr("attrs").cast<py::dict>();
        op.work = node.attr("W_fwd").cast<double>();
        op.parents = node.attr("parents").cast<std::vector<Id>>();
        op.output_bytes = field<double>(attrs, "out_bytes");
        op.primary_bytes = field<double>(attrs, "primary_out_bytes", op.output_bytes);
        op.producer = owner;
        op.externalized = external;
        op.invariant = invariant;
        op.triangular = field<bool>(attrs, "is_triangular_mask");
        op.expansion = field<bool>(attrs, "gqa_expand_clone");
        op.depthwise = field<bool>(attrs, "is_depthwise");
        op.need_dx = dx;
        op.need_dw = dw;
        op.impure = impure;
        for (const auto& [id, root, buffer, shape, bytes, label] : inputs)
            op.external.push_back({id, root, buffer, shape, bytes, label});
        const auto parameters = field<py::object>(attrs, "param_root_bytes");
        if (parameters && py::isinstance<py::dict>(parameters) && py::len(parameters) > 0) {
            for (const auto& pair : parameters.cast<py::dict>())
                op.parameters.emplace_back(
                    py::int_(py::reinterpret_borrow<py::object>(pair.first)).cast<Id>(),
                    pair.second.cast<double>()
                );
        } else
            op.fallback_parameters = field<double>(attrs, "param_bytes");
    }
    std::vector<PrimalKernel> groups;
    groups.reserve(kernels.size());
    for (const auto& [id, kind, work, members, live, dx, dw, prep, meta, lse] : kernels) {
        auto& k = groups.emplace_back(id, kind, work, members, live, dx, dw, prep, std::nullopt);
        if (kind == "flash_attention") {
            const auto heads = field<Id>(meta, "b_heads");
            k.attention = AttentionPrimals{
                field<Id>(meta, "anchor_id", members.empty() ? 0 : members.front()),
                field<Id>(meta, "batch", 1),
                field<Id>(meta, "h_q", heads),
                heads,
                field<Id>(meta, "n_q"),
                field<Id>(meta, "n_kv"),
                field<Id>(meta, "d_v"),
                field<Shape>(meta, "out_shape"),
                field<double>(meta, "dropout_p") > 0,
                lse,
                field<std::string>(meta, "source") == "native_sdpa",
                field<bool>(meta, "is_causal")
            };
        }
    }
    return {std::move(ops), std::move(groups)};
}
} // namespace

void
bind_primals(py::module_& m) {
    using namespace py::literals;
    py::class_<ProducerProfile>(m, "ProducerProfile")
        .def_readonly("kernel", &ProducerProfile::kernel)
        .def_readonly("backend", &ProducerProfile::backend)
        .def_readonly("mandatory", &ProducerProfile::mandatory)
        .def_readonly("cheap", &ProducerProfile::cheap)
        .def_readonly("work", &ProducerProfile::work)
        .def_readonly("rate", &ProducerProfile::rate);
    py::class_<PrimalCandidate>(m, "PrimalCandidate")
        .def_readonly("tensor_id", &PrimalCandidate::tensor_id)
        .def_readonly("producer_kernel", &PrimalCandidate::producer_kernel)
        .def_readonly("consumer_bwd_kernels", &PrimalCandidate::consumer_bwd_kernels)
        .def_readonly("shape", &PrimalCandidate::shape)
        .def_readonly("bytes", &PrimalCandidate::bytes)
        .def_readonly("is_mandatory", &PrimalCandidate::is_mandatory)
        .def_readonly("is_cheap", &PrimalCandidate::is_cheap)
        .def_readonly("producer_backend", &PrimalCandidate::producer_backend)
        .def_readonly("recompute_w", &PrimalCandidate::recompute_w)
        .def_readonly("recompute_f", &PrimalCandidate::recompute_f)
        .def_readonly("decision_fixed", &PrimalCandidate::decision_fixed)
        .def_readonly("score_matrix_bytes", &PrimalCandidate::score_matrix_bytes)
        .def_readonly("is_internal", &PrimalCandidate::is_internal)
        .def_readonly("owner_fk_idx", &PrimalCandidate::owner_fk_idx)
        .def_readonly("dag_pid", &PrimalCandidate::dag_pid)
        .def_readonly("custom_reason", &PrimalCandidate::custom_reason);
    py::class_<PrimalPlan>(m, "PrimalPlan")
        .def_readonly("candidates", &PrimalPlan::candidates)
        .def_readonly("producers", &PrimalPlan::producers)
        .def_property_readonly(
            "reads",
            [](const PrimalPlan& p) {
                py::list rows;
                for (const auto& r : p.reads)
                    rows.append(py::make_tuple(r.consumer, r.label, r.shape, r.bytes));
                return rows;
            }
        )
        .def_property_readonly("writes", [](const PrimalPlan& p) {
            py::list rows;
            for (const auto& w : p.writes)
                rows.append(py::make_tuple(w.kernel, w.label, w.shape, w.bytes));
            return rows;
        });
    m.def(
        "collect",
        [](const std::vector<Operation>& rows,
           const std::vector<Kernel>& kernels,
           double width,
           double alu,
           double tensor) {
            auto [ops, groups] = prepare(rows, kernels);
            py::gil_scoped_release release;
            return collect_primals(std::move(ops), groups, {width, alu, tensor});
        }
    );
    m.def("recomputable", [](py::handle node, bool impure) {
        auto op = operation(node);
        op.impure = impure;
        return recomputable(op);
    });
    m.def("needs_input", [](py::handle node) { return requires_input_for_dw(operation(node)); });
    m.def("needs_parameter", [](py::handle node) {
        return requires_parameter_for_dw(operation(node));
    });
    m.def("requirements", [](py::handle node, bool dx, bool dw, bool materialized) {
        auto op = operation(node);
        operands(op, node);
        const auto r = adjoint_requirements(op, dx, dw, materialized);
        py::set saved, buffers;
        for (const auto i : r.activations)
            saved.add(py::int_(i));
        for (const auto i : r.buffers)
            buffers.add(py::int_(i));
        py::list extra;
        if (r.extra) {
            const auto& aux = *r.extra;
            extra.append(
                py::make_tuple(aux.tensor_id, py::tuple(py::cast(aux.shape)), aux.bytes, aux.reason)
            );
        }
        return py::dict(
            "save_operand_indices"_a = saved,
            "buffer_primal_indices"_a = buffers,
            "use_output_primal"_a = r.output,
            "extra_mandatory_saves"_a = extra
        );
    });
}

// Registered on replay after the two prerequisite plan types. This sits
// beside prepare() so both entry points share a single host-to-domain import.
void
bind_activations(py::module_& m) {
    py::class_<ActivationPlan>(m, "ActivationPlan")
        .def_readonly("primals", &ActivationPlan::primals)
        .def_readonly("retention", &ActivationPlan::retention)
        .def_readonly("replay", &ActivationPlan::replay);
    m.def(
        "plan_activations",
        [](const std::vector<Operation>& rows,
           const std::vector<Kernel>& kernels,
           const std::vector<std::array<double, 4>>& charges,
           const RetentionBudget& budget,
           double launch_seconds,
           std::size_t register_limit,
           double cached_traffic) {
            auto [ops, groups] = prepare(rows, kernels);
            py::gil_scoped_release release;
            std::vector<ForwardCharge> costs;
            costs.reserve(charges.size());
            for (const auto& charge : charges)
                costs.emplace_back(charge[0], charge[1], charge[2], charge[3]);
            return plan_activations(
                std::move(ops),
                groups,
                costs,
                budget,
                launch_seconds,
                register_limit,
                cached_traffic
            );
        }
    );
}
} // namespace proofline::bindings
