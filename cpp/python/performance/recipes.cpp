#include "proofline/performance/recipes.hpp"
#include "proofline/performance/ordering.hpp"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace proofline::bindings {
namespace py = pybind11;

namespace {
using namespace proofline::performance;

TiledIO
tiled_io(py::handle source) {
    if (py::isinstance<Formula>(source))
        return source.cast<Formula>();
    std::vector<Formula> dims = source.cast<std::vector<Formula>>();
    if (dims.size() == 4)
        return GemmShape{dims[0], dims[1], dims[2], dims[3]};
    if (dims.size() == 5)
        return AttentionShape{dims[0], dims[1], dims[2], dims[3], dims[4]};
    throw py::value_error("expected a GEMM or attention shape");
}

RecipeStage
stage(
    std::string kind,
    std::vector<std::size_t> after,
    Formula repeat,
    Formula work,
    Formula traffic,
    py::handle tiled,
    const py::dict& fields
) {
    const auto get = [&](const char* name) -> std::optional<Formula> {
        if (fields.contains(name))
            return fields[name].cast<Formula>();
        return std::nullopt;
    };
    return {
        std::move(kind),
        std::move(after),
        std::move(repeat),
        std::move(work),
        std::move(traffic),
        tiled_io(tiled),
        get("W_bwd_dx"),
        get("W_bwd_dw"),
        get("Q_bwd_store"),
        get("Q_bwd_remat"),
        get("Q_hk_bwd"),
        get("act_save_bytes"),
        get("remat_flops"),
        get("tau_fwd"),
        get("tau_bwd"),
        get("requires_grad_in"),
        get("requires_grad_param")
    };
}

py::tuple
instantiate(const OperatorRecipe& recipe, const RecipeInputs& inputs) {
    RecipeGraph result;
    {
        py::gil_scoped_release release;
        result = recipe.instantiate(inputs);
    }
    py::list rows;
    for (const graph::Node& node : result.nodes) {
        const auto [stage_id, iteration] = result.origins[node.id];
        const graph::Costs& c = node.costs;
        py::tuple parents(node.parents.size());
        for (std::size_t i = 0; i < node.parents.size(); ++i)
            parents[i] = node.parents[i];
        // Cost fields follow the public OpNode positional constructor.
        rows.append(
            py::make_tuple(
                stage_id,
                iteration,
                c.work,
                c.dx,
                c.dw,
                c.traffic,
                c.store_traffic,
                c.remat_traffic,
                c.tiled_traffic,
                c.tiled_backward,
                c.saved_bytes,
                c.recompute_work,
                c.steps,
                c.gradient_steps,
                parents,
                c.gradient_input,
                c.gradient_parameter
            )
        );
    }
    const graph::Boundary& b = result.boundary;
    return py::make_tuple(result.variables, rows, b.inputs, b.parameters, b.outputs);
}
} // namespace

void
bind_recipes(py::module_& m) {
    using namespace proofline::performance;
    m.def("dependency_order", [](const std::vector<NamedDependency>& edges) {
        return dependency_order(edges);
    });
    py::class_<RecipeInputs>(m, "Inputs").def(py::init<double, double, double, Overrides>());
    py::class_<RecipeStage>(m, "Stage").def(py::init(&stage));
    py::class_<OperatorRecipe>(m, "OperatorRecipe")
        .def(py::init<std::string, std::vector<Assignment>, std::vector<RecipeStage>>())
        .def("variables", &OperatorRecipe::variables)
        .def("instantiate", &instantiate);
    py::class_<AttentionAccounting>(m, "AttentionAccounting")
        .def(
            py::init<
                const Formula&,
                const Formula&,
                const Formula&,
                const Formula&,
                const Formula&
            >()
        )
        .def(
            "evaluate",
            [](const AttentionAccounting& model,
               double pairs,
               double qk,
               double value,
               bool masked,
               bool softcap,
               bool dropout) {
                const AttentionWork w = model.evaluate(pairs, qk, value, masked, softcap, dropout);
                return py::make_tuple(w.tensor, w.scalar, w.sfu);
            }
        );
}
} // namespace proofline::bindings
