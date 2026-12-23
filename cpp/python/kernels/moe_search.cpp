#include "../../src/kernels/moe_geometry.hpp"
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace proofline::bindings {
namespace py = pybind11;

namespace {
using Count = nongemm::Count;

struct Wide {
    py::object n;

    explicit Wide(Count value)
        : n(py::int_(value)) {}

    explicit Wide(py::object value)
        : n(std::move(value)) {}

    bool
    operator<(const Wide& rhs) const {
        return n < rhs.n;
    }

    Wide
    operator+(const Wide& rhs) const {
        return Wide(n + rhs.n);
    }

    Wide
    operator-(const Wide& rhs) const {
        return Wide(n - rhs.n);
    }

    Wide
    operator*(const Wide& rhs) const {
        return Wide(n * rhs.n);
    }

    Wide
    ceil(Count d) const {
        return Wide((n + py::int_(d - 1)).attr("__floordiv__")(py::int_(d)));
    }

    double
    real() const {
        const double value = PyLong_AsDouble(n.ptr());
        if (value == -1 && PyErr_Occurred()) {
            PyErr_Clear();
            throw std::invalid_argument("MoE projection exceeds float64 range");
        }
        return value;
    }

    double
    ratio(const Wide& rhs) const {
        return (n / rhs.n).cast<double>();
    }
};

kernels::MoePlan
solve(
    const kernels::MoeSearch& query,
    py::int_ hidden,
    py::int_ ffn,
    bool gated,
    const py::sequence& routed,
    std::size_t top_k
) {
    using namespace kernels;
    try {
        const MoeProblem problem{
            hidden.cast<Count>(),
            ffn.cast<Count>(),
            gated,
            routed.cast<std::vector<Count>>()
        };
        py::gil_scoped_release release;
        return search_moe(query, problem, top_k);
    } catch (const py::cast_error&) {
        // At least one dimension itself requires arbitrary-width integers.
    } catch (const std::overflow_error&) {
        // Dimensions fit individually but intermediate tile work is larger.
    }
    std::vector<Wide> counts;
    for (const py::handle n : routed)
        counts.emplace_back(py::cast<py::int_>(n));
    const moe::Work work = moe::project(query, Wide(hidden), Wide(ffn), gated, counts);
    py::gil_scoped_release release;
    return moe::select(query, work, top_k);
}
} // namespace

void
bind_moe_search(py::module_& m) {
    using namespace proofline::kernels;
    using Axis = std::vector<nongemm::Count>;
    py::class_<MoeSearch>(m, "Search")
        .def(
            py::init<
                nongemm::Machine,
                occupancy::Limits,
                Axis,
                Axis,
                Axis,
                Axis,
                Axis,
                occupancy::Count,
                occupancy::Count,
                double,
                double
            >()
        );
    py::class_<MoeChoice>(m, "Choice")
        .def_readonly("block_m", &MoeChoice::block_m)
        .def_readonly("block_n", &MoeChoice::block_n)
        .def_readonly("block_k", &MoeChoice::block_k)
        .def_property_readonly(
            "strategy",
            [](const MoeChoice& c) { return static_cast<std::size_t>(c.strategy); }
        )
        .def_readonly("warps", &MoeChoice::warps)
        .def_readonly("stages", &MoeChoice::stages)
        .def_readonly("registers", &MoeChoice::registers)
        .def_readonly("resident", &MoeChoice::resident)
        .def_readonly("smem_bytes", &MoeChoice::smem_bytes)
        .def_readonly("occupancy_pct", &MoeChoice::occupancy_pct)
        .def_readonly("seconds", &MoeChoice::seconds)
        .def_readonly("waste", &MoeChoice::waste)
        .def_readonly("efficiency", &MoeChoice::efficiency)
        .def_readonly("binding", &MoeChoice::binding);
    py::class_<MoePlan>(m, "Plan")
        .def_readonly("useful_flops", &MoePlan::useful_flops)
        .def_readonly("weight_bytes", &MoePlan::weight_bytes)
        .def_readonly("compulsory_bytes", &MoePlan::compulsory_bytes)
        .def_readonly("floor_seconds", &MoePlan::floor_seconds)
        .def_readonly("feasible", &MoePlan::feasible)
        .def_readonly("register_rejections", &MoePlan::register_rejections)
        .def_readonly("shared_rejections", &MoePlan::shared_rejections)
        .def_readonly("residency_rejections", &MoePlan::residency_rejections)
        .def_readonly("choices", &MoePlan::choices)
        .def_readonly("best_by_strategy", &MoePlan::best_by_strategy)
        .def_property_readonly("attempted", &MoePlan::attempted);
    m.def("search", &solve);
}
} // namespace proofline::bindings
