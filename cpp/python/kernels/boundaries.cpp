#include <proofline/kernels/boundaries.hpp>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace proofline::bindings {
namespace py = pybind11;

namespace {
using namespace proofline::kernels;
// The public Python ledger accepts Fraction and arbitrary-width integers.
// Instantiate the same C++ equations over that ordered field for exact replay.
using Exact = py::object;
using Ledger = BoundaryLedger<Exact>;

Ledger
allocate(
    const py::sequence& rows,
    pipeline::Edges parents,
    const std::vector<Exact>& ready,
    const std::array<Exact, 7>& budget
) {
    if (rows.size() != ready.size())
        throw std::invalid_argument("Boundary readiness and stage counts differ");
    std::vector<BoundaryStage<Exact>> stages;
    stages.reserve(rows.size());
    for (py::handle item : rows) {
        const auto row = py::reinterpret_borrow<py::dict>(item);
        stages.push_back(
            {row["act_out_bytes_fr"],
             row["cons_act_read_cap_bytes_fr"],
             row["q_fwd_fr"],
             row["q_hk_fwd_fr"],
             row["t_comp_us_fr"],
             row["t_mem_us_fr"],
             row["t_hk_us_fr"],
             row["t_active_us_fr"],
             row["t_tail_us_fr"],
             row["t_load_wt_us_fr"],
             ready[stages.size()]}
        );
    }
    return allocate_handoffs<Exact>(
        stages,
        std::move(parents),
        std::make_from_tuple<BoundaryBudget<Exact>>(budget)
    );
}

py::list
handoffs(const Ledger& ledger) {
    py::list rows;
    for (const auto& edge : ledger.handoffs)
        rows.append(py::make_tuple(edge.producer, edge.consumer, edge.l2_us, edge.stream_us));
    return rows;
}

py::tuple
project(
    const Ledger& ledger,
    const Exact& floor,
    const Exact& graph,
    const Exact& eager,
    const Exact& atomic,
    const Exact& drain
) {
    const BoundaryTimes<Exact> result = price_boundaries(
        ledger,
        {floor, graph, eager, atomic, drain},
        [](const Exact& amount, std::size_t n) { return amount * py::int_(n); }
    );
    return py::make_tuple(
        result.graph_us,
        result.eager_us,
        result.persistent_us,
        result.gain_us,
        result.gross_us,
        result.gain_sign
    );
}
} // namespace

void
bind_boundaries(py::module_& m) {
    py::class_<Ledger>(m, "Ledger")
        .def_readonly("active_us", &Ledger::sequential_us)
        .def_readonly("hidden_us", &Ledger::hidden_us)
        .def_readonly("l2_us", &Ledger::l2_us)
        .def_readonly("stream_us", &Ledger::stream_us)
        .def_readonly("saved_bytes", &Ledger::saved_bytes)
        .def_readonly("remaining_bytes", &Ledger::remaining_bytes)
        .def_readonly("observed_us", &Ledger::observed_us)
        .def_readonly("recovered_us", &Ledger::recovered_us)
        .def_readonly("unrecovered_us", &Ledger::unrecovered_us)
        .def_readonly("overlap", &Ledger::overlap)
        .def_readonly("recovery", &Ledger::recovery)
        .def_readonly("parents", &Ledger::parents)
        .def_property_readonly("handoffs", &handoffs)
        .def("price", &project);
    m.def("allocate", &allocate);
    m.def(
        "floor",
        [](const std::vector<Exact>& work,
           const std::vector<Exact>& traffic,
           const std::vector<Exact>& tiled,
           const Exact& edges,
           const Exact& parameters,
           const Exact& us_per_flop,
           const Exact& us_per_byte) {
            const auto floor = boundary_floor<Exact>(
                work,
                traffic,
                tiled,
                edges,
                parameters,
                us_per_flop,
                us_per_byte
            );
            return std::tuple{floor.minimum_bytes, floor.stage_bytes, floor.active_us};
        }
    );
    m.def(
        "classify",
        [](bool supported,
           bool resident,
           int sign,
           double gross,
           double graph,
           std::optional<double> persistent,
           double min_tax,
           double high_tax,
           double min_speedup) {
            constexpr std::array labels{
                "unsupported_backend",
                "infeasible_resource_pressure",
                "sync_overhead_dominated_no_gain",
                "compute_saturated_marginal_gain",
                "small_batch_boundary_dominated",
                "moderate_boundary_tax"
            };
            const auto value = classify_boundaries(
                supported,
                resident,
                sign,
                gross,
                graph,
                persistent,
                min_tax,
                high_tax,
                min_speedup
            );
            return std::pair{labels[static_cast<std::size_t>(value.regime)], value.tax_pct};
        }
    );
}
} // namespace proofline::bindings
